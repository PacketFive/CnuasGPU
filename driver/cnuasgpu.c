/*
 * CnuasGPU - kernel driver.
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include <linux/atomic.h>
#include <linux/cdev.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/init.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/iosys-map.h>
#include <linux/kernel.h>
#include <linux/kref.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/overflow.h>
#include <linux/pci.h>
#include <linux/rwsem.h>
#include <linux/scatterlist.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/version.h>
#include <linux/wait.h>

#include "cnuasgpu.h"

MODULE_LICENSE("GPL");
MODULE_AUTHOR("PacketFive / Project Cnuas");
MODULE_DESCRIPTION("CnuasGPU virtual GPU driver");
MODULE_VERSION(CNUASGPU_DRV_VERSION);
/* The namespace argument became a string literal in 6.13; before that it
 * was a bare token that the macro stringified itself. Getting it wrong
 * builds cleanly and then fails at modpost, so the guard is not
 * cosmetic. */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#else
MODULE_IMPORT_NS(DMA_BUF);
#endif

static dev_t cnuasgpu_devt;
static struct class *cnuasgpu_class;
static DEFINE_IDA(cnuasgpu_minor_ida);

static int cnuasgpu_link_status(struct cnuasgpu_device *hd, void __user *arg);
static int cnuasgpu_link_send(struct cnuasgpu_device *hd, void __user *arg);
static int cnuasgpu_link_recv(struct cnuasgpu_device *hd, void __user *arg);

static const struct pci_device_id cnuasgpu_pci_ids[] = {
	{ PCI_DEVICE(CNUASGPU_VENDOR_ID, CNUASGPU_DEVICE_ID) },
	{ 0 },
};
MODULE_DEVICE_TABLE(pci, cnuasgpu_pci_ids);

static inline u32 cnuasgpu_read(struct cnuasgpu_device *hd, u32 reg)
{
	return readl(hd->bar0 + reg);
}

static inline void cnuasgpu_write(struct cnuasgpu_device *hd, u32 reg, u32 val)
{
	writel(val, hd->bar0 + reg);
}

/* ---- Device and allocation lifetime ---------------------------------
 *
 * A dma-buf export (see the peer-memory section further down) can
 * outlive both the /dev/cnuasgpuN file that created it and the PCI
 * bind of the device it points into. Two reference counts make that
 * safe:
 *
 *   struct cnuasgpu_device::ref  one for the driver bind, one per
 *                                live export. BAR1 stays iomapped and
 *                                its PCI regions stay claimed until
 *                                this hits zero, so an established
 *                                iomem mapping never dangles.
 *
 *   struct cnuasgpu_alloc_node::ref  one for the owning file, one per
 *                                live export of any subrange.
 *
 * Neither count lets a consumer touch a device that is physically
 * gone: cnuasgpu_remove() sets hd->removed under hd->removed_sem and
 * every dma-buf entry point rechecks it.
 */

static void cnuasgpu_dev_release(struct kref *kref)
{
	struct cnuasgpu_device *hd =
		container_of(kref, struct cnuasgpu_device, ref);
	struct pci_dev *pdev = hd->pdev;

	if (hd->bar1)
		pci_iounmap(pdev, hd->bar1);
	if (hd->bar0)
		pci_iounmap(pdev, hd->bar0);
	if (hd->regions_held)
		pci_release_regions(pdev);

	kfree(hd);
	pci_dev_put(pdev);
}

static inline struct cnuasgpu_device *cnuasgpu_dev_get(struct cnuasgpu_device *hd)
{
	kref_get(&hd->ref);
	return hd;
}

static inline void cnuasgpu_dev_put(struct cnuasgpu_device *hd)
{
	kref_put(&hd->ref, cnuasgpu_dev_release);
}

/*
 * Enter a section that touches the device: BAR MMIO, BAR physical
 * addresses, anything that stops being real once the PCI device is
 * unbound. Pairs with cnuasgpu_dev_exit(). cnuasgpu_remove() takes
 * the same lock for write, so entering after removal fails and
 * removal waits for sections already in flight.
 */
static int cnuasgpu_dev_enter(struct cnuasgpu_device *hd)
{
	down_read(&hd->removed_sem);
	if (hd->removed) {
		up_read(&hd->removed_sem);
		return -ENODEV;
	}
	return 0;
}

static void cnuasgpu_dev_exit(struct cnuasgpu_device *hd)
{
	up_read(&hd->removed_sem);
}

/* Caller must hold hd->alloc_lock. */
static void cnuasgpu_alloc_release(struct kref *kref)
{
	struct cnuasgpu_alloc_node *node =
		container_of(kref, struct cnuasgpu_alloc_node, ref);
	struct cnuasgpu_device *hd = node->hd;

	lockdep_assert_held(&hd->alloc_lock);

	list_del(&node->node);
	hd->used_bytes -= node->size;
	kfree(node);
}

/* Drop a reference while holding hd->alloc_lock. */
static inline void cnuasgpu_alloc_put_locked(struct cnuasgpu_alloc_node *node)
{
	kref_put(&node->ref, cnuasgpu_alloc_release);
}

static int cnuasgpu_open(struct inode *inode, struct file *filp)
{
	struct cnuasgpu_device *hd;
	struct cnuasgpu_fctx *fctx;

	hd = container_of(inode->i_cdev, struct cnuasgpu_device, cdev);

	fctx = kzalloc(sizeof(*fctx), GFP_KERNEL);
	if (!fctx)
		return -ENOMEM;
	/*
	 * The open file keeps hd alive on its own so an ioctl racing
	 * PCI removal finds a live (if -ENODEV-flagged) struct rather
	 * than freed memory.
	 */
	fctx->hd = cnuasgpu_dev_get(hd);
	INIT_LIST_HEAD(&fctx->allocs);

	filp->private_data = fctx;
	return 0;
}

static int cnuasgpu_release(struct inode *inode, struct file *filp)
{
	struct cnuasgpu_fctx *fctx = filp->private_data;
	struct cnuasgpu_device *hd = fctx->hd;
	struct cnuasgpu_alloc_node *node, *tmp;
	u64 reclaimed = 0;
	unsigned int reclaimed_n = 0;
	unsigned int orphaned_n = 0;

	mutex_lock(&hd->alloc_lock);
	list_for_each_entry_safe(node, tmp, &fctx->allocs, fnode) {
		list_del(&node->fnode);
		node->owner_gone = true;
		if (node->export_count) {
			/*
			 * Still exported. The range keeps its BAR1
			 * bytes and its used_bytes accounting until
			 * the last dma-buf reference goes away; the
			 * fd the consumer holds stays valid.
			 */
			orphaned_n++;
			cnuasgpu_alloc_put_locked(node);
			continue;
		}
		reclaimed += node->size;
		reclaimed_n++;
		cnuasgpu_alloc_put_locked(node);
	}
	mutex_unlock(&hd->alloc_lock);

	if (reclaimed_n)
		dev_dbg(&hd->pdev->dev,
			"release: reclaimed %u allocations (%llu bytes)\n",
			reclaimed_n, reclaimed);
	if (orphaned_n)
		dev_dbg(&hd->pdev->dev,
			"release: %u allocations still exported, deferred\n",
			orphaned_n);

	kfree(fctx);
	cnuasgpu_dev_put(hd);
	return 0;
}

static int cnuasgpu_get_info(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_info info;

	info.gpu_id = cnuasgpu_read(hd, CNUASGPU_REG_GPU_ID);
	info.sm_count = cnuasgpu_read(hd, CNUASGPU_REG_SM_COUNT);
	info.lanes_per_sm = cnuasgpu_read(hd, CNUASGPU_REG_LANES_PER_SM);
	info.tensor_size = cnuasgpu_read(hd, CNUASGPU_REG_TENSOR_SIZE);
	info.devmem_size = hd->bar1_size;
	info.devmem_used = hd->used_bytes;
	info.fw_version = cnuasgpu_read(hd, CNUASGPU_REG_FW_VERSION);
	info.revision = cnuasgpu_read(hd, CNUASGPU_REG_REVISION);

	if (copy_to_user(arg, &info, sizeof(info)))
		return -EFAULT;

	return 0;
}

static int cnuasgpu_alloc(struct cnuasgpu_fctx *fctx, void __user *arg)
{
	struct cnuasgpu_device *hd = fctx->hd;
	struct cnuasgpu_alloc req;
	struct cnuasgpu_alloc_node *node;
	int rc = 0;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	if (req.size == 0)
		return -EINVAL;

	req.size = ALIGN(req.size, PAGE_SIZE);

	node = kzalloc(sizeof(*node), GFP_KERNEL);
	if (!node)
		return -ENOMEM;

	mutex_lock(&hd->alloc_lock);
	if (hd->next_offset + req.size > hd->bar1_size) {
		rc = -ENOMEM;
		goto out;
	}

	kref_init(&node->ref);
	node->hd = hd;
	node->offset = hd->next_offset;
	node->size = req.size;
	list_add(&node->node, &hd->allocs);
	list_add(&node->fnode, &fctx->allocs);

	req.dev_offset = node->offset;
	hd->next_offset += req.size;
	hd->used_bytes += req.size;
out:
	mutex_unlock(&hd->alloc_lock);

	if (rc) {
		kfree(node);
		return rc;
	}

	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_free(struct cnuasgpu_fctx *fctx, void __user *arg)
{
	struct cnuasgpu_device *hd = fctx->hd;
	u64 offset;
	struct cnuasgpu_alloc_node *node, *tmp;
	int rc = -EINVAL;

	if (copy_from_user(&offset, arg, sizeof(offset)))
		return -EFAULT;

	mutex_lock(&hd->alloc_lock);
	list_for_each_entry_safe(node, tmp, &fctx->allocs, fnode) {
		if (node->offset != offset)
			continue;
		if (node->export_count) {
			/*
			 * An explicit free of a range that still has
			 * live dma-buf exports is a consumer bug, not
			 * something to paper over: the importer would
			 * keep reading BAR1 bytes that the allocator
			 * had handed to somebody else.
			 */
			rc = -EBUSY;
			break;
		}
		list_del(&node->fnode);
		node->owner_gone = true;
		cnuasgpu_alloc_put_locked(node);
		rc = 0;
		break;
	}
	mutex_unlock(&hd->alloc_lock);
	return rc;
}

static int cnuasgpu_memcpy(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_memcpy req;
	void __user *user_ptr;
	void __iomem *dev_ptr;
	void *bounce;
	size_t chunk;
	size_t remaining;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	if (req.dev_offset + req.size > hd->bar1_size)
		return -EINVAL;

	if (req.direction != CNUASGPU_MEMCPY_H2D &&
	    req.direction != CNUASGPU_MEMCPY_D2H &&
	    req.direction != CNUASGPU_MEMCPY_D2D)
		return -EINVAL;

	user_ptr = (void __user *)(uintptr_t)req.user_ptr;
	dev_ptr = hd->bar1 + req.dev_offset;

	if (req.direction == CNUASGPU_MEMCPY_D2D) {
		void __iomem *src = hd->bar1 + req.user_ptr;
		memcpy_toio(dev_ptr, (void *)src, req.size);
		return 0;
	}

	bounce = kmalloc(min_t(size_t, req.size, PAGE_SIZE * 16), GFP_KERNEL);
	if (!bounce)
		return -ENOMEM;

	remaining = req.size;
	while (remaining) {
		chunk = min_t(size_t, remaining, PAGE_SIZE * 16);

		if (req.direction == CNUASGPU_MEMCPY_H2D) {
			if (copy_from_user(bounce, user_ptr, chunk)) {
				kfree(bounce);
				return -EFAULT;
			}
			memcpy_toio(dev_ptr, bounce, chunk);
		} else {
			memcpy_fromio(bounce, dev_ptr, chunk);
			if (copy_to_user(user_ptr, bounce, chunk)) {
				kfree(bounce);
				return -EFAULT;
			}
		}

		user_ptr += chunk;
		dev_ptr += chunk;
		remaining -= chunk;
	}

	kfree(bounce);
	return 0;
}

/* ---- Peer memory: dma-buf export of a BAR1 subrange -----------------
 *
 * This is the CnuasGPU half of the Cnuas peer-memory path. It is a
 * plain dma-buf exporter over a window of the device's PCI BAR1,
 * NOT the legacy out-of-tree ib_register_peer_memory_client shim
 * that nvidia-peermem implements: the pinned Cnuas kernel carries
 * ib_device_ops.reg_user_mr_dmabuf and UVERBS_METHOD_REG_DMABUF_MR,
 * so an RDMA provider imports this fd through the standard verbs
 * ibv_reg_dmabuf_mr() call and no side-channel registration API is
 * needed.
 *
 * The exported memory is device MMIO. Importers are told so:
 *
 *   .vmap        hands back an iosys_map tagged is_iomem, so the
 *                importer is forced through iosys_map_memcpy_to/from
 *                (memcpy_toio/fromio) rather than a plain memcpy.
 *   .mmap        uses io_remap_pfn_range with a write-combining
 *                pgprot, and covers only the exported subrange.
 *   .map_dma_buf attempts a real peer-to-peer mapping with
 *                dma_map_resource() and fails cleanly when the
 *                importer is not peer2peer-capable or the platform
 *                cannot represent the BAR. The Cnuas software RNIC
 *                importer never needs this path -- it copies through
 *                the vmap -- so a failure here is not fatal to the
 *                Cnuas peer-memory story.
 */

struct cnuasgpu_export {
	struct cnuasgpu_device *hd;
	struct cnuasgpu_alloc_node *node;
	u64 offset;		/* absolute BAR1 offset of the window */
	u64 size;
	u32 flags;

	struct mutex lock;	/* guards the two counts below */
	unsigned int vmap_count;
	unsigned int cpu_access_count;
};

/*
 * Take hd->removed_sem for read and confirm the PCI device is still
 * bound. Every dma-buf entry point that dereferences BAR1 goes
 * through this, so a surprise removal turns into -ENODEV instead of
 * MMIO reads against a device that is no longer there.
 */
static int cnuasgpu_export_enter(struct cnuasgpu_export *exp)
{
	return cnuasgpu_dev_enter(exp->hd);
}

static void cnuasgpu_export_exit(struct cnuasgpu_export *exp)
{
	cnuasgpu_dev_exit(exp->hd);
}

static int cnuasgpu_dmabuf_attach(struct dma_buf *dmabuf,
				  struct dma_buf_attachment *attach)
{
	struct cnuasgpu_export *exp = dmabuf->priv;
	int rc;

	rc = cnuasgpu_export_enter(exp);
	if (rc)
		return rc;
	cnuasgpu_export_exit(exp);
	return 0;
}

static struct sg_table *cnuasgpu_dmabuf_map(struct dma_buf_attachment *attach,
					    enum dma_data_direction dir)
{
	struct cnuasgpu_export *exp = attach->dmabuf->priv;
	struct sg_table *sgt;
	dma_addr_t dma_addr;
	phys_addr_t phys;
	int rc;

	/*
	 * BAR MMIO has no struct page behind it, so the only honest
	 * mapping is a peer-to-peer one. An importer that did not ask
	 * for peer2peer would silently treat the result as normal
	 * system memory.
	 */
	if (!attach->peer2peer)
		return ERR_PTR(-EOPNOTSUPP);

	rc = cnuasgpu_export_enter(exp);
	if (rc)
		return ERR_PTR(rc);

	/*
	 * A read-only export must not hand out a mapping the importer
	 * can write through, and scatterlist lengths are unsigned int:
	 * a range of 4 GiB or more would be published truncated while
	 * the full span stayed mapped.
	 */
	if ((exp->flags & CNUASGPU_EXPORT_F_RDONLY) &&
	    (dir == DMA_TO_DEVICE || dir == DMA_BIDIRECTIONAL)) {
		rc = -EPERM;
		goto err_exit;
	}
	if (exp->size > (u64)UINT_MAX) {
		rc = -EOPNOTSUPP;
		goto err_exit;
	}

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt) {
		rc = -ENOMEM;
		goto err_exit;
	}

	rc = sg_alloc_table(sgt, 1, GFP_KERNEL);
	if (rc)
		goto err_free_sgt;

	phys = exp->hd->bar1_phys + exp->offset;
	dma_addr = dma_map_resource(attach->dev, phys, (size_t)exp->size, dir,
				    DMA_ATTR_SKIP_CPU_SYNC);
	if (dma_mapping_error(attach->dev, dma_addr)) {
		/*
		 * No IOMMU route from the importer to this BAR. Fail
		 * safely rather than handing back a bogus address --
		 * the Cnuas RNIC importer does not use this path.
		 */
		rc = -EOPNOTSUPP;
		goto err_free_table;
	}

	sg_dma_address(sgt->sgl) = dma_addr;
	sg_dma_len(sgt->sgl) = (unsigned int)exp->size;
	sgt->nents = 1;

	cnuasgpu_export_exit(exp);
	return sgt;

err_free_table:
	sg_free_table(sgt);
err_free_sgt:
	kfree(sgt);
err_exit:
	cnuasgpu_export_exit(exp);
	return ERR_PTR(rc);
}

static void cnuasgpu_dmabuf_unmap(struct dma_buf_attachment *attach,
				  struct sg_table *sgt,
				  enum dma_data_direction dir)
{
	if (!sgt)
		return;

	if (sgt->nents)
		dma_unmap_resource(attach->dev, sg_dma_address(sgt->sgl),
				   sg_dma_len(sgt->sgl), dir,
				   DMA_ATTR_SKIP_CPU_SYNC);
	sg_free_table(sgt);
	kfree(sgt);
}

static int cnuasgpu_dmabuf_mmap(struct dma_buf *dmabuf,
				struct vm_area_struct *vma)
{
	struct cnuasgpu_export *exp = dmabuf->priv;
	unsigned long size = vma->vm_end - vma->vm_start;
	unsigned long pgoff = vma->vm_pgoff;
	u64 window_off;
	int rc;

	if (size == 0 || (size & ~PAGE_MASK))
		return -EINVAL;
	if (pgoff > (exp->size >> PAGE_SHIFT))
		return -EINVAL;

	window_off = (u64)pgoff << PAGE_SHIFT;
	if (window_off + size > exp->size)
		return -EINVAL;

	if ((exp->flags & CNUASGPU_EXPORT_F_RDONLY) &&
	    (vma->vm_flags & VM_WRITE))
		return -EPERM;

	rc = cnuasgpu_export_enter(exp);
	if (rc)
		return rc;

	if (exp->flags & CNUASGPU_EXPORT_F_RDONLY)
		vm_flags_clear(vma, VM_MAYWRITE);

	vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
	rc = io_remap_pfn_range(vma, vma->vm_start,
				(exp->hd->bar1_phys + exp->offset +
				 window_off) >> PAGE_SHIFT,
				size, vma->vm_page_prot);
	cnuasgpu_export_exit(exp);
	return rc;
}

static int cnuasgpu_dmabuf_vmap(struct dma_buf *dmabuf, struct iosys_map *map)
{
	struct cnuasgpu_export *exp = dmabuf->priv;
	int rc;

	rc = cnuasgpu_export_enter(exp);
	if (rc)
		return rc;

	/*
	 * BAR1 is already iomapped for the whole device; the export
	 * is a window into it, so there is nothing to establish here
	 * beyond handing back the tagged pointer. Flagging it iomem
	 * is what keeps importers off plain memcpy.
	 */
	iosys_map_set_vaddr_iomem(map, exp->hd->bar1 + exp->offset);

	mutex_lock(&exp->lock);
	exp->vmap_count++;
	mutex_unlock(&exp->lock);

	cnuasgpu_export_exit(exp);
	return 0;
}

static void cnuasgpu_dmabuf_vunmap(struct dma_buf *dmabuf,
				   struct iosys_map *map)
{
	struct cnuasgpu_export *exp = dmabuf->priv;

	mutex_lock(&exp->lock);
	if (!WARN_ON(exp->vmap_count == 0))
		exp->vmap_count--;
	mutex_unlock(&exp->lock);

	iosys_map_clear(map);
}

static int cnuasgpu_dmabuf_begin_cpu_access(struct dma_buf *dmabuf,
					    enum dma_data_direction dir)
{
	struct cnuasgpu_export *exp = dmabuf->priv;
	int rc;

	if ((exp->flags & CNUASGPU_EXPORT_F_RDONLY) &&
	    (dir == DMA_TO_DEVICE || dir == DMA_BIDIRECTIONAL))
		return -EPERM;

	rc = cnuasgpu_export_enter(exp);
	if (rc)
		return rc;

	/*
	 * Uncached device MMIO: there are no CPU cache lines to
	 * invalidate or write back. The count exists so a missing
	 * end_cpu_access shows up as a warning at release rather
	 * than as silence.
	 */
	mutex_lock(&exp->lock);
	exp->cpu_access_count++;
	mutex_unlock(&exp->lock);

	cnuasgpu_export_exit(exp);
	return 0;
}

static int cnuasgpu_dmabuf_end_cpu_access(struct dma_buf *dmabuf,
					  enum dma_data_direction dir)
{
	struct cnuasgpu_export *exp = dmabuf->priv;
	int rc = 0;

	mutex_lock(&exp->lock);
	if (exp->cpu_access_count == 0)
		rc = -EINVAL;
	else
		exp->cpu_access_count--;
	mutex_unlock(&exp->lock);

	return rc;
}

static void cnuasgpu_dmabuf_release(struct dma_buf *dmabuf)
{
	struct cnuasgpu_export *exp = dmabuf->priv;
	struct cnuasgpu_device *hd = exp->hd;
	struct cnuasgpu_alloc_node *node = exp->node;

	WARN_ON(exp->vmap_count);
	if (exp->cpu_access_count)
		pr_debug("cnuasgpu: export released with %u unmatched begin_cpu_access\n",
			 exp->cpu_access_count);

	mutex_lock(&hd->alloc_lock);
	node->export_count--;
	/*
	 * Drops the export's reference. If the owning file is already
	 * gone this is the last one and the range is reclaimed here,
	 * which is exactly the orphan case: the consumer outlived the
	 * process that allocated the memory.
	 */
	cnuasgpu_alloc_put_locked(node);
	mutex_unlock(&hd->alloc_lock);

	atomic_dec(&hd->export_count);
	mutex_destroy(&exp->lock);
	kfree(exp);
	cnuasgpu_dev_put(hd);
}

static const struct dma_buf_ops cnuasgpu_dmabuf_ops = {
	.attach           = cnuasgpu_dmabuf_attach,
	.map_dma_buf      = cnuasgpu_dmabuf_map,
	.unmap_dma_buf    = cnuasgpu_dmabuf_unmap,
	.release          = cnuasgpu_dmabuf_release,
	.mmap             = cnuasgpu_dmabuf_mmap,
	.vmap             = cnuasgpu_dmabuf_vmap,
	.vunmap           = cnuasgpu_dmabuf_vunmap,
	.begin_cpu_access = cnuasgpu_dmabuf_begin_cpu_access,
	.end_cpu_access   = cnuasgpu_dmabuf_end_cpu_access,
};

/*
 * Find the caller's allocation that fully contains [off, off+size).
 * Caller holds hd->alloc_lock. Returns NULL when the range crosses
 * an allocation boundary or belongs to somebody else -- exporting a
 * range this file does not own is exactly the hole a peer-memory
 * interface must not have.
 */
static struct cnuasgpu_alloc_node *
cnuasgpu_find_owned_range(struct cnuasgpu_fctx *fctx, u64 off, u64 size)
{
	struct cnuasgpu_alloc_node *node;

	list_for_each_entry(node, &fctx->allocs, fnode) {
		if (off < node->offset)
			continue;
		if (off - node->offset > node->size)
			continue;
		if (size > node->size - (off - node->offset))
			continue;
		return node;
	}
	return NULL;
}

static int cnuasgpu_export_dmabuf(struct cnuasgpu_fctx *fctx, void __user *arg)
{
	DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
	struct cnuasgpu_device *hd = fctx->hd;
	struct cnuasgpu_export_dmabuf req;
	struct cnuasgpu_alloc_node *node;
	struct cnuasgpu_export *exp;
	struct dma_buf *dmabuf;
	int fd;
	int rc;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	rc = cnuasgpu_export_check(&req, PAGE_SIZE, hd->bar1_size);
	if (rc)
		return rc;

	exp = kzalloc(sizeof(*exp), GFP_KERNEL);
	if (!exp)
		return -ENOMEM;
	mutex_init(&exp->lock);

	mutex_lock(&hd->alloc_lock);
	if (hd->removed) {
		mutex_unlock(&hd->alloc_lock);
		rc = -ENODEV;
		goto err_free_exp;
	}
	node = cnuasgpu_find_owned_range(fctx, req.dev_offset, req.size);
	if (!node) {
		mutex_unlock(&hd->alloc_lock);
		rc = -ENOENT;
		goto err_free_exp;
	}
	kref_get(&node->ref);
	node->export_count++;
	mutex_unlock(&hd->alloc_lock);

	exp->hd = cnuasgpu_dev_get(hd);
	exp->node = node;
	exp->offset = req.dev_offset;
	exp->size = req.size;
	exp->flags = req.flags;
	atomic_inc(&hd->export_count);

	exp_info.ops = &cnuasgpu_dmabuf_ops;
	exp_info.size = req.size;
	exp_info.flags = O_RDWR;
	exp_info.priv = exp;

	dmabuf = dma_buf_export(&exp_info);
	if (IS_ERR(dmabuf)) {
		rc = PTR_ERR(dmabuf);
		goto err_drop_refs;
	}

	fd = get_unused_fd_flags((req.flags & CNUASGPU_EXPORT_F_CLOEXEC) ?
				 O_CLOEXEC : 0);
	if (fd < 0) {
		rc = fd;
		/* Runs cnuasgpu_dmabuf_release, which owns the
		 * teardown of everything set up above. */
		dma_buf_put(dmabuf);
		goto err_free_nothing;
	}

	req.fd = fd;
	if (copy_to_user(arg, &req, sizeof(req))) {
		put_unused_fd(fd);
		dma_buf_put(dmabuf);
		rc = -EFAULT;
		goto err_free_nothing;
	}

	/* Past this point the fd is the consumer's and nothing here
	 * may unwind it. */
	fd_install(fd, dmabuf->file);
	return 0;

err_drop_refs:
	mutex_lock(&hd->alloc_lock);
	node->export_count--;
	cnuasgpu_alloc_put_locked(node);
	mutex_unlock(&hd->alloc_lock);
	atomic_dec(&hd->export_count);
	/* Last, because everything above dereferences hd. */
	cnuasgpu_dev_put(hd);
err_free_exp:
	mutex_destroy(&exp->lock);
	kfree(exp);
	return rc;
err_free_nothing:
	return rc;
}

static bool cnuasgpu_peer_rdma_supported(void)
{
	/*
	 * Only claim the capability when the exporter is actually
	 * compiled in. CONFIG_DMA_SHARED_BUFFER=n turns dma_buf_export
	 * into a stub, and advertising peer RDMA in that build would
	 * have consumers plan around a path that cannot work.
	 */
	return IS_ENABLED(CONFIG_DMA_SHARED_BUFFER);
}

static int cnuasgpu_get_caps(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_caps caps;

	if (copy_from_user(&caps, arg, sizeof(caps)))
		return -EFAULT;
	if (caps.abi_version != CNUASGPU_CAPS_ABI_VERSION)
		return -EINVAL;
	if (caps.reserved[0] || caps.reserved[1])
		return -EINVAL;

	memset(&caps, 0, sizeof(caps));
	caps.abi_version = CNUASGPU_CAPS_ABI_VERSION;
	caps.caps = CNUASGPU_CAP_LINK;
	if (cnuasgpu_peer_rdma_supported())
		caps.caps |= CNUASGPU_CAP_PEER_RDMA_DMABUF;
	caps.export_align = PAGE_SIZE;
	caps.export_max = hd->bar1_size;

	if (copy_to_user(arg, &caps, sizeof(caps)))
		return -EFAULT;
	return 0;
}

static long cnuasgpu_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct cnuasgpu_fctx *fctx = filp->private_data;
	struct cnuasgpu_device *hd = fctx->hd;
	void __user *p = (void __user *)arg;
	long rc;

	switch (cmd) {
	/*
	 * Commands that touch no MMIO and no BAR address run without
	 * the removal lock. ALLOC and FREE only move bookkeeping;
	 * CAPS answers from driver state. EXPORT_DMABUF rechecks
	 * hd->removed under alloc_lock itself, because holding the
	 * removal lock across dma_buf_export() would nest it under
	 * the dma-buf machinery for no benefit.
	 */
	case CNUASGPU_IOC_ALLOC:
		return cnuasgpu_alloc(fctx, p);
	case CNUASGPU_IOC_FREE:
		return cnuasgpu_free(fctx, p);
	case CNUASGPU_IOC_CAPS:
		return cnuasgpu_get_caps(hd, p);
	case CNUASGPU_IOC_EXPORT_DMABUF:
		return cnuasgpu_export_dmabuf(fctx, p);
	}

	/*
	 * Everything below reads or writes the device. LINK_RECV can
	 * block indefinitely, so it takes the cheap check rather than
	 * pinning the removal lock for the length of a wait.
	 */
	if (cmd == CNUASGPU_IOC_LINK_STATUS ||
	    cmd == CNUASGPU_IOC_LINK_SEND ||
	    cmd == CNUASGPU_IOC_LINK_RECV) {
		if (READ_ONCE(hd->removed))
			return -ENODEV;
		switch (cmd) {
		case CNUASGPU_IOC_LINK_STATUS:
			return cnuasgpu_link_status(hd, p);
		case CNUASGPU_IOC_LINK_SEND:
			return cnuasgpu_link_send(hd, p);
		default:
			return cnuasgpu_link_recv(hd, p);
		}
	}

	rc = cnuasgpu_dev_enter(hd);
	if (rc)
		return rc;

	switch (cmd) {
	case CNUASGPU_IOC_INFO:
		rc = cnuasgpu_get_info(hd, p);
		break;
	case CNUASGPU_IOC_MEMCPY:
		rc = cnuasgpu_memcpy(hd, p);
		break;
	default:
		rc = -ENOTTY;
		break;
	}

	cnuasgpu_dev_exit(hd);
	return rc;
}

static int cnuasgpu_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct cnuasgpu_fctx *fctx = filp->private_data;
	struct cnuasgpu_device *hd = fctx->hd;
	unsigned long size = vma->vm_end - vma->vm_start;
	unsigned long offset = vma->vm_pgoff << PAGE_SHIFT;
	int rc;

	if (offset + size > hd->bar1_size)
		return -EINVAL;

	rc = cnuasgpu_dev_enter(hd);
	if (rc)
		return rc;

	vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);

	rc = io_remap_pfn_range(vma, vma->vm_start,
				(hd->bar1_phys + offset) >> PAGE_SHIFT,
				size, vma->vm_page_prot);
	cnuasgpu_dev_exit(hd);
	return rc;
}

static const struct file_operations cnuasgpu_fops = {
	.owner = THIS_MODULE,
	.open = cnuasgpu_open,
	.release = cnuasgpu_release,
	.unlocked_ioctl = cnuasgpu_ioctl,
	.mmap = cnuasgpu_mmap,
};

static ssize_t gpu_id_show(struct device *dev, struct device_attribute *attr,
			   char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%u\n", cnuasgpu_read(hd, CNUASGPU_REG_GPU_ID));
}
static DEVICE_ATTR_RO(gpu_id);

static ssize_t sm_count_show(struct device *dev, struct device_attribute *attr,
			     char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%u\n", cnuasgpu_read(hd, CNUASGPU_REG_SM_COUNT));
}
static DEVICE_ATTR_RO(sm_count);

static ssize_t devmem_size_show(struct device *dev,
				struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%llu\n", hd->bar1_size);
}
static DEVICE_ATTR_RO(devmem_size);

static ssize_t devmem_used_show(struct device *dev,
				struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%llu\n", hd->used_bytes);
}
static DEVICE_ATTR_RO(devmem_used);

static ssize_t link_up_show(struct device *dev,
			    struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	u32 v = cnuasgpu_read(hd, CNUASGPU_REG_LINK_STATUS);
	return sprintf(buf, "%u\n", !!(v & CNUASGPU_LINK_STATUS_UP));
}
static DEVICE_ATTR_RO(link_up);

static ssize_t link_rx_ready_show(struct device *dev,
				  struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	u32 v = cnuasgpu_read(hd, CNUASGPU_REG_LINK_STATUS);
	return sprintf(buf, "%u\n", !!(v & CNUASGPU_LINK_STATUS_RX_READY));
}
static DEVICE_ATTR_RO(link_rx_ready);

/*
 * Peer-memory capability, readable without opening the device. "1"
 * means CNUASGPU_IOC_EXPORT_DMABUF is present and functional, so an
 * RDMA consumer can expect ibv_reg_dmabuf_mr() on the resulting fd
 * to work against a provider that supports it.
 */
static ssize_t peer_rdma_show(struct device *dev,
			      struct device_attribute *attr, char *buf)
{
	return sprintf(buf, "%u\n", cnuasgpu_peer_rdma_supported() ? 1 : 0);
}
static DEVICE_ATTR_RO(peer_rdma);

static ssize_t export_align_show(struct device *dev,
				 struct device_attribute *attr, char *buf)
{
	return sprintf(buf, "%lu\n", PAGE_SIZE);
}
static DEVICE_ATTR_RO(export_align);

static ssize_t exports_show(struct device *dev,
			    struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);

	return sprintf(buf, "%d\n", atomic_read(&hd->export_count));
}
static DEVICE_ATTR_RO(exports);

static struct attribute *cnuasgpu_attrs[] = {
	&dev_attr_gpu_id.attr,
	&dev_attr_sm_count.attr,
	&dev_attr_devmem_size.attr,
	&dev_attr_devmem_used.attr,
	&dev_attr_link_up.attr,
	&dev_attr_link_rx_ready.attr,
	&dev_attr_peer_rdma.attr,
	&dev_attr_export_align.attr,
	&dev_attr_exports.attr,
	NULL,
};
ATTRIBUTE_GROUPS(cnuasgpu);

static irqreturn_t cnuasgpu_irq(int irq, void *data)
{
	struct cnuasgpu_device *hd = data;
	u32 status = cnuasgpu_read(hd, CNUASGPU_REG_IRQ_STATUS);

	if (!status)
		return IRQ_NONE;

	if (status & CNUASGPU_IRQ_LINK_TX_DONE) {
		atomic_set(&hd->link_tx_done, 1);
		wake_up_interruptible(&hd->link_tx_wq);
	}
	if (status & CNUASGPU_IRQ_LINK_RX_AVAIL) {
		atomic_set(&hd->link_rx_avail, 1);
		wake_up_interruptible(&hd->link_rx_wq);
	}

	cnuasgpu_write(hd, CNUASGPU_REG_IRQ_STATUS, status);
	return IRQ_HANDLED;
}

static int cnuasgpu_link_status(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_link_status st = {0};
	u32 v = cnuasgpu_read(hd, CNUASGPU_REG_LINK_STATUS);
	st.link_up  = !!(v & CNUASGPU_LINK_STATUS_UP);
	st.rx_ready = !!(v & CNUASGPU_LINK_STATUS_RX_READY);
	if (copy_to_user(arg, &st, sizeof(st)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_link_send(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_link_xfer req;
	void *tmp;
	u64 off;
	u32 v;
	int rc = 0;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (req.size == 0 || req.size > CNUASGPU_LINK_TX_STAGING_BYTES)
		return -EINVAL;

	v = cnuasgpu_read(hd, CNUASGPU_REG_LINK_STATUS);
	if (!(v & CNUASGPU_LINK_STATUS_UP))
		return -ENOTCONN;

	tmp = kmalloc(req.size, GFP_KERNEL);
	if (!tmp)
		return -ENOMEM;
	if (copy_from_user(tmp, (void __user *)(uintptr_t)req.user_ptr,
	                   req.size)) {
		rc = -EFAULT;
		goto out_free;
	}

	mutex_lock(&hd->link_tx_lock);
	off = hd->link_tx_staging_off;
	memcpy_toio(hd->bar1 + off, tmp, req.size);

	atomic_set(&hd->link_tx_done, 0);
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_TX_OFFSET_LO, lower_32_bits(off));
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_TX_OFFSET_HI, upper_32_bits(off));
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_TX_LEN, req.size);

	/* Unmask, enable in mask, then doorbell. */
	cnuasgpu_write(hd, CNUASGPU_REG_IRQ_MASK,
	            CNUASGPU_IRQ_LINK_TX_DONE | CNUASGPU_IRQ_LINK_RX_AVAIL);
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_TX_DOORBELL, 1);

	if (!wait_event_interruptible_timeout(hd->link_tx_wq,
	                                      atomic_read(&hd->link_tx_done),
	                                      msecs_to_jiffies(1000))) {
		rc = -ETIMEDOUT;
	}
	mutex_unlock(&hd->link_tx_lock);

out_free:
	kfree(tmp);
	return rc;
}

static int cnuasgpu_link_recv(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_link_xfer req;
	void *tmp;
	u64 off;
	u32 len;
	int rc = 0;
	long timeo;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (req.size == 0 || req.size > CNUASGPU_LINK_RX_STAGING_BYTES)
		return -EINVAL;

	mutex_lock(&hd->link_rx_lock);

	off = hd->link_rx_staging_off;
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_RX_OFFSET_LO, lower_32_bits(off));
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_RX_OFFSET_HI, upper_32_bits(off));
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_RX_BUF_SIZE, req.size);
	cnuasgpu_write(hd, CNUASGPU_REG_IRQ_MASK,
	            CNUASGPU_IRQ_LINK_TX_DONE | CNUASGPU_IRQ_LINK_RX_AVAIL);

	if (req.timeout_ms == 0) {
		if (!atomic_read(&hd->link_rx_avail) &&
		    !(cnuasgpu_read(hd, CNUASGPU_REG_LINK_STATUS) &
		      CNUASGPU_LINK_STATUS_RX_READY)) {
			rc = -EAGAIN;
			goto out;
		}
	} else {
		timeo = (req.timeout_ms == ~0u) ?
		         MAX_SCHEDULE_TIMEOUT :
		         msecs_to_jiffies(req.timeout_ms);
		if (req.timeout_ms == ~0u) {
			rc = wait_event_interruptible(hd->link_rx_wq,
			        atomic_read(&hd->link_rx_avail));
			if (rc)
				goto out;
		} else if (!wait_event_interruptible_timeout(
		             hd->link_rx_wq,
		             atomic_read(&hd->link_rx_avail), timeo)) {
			rc = -ETIMEDOUT;
			goto out;
		}
	}

	len = cnuasgpu_read(hd, CNUASGPU_REG_LINK_RX_LEN);
	if (len == 0) {
		rc = -EAGAIN;
		goto out;
	}
	if (len > req.size) {
		rc = -EMSGSIZE;
		goto consume;
	}

	tmp = kmalloc(len, GFP_KERNEL);
	if (!tmp) {
		rc = -ENOMEM;
		goto consume;
	}
	memcpy_fromio(tmp, hd->bar1 + off, len);
	if (copy_to_user((void __user *)(uintptr_t)req.user_ptr, tmp, len))
		rc = -EFAULT;
	kfree(tmp);

	if (!rc) {
		req.size = len;
		if (copy_to_user(arg, &req, sizeof(req)))
			rc = -EFAULT;
	}

consume:
	atomic_set(&hd->link_rx_avail, 0);
	cnuasgpu_write(hd, CNUASGPU_REG_LINK_RX_CONSUME, 1);
out:
	mutex_unlock(&hd->link_rx_lock);
	return rc;
}

static int cnuasgpu_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
	struct cnuasgpu_device *hd;
	int devmem_bar;
	int rc;
	int minor;

	hd = kzalloc(sizeof(*hd), GFP_KERNEL);
	if (!hd)
		return -ENOMEM;

	/*
	 * hd is refcounted rather than devm-allocated: a dma-buf
	 * export outlives the driver bind, and everything it points
	 * at -- BAR1's iomap, the claimed PCI regions, the pci_dev
	 * itself -- has to outlive it too. All the matching puts live
	 * in cnuasgpu_dev_release().
	 */
	kref_init(&hd->ref);
	hd->pdev = pci_dev_get(pdev);
	init_rwsem(&hd->removed_sem);
	atomic_set(&hd->export_count, 0);
	mutex_init(&hd->alloc_lock);
	mutex_init(&hd->link_tx_lock);
	mutex_init(&hd->link_rx_lock);
	init_waitqueue_head(&hd->link_tx_wq);
	init_waitqueue_head(&hd->link_rx_wq);
	atomic_set(&hd->link_tx_done, 0);
	atomic_set(&hd->link_rx_avail, 0);
	INIT_LIST_HEAD(&hd->allocs);

	rc = pcim_enable_device(pdev);
	if (rc)
		goto err_put;

	pci_set_master(pdev);

	rc = pci_request_regions(pdev, CNUASGPU_DRV_NAME);
	if (rc)
		goto err_put;
	hd->regions_held = true;

	hd->bar0 = pci_iomap(pdev, 0, 0);
	if (!hd->bar0) {
		rc = -EIO;
		goto err_put;
	}

	/*
	 * Device memory is BAR1 on the QEMU model. The vfio-user server can
	 * only place a 64-bit BAR at an even index, so it uses BAR2 and leaves
	 * BAR1 unimplemented.
	 */
	devmem_bar = pci_resource_len(pdev, 1) ? 1 : 2;
	hd->bar1_phys = pci_resource_start(pdev, devmem_bar);
	hd->bar1_size = pci_resource_len(pdev, devmem_bar);
	hd->bar1 = pci_iomap(pdev, devmem_bar, 0);
	if (!hd->bar1) {
		rc = -EIO;
		goto err_put;
	}

	if (hd->bar1_size < CNUASGPU_LINK_STAGING_BYTES) {
		rc = -ENOMEM;
		goto err_put;
	}
	hd->link_rx_staging_off = hd->bar1_size - CNUASGPU_LINK_RX_STAGING_BYTES;
	hd->link_tx_staging_off = hd->link_rx_staging_off -
				  CNUASGPU_LINK_TX_STAGING_BYTES;
	/*
	 * Reserve the staging window so user allocations cannot overlap
	 * by ensuring next_offset/used_bytes account for it. We treat
	 * the staging area as already-used.
	 */
	hd->next_offset = 0;
	hd->used_bytes = 0;
	hd->bar1_size -= CNUASGPU_LINK_STAGING_BYTES;

	rc = pci_alloc_irq_vectors(pdev, 1, 1, PCI_IRQ_MSI | PCI_IRQ_INTX);
	if (rc < 0)
		goto err_put;

	hd->irq = pci_irq_vector(pdev, 0);
	rc = request_irq(hd->irq, cnuasgpu_irq, 0, CNUASGPU_DRV_NAME, hd);
	if (rc)
		goto err_free_vec;

	minor = ida_alloc_max(&cnuasgpu_minor_ida, CNUASGPU_MAX_DEVICES - 1,
			      GFP_KERNEL);
	if (minor < 0) {
		rc = minor;
		goto err_free_irq;
	}
	hd->minor = minor;

	cdev_init(&hd->cdev, &cnuasgpu_fops);
	hd->cdev.owner = THIS_MODULE;
	rc = cdev_add(&hd->cdev, MKDEV(MAJOR(cnuasgpu_devt), minor), 1);
	if (rc)
		goto err_free_minor;

	hd->dev = device_create_with_groups(cnuasgpu_class, &pdev->dev,
					    MKDEV(MAJOR(cnuasgpu_devt), minor),
					    hd, cnuasgpu_groups,
					    "cnuasgpu%d", minor);
	if (IS_ERR(hd->dev)) {
		rc = PTR_ERR(hd->dev);
		goto err_cdev_del;
	}

	pci_set_drvdata(pdev, hd);

	dev_info(&pdev->dev,
		 "CnuasGPU %d: gpu_id=%u sm=%u lanes=%u devmem=%llu MiB peer_rdma=%s\n",
		 minor, cnuasgpu_read(hd, CNUASGPU_REG_GPU_ID),
		 cnuasgpu_read(hd, CNUASGPU_REG_SM_COUNT),
		 cnuasgpu_read(hd, CNUASGPU_REG_LANES_PER_SM),
		 hd->bar1_size >> 20,
		 cnuasgpu_peer_rdma_supported() ? "dma-buf" : "no");

	return 0;

err_cdev_del:
	cdev_del(&hd->cdev);
err_free_minor:
	ida_free(&cnuasgpu_minor_ida, minor);
err_free_irq:
	free_irq(hd->irq, hd);
err_free_vec:
	pci_free_irq_vectors(pdev);
err_put:
	/* Unmaps whichever BARs got mapped, releases the regions if
	 * they were claimed, and frees hd. No export can exist yet. */
	cnuasgpu_dev_put(hd);
	return rc;
}

static void cnuasgpu_remove(struct pci_dev *pdev)
{
	struct cnuasgpu_device *hd = pci_get_drvdata(pdev);
	struct cnuasgpu_alloc_node *node, *tmp;
	int exports;

	/*
	 * Close the door on new dma-buf work first. Anything already
	 * inside an entry point holds removed_sem for read, so this
	 * also waits for those to drain.
	 */
	down_write(&hd->removed_sem);
	hd->removed = true;
	up_write(&hd->removed_sem);

	device_destroy(cnuasgpu_class, MKDEV(MAJOR(cnuasgpu_devt), hd->minor));
	cdev_del(&hd->cdev);
	ida_free(&cnuasgpu_minor_ida, hd->minor);
	free_irq(hd->irq, hd);
	pci_free_irq_vectors(pdev);

	/*
	 * Drop the driver's reference to every allocation. Ranges that
	 * still have exports survive here and are reclaimed by the
	 * last dma-buf release; the loop must therefore not assume it
	 * frees anything.
	 */
	mutex_lock(&hd->alloc_lock);
	list_for_each_entry_safe(node, tmp, &hd->allocs, node) {
		if (node->owner_gone)
			continue;
		list_del_init(&node->fnode);
		node->owner_gone = true;
		cnuasgpu_alloc_put_locked(node);
	}
	mutex_unlock(&hd->alloc_lock);

	exports = atomic_read(&hd->export_count);
	if (exports)
		dev_warn(&pdev->dev,
			 "removing with %d live dma-buf export(s); BAR1 mapping is held until they close\n",
			 exports);

	pci_set_drvdata(pdev, NULL);

	/*
	 * Releases BAR0/BAR1 and the PCI regions once the last export
	 * has gone. Deferring rather than unmapping here is what stops
	 * an importer's established iomem mapping from pointing into
	 * torn-down page tables or a BAR another driver has claimed.
	 */
	cnuasgpu_dev_put(hd);
}

static struct pci_driver cnuasgpu_pci_driver = {
	.name = CNUASGPU_DRV_NAME,
	.id_table = cnuasgpu_pci_ids,
	.probe = cnuasgpu_probe,
	.remove = cnuasgpu_remove,
};

static char *cnuasgpu_devnode(const struct device *dev, umode_t *mode)
{
	if (mode)
		*mode = 0666;
	return NULL;
}

static int __init cnuasgpu_init(void)
{
	int rc;

	rc = alloc_chrdev_region(&cnuasgpu_devt, 0, CNUASGPU_MAX_DEVICES,
				 CNUASGPU_DRV_NAME);
	if (rc)
		return rc;

	cnuasgpu_class = class_create(CNUASGPU_DRV_NAME);
	if (IS_ERR(cnuasgpu_class)) {
		rc = PTR_ERR(cnuasgpu_class);
		goto err_chrdev;
	}
	cnuasgpu_class->devnode = cnuasgpu_devnode;

	rc = pci_register_driver(&cnuasgpu_pci_driver);
	if (rc)
		goto err_class;

	pr_info("cnuasgpu: module loaded\n");
	return 0;

err_class:
	class_destroy(cnuasgpu_class);
err_chrdev:
	unregister_chrdev_region(cnuasgpu_devt, CNUASGPU_MAX_DEVICES);
	return rc;
}

static void __exit cnuasgpu_exit(void)
{
	pci_unregister_driver(&cnuasgpu_pci_driver);
	class_destroy(cnuasgpu_class);
	unregister_chrdev_region(cnuasgpu_devt, CNUASGPU_MAX_DEVICES);
	ida_destroy(&cnuasgpu_minor_ida);
	pr_info("cnuasgpu: module unloaded\n");
}

module_init(cnuasgpu_init);
module_exit(cnuasgpu_exit);
