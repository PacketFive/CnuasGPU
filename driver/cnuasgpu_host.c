/*
 * CnuasGPU - host character-device backend.
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * A second, independent module that serves the CnuasGPU
 * character-device ABI from host pages. There is no PCI function
 * behind it, no BAR, no QEMU and no guest: the nodes it creates,
 * /dev/cnuasgpu_hostN, exist as soon as the module is loaded.
 *
 * Relationship to cnuasgpu.ko
 * ---------------------------
 * The two modules are disjoint. cnuasgpu.ko owns /dev/cnuasgpuN, its
 * own major from its own alloc_chrdev_region(), its own minor ida and
 * the "cnuasgpu" class. This module owns /dev/cnuasgpu_hostN, a
 * separate major, a separate minor space and the "cnuasgpu_host"
 * class. Nothing is shared at runtime, so either can be loaded,
 * unloaded or absent without affecting the other, and there is no
 * ordering requirement between them. What is shared is the ABI, taken
 * from driver/cnuasgpu.h rather than restated; see
 * driver/cnuasgpu_host.h for exactly which parts, and for the parts
 * that are deliberately not offered here.
 *
 * Memory model
 * ------------
 * The device memory of a host node is an arena of `devmem_mb` MiB
 * described by an array of struct page pointers. A slot is NULL until
 * something needs the page behind it, at which point it is filled from
 * the page allocator; that is the same shape as the emulated BAR,
 * where address space exists up front and host pages are committed as
 * they are touched. Once populated a page is retained until the device
 * is torn down, which is what makes an mmap, a dma-buf export, a
 * MEMCPY and an async copy of the same offset all look at the same
 * page. Offsets are handed out by a bump allocator and never reused,
 * matching cnuasgpu.ko, so a freed range can never be re-issued under
 * a different identity.
 *
 * The arena is one shared address space, exactly as BAR1 is: any
 * descriptor open on the node can copy from any offset. The default
 * node mode is therefore 0600 rather than the 0666 the PCI driver
 * uses, and `devnode_mode` relaxes it deliberately.
 */
#include <linux/atomic.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/init.h>
#include <linux/iosys-map.h>
#include <linux/kernel.h>
#include <linux/kref.h>
#include <linux/kthread.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/overflow.h>
#include <linux/poll.h>
#include <linux/sched/mm.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/string.h>
#include <linux/uaccess.h>
#include <linux/vmalloc.h>
#include <linux/version.h>
#include <linux/wait.h>
#include <linux/workqueue.h>

#include "cnuasgpu_host.h"

MODULE_LICENSE("GPL");
MODULE_AUTHOR("PacketFive / Project Cnuas");
MODULE_DESCRIPTION("CnuasGPU host character-device backend");
MODULE_VERSION(CNUASGPU_HOST_DRV_VERSION);
/* The namespace argument became a string literal in 6.13; before that
 * it was a bare token that the macro stringified itself. */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#else
MODULE_IMPORT_NS(DMA_BUF);
#endif

/* ---- Module parameters ---------------------------------------------
 *
 * Every one of these is read-only after load. A capability a consumer
 * has already queried must not change underneath it, and there is no
 * safe way to shrink an arena or a queue that is in use.
 */

static unsigned int cnuasgpu_host_devices = 1;
module_param_named(devices, cnuasgpu_host_devices, uint, 0444);
MODULE_PARM_DESC(devices, "number of host nodes to create (1-8, default 1)");

static unsigned int cnuasgpu_host_devmem_mb = CNUASGPU_HOST_DEVMEM_MB_DEFAULT;
module_param_named(devmem_mb, cnuasgpu_host_devmem_mb, uint, 0444);
MODULE_PARM_DESC(devmem_mb,
		 "arena size per node in MiB (1-65536, default 64); pages are committed on first touch");

static unsigned int cnuasgpu_host_pinned_max_mb = CNUASGPU_HOST_PINNED_MB_DEFAULT;
module_param_named(pinned_max_mb, cnuasgpu_host_pinned_max_mb, uint, 0444);
MODULE_PARM_DESC(pinned_max_mb,
		 "ceiling on concurrently pinned bytes per node in MiB (default 32, must not exceed devmem_mb)");

static bool cnuasgpu_host_zerocopy = true;
module_param_named(zerocopy, cnuasgpu_host_zerocopy, bool, 0444);
MODULE_PARM_DESC(zerocopy,
		 "allow mmap of the arena into userspace (default Y); N makes mmap return -EOPNOTSUPP");

static bool cnuasgpu_host_pinned = true;
module_param_named(pinned, cnuasgpu_host_pinned, bool, 0444);
MODULE_PARM_DESC(pinned,
		 "allow CNUASGPU_HOST_ALLOC_F_PINNED (default Y); N makes pinned allocation return -EOPNOTSUPP");

static bool cnuasgpu_host_dmabuf = true;
module_param_named(dmabuf, cnuasgpu_host_dmabuf, bool, 0444);
MODULE_PARM_DESC(dmabuf,
		 "allow dma-buf export of pinned allocations (default Y); requires pinned=Y");

static bool cnuasgpu_host_async = true;
module_param_named(async, cnuasgpu_host_async, bool, 0444);
MODULE_PARM_DESC(async,
		 "enable the batched asynchronous queue (default Y); N makes SUBMIT and WAIT return -EOPNOTSUPP");

static unsigned int cnuasgpu_host_queue_depth = CNUASGPU_HOST_QDEPTH_DEFAULT;
module_param_named(queue_depth, cnuasgpu_host_queue_depth, uint, 0444);
MODULE_PARM_DESC(queue_depth,
		 "operations outstanding per descriptor (1-4096, default 64)");

static unsigned int cnuasgpu_host_batch_max = CNUASGPU_HOST_BATCH_DEFAULT;
module_param_named(batch_max, cnuasgpu_host_batch_max, uint, 0444);
MODULE_PARM_DESC(batch_max,
		 "operations accepted in one submission (1-1024, default 32)");

static unsigned int cnuasgpu_host_devnode_mode = 0600;
module_param_named(devnode_mode, cnuasgpu_host_devnode_mode, uint, 0444);
MODULE_PARM_DESC(devnode_mode,
		 "permissions for the created nodes (default 0600; the arena is a single shared address space)");

static dev_t cnuasgpu_host_devt;
static struct class *cnuasgpu_host_class;
static struct cnuasgpu_host_device **cnuasgpu_host_devs;
static unsigned int cnuasgpu_host_ndevs;

/*
 * One unbound workqueue for the whole module. Ordering is a property
 * of the per-descriptor work_struct, not of the queue: a work_struct
 * is never run concurrently with itself, so a single item that drains
 * its own FIFO gives strict per-descriptor ordering without a
 * workqueue per open file.
 */
static struct workqueue_struct *cnuasgpu_host_wq;

static void cnuasgpu_host_worker(struct work_struct *w);

static u32 cnuasgpu_host_caps_mask(void)
{
	u32 caps = 0;

	if (cnuasgpu_host_zerocopy)
		caps |= CNUASGPU_HOST_CAP_ZEROCOPY;
	if (cnuasgpu_host_pinned)
		caps |= CNUASGPU_HOST_CAP_PINNED;
	/* A dma-buf export publishes a scatter list that has to stay
	 * valid for the importer, which only a pinned allocation can
	 * promise. Reporting the capability with pinning off would
	 * advertise something that could never be used. */
	if (cnuasgpu_host_dmabuf && cnuasgpu_host_pinned &&
	    IS_ENABLED(CONFIG_DMA_SHARED_BUFFER))
		caps |= CNUASGPU_HOST_CAP_DMABUF;
	if (cnuasgpu_host_async)
		caps |= CNUASGPU_HOST_CAP_ASYNC;
	return caps;
}

/* ---- Arena pages ----------------------------------------------------
 *
 * GFP_KERNEL never returns a highmem page, so page_address() is always
 * a valid direct-map kernel pointer here and no kmap dance is needed.
 * Populated slots are published with a release store and read with an
 * acquire load, so a reader that sees a non-NULL slot also sees the
 * zeroed contents that were established before it was published.
 */

static struct page *cnuasgpu_host_page(struct cnuasgpu_host_device *hd,
				       unsigned long idx)
{
	struct page *page;

	if (idx >= hd->arena_npages)
		return NULL;

	page = smp_load_acquire(&hd->pages[idx]);
	if (page)
		return page;

	mutex_lock(&hd->page_lock);
	page = hd->pages[idx];
	if (!page) {
		page = alloc_page(GFP_KERNEL | __GFP_ZERO);
		if (page) {
			hd->resident_bytes += PAGE_SIZE;
			smp_store_release(&hd->pages[idx], page);
		}
	}
	mutex_unlock(&hd->page_lock);
	return page;
}

/* Populate every page of [offset, offset+size). Used by pinned
 * allocation, which has to fail now rather than at fault time. */
static int cnuasgpu_host_populate(struct cnuasgpu_host_device *hd, u64 offset,
				  u64 size)
{
	unsigned long first = offset >> PAGE_SHIFT;
	unsigned long last = (offset + size - 1) >> PAGE_SHIFT;
	unsigned long i;

	for (i = first; i <= last; i++) {
		if (!cnuasgpu_host_page(hd, i))
			return -ENOMEM;
		cond_resched();
	}
	return 0;
}

/*
 * Copy between the arena and a user buffer, page by page. @to_dev
 * selects the direction. The caller has already bounds-checked
 * [offset, offset+size) against the arena.
 */
static int cnuasgpu_host_copy_user(struct cnuasgpu_host_device *hd, u64 offset,
				   void __user *ubuf, u64 size, bool to_dev)
{
	while (size) {
		unsigned long idx = offset >> PAGE_SHIFT;
		unsigned int page_off = offset & ~PAGE_MASK;
		size_t chunk = min_t(u64, size, PAGE_SIZE - page_off);
		struct page *page = cnuasgpu_host_page(hd, idx);
		void *kaddr;

		if (!page)
			return -ENOMEM;
		kaddr = page_address(page) + page_off;

		if (to_dev) {
			if (copy_from_user(kaddr, ubuf, chunk))
				return -EFAULT;
		} else {
			if (copy_to_user(ubuf, kaddr, chunk))
				return -EFAULT;
		}

		ubuf += chunk;
		offset += chunk;
		size -= chunk;
		cond_resched();
	}
	return 0;
}

/* Arena to arena. Overlap is rejected by the callers, so a plain
 * memcpy per page pair is correct. */
static int cnuasgpu_host_copy_dev(struct cnuasgpu_host_device *hd, u64 dst,
				  u64 src, u64 size)
{
	while (size) {
		struct page *dpage = cnuasgpu_host_page(hd, dst >> PAGE_SHIFT);
		struct page *spage = cnuasgpu_host_page(hd, src >> PAGE_SHIFT);
		unsigned int doff = dst & ~PAGE_MASK;
		unsigned int soff = src & ~PAGE_MASK;
		size_t chunk;

		if (!dpage || !spage)
			return -ENOMEM;

		chunk = min3((u64)(PAGE_SIZE - doff), (u64)(PAGE_SIZE - soff),
			     size);
		memcpy(page_address(dpage) + doff, page_address(spage) + soff,
		       chunk);

		dst += chunk;
		src += chunk;
		size -= chunk;
		cond_resched();
	}
	return 0;
}

static int cnuasgpu_host_fill(struct cnuasgpu_host_device *hd, u64 offset,
			      u8 value, u64 size)
{
	while (size) {
		struct page *page = cnuasgpu_host_page(hd, offset >> PAGE_SHIFT);
		unsigned int page_off = offset & ~PAGE_MASK;
		size_t chunk = min_t(u64, size, PAGE_SIZE - page_off);

		if (!page)
			return -ENOMEM;
		memset(page_address(page) + page_off, value, chunk);

		offset += chunk;
		size -= chunk;
		cond_resched();
	}
	return 0;
}

/* ---- Allocation lifetime -------------------------------------------- */

/* Caller must hold hd->alloc_lock. */
static void cnuasgpu_host_alloc_release(struct kref *kref)
{
	struct cnuasgpu_host_alloc_node *node =
		container_of(kref, struct cnuasgpu_host_alloc_node, ref);
	struct cnuasgpu_host_device *hd = node->hd;

	lockdep_assert_held(&hd->alloc_lock);

	list_del(&node->node);
	hd->used_bytes -= node->size;
	if (node->pinned)
		hd->pinned_bytes -= node->size;
	kfree(node);
}

static inline void
cnuasgpu_host_alloc_put_locked(struct cnuasgpu_host_alloc_node *node)
{
	kref_put(&node->ref, cnuasgpu_host_alloc_release);
}

/*
 * The caller's allocation that fully contains [off, off+size).
 * Caller holds hd->alloc_lock. Exporting a range this descriptor does
 * not own is exactly the hole a sharing interface must not have, so
 * the search is over the descriptor's list rather than the device's.
 */
static struct cnuasgpu_host_alloc_node *
cnuasgpu_host_find_owned(struct cnuasgpu_host_fctx *fctx, u64 off, u64 size)
{
	struct cnuasgpu_host_alloc_node *node;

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

static int cnuasgpu_host_do_alloc(struct cnuasgpu_host_fctx *fctx, u64 size,
				  u32 flags, u64 *out_offset)
{
	struct cnuasgpu_host_device *hd = fctx->hd;
	struct cnuasgpu_host_alloc_node *node;
	bool want_pinned = flags & CNUASGPU_HOST_ALLOC_F_PINNED;
	u64 offset;
	u64 end;
	int rc;

	if (want_pinned && !cnuasgpu_host_pinned)
		return -EOPNOTSUPP;

	/*
	 * Both entry points land here, so the size rules live here rather
	 * than in either of them. ALIGN is a wrapping add on a u64: a size
	 * of ~0 rounds to zero, which would otherwise pass every check
	 * below and hand out an offset without advancing the bump
	 * allocator, so the same offset could be issued twice.
	 * cnuasgpu_host_alloc_check() states the same rules to userspace.
	 */
	if (size == 0)
		return -EINVAL;
	if (size > ~(u64)0 - (PAGE_SIZE - 1))
		return -EOVERFLOW;
	size = ALIGN(size, PAGE_SIZE);
	if (size > hd->arena_size)
		return -ENOMEM;

	node = kzalloc(sizeof(*node), GFP_KERNEL);
	if (!node)
		return -ENOMEM;

	mutex_lock(&hd->alloc_lock);
	/*
	 * The ceiling is checked before the arena, so a request over the
	 * configured pinned limit always reports the same thing whatever
	 * else has been allocated. Checking the arena first would make
	 * the answer depend on how full it happened to be, which is not
	 * something a caller can reason about.
	 *
	 * The distinct errno is the point: a configured ceiling is not an
	 * exhausted machine, and only the caller can decide whether
	 * retrying smaller is worth anything.
	 */
	if (want_pinned &&
	    hd->pinned_bytes + size > hd->pinned_max_bytes) {
		mutex_unlock(&hd->alloc_lock);
		kfree(node);
		return -EDQUOT;
	}
	if (check_add_overflow(hd->next_offset, size, &end) ||
	    end > hd->arena_size) {
		mutex_unlock(&hd->alloc_lock);
		kfree(node);
		return -ENOMEM;
	}

	kref_init(&node->ref);
	node->hd = hd;
	node->offset = hd->next_offset;
	node->size = size;
	node->pinned = want_pinned;
	node->ready = !want_pinned;
	list_add(&node->node, &hd->allocs);
	list_add(&node->fnode, &fctx->allocs);
	hd->next_offset = end;
	hd->used_bytes += size;
	if (want_pinned)
		hd->pinned_bytes += size;
	offset = node->offset;
	/*
	 * The reference kref_init established belongs to the owning
	 * descriptor, and CNUASGPU_IOC_FREE on another thread sharing that
	 * descriptor can drop it the moment this lock goes. Populating a
	 * pinned range sleeps for as long as it takes to allocate every
	 * page of it, so take a reference of this call's own before
	 * dereferencing the node afterwards.
	 */
	if (want_pinned)
		kref_get(&node->ref);
	mutex_unlock(&hd->alloc_lock);

	if (want_pinned) {
		rc = cnuasgpu_host_populate(hd, offset, size);

		mutex_lock(&hd->alloc_lock);
		/*
		 * owner_gone says a racing free or a release already
		 * unlinked this node and dropped the owner's reference;
		 * unlinking it again would corrupt the list.
		 */
		if (rc && !node->owner_gone) {
			list_del(&node->fnode);
			node->owner_gone = true;
			cnuasgpu_host_alloc_put_locked(node);
		}
		if (!rc)
			node->ready = true;
		cnuasgpu_host_alloc_put_locked(node);
		mutex_unlock(&hd->alloc_lock);

		/*
		 * next_offset is deliberately not rewound. Reusing an
		 * offset whose pages were already populated would hand a
		 * later allocation somebody else's bytes.
		 */
		if (rc)
			return rc;
	}

	/* Read from the local, not from the node: by now the node may
	 * belong to nobody. */
	*out_offset = offset;
	return 0;
}

/* ---- File operations ------------------------------------------------ */

static void cnuasgpu_host_work_free(struct cnuasgpu_host_work *item)
{
	if (item->mm)
		mmput(item->mm);
	kfree(item);
}

static int cnuasgpu_host_open(struct inode *inode, struct file *filp)
{
	struct cnuasgpu_host_device *hd;
	struct cnuasgpu_host_fctx *fctx;

	hd = container_of(inode->i_cdev, struct cnuasgpu_host_device, cdev);

	fctx = kzalloc(sizeof(*fctx), GFP_KERNEL);
	if (!fctx)
		return -ENOMEM;

	fctx->hd = hd;
	INIT_LIST_HEAD(&fctx->allocs);
	INIT_LIST_HEAD(&fctx->pending);
	spin_lock_init(&fctx->qlock);
	mutex_init(&fctx->wait_lock);
	init_waitqueue_head(&fctx->cq_wq);

	if (cnuasgpu_host_async) {
		fctx->ring_size = cnuasgpu_host_queue_depth;
		fctx->ring = kcalloc(fctx->ring_size, sizeof(*fctx->ring),
				     GFP_KERNEL);
		if (!fctx->ring) {
			kfree(fctx);
			return -ENOMEM;
		}
		INIT_WORK(&fctx->work, cnuasgpu_host_worker);
	}

	atomic_inc(&hd->open_count);
	filp->private_data = fctx;
	return 0;
}

static int cnuasgpu_host_release(struct inode *inode, struct file *filp)
{
	struct cnuasgpu_host_fctx *fctx = filp->private_data;
	struct cnuasgpu_host_device *hd = fctx->hd;
	struct cnuasgpu_host_alloc_node *node, *ntmp;
	struct cnuasgpu_host_work *item, *itmp;
	unsigned int orphaned = 0;

	if (fctx->ring) {
		/*
		 * Stop taking work, then wait for the worker. draining
		 * makes the running instance finish its FIFO by failing
		 * the rest with -ECANCELED instead of executing it, so
		 * cancel_work_sync() returns in bounded time however
		 * much was queued. Nothing is freed until it has
		 * returned, so a work item can never outlive its fctx.
		 */
		spin_lock(&fctx->qlock);
		fctx->draining = true;
		spin_unlock(&fctx->qlock);

		cancel_work_sync(&fctx->work);

		/* The worker cannot run again: whatever is left is ours. */
		list_for_each_entry_safe(item, itmp, &fctx->pending, node) {
			list_del(&item->node);
			cnuasgpu_host_work_free(item);
		}
		kfree(fctx->ring);
	}

	mutex_lock(&hd->alloc_lock);
	list_for_each_entry_safe(node, ntmp, &fctx->allocs, fnode) {
		list_del(&node->fnode);
		node->owner_gone = true;
		if (node->export_count)
			orphaned++;
		cnuasgpu_host_alloc_put_locked(node);
	}
	mutex_unlock(&hd->alloc_lock);

	if (orphaned)
		dev_dbg(hd->dev,
			"release: %u allocation(s) still exported, deferred\n",
			orphaned);

	atomic_dec(&hd->open_count);
	mutex_destroy(&fctx->wait_lock);
	kfree(fctx);
	return 0;
}

static int cnuasgpu_host_get_info(struct cnuasgpu_host_device *hd,
				  void __user *arg)
{
	struct cnuasgpu_info info;

	memset(&info, 0, sizeof(info));
	/*
	 * The geometry describes the host, because that is what runs the
	 * arithmetic in this configuration. There is no emulated SM
	 * array to report and no firmware, so lanes_per_sm, tensor_size,
	 * fw_version and revision stay at the values the ABI documents
	 * for "none" rather than being given plausible numbers.
	 */
	info.gpu_id = hd->index;
	info.sm_count = num_online_cpus();
	info.lanes_per_sm = 1;
	info.tensor_size = 0;
	info.devmem_size = hd->arena_size;
	mutex_lock(&hd->alloc_lock);
	info.devmem_used = hd->used_bytes;
	mutex_unlock(&hd->alloc_lock);
	info.fw_version = 0;
	info.revision = 0;

	if (copy_to_user(arg, &info, sizeof(info)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_host_ioc_alloc(struct cnuasgpu_host_fctx *fctx,
				   void __user *arg)
{
	struct cnuasgpu_alloc req;
	u64 offset;
	int rc;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	/* Size validation lives in cnuasgpu_host_do_alloc so that this
	 * path and the flagged one cannot diverge. */
	rc = cnuasgpu_host_do_alloc(fctx, req.size, 0, &offset);
	if (rc)
		return rc;

	req.dev_offset = offset;
	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_host_ioc_alloc_flags(struct cnuasgpu_host_fctx *fctx,
					 void __user *arg)
{
	struct cnuasgpu_host_alloc req;
	u64 offset;
	int rc;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	rc = cnuasgpu_host_alloc_check(&req, PAGE_SIZE, fctx->hd->arena_size);
	if (rc)
		return rc;

	rc = cnuasgpu_host_do_alloc(fctx, req.size, req.flags, &offset);
	if (rc)
		return rc;

	req.dev_offset = offset;
	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_host_ioc_free(struct cnuasgpu_host_fctx *fctx,
				  void __user *arg)
{
	struct cnuasgpu_host_device *hd = fctx->hd;
	struct cnuasgpu_host_alloc_node *node, *tmp;
	u64 offset;
	int rc = -EINVAL;

	if (copy_from_user(&offset, arg, sizeof(offset)))
		return -EFAULT;

	mutex_lock(&hd->alloc_lock);
	list_for_each_entry_safe(node, tmp, &fctx->allocs, fnode) {
		if (node->offset != offset)
			continue;
		if (node->export_count) {
			/* An explicit free of an exported range is a
			 * consumer bug, not something to paper over. */
			rc = -EBUSY;
			break;
		}
		list_del(&node->fnode);
		node->owner_gone = true;
		cnuasgpu_host_alloc_put_locked(node);
		rc = 0;
		break;
	}
	mutex_unlock(&hd->alloc_lock);
	return rc;
}

static int cnuasgpu_host_ioc_memcpy(struct cnuasgpu_host_device *hd,
				    void __user *arg)
{
	struct cnuasgpu_memcpy req;
	u64 end;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (req.reserved)
		return -EINVAL;
	if (req.size == 0)
		return -EINVAL;
	if (check_add_overflow(req.dev_offset, req.size, &end) ||
	    end > hd->arena_size)
		return -EINVAL;

	switch (req.direction) {
	case CNUASGPU_MEMCPY_H2D:
	case CNUASGPU_MEMCPY_D2H: {
		void __user *uptr = (void __user *)(uintptr_t)req.user_ptr;

		if (!uptr)
			return -EFAULT;
		return cnuasgpu_host_copy_user(hd, req.dev_offset, uptr,
					       req.size,
					       req.direction ==
					       CNUASGPU_MEMCPY_H2D);
	}
	case CNUASGPU_MEMCPY_D2D: {
		u64 src_end;

		if (check_add_overflow(req.user_ptr, req.size, &src_end) ||
		    src_end > hd->arena_size)
			return -EINVAL;
		/*
		 * Overlap is refused rather than quietly turned into a
		 * memmove. cnuasgpu.ko copies through MMIO, where an
		 * overlapping copy is undefined; accepting it here would
		 * let code pass on a host node and corrupt data against
		 * the emulated device.
		 */
		if (req.dev_offset < src_end && req.user_ptr < end)
			return -EINVAL;
		return cnuasgpu_host_copy_dev(hd, req.dev_offset,
					      req.user_ptr, req.size);
	}
	default:
		return -EINVAL;
	}
}

static int cnuasgpu_host_ioc_legacy_caps(struct cnuasgpu_host_device *hd,
					 void __user *arg)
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
	/*
	 * Neither of the two bits this ioctl can report is true of a
	 * host node. There is no CnuasLink fabric, and although
	 * CNUASGPU_IOC_EXPORT_DMABUF works, what it exports is host RAM
	 * rather than a window of a PCI BAR, so it is not peer memory
	 * in the sense CNUASGPU_CAP_PEER_RDMA_DMABUF describes. The
	 * dma-buf capability of a host node is reported by
	 * CNUASGPU_HOST_IOC_CAPS and the `dmabuf` sysfs attribute.
	 */
	caps.caps = 0;
	caps.export_align = PAGE_SIZE;
	caps.export_max = hd->arena_size;

	if (copy_to_user(arg, &caps, sizeof(caps)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_host_ioc_caps(struct cnuasgpu_host_device *hd,
				  void __user *arg)
{
	struct cnuasgpu_host_caps caps;
	int rc;

	if (copy_from_user(&caps, arg, sizeof(caps)))
		return -EFAULT;
	rc = cnuasgpu_host_caps_check(&caps);
	if (rc)
		return rc;

	memset(&caps, 0, sizeof(caps));
	caps.abi_version = CNUASGPU_HOST_CAPS_ABI_VERSION;
	caps.caps = cnuasgpu_host_caps_mask();
	caps.devmem_size = hd->arena_size;
	caps.pinned_max = cnuasgpu_host_pinned ? hd->pinned_max_bytes : 0;
	mutex_lock(&hd->alloc_lock);
	caps.pinned_used = hd->pinned_bytes;
	mutex_unlock(&hd->alloc_lock);
	if (cnuasgpu_host_async) {
		caps.queue_depth = cnuasgpu_host_queue_depth;
		caps.batch_max = cnuasgpu_host_batch_max;
	}
	caps.alloc_align = PAGE_SIZE;

	if (copy_to_user(arg, &caps, sizeof(caps)))
		return -EFAULT;
	return 0;
}

/* ---- Batched asynchronous queue --------------------------------------
 *
 * One work_struct per descriptor drains that descriptor's FIFO. A
 * work_struct is never run concurrently with itself, so operations
 * execute strictly in submission order without a queue per file.
 *
 * Capacity is reserved at submission time: inflight + ready
 * completions never exceeds the ring size, so the completion ring
 * cannot overflow and no completion is ever dropped. An operation that
 * is accepted always produces exactly one completion, and no
 * completion is produced before its work has run.
 */

