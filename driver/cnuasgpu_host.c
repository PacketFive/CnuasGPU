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

static bool cnuasgpu_host_cq_ready(struct cnuasgpu_host_fctx *fctx,
				   unsigned int min_count)
{
	bool ready;

	spin_lock(&fctx->qlock);
	ready = fctx->ring_count >= min_count;
	spin_unlock(&fctx->qlock);
	return ready;
}

/*
 * Can @min_count completions still arrive from work already submitted?
 *
 * Every accepted operation produces exactly one completion, and
 * completions are only removed by a reaper holding fctx->wait_lock, so
 * ring_count + inflight cannot fall while a reap is in progress. That
 * is what makes the sleep below bounded: if this is true at entry, the
 * predicate above becomes true without anything new being submitted.
 */
static bool cnuasgpu_host_cq_satisfiable(struct cnuasgpu_host_fctx *fctx,
					 unsigned int min_count)
{
	bool ok;

	spin_lock(&fctx->qlock);
	ok = (u64)fctx->ring_count + fctx->inflight >= min_count;
	spin_unlock(&fctx->qlock);
	return ok;
}

static void cnuasgpu_host_complete(struct cnuasgpu_host_fctx *fctx,
				   struct cnuasgpu_host_work *item, int result)
{
	struct cnuasgpu_host_completion *slot;
	unsigned int idx;

	spin_lock(&fctx->qlock);
	idx = (fctx->ring_head + fctx->ring_count) % fctx->ring_size;
	slot = &fctx->ring[idx];
	slot->seq = item->seq;
	slot->user_data = item->user_data;
	slot->result = result;
	slot->opcode = item->opcode;
	slot->reserved = 0;
	fctx->ring_count++;
	fctx->inflight--;
	spin_unlock(&fctx->qlock);

	wake_up_interruptible(&fctx->cq_wq);
}

static int cnuasgpu_host_exec(struct cnuasgpu_host_work *item)
{
	struct cnuasgpu_host_device *hd = item->fctx->hd;
	int rc;

	switch (item->opcode) {
	case CNUASGPU_HOST_OP_NOP:
	case CNUASGPU_HOST_OP_BARRIER:
		/*
		 * The executor is strictly serial per descriptor, so by
		 * the time a barrier is dequeued everything submitted
		 * before it has already completed. It is an ordering
		 * point a caller can wait on, not a fence across
		 * independent queues: there are none to fence.
		 */
		return 0;
	case CNUASGPU_HOST_OP_COPY_H2D:
	case CNUASGPU_HOST_OP_COPY_D2H: {
		void __user *uptr = (void __user *)(uintptr_t)item->src;
		bool to_dev = item->opcode == CNUASGPU_HOST_OP_COPY_H2D;

		/*
		 * A workqueue worker is a kernel thread and has no user
		 * mapping of its own, so borrow the submitter's. The
		 * reference taken with mmget() at submission is what
		 * keeps that address space intact until the copy is
		 * done, even if the process has since exited.
		 */
		if (!item->mm)
			return -EINVAL;
		kthread_use_mm(item->mm);
		rc = cnuasgpu_host_copy_user(hd, item->dev_offset, uptr,
					     item->size, to_dev);
		kthread_unuse_mm(item->mm);
		return rc;
	}
	case CNUASGPU_HOST_OP_COPY_D2D:
		return cnuasgpu_host_copy_dev(hd, item->dev_offset, item->src,
					      item->size);
	case CNUASGPU_HOST_OP_FILL:
		return cnuasgpu_host_fill(hd, item->dev_offset,
					  (u8)(item->src & 0xff), item->size);
	default:
		return -EINVAL;
	}
}

static void cnuasgpu_host_worker(struct work_struct *w)
{
	struct cnuasgpu_host_fctx *fctx =
		container_of(w, struct cnuasgpu_host_fctx, work);

	for (;;) {
		struct cnuasgpu_host_work *item;
		bool draining;
		int rc;

		spin_lock(&fctx->qlock);
		item = list_first_entry_or_null(&fctx->pending,
						struct cnuasgpu_host_work,
						node);
		if (item)
			list_del(&item->node);
		draining = fctx->draining;
		spin_unlock(&fctx->qlock);

		if (!item)
			break;

		/*
		 * Once the descriptor is closing, the rest of the FIFO
		 * is failed rather than executed, so that
		 * cancel_work_sync() in release returns in bounded time
		 * however much was queued. -ECANCELED is a real result,
		 * not a silent drop: the accounting still runs.
		 */
		rc = draining ? -ECANCELED : cnuasgpu_host_exec(item);
		cnuasgpu_host_complete(fctx, item, rc);
		cnuasgpu_host_work_free(item);
	}
}

static int cnuasgpu_host_ioc_submit(struct cnuasgpu_host_fctx *fctx,
				    void __user *arg)
{
	struct cnuasgpu_host_device *hd = fctx->hd;
	struct cnuasgpu_host_submit req;
	struct cnuasgpu_host_op *ops;
	struct cnuasgpu_host_work *item, *tmp;
	struct list_head batch;
	LIST_HEAD(taken);
	unsigned int built = 0;
	unsigned int accepted;
	unsigned int room;
	unsigned int i;
	u64 first_seq = 0;
	int rc;

	if (!cnuasgpu_host_async || !fctx->ring)
		return -EOPNOTSUPP;
	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	rc = cnuasgpu_host_submit_check(&req, cnuasgpu_host_batch_max);
	if (rc)
		return rc;
	/* An ioctl always runs in the submitting task, so this is a
	 * sanity check rather than a reachable path. */
	if (!current->mm)
		return -EINVAL;

	INIT_LIST_HEAD(&batch);

	ops = kvmalloc_array(req.count, sizeof(*ops), GFP_KERNEL);
	if (!ops)
		return -ENOMEM;
	if (copy_from_user(ops, (void __user *)(uintptr_t)req.ops,
			   (size_t)req.count * sizeof(*ops))) {
		kvfree(ops);
		return -EFAULT;
	}

	/*
	 * Build in order and stop at the first entry that cannot be
	 * taken. Partial acceptance is reported, never hidden: the
	 * caller compares accepted against count and resubmits the
	 * tail. Nothing is queued behind a rejected operation, so the
	 * order the caller wrote is the order that runs.
	 */
	for (i = 0; i < req.count; i++) {
		const struct cnuasgpu_host_op *op = &ops[i];

		rc = cnuasgpu_host_op_check(op, hd->arena_size);
		if (rc)
			break;

		if (op->opcode == CNUASGPU_HOST_OP_COPY_H2D ||
		    op->opcode == CNUASGPU_HOST_OP_COPY_D2H) {
			if (!access_ok((void __user *)(uintptr_t)op->src,
				       op->size)) {
				rc = -EFAULT;
				break;
			}
		}

		item = kzalloc(sizeof(*item), GFP_KERNEL);
		if (!item) {
			rc = -ENOMEM;
			break;
		}
		item->fctx = fctx;
		item->opcode = op->opcode;
		item->dev_offset = op->dev_offset;
		item->src = op->src;
		item->size = op->size;
		item->user_data = op->user_data;
		if (op->opcode == CNUASGPU_HOST_OP_COPY_H2D ||
		    op->opcode == CNUASGPU_HOST_OP_COPY_D2H) {
			mmget(current->mm);
			item->mm = current->mm;
		}
		list_add_tail(&item->node, &batch);
		built++;
	}
	kvfree(ops);

	if (!built)
		return rc ? rc : -EINVAL;

	/*
	 * Sequence numbers are handed out and the work is queued in one
	 * critical section. Splitting them would let a second submitter on
	 * the same descriptor reserve later numbers and queue them first,
	 * which would break the ordering the ABI states as a guarantee and
	 * would let a barrier complete ahead of work submitted before it.
	 */
	spin_lock(&fctx->qlock);
	if (fctx->draining) {
		accepted = 0;
		rc = -ESHUTDOWN;
	} else {
		room = fctx->ring_size - (fctx->inflight + fctx->ring_count);
		accepted = min(built, room);
	}
	if (accepted) {
		struct list_head *cut = &batch;

		first_seq = fctx->next_seq;
		i = 0;
		list_for_each_entry(item, &batch, node) {
			item->seq = fctx->next_seq++;
			cut = &item->node;
			if (++i == accepted)
				break;
		}
		list_cut_position(&taken, &batch, cut);
		list_splice_tail_init(&taken, &fctx->pending);
		fctx->inflight += accepted;
	}
	spin_unlock(&fctx->qlock);

	/*
	 * Whatever is left never had a sequence number and never becomes a
	 * completion. Freeing it drops an mm reference, which can sleep,
	 * so it happens outside the lock.
	 */
	list_for_each_entry_safe(item, tmp, &batch, node) {
		list_del(&item->node);
		cnuasgpu_host_work_free(item);
	}

	if (!accepted)
		return rc ? rc : -EAGAIN;

	queue_work(cnuasgpu_host_wq, &fctx->work);

	req.accepted = accepted;
	req.first_seq = first_seq;
	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_host_ioc_wait(struct cnuasgpu_host_fctx *fctx,
				  void __user *arg)
{
	struct cnuasgpu_host_wait req;
	struct cnuasgpu_host_completion *buf;
	unsigned int want;
	unsigned int n = 0;
	unsigned int idx;
	u64 inflight;
	long wrc;
	int rc;

	if (!cnuasgpu_host_async || !fctx->ring)
		return -EOPNOTSUPP;
	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	rc = cnuasgpu_host_wait_check(&req);
	if (rc)
		return rc;
	/* Runtime bound, so not something the shared validator can
	 * check: a wait for more completions than the ring can hold
	 * could never be satisfied. */
	if (req.min_count > fctx->ring_size)
		return -EINVAL;

	want = min_t(u32, req.count, fctx->ring_size);
	buf = kvmalloc_array(want, sizeof(*buf), GFP_KERNEL);
	if (!buf)
		return -ENOMEM;

	/* Reaping is serialised per descriptor so that a peek, a copy
	 * out and the consume that follows cannot interleave with
	 * another reaper and hand the same completion out twice. */
	mutex_lock(&fctx->wait_lock);

	if (req.min_count && !cnuasgpu_host_cq_ready(fctx, req.min_count)) {
		/*
		 * This call waits for work already submitted on this
		 * descriptor and never for work that has not been
		 * submitted yet, so a request that nothing in flight can
		 * satisfy is answered now rather than slept on. A caller
		 * submitting from another thread submits before it waits.
		 *
		 *   timeout_ms == 0   -EAGAIN, the ordinary non-blocking
		 *                     answer
		 *   timeout_ms  > 0   -ETIMEDOUT, whether the deadline was
		 *                     slept through or was unreachable
		 *                     from the start
		 *   timeout_ms  < 0   -EAGAIN when unsatisfiable, because
		 *                     there is no deadline to miss and
		 *                     sleeping for good is not an answer
		 *
		 * Nothing is consumed on any of these, so no completion
		 * is lost by asking too early.
		 */
		if (req.timeout_ms == 0) {
			rc = -EAGAIN;
			goto out;
		}
		if (!cnuasgpu_host_cq_satisfiable(fctx, req.min_count)) {
			rc = req.timeout_ms > 0 ? -ETIMEDOUT : -EAGAIN;
			goto out;
		}
		if (req.timeout_ms < 0) {
			wrc = wait_event_interruptible(fctx->cq_wq,
				cnuasgpu_host_cq_ready(fctx, req.min_count));
			if (wrc) {
				rc = (int)wrc;
				goto out;
			}
		} else {
			wrc = wait_event_interruptible_timeout(fctx->cq_wq,
				cnuasgpu_host_cq_ready(fctx, req.min_count),
				msecs_to_jiffies(req.timeout_ms));
			if (wrc < 0) {
				rc = (int)wrc;
				goto out;
			}
			if (wrc == 0) {
				rc = -ETIMEDOUT;
				goto out;
			}
		}
	}

	spin_lock(&fctx->qlock);
	n = min(want, fctx->ring_count);
	for (idx = 0; idx < n; idx++)
		buf[idx] = fctx->ring[(fctx->ring_head + idx) % fctx->ring_size];
	spin_unlock(&fctx->qlock);

	if (n && copy_to_user((void __user *)(uintptr_t)req.entries, buf,
			      (size_t)n * sizeof(*buf))) {
		/* Nothing has been consumed yet, so a failed copy loses
		 * no completion: the caller can retry. */
		rc = -EFAULT;
		goto out;
	}

	spin_lock(&fctx->qlock);
	fctx->ring_head = (fctx->ring_head + n) % fctx->ring_size;
	fctx->ring_count -= n;
	inflight = fctx->inflight;
	spin_unlock(&fctx->qlock);

	req.count = n;
	req.inflight = inflight;
	rc = copy_to_user(arg, &req, sizeof(req)) ? -EFAULT : 0;

out:
	mutex_unlock(&fctx->wait_lock);
	kvfree(buf);
	return rc;
}

static __poll_t cnuasgpu_host_poll(struct file *filp, poll_table *wait)
{
	struct cnuasgpu_host_fctx *fctx = filp->private_data;
	__poll_t mask = 0;

	/* With the async feature off nothing can ever become readable,
	 * so say so rather than leaving a poller asleep for good. */
	if (!fctx->ring)
		return EPOLLERR;

	poll_wait(filp, &fctx->cq_wq, wait);

	spin_lock(&fctx->qlock);
	if (fctx->ring_count)
		mask |= EPOLLIN | EPOLLRDNORM;
	spin_unlock(&fctx->qlock);
	return mask;
}

/* ---- Zero-copy mapping of the arena ---------------------------------
 *
 * The pages handed to userspace here are the same pages
 * CNUASGPU_IOC_MEMCPY and the async engine write, so a store through
 * the mapping is visible to a subsequent D2H copy with nothing copied
 * in between. That is what the zerocopy capability means, and it is
 * the whole of what it means: it is zero-copy into one process, not
 * sharing between two. Cross-process sharing is dma-buf, below.
 *
 * The mapping is served by a fault handler rather than established up
 * front so that mapping the whole arena, which is what libcnuasrt
 * does, does not commit every page of it.
 *
 * Neither the device nor the arena can go away underneath a mapping: a
 * live VMA holds a reference on the struct file, which holds a
 * reference on this module, and the devices are created at module init
 * and destroyed at module exit.
 */

static vm_fault_t cnuasgpu_host_vm_fault(struct vm_fault *vmf)
{
	struct cnuasgpu_host_device *hd = vmf->vma->vm_private_data;
	struct page *page;

	if (vmf->pgoff >= hd->arena_npages)
		return VM_FAULT_SIGBUS;

	page = cnuasgpu_host_page(hd, vmf->pgoff);
	if (!page)
		return VM_FAULT_OOM;

	get_page(page);
	vmf->page = page;
	return 0;
}

static const struct vm_operations_struct cnuasgpu_host_vm_ops = {
	.fault = cnuasgpu_host_vm_fault,
};

static int cnuasgpu_host_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct cnuasgpu_host_fctx *fctx = filp->private_data;
	struct cnuasgpu_host_device *hd = fctx->hd;
	unsigned long size = vma->vm_end - vma->vm_start;
	u64 offset;
	u64 end;

	if (!cnuasgpu_host_zerocopy)
		return -EOPNOTSUPP;
	if (size == 0)
		return -EINVAL;
	/* Check the page offset before shifting it, so a pgoff that
	 * would overflow the byte offset is rejected rather than
	 * wrapping into a plausible in-range value. */
	if (vma->vm_pgoff > hd->arena_npages)
		return -EINVAL;

	offset = (u64)vma->vm_pgoff << PAGE_SHIFT;
	if (check_add_overflow(offset, (u64)size, &end) || end > hd->arena_size)
		return -EINVAL;

	vma->vm_ops = &cnuasgpu_host_vm_ops;
	vma->vm_private_data = hd;
	vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
	return 0;
}

/* ---- dma-buf export of a pinned allocation ---------------------------
 *
 * This is the cross-process, cross-subsystem sharing mechanism. What is
 * exported is host RAM: ordinary kernel pages, not a window of a PCI
 * BAR, so unlike the exporter in cnuasgpu.c an importer needs no
 * peer2peer capability, the scatter list is a real page list, and the
 * vmap is a normal kernel pointer rather than an iomem one.
 *
 * Ownership and lifetime:
 *
 *   The descriptor returned by CNUASGPU_IOC_EXPORT_DMABUF is
 *   independent of the /dev/cnuasgpu_hostN descriptor it came from.
 *   Closing the node descriptor orphans the allocation rather than
 *   reclaiming it; the export, and the pages behind it, stay valid
 *   until the last dma-buf reference goes away. An explicit
 *   CNUASGPU_IOC_FREE while an export is live is refused with -EBUSY,
 *   because that is a consumer bug rather than an ordinary teardown.
 *
 *   The export also holds a reference on this module, so the module
 *   cannot be unloaded out from under an importer.
 *
 * Only a pinned allocation can be exported: an exporter must publish a
 * page list that stays valid for as long as the importer holds it, and
 * only a pinned allocation promises that its pages exist at all.
 */

struct cnuasgpu_host_export {
	struct cnuasgpu_host_device *hd;
	struct cnuasgpu_host_alloc_node *node;
	struct page **pages;
	unsigned long npages;
	u64 offset;
	u64 size;
	u32 flags;

	struct mutex lock;	/* guards the counts and vaddr below */
	unsigned int vmap_count;
	unsigned int cpu_access_count;
	void *vaddr;
};

static struct sg_table *
cnuasgpu_host_dmabuf_map(struct dma_buf_attachment *attach,
			 enum dma_data_direction dir)
{
	struct cnuasgpu_host_export *exp = attach->dmabuf->priv;
	struct sg_table *sgt;
	int rc;

	/* A read-only export must not hand out a mapping the importer
	 * can write through. */
	if ((exp->flags & CNUASGPU_EXPORT_F_RDONLY) &&
	    (dir == DMA_TO_DEVICE || dir == DMA_BIDIRECTIONAL))
		return ERR_PTR(-EPERM);

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);

	rc = sg_alloc_table_from_pages_segment(sgt, exp->pages, exp->npages, 0,
					       (unsigned long)exp->size,
					       UINT_MAX, GFP_KERNEL);
	if (rc)
		goto err_free_sgt;

	rc = dma_map_sgtable(attach->dev, sgt, dir, 0);
	if (rc)
		goto err_free_table;

	return sgt;

err_free_table:
	sg_free_table(sgt);
err_free_sgt:
	kfree(sgt);
	return ERR_PTR(rc);
}

static void cnuasgpu_host_dmabuf_unmap(struct dma_buf_attachment *attach,
				       struct sg_table *sgt,
				       enum dma_data_direction dir)
{
	if (!sgt)
		return;
	dma_unmap_sgtable(attach->dev, sgt, dir, 0);
	sg_free_table(sgt);
	kfree(sgt);
}

static vm_fault_t cnuasgpu_host_dmabuf_vm_fault(struct vm_fault *vmf)
{
	struct cnuasgpu_host_export *exp = vmf->vma->vm_private_data;
	struct page *page;

	if (vmf->pgoff >= exp->npages)
		return VM_FAULT_SIGBUS;

	page = exp->pages[vmf->pgoff];
	if (!page)
		return VM_FAULT_SIGBUS;

	get_page(page);
	vmf->page = page;
	return 0;
}

static const struct vm_operations_struct cnuasgpu_host_dmabuf_vm_ops = {
	.fault = cnuasgpu_host_dmabuf_vm_fault,
};

static int cnuasgpu_host_dmabuf_mmap(struct dma_buf *dmabuf,
				     struct vm_area_struct *vma)
{
	struct cnuasgpu_host_export *exp = dmabuf->priv;
	unsigned long size = vma->vm_end - vma->vm_start;
	u64 window_off;
	u64 end;

	if (size == 0 || (size & ~PAGE_MASK))
		return -EINVAL;
	if (vma->vm_pgoff > exp->npages)
		return -EINVAL;

	window_off = (u64)vma->vm_pgoff << PAGE_SHIFT;
	if (check_add_overflow(window_off, (u64)size, &end) || end > exp->size)
		return -EINVAL;

	if (exp->flags & CNUASGPU_EXPORT_F_RDONLY) {
		if (vma->vm_flags & VM_WRITE)
			return -EPERM;
		/* Clear VM_MAYWRITE too, so a later mprotect cannot
		 * re-acquire what was refused here. */
		vm_flags_clear(vma, VM_MAYWRITE);
	}

	vma->vm_ops = &cnuasgpu_host_dmabuf_vm_ops;
	vma->vm_private_data = exp;
	vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
	return 0;
}

static int cnuasgpu_host_dmabuf_vmap(struct dma_buf *dmabuf,
				     struct iosys_map *map)
{
	struct cnuasgpu_host_export *exp = dmabuf->priv;
	int rc = 0;

	mutex_lock(&exp->lock);
	if (!exp->vaddr) {
		exp->vaddr = vmap(exp->pages, exp->npages, VM_MAP, PAGE_KERNEL);
		if (!exp->vaddr) {
			rc = -ENOMEM;
			goto out;
		}
	}
	exp->vmap_count++;
	/* Host pages, so a plain kernel pointer: importers may memcpy
	 * rather than being forced through memcpy_toio as they are with
	 * the BAR exporter in cnuasgpu.c. */
	iosys_map_set_vaddr(map, exp->vaddr);
out:
	mutex_unlock(&exp->lock);
	return rc;
}

static void cnuasgpu_host_dmabuf_vunmap(struct dma_buf *dmabuf,
					struct iosys_map *map)
{
	struct cnuasgpu_host_export *exp = dmabuf->priv;

	mutex_lock(&exp->lock);
	if (!WARN_ON(exp->vmap_count == 0) && --exp->vmap_count == 0) {
		vunmap(exp->vaddr);
		exp->vaddr = NULL;
	}
	mutex_unlock(&exp->lock);

	iosys_map_clear(map);
}

static int cnuasgpu_host_dmabuf_begin_cpu_access(struct dma_buf *dmabuf,
						 enum dma_data_direction dir)
{
	struct cnuasgpu_host_export *exp = dmabuf->priv;

	/*
	 * dma-buf has no read-only vmap, so refusing a writing direction
	 * here is how a CPU-access importer learns the window is
	 * read-only. An importer that ignores this is not constrained by
	 * the flag.
	 */
	if ((exp->flags & CNUASGPU_EXPORT_F_RDONLY) &&
	    (dir == DMA_TO_DEVICE || dir == DMA_BIDIRECTIONAL))
		return -EPERM;

	/* Cache-coherent kernel pages: there is nothing to flush. The
	 * count exists so that a missing end_cpu_access shows up as a
	 * warning at release rather than as silence. */
	mutex_lock(&exp->lock);
	exp->cpu_access_count++;
	mutex_unlock(&exp->lock);
	return 0;
}

static int cnuasgpu_host_dmabuf_end_cpu_access(struct dma_buf *dmabuf,
					       enum dma_data_direction dir)
{
	struct cnuasgpu_host_export *exp = dmabuf->priv;
	int rc = 0;

	/*
	 * DMA_BUF_IOCTL_SYNC passes END straight through with no pairing
	 * check of its own, so an unmatched END is something any holder of
	 * the descriptor can ask for. That makes it a caller error to
	 * report, not a kernel invariant to WARN about: warning here would
	 * let userspace taint the kernel, and panic it outright where
	 * panic_on_warn is set.
	 */
	mutex_lock(&exp->lock);
	if (exp->cpu_access_count == 0)
		rc = -EINVAL;
	else
		exp->cpu_access_count--;
	mutex_unlock(&exp->lock);
	return rc;
}

static void cnuasgpu_host_dmabuf_release(struct dma_buf *dmabuf)
{
	struct cnuasgpu_host_export *exp = dmabuf->priv;
	struct cnuasgpu_host_device *hd = exp->hd;

	/* vmap has no userspace entry point, so an unbalanced count there
	 * is an importer bug worth a warning. cpu_access_count is reachable
	 * from DMA_BUF_IOCTL_SYNC and is only reported. */
	WARN_ON(exp->vmap_count);
	if (exp->cpu_access_count)
		pr_debug("cnuasgpu_host: export released with %u unmatched begin_cpu_access\n",
			 exp->cpu_access_count);
	if (exp->vaddr)
		vunmap(exp->vaddr);

	mutex_lock(&hd->alloc_lock);
	exp->node->export_count--;
	/* Drops the export's reference. If the owning descriptor has
	 * already closed, this is the last one and the allocation is
	 * reclaimed here: the importer outlived the process that made
	 * it. */
	cnuasgpu_host_alloc_put_locked(exp->node);
	mutex_unlock(&hd->alloc_lock);

	atomic_dec(&hd->export_count);
	kvfree(exp->pages);
	mutex_destroy(&exp->lock);
	kfree(exp);
}

static const struct dma_buf_ops cnuasgpu_host_dmabuf_ops = {
	.map_dma_buf      = cnuasgpu_host_dmabuf_map,
	.unmap_dma_buf    = cnuasgpu_host_dmabuf_unmap,
	.release          = cnuasgpu_host_dmabuf_release,
	.mmap             = cnuasgpu_host_dmabuf_mmap,
	.vmap             = cnuasgpu_host_dmabuf_vmap,
	.vunmap           = cnuasgpu_host_dmabuf_vunmap,
	.begin_cpu_access = cnuasgpu_host_dmabuf_begin_cpu_access,
	.end_cpu_access   = cnuasgpu_host_dmabuf_end_cpu_access,
};

static int cnuasgpu_host_ioc_export(struct cnuasgpu_host_fctx *fctx,
				    void __user *arg)
{
	DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
	struct cnuasgpu_host_device *hd = fctx->hd;
	struct cnuasgpu_export_dmabuf req;
	struct cnuasgpu_host_alloc_node *node;
	struct cnuasgpu_host_export *exp;
	struct dma_buf *dmabuf;
	unsigned long i;
	unsigned long base;
	int fd;
	int rc;

	if (!(cnuasgpu_host_caps_mask() & CNUASGPU_HOST_CAP_DMABUF))
		return -EOPNOTSUPP;
	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	rc = cnuasgpu_export_check(&req, PAGE_SIZE, hd->arena_size);
	if (rc)
		return rc;

	exp = kzalloc(sizeof(*exp), GFP_KERNEL);
	if (!exp)
		return -ENOMEM;
	mutex_init(&exp->lock);

	exp->npages = req.size >> PAGE_SHIFT;
	exp->pages = kvmalloc_array(exp->npages, sizeof(*exp->pages),
				    GFP_KERNEL);
	if (!exp->pages) {
		rc = -ENOMEM;
		goto err_free_exp;
	}

	mutex_lock(&hd->alloc_lock);
	node = cnuasgpu_host_find_owned(fctx, req.dev_offset, req.size);
	if (!node) {
		mutex_unlock(&hd->alloc_lock);
		rc = -ENOENT;
		goto err_free_pages;
	}
	if (!node->pinned) {
		/* Not a refusal of the range but of its class: an
		 * exporter has to publish a page list that stays valid,
		 * and only a pinned allocation has one. */
		mutex_unlock(&hd->alloc_lock);
		rc = -EOPNOTSUPP;
		goto err_free_pages;
	}
	if (!node->ready) {
		/* The allocation that owns this range is still populating
		 * its pages on another thread. Transient, so it is
		 * -EAGAIN rather than a refusal of the request. */
		mutex_unlock(&hd->alloc_lock);
		rc = -EAGAIN;
		goto err_free_pages;
	}
	kref_get(&node->ref);
	node->export_count++;
	mutex_unlock(&hd->alloc_lock);

	/* Every page is present because the allocation is pinned, so
	 * this cannot fault them in and cannot fail. */
	base = req.dev_offset >> PAGE_SHIFT;
	for (i = 0; i < exp->npages; i++) {
		exp->pages[i] = smp_load_acquire(&hd->pages[base + i]);
		if (WARN_ON(!exp->pages[i])) {
			rc = -EIO;
			goto err_drop_refs;
		}
	}

	exp->hd = hd;
	exp->node = node;
	exp->offset = req.dev_offset;
	exp->size = req.size;
	exp->flags = req.flags;
	atomic_inc(&hd->export_count);

	exp_info.ops = &cnuasgpu_host_dmabuf_ops;
	exp_info.size = req.size;
	exp_info.flags = O_RDWR;
	exp_info.priv = exp;

	dmabuf = dma_buf_export(&exp_info);
	if (IS_ERR(dmabuf)) {
		rc = PTR_ERR(dmabuf);
		atomic_dec(&hd->export_count);
		goto err_drop_refs;
	}

	fd = get_unused_fd_flags((req.flags & CNUASGPU_EXPORT_F_CLOEXEC) ?
				 O_CLOEXEC : 0);
	if (fd < 0) {
		/* Runs cnuasgpu_host_dmabuf_release, which owns the
		 * teardown of everything set up above. */
		dma_buf_put(dmabuf);
		return fd;
	}

	req.fd = fd;
	if (copy_to_user(arg, &req, sizeof(req))) {
		put_unused_fd(fd);
		dma_buf_put(dmabuf);
		return -EFAULT;
	}

	/* Past this point the descriptor is the consumer's and nothing
	 * here may unwind it. */
	fd_install(fd, dmabuf->file);
	return 0;

err_drop_refs:
	mutex_lock(&hd->alloc_lock);
	node->export_count--;
	cnuasgpu_host_alloc_put_locked(node);
	mutex_unlock(&hd->alloc_lock);
err_free_pages:
	kvfree(exp->pages);
err_free_exp:
	mutex_destroy(&exp->lock);
	kfree(exp);
	return rc;
}

/* ---- ioctl dispatch -------------------------------------------------- */

static long cnuasgpu_host_ioctl(struct file *filp, unsigned int cmd,
				unsigned long arg)
{
	struct cnuasgpu_host_fctx *fctx = filp->private_data;
	struct cnuasgpu_host_device *hd = fctx->hd;
	void __user *p = (void __user *)arg;

	switch (cmd) {
	case CNUASGPU_IOC_INFO:
		return cnuasgpu_host_get_info(hd, p);
	case CNUASGPU_IOC_ALLOC:
		return cnuasgpu_host_ioc_alloc(fctx, p);
	case CNUASGPU_IOC_FREE:
		return cnuasgpu_host_ioc_free(fctx, p);
	case CNUASGPU_IOC_MEMCPY:
		return cnuasgpu_host_ioc_memcpy(hd, p);
	case CNUASGPU_IOC_EXPORT_DMABUF:
		return cnuasgpu_host_ioc_export(fctx, p);
	case CNUASGPU_IOC_CAPS:
		return cnuasgpu_host_ioc_legacy_caps(hd, p);
	case CNUASGPU_HOST_IOC_CAPS:
		return cnuasgpu_host_ioc_caps(hd, p);
	case CNUASGPU_HOST_IOC_ALLOC:
		return cnuasgpu_host_ioc_alloc_flags(fctx, p);
	case CNUASGPU_HOST_IOC_SUBMIT:
		return cnuasgpu_host_ioc_submit(fctx, p);
	case CNUASGPU_HOST_IOC_WAIT:
		return cnuasgpu_host_ioc_wait(fctx, p);
	/*
	 * The CnuasLink calls are recognised and refused rather than
	 * left to fall through to -ENOTTY. There is no fabric behind a
	 * host node, and a caller that gets "unknown ioctl" cannot tell
	 * that apart from an old driver.
	 */
	case CNUASGPU_IOC_LINK_STATUS:
	case CNUASGPU_IOC_LINK_SEND:
	case CNUASGPU_IOC_LINK_RECV:
		return -EOPNOTSUPP;
	default:
		return -ENOTTY;
	}
}

static const struct file_operations cnuasgpu_host_fops = {
	.owner          = THIS_MODULE,
	.open           = cnuasgpu_host_open,
	.release        = cnuasgpu_host_release,
	.unlocked_ioctl = cnuasgpu_host_ioctl,
	.compat_ioctl   = compat_ptr_ioctl,
	.mmap           = cnuasgpu_host_mmap,
	.poll           = cnuasgpu_host_poll,
};

/* ---- sysfs ----------------------------------------------------------
 *
 * The same information the capability ioctl reports, readable without
 * opening the node, so that a deployment can check what a host node
 * offers before a process commits to it.
 */

static ssize_t backend_show(struct device *dev, struct device_attribute *attr,
			    char *buf)
{
	return sysfs_emit(buf, "host_cdev\n");
}
static DEVICE_ATTR_RO(backend);

static ssize_t devmem_size_show(struct device *dev,
				struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);

	return sysfs_emit(buf, "%llu\n", hd->arena_size);
}
static DEVICE_ATTR_RO(devmem_size);

static ssize_t devmem_used_show(struct device *dev,
				struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);
	u64 used;

	mutex_lock(&hd->alloc_lock);
	used = hd->used_bytes;
	mutex_unlock(&hd->alloc_lock);
	return sysfs_emit(buf, "%llu\n", used);
}
static DEVICE_ATTR_RO(devmem_used);

/*
 * The high-water mark of the bump allocator.
 *
 * Distinct from devmem_used, which counts live allocations. Offsets are
 * never reused, so this is the figure that says how much of the arena
 * can still be handed out: a workload that allocates and frees
 * repeatedly leaves devmem_used low while this one climbs.
 */
static ssize_t devmem_reserved_show(struct device *dev,
				    struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);
	u64 reserved;

	mutex_lock(&hd->alloc_lock);
	reserved = hd->next_offset;
	mutex_unlock(&hd->alloc_lock);
	return sysfs_emit(buf, "%llu\n", reserved);
}
static DEVICE_ATTR_RO(devmem_reserved);

/*
 * Bytes of the arena actually committed to host pages. Distinct from
 * devmem_used, which counts allocated address space: an unpinned
 * allocation reserves offsets without committing memory until it is
 * touched.
 */
static ssize_t resident_bytes_show(struct device *dev,
				   struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);
	u64 resident;

	mutex_lock(&hd->page_lock);
	resident = hd->resident_bytes;
	mutex_unlock(&hd->page_lock);
	return sysfs_emit(buf, "%llu\n", resident);
}
static DEVICE_ATTR_RO(resident_bytes);

static ssize_t pinned_bytes_show(struct device *dev,
				 struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);
	u64 pinned;

	mutex_lock(&hd->alloc_lock);
	pinned = hd->pinned_bytes;
	mutex_unlock(&hd->alloc_lock);
	return sysfs_emit(buf, "%llu\n", pinned);
}
static DEVICE_ATTR_RO(pinned_bytes);

static ssize_t pinned_max_show(struct device *dev,
			       struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);

	return sysfs_emit(buf, "%llu\n",
			  cnuasgpu_host_pinned ? hd->pinned_max_bytes : 0);
}
static DEVICE_ATTR_RO(pinned_max);

static ssize_t caps_show(struct device *dev, struct device_attribute *attr,
			 char *buf)
{
	return sysfs_emit(buf, "0x%08x\n", cnuasgpu_host_caps_mask());
}
static DEVICE_ATTR_RO(caps);

static ssize_t zerocopy_show(struct device *dev, struct device_attribute *attr,
			     char *buf)
{
	return sysfs_emit(buf, "%u\n", cnuasgpu_host_zerocopy ? 1 : 0);
}
static DEVICE_ATTR_RO(zerocopy);

static ssize_t pinned_show(struct device *dev, struct device_attribute *attr,
			   char *buf)
{
	return sysfs_emit(buf, "%u\n", cnuasgpu_host_pinned ? 1 : 0);
}
static DEVICE_ATTR_RO(pinned);

static ssize_t dmabuf_show(struct device *dev, struct device_attribute *attr,
			   char *buf)
{
	return sysfs_emit(buf, "%u\n",
			  (cnuasgpu_host_caps_mask() &
			   CNUASGPU_HOST_CAP_DMABUF) ? 1 : 0);
}
static DEVICE_ATTR_RO(dmabuf);

static ssize_t async_show(struct device *dev, struct device_attribute *attr,
			  char *buf)
{
	return sysfs_emit(buf, "%u\n", cnuasgpu_host_async ? 1 : 0);
}
static DEVICE_ATTR_RO(async);

static ssize_t queue_depth_show(struct device *dev,
				struct device_attribute *attr, char *buf)
{
	return sysfs_emit(buf, "%u\n",
			  cnuasgpu_host_async ? cnuasgpu_host_queue_depth : 0);
}
static DEVICE_ATTR_RO(queue_depth);

static ssize_t batch_max_show(struct device *dev, struct device_attribute *attr,
			      char *buf)
{
	return sysfs_emit(buf, "%u\n",
			  cnuasgpu_host_async ? cnuasgpu_host_batch_max : 0);
}
static DEVICE_ATTR_RO(batch_max);

static ssize_t exports_show(struct device *dev, struct device_attribute *attr,
			    char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);

	return sysfs_emit(buf, "%d\n", atomic_read(&hd->export_count));
}
static DEVICE_ATTR_RO(exports);

static ssize_t opens_show(struct device *dev, struct device_attribute *attr,
			  char *buf)
{
	struct cnuasgpu_host_device *hd = dev_get_drvdata(dev);

	return sysfs_emit(buf, "%d\n", atomic_read(&hd->open_count));
}
static DEVICE_ATTR_RO(opens);

static ssize_t export_align_show(struct device *dev,
				 struct device_attribute *attr, char *buf)
{
	return sysfs_emit(buf, "%lu\n", PAGE_SIZE);
}
static DEVICE_ATTR_RO(export_align);

/*
 * Always 0. cnuasgpu.ko's peer_rdma attribute means "a dma-buf export
 * from this node is a window of a PCI BAR, and an RDMA importer can
 * treat it as peer memory". A host node exports host RAM, so the
 * honest answer is no even though CNUASGPU_IOC_EXPORT_DMABUF works;
 * the `dmabuf` attribute above is the one to read for that.
 */
static ssize_t peer_rdma_show(struct device *dev,
			      struct device_attribute *attr, char *buf)
{
	return sysfs_emit(buf, "0\n");
}
static DEVICE_ATTR_RO(peer_rdma);

static struct attribute *cnuasgpu_host_attrs[] = {
	&dev_attr_backend.attr,
	&dev_attr_devmem_size.attr,
	&dev_attr_devmem_used.attr,
	&dev_attr_devmem_reserved.attr,
	&dev_attr_resident_bytes.attr,
	&dev_attr_pinned_bytes.attr,
	&dev_attr_pinned_max.attr,
	&dev_attr_caps.attr,
	&dev_attr_zerocopy.attr,
	&dev_attr_pinned.attr,
	&dev_attr_dmabuf.attr,
	&dev_attr_async.attr,
	&dev_attr_queue_depth.attr,
	&dev_attr_batch_max.attr,
	&dev_attr_exports.attr,
	&dev_attr_opens.attr,
	&dev_attr_export_align.attr,
	&dev_attr_peer_rdma.attr,
	NULL,
};
ATTRIBUTE_GROUPS(cnuasgpu_host);

/* ---- Module and device lifetime ------------------------------------- */

static char *cnuasgpu_host_devnode(const struct device *dev, umode_t *mode)
{
	if (mode)
		*mode = cnuasgpu_host_devnode_mode & 0777;
	return NULL;
}

static void cnuasgpu_host_device_free(struct cnuasgpu_host_device *hd)
{
	unsigned long i;

	if (!hd)
		return;

	if (hd->pages) {
		for (i = 0; i < hd->arena_npages; i++)
			if (hd->pages[i])
				__free_pages(hd->pages[i], 0);
		kvfree(hd->pages);
	}
	mutex_destroy(&hd->alloc_lock);
	mutex_destroy(&hd->page_lock);
	kfree(hd);
}

static struct cnuasgpu_host_device *cnuasgpu_host_device_add(int index)
{
	struct cnuasgpu_host_device *hd;
	int rc;

	hd = kzalloc(sizeof(*hd), GFP_KERNEL);
	if (!hd)
		return ERR_PTR(-ENOMEM);

	hd->index = index;
	hd->minor = index;
	hd->arena_size = (u64)cnuasgpu_host_devmem_mb << 20;
	hd->arena_npages = hd->arena_size >> PAGE_SHIFT;
	hd->pinned_max_bytes = (u64)cnuasgpu_host_pinned_max_mb << 20;
	mutex_init(&hd->alloc_lock);
	mutex_init(&hd->page_lock);
	INIT_LIST_HEAD(&hd->allocs);
	atomic_set(&hd->export_count, 0);
	atomic_set(&hd->open_count, 0);

	/* Slot array only: the pages themselves are committed on first
	 * touch, so a large declared arena costs pointers rather than
	 * memory. */
	hd->pages = kvcalloc(hd->arena_npages, sizeof(*hd->pages), GFP_KERNEL);
	if (!hd->pages) {
		rc = -ENOMEM;
		goto err_free;
	}

	cdev_init(&hd->cdev, &cnuasgpu_host_fops);
	hd->cdev.owner = THIS_MODULE;
	rc = cdev_add(&hd->cdev, MKDEV(MAJOR(cnuasgpu_host_devt), hd->minor), 1);
	if (rc)
		goto err_free;

	hd->dev = device_create_with_groups(cnuasgpu_host_class, NULL,
					    MKDEV(MAJOR(cnuasgpu_host_devt),
						  hd->minor),
					    hd, cnuasgpu_host_groups,
					    CNUASGPU_HOST_NODE_FMT, index);
	if (IS_ERR(hd->dev)) {
		rc = PTR_ERR(hd->dev);
		goto err_cdev_del;
	}

	return hd;

err_cdev_del:
	cdev_del(&hd->cdev);
err_free:
	cnuasgpu_host_device_free(hd);
	return ERR_PTR(rc);
}

static void cnuasgpu_host_device_del(struct cnuasgpu_host_device *hd)
{
	int opens = atomic_read(&hd->open_count);
	int exports = atomic_read(&hd->export_count);

	/*
	 * Neither of these can be non-zero: an open descriptor and a
	 * live dma-buf export each hold a reference on this module, so
	 * module_exit cannot run while either exists. The warnings exist
	 * so that a future change which breaks that invariant is loud
	 * rather than silently reclaiming memory somebody is using.
	 */
	WARN_ON(opens);
	WARN_ON(exports);

	device_destroy(cnuasgpu_host_class,
		       MKDEV(MAJOR(cnuasgpu_host_devt), hd->minor));
	cdev_del(&hd->cdev);
	cnuasgpu_host_device_free(hd);
}

static int cnuasgpu_host_check_params(void)
{
	if (cnuasgpu_host_devices < 1 ||
	    cnuasgpu_host_devices > CNUASGPU_HOST_MAX_DEVICES) {
		pr_err("cnuasgpu_host: devices=%u out of range (1-%u)\n",
		       cnuasgpu_host_devices, CNUASGPU_HOST_MAX_DEVICES);
		return -EINVAL;
	}
	if (cnuasgpu_host_devmem_mb < CNUASGPU_HOST_DEVMEM_MB_MIN ||
	    cnuasgpu_host_devmem_mb > CNUASGPU_HOST_DEVMEM_MB_MAX) {
		pr_err("cnuasgpu_host: devmem_mb=%u out of range (%u-%u)\n",
		       cnuasgpu_host_devmem_mb, CNUASGPU_HOST_DEVMEM_MB_MIN,
		       CNUASGPU_HOST_DEVMEM_MB_MAX);
		return -EINVAL;
	}
	if (cnuasgpu_host_pinned &&
	    cnuasgpu_host_pinned_max_mb > cnuasgpu_host_devmem_mb) {
		/* Pinned allocations come out of the arena, so a ceiling
		 * above it could never be reached and would misreport
		 * the limit through the capability ioctl. With pinning
		 * disabled the ceiling is not used at all and is left
		 * alone rather than made a reason to refuse to load. */
		pr_err("cnuasgpu_host: pinned_max_mb=%u exceeds devmem_mb=%u\n",
		       cnuasgpu_host_pinned_max_mb, cnuasgpu_host_devmem_mb);
		return -EINVAL;
	}
	if (cnuasgpu_host_queue_depth < CNUASGPU_HOST_QDEPTH_MIN ||
	    cnuasgpu_host_queue_depth > CNUASGPU_HOST_QDEPTH_MAX) {
		pr_err("cnuasgpu_host: queue_depth=%u out of range (%u-%u)\n",
		       cnuasgpu_host_queue_depth, CNUASGPU_HOST_QDEPTH_MIN,
		       CNUASGPU_HOST_QDEPTH_MAX);
		return -EINVAL;
	}
	if (cnuasgpu_host_batch_max < CNUASGPU_HOST_BATCH_MIN ||
	    cnuasgpu_host_batch_max > CNUASGPU_HOST_BATCH_MAX) {
		pr_err("cnuasgpu_host: batch_max=%u out of range (%u-%u)\n",
		       cnuasgpu_host_batch_max, CNUASGPU_HOST_BATCH_MIN,
		       CNUASGPU_HOST_BATCH_MAX);
		return -EINVAL;
	}
	if (cnuasgpu_host_devnode_mode & ~0777u) {
		pr_err("cnuasgpu_host: devnode_mode=0%o is not a permission mask\n",
		       cnuasgpu_host_devnode_mode);
		return -EINVAL;
	}
	if (cnuasgpu_host_dmabuf && !cnuasgpu_host_pinned)
		pr_warn("cnuasgpu_host: dmabuf=Y with pinned=N; export needs a pinned allocation, so the capability is reported absent\n");
	return 0;
}

static int __init cnuasgpu_host_init(void)
{
	unsigned int i;
	int rc;

	rc = cnuasgpu_host_check_params();
	if (rc)
		return rc;

	rc = alloc_chrdev_region(&cnuasgpu_host_devt, 0, cnuasgpu_host_devices,
				 CNUASGPU_HOST_DRV_NAME);
	if (rc)
		return rc;

	cnuasgpu_host_class = class_create(CNUASGPU_HOST_DRV_NAME);
	if (IS_ERR(cnuasgpu_host_class)) {
		rc = PTR_ERR(cnuasgpu_host_class);
		goto err_chrdev;
	}
	cnuasgpu_host_class->devnode = cnuasgpu_host_devnode;

	if (cnuasgpu_host_async) {
		cnuasgpu_host_wq = alloc_workqueue("cnuasgpu_host",
						   WQ_UNBOUND, 0);
		if (!cnuasgpu_host_wq) {
			rc = -ENOMEM;
			goto err_class;
		}
	}

	cnuasgpu_host_devs = kcalloc(cnuasgpu_host_devices,
				     sizeof(*cnuasgpu_host_devs), GFP_KERNEL);
	if (!cnuasgpu_host_devs) {
		rc = -ENOMEM;
		goto err_wq;
	}

	for (i = 0; i < cnuasgpu_host_devices; i++) {
		struct cnuasgpu_host_device *hd = cnuasgpu_host_device_add(i);

		if (IS_ERR(hd)) {
			rc = PTR_ERR(hd);
			goto err_devs;
		}
		cnuasgpu_host_devs[i] = hd;
		cnuasgpu_host_ndevs++;
	}

	pr_info("cnuasgpu_host: %u node(s) /dev/cnuasgpu_host0..%u, arena %u MiB, caps 0x%08x\n",
		cnuasgpu_host_ndevs, cnuasgpu_host_ndevs - 1,
		cnuasgpu_host_devmem_mb, cnuasgpu_host_caps_mask());
	return 0;

err_devs:
	while (cnuasgpu_host_ndevs--)
		cnuasgpu_host_device_del(cnuasgpu_host_devs[cnuasgpu_host_ndevs]);
	cnuasgpu_host_ndevs = 0;
	kfree(cnuasgpu_host_devs);
	cnuasgpu_host_devs = NULL;
err_wq:
	if (cnuasgpu_host_wq) {
		destroy_workqueue(cnuasgpu_host_wq);
		cnuasgpu_host_wq = NULL;
	}
err_class:
	class_destroy(cnuasgpu_host_class);
err_chrdev:
	unregister_chrdev_region(cnuasgpu_host_devt, cnuasgpu_host_devices);
	return rc;
}

static void __exit cnuasgpu_host_exit(void)
{
	unsigned int i;

	for (i = 0; i < cnuasgpu_host_ndevs; i++)
		cnuasgpu_host_device_del(cnuasgpu_host_devs[i]);
	kfree(cnuasgpu_host_devs);
	cnuasgpu_host_devs = NULL;
	cnuasgpu_host_ndevs = 0;

	if (cnuasgpu_host_wq) {
		destroy_workqueue(cnuasgpu_host_wq);
		cnuasgpu_host_wq = NULL;
	}
	class_destroy(cnuasgpu_host_class);
	unregister_chrdev_region(cnuasgpu_host_devt, cnuasgpu_host_devices);
	pr_info("cnuasgpu_host: module unloaded\n");
}

module_init(cnuasgpu_host_init);
module_exit(cnuasgpu_host_exit);
