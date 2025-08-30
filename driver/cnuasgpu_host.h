/*
 * CnuasGPU - host character-device backend, shared ABI.
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * cnuasgpu_host.ko serves the CnuasGPU character-device ABI from host
 * pages, with no PCI function, no BAR and no QEMU. It is a second,
 * independent module: cnuasgpu.ko still owns /dev/cnuasgpuN and the
 * emulated PCI device, and the two never share a major, a minor or a
 * class. The host module's nodes are /dev/cnuasgpu_hostN under the
 * cnuasgpu_host class.
 *
 * What is shared with cnuasgpu.ko, by including its header rather than
 * restating it:
 *
 *   struct cnuasgpu_info, cnuasgpu_alloc, cnuasgpu_memcpy,
 *   cnuasgpu_caps, cnuasgpu_export_dmabuf, the CNUASGPU_IOC_* numbers
 *   and cnuasgpu_export_check().
 *
 * What is deliberately NOT shared, because the host module does not
 * have it and must not pretend to:
 *
 *   CNUASGPU_IOC_LINK_STATUS / LINK_SEND / LINK_RECV return
 *   -EOPNOTSUPP. There is no CnuasLink fabric behind a host node, so
 *   CNUASGPU_CAP_LINK is never reported.
 *
 *   BAR-derived geometry. CNUASGPU_IOC_INFO reports the configured
 *   arena size as devmem_size and describes the host, not an emulated
 *   SM array; see the driver's info handler.
 *
 * Everything added here lives in its own ioctl range (base 'H',
 * numbers 32 and up) so that a single descriptor can carry both sets
 * without ambiguity, and so a request aimed at a host node cannot be
 * mistaken for a PCI-driver request or the reverse.
 */
#ifndef CNUASGPU_HOST_H
#define CNUASGPU_HOST_H

/* The host module has no pci_dev and no struct cnuasgpu_device: take
 * the ABI from the driver header, not its private state. */
#ifdef __KERNEL__
#define CNUASGPU_UAPI_ONLY
#endif
#include "cnuasgpu.h"

#ifdef __KERNEL__
#ifndef CNUASGPU_HOST_UAPI_ONLY
#include <linux/atomic.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/kref.h>
#include <linux/list.h>
#include <linux/mm_types.h>
#include <linux/mutex.h>
#include <linux/spinlock.h>
#include <linux/wait.h>
#include <linux/workqueue.h>
#endif
#endif

#define CNUASGPU_HOST_DRV_NAME    "cnuasgpu_host"
#define CNUASGPU_HOST_DRV_VERSION "0.1.0"

/* Node basename: /dev/cnuasgpu_host0, /dev/cnuasgpu_host1, ... */
#define CNUASGPU_HOST_NODE_FMT    "cnuasgpu_host%d"
#define CNUASGPU_HOST_MAX_DEVICES 8

/*
 * Module-parameter bounds. Published here rather than kept in the .c
 * so the host-side ABI test can check that the driver refuses the same
 * values the documentation says it refuses.
 */
#define CNUASGPU_HOST_DEVMEM_MB_MIN     1u
#define CNUASGPU_HOST_DEVMEM_MB_MAX     65536u
#define CNUASGPU_HOST_DEVMEM_MB_DEFAULT 64u
#define CNUASGPU_HOST_PINNED_MB_MAX     CNUASGPU_HOST_DEVMEM_MB_MAX
#define CNUASGPU_HOST_PINNED_MB_DEFAULT 32u
#define CNUASGPU_HOST_QDEPTH_MIN        1u
#define CNUASGPU_HOST_QDEPTH_MAX        4096u
#define CNUASGPU_HOST_QDEPTH_DEFAULT    64u
#define CNUASGPU_HOST_BATCH_MIN         1u
#define CNUASGPU_HOST_BATCH_MAX         1024u
#define CNUASGPU_HOST_BATCH_DEFAULT     32u

/* ------------------------------------------------------------------ *
 * Capabilities
 *
 * Every feature below is independently switchable with a module
 * parameter. A capability bit is set only when the feature is both
 * compiled in and enabled, so a consumer that checks the bit and then
 * uses the feature cannot be told yes and then refused.
 * ------------------------------------------------------------------ */
#define CNUASGPU_HOST_CAPS_ABI_VERSION 1

/* mmap() of the arena is served from the same pages the MEMCPY ioctl
 * and the async engine touch, so a write through one is visible
 * through the other with no copy. Controlled by the `zerocopy`
 * parameter. */
#define CNUASGPU_HOST_CAP_ZEROCOPY (1u << 0)
/* CNUASGPU_HOST_ALLOC_F_PINNED is accepted. Controlled by `pinned`. */
#define CNUASGPU_HOST_CAP_PINNED   (1u << 1)
/* CNUASGPU_IOC_EXPORT_DMABUF is accepted for pinned allocations.
 * Controlled by `dmabuf`. */
#define CNUASGPU_HOST_CAP_DMABUF   (1u << 2)
/* CNUASGPU_HOST_IOC_SUBMIT / _WAIT and poll() are accepted.
 * Controlled by `async`. */
#define CNUASGPU_HOST_CAP_ASYNC    (1u << 3)

#define CNUASGPU_HOST_CAP_ALL                                          \
	(CNUASGPU_HOST_CAP_ZEROCOPY | CNUASGPU_HOST_CAP_PINNED |       \
	 CNUASGPU_HOST_CAP_DMABUF | CNUASGPU_HOST_CAP_ASYNC)

struct cnuasgpu_host_caps {
	__u32 abi_version;	/* in:  CNUASGPU_HOST_CAPS_ABI_VERSION
				 * out: version the driver answered with */
	__u32 caps;		/* out: CNUASGPU_HOST_CAP_*             */
	__u64 devmem_size;	/* out: arena bytes                     */
	__u64 pinned_max;	/* out: pinned ceiling, 0 if disabled   */
	__u64 pinned_used;	/* out: pinned bytes committed now      */
	__u32 queue_depth;	/* out: 0 when async is off             */
	__u32 batch_max;	/* out: 0 when async is off             */
	__u64 alloc_align;	/* out: allocation granularity, bytes   */
	__u64 reserved[2];	/* in:  must be zero                    */
};

/* ------------------------------------------------------------------ *
 * Allocation with flags
 *
 * CNUASGPU_IOC_ALLOC stays exactly as the PCI driver defines it and
 * keeps its meaning: an unpinned allocation. The extended form below
 * exists because struct cnuasgpu_alloc has no spare field and its size
 * is baked into the ioctl number, so a flag cannot be added to it
 * without silently breaking every compiled consumer.
 * ------------------------------------------------------------------ */
#define CNUASGPU_HOST_ALLOC_ABI_VERSION 1

/*
 * Pinned allocation.
 *
 * "Pinned" here means three specific things, and nothing else:
 *
 *   1. Every page of the range is allocated from the kernel page
 *      allocator at ALLOC time rather than on first touch, so the
 *      request either succeeds with its memory already present or
 *      fails immediately with -ENOMEM. An unpinned allocation is
 *      populated on demand and can therefore fail late, at fault time,
 *      as SIGBUS.
 *   2. Those pages are held for the lifetime of the allocation and are
 *      never migrated or reclaimed. Kernel page allocations are not
 *      swappable to begin with; what the flag adds is that they exist
 *      now and keep existing, which is what a stable mapping or a
 *      dma-buf importer needs.
 *   3. The bytes are charged against a configurable per-device ceiling
 *      (the `pinned_max_mb` parameter), because unswappable memory is
 *      a machine-wide resource. Exceeding it is refused with -EDQUOT,
 *      which is deliberately distinct from the -ENOMEM the host
 *      allocator returns, so a caller can tell a policy limit from an
 *      exhausted machine.
 *
 * It does not mean pinning user pages: no call in this module takes a
 * reference on memory the caller already owns.
 *
 * CNUASGPU_IOC_EXPORT_DMABUF requires this flag, because an exporter
 * has to publish a scatter list that stays valid for as long as the
 * importer holds the descriptor.
 */
#define CNUASGPU_HOST_ALLOC_F_PINNED (1u << 0)
#define CNUASGPU_HOST_ALLOC_F_ALL    (CNUASGPU_HOST_ALLOC_F_PINNED)

struct cnuasgpu_host_alloc {
	__u32 abi_version;	/* in:  CNUASGPU_HOST_ALLOC_ABI_VERSION */
	__u32 flags;		/* in:  CNUASGPU_HOST_ALLOC_F_*         */
	__u64 size;		/* in:  bytes, non-zero                 */
	__u64 dev_offset;	/* out: page-aligned arena offset       */
	__u64 reserved[2];	/* in:  must be zero                    */
};

/* ------------------------------------------------------------------ *
 * Batched asynchronous submission
 *
 * A submission is a vector of operations that the driver executes in
 * order on a per-descriptor ordered workqueue. Order is a property of
 * the queue, not a hint: operation N+1 starts only after operation N
 * has finished.
 *
 * Every accepted operation produces exactly one completion carrying
 * its sequence number, its opcode, the caller's cookie and a result of
 * 0 or a negative errno. There is no path on which an operation is
 * accepted and then silently dropped, and no path on which an
 * operation is reported complete before its work has run. An operation
 * that cannot be validated is not accepted at all: submission stops at
 * the first bad entry and reports how many were taken.
 *
 * Nothing here falls back to synchronous execution. If the async
 * feature is off, CNUASGPU_HOST_IOC_SUBMIT returns -EOPNOTSUPP and the
 * capability bit is absent; the caller uses CNUASGPU_IOC_MEMCPY.
 * ------------------------------------------------------------------ */
#define CNUASGPU_HOST_ASYNC_ABI_VERSION 1

/* Reserved: a zeroed operation is not a valid request. */
#define CNUASGPU_HOST_OP_NONE     0u
/* src is a user virtual address, dev_offset an arena offset. */
#define CNUASGPU_HOST_OP_COPY_H2D 1u
#define CNUASGPU_HOST_OP_COPY_D2H 2u
/* src and dev_offset are both arena offsets; ranges must not overlap. */
#define CNUASGPU_HOST_OP_COPY_D2D 3u
/* src carries the fill byte in its low 8 bits; the rest must be zero. */
#define CNUASGPU_HOST_OP_FILL     4u
/*
 * Completes only after every operation submitted before it on the same
 * descriptor has completed. dev_offset, src and size must be zero.
 * This is the synchronisation primitive: submit work, submit a
 * barrier, wait for the barrier's sequence number.
 */
#define CNUASGPU_HOST_OP_BARRIER  5u
/* Completes immediately with 0. Useful as a sequence-number probe. */
#define CNUASGPU_HOST_OP_NOP      6u
#define CNUASGPU_HOST_OP__COUNT   7u

struct cnuasgpu_host_op {
	__u32 opcode;		/* CNUASGPU_HOST_OP_*                    */
	__u32 flags;		/* must be zero                          */
	__u64 dev_offset;	/* destination arena offset              */
	__u64 src;		/* see the opcode comments above         */
	__u64 size;		/* bytes                                 */
	__u64 user_data;	/* echoed back in the completion         */
};

struct cnuasgpu_host_submit {
	__u32 abi_version;	/* in:  CNUASGPU_HOST_ASYNC_ABI_VERSION  */
	__u32 flags;		/* in:  must be zero                     */
	__u32 count;		/* in:  operations offered               */
	__u32 accepted;		/* out: operations queued                */
	__u64 ops;		/* in:  user pointer to @count ops       */
	__u64 first_seq;	/* out: sequence of ops[0], if accepted  */
	__u64 reserved[2];	/* in:  must be zero                     */
};

struct cnuasgpu_host_completion {
	__u64 seq;		/* out: monotonic, per descriptor        */
	__u64 user_data;	/* out: the submitting op's cookie       */
	__s32 result;		/* out: 0 or -errno                      */
	__u32 opcode;		/* out: the submitting op's opcode       */
	__u64 reserved;		/* out: zero                             */
};

struct cnuasgpu_host_wait {
	__u32 abi_version;	/* in:  CNUASGPU_HOST_ASYNC_ABI_VERSION  */
	__u32 flags;		/* in:  must be zero                     */
	__u32 count;		/* in:  entries available
				 * out: entries written                  */
	__u32 min_count;	/* in:  block for this many; 0 polls     */
	__u64 entries;		/* in:  user pointer to @count entries   */
	__s32 timeout_ms;	/* in:  negative waits without limit     */
	__u32 reserved0;	/* in:  must be zero                     */
	__u64 inflight;		/* out: still queued or running          */
	__u64 reserved[1];	/* in:  must be zero                     */
};

#define CNUASGPU_HOST_IOC_CAPS   _IOWR(CNUASGPU_IOCTL_BASE, 32, struct cnuasgpu_host_caps)
#define CNUASGPU_HOST_IOC_ALLOC  _IOWR(CNUASGPU_IOCTL_BASE, 33, struct cnuasgpu_host_alloc)
#define CNUASGPU_HOST_IOC_SUBMIT _IOWR(CNUASGPU_IOCTL_BASE, 34, struct cnuasgpu_host_submit)
#define CNUASGPU_HOST_IOC_WAIT   _IOWR(CNUASGPU_IOCTL_BASE, 35, struct cnuasgpu_host_wait)

/* ------------------------------------------------------------------ *
 * Shared validators
 *
 * Free of any kernel dependency, exactly as cnuasgpu_export_check() is,
 * so the host-side ABI test exercises the code the driver runs instead
 * of a re-implementation that can drift. Each returns 0 or a negative
 * errno. None of them can check ownership or resource limits: those
 * need driver state and are enforced separately.
 * ------------------------------------------------------------------ */

static inline int
cnuasgpu_host_caps_check(const struct cnuasgpu_host_caps *r)
{
	if (r->abi_version != CNUASGPU_HOST_CAPS_ABI_VERSION)
		return -EINVAL;
	if (r->reserved[0] || r->reserved[1])
		return -EINVAL;
	return 0;
}

/*
 * @page_size is the allocation granularity and @devmem_size the arena
 * size; both are runtime values the caller cannot assume.
 */
static inline int
cnuasgpu_host_alloc_check(const struct cnuasgpu_host_alloc *r,
			  __u64 page_size, __u64 devmem_size)
{
	__u64 rounded;

	if (r->abi_version != CNUASGPU_HOST_ALLOC_ABI_VERSION)
		return -EINVAL;
	if (r->flags & ~(__u32)CNUASGPU_HOST_ALLOC_F_ALL)
		return -EINVAL;
	if (r->reserved[0] || r->reserved[1])
		return -EINVAL;
	if (r->size == 0)
		return -EINVAL;
	if (page_size == 0 || (page_size & (page_size - 1)) != 0)
		return -EINVAL;

	/* Reject a size whose page-aligned form wraps, before the wrapped
	 * value passes for a small request further down. */
	if (r->size > ~(__u64)0 - (page_size - 1))
		return -EOVERFLOW;
	rounded = (r->size + page_size - 1) & ~(page_size - 1);
	if (rounded > devmem_size)
		return -ENOMEM;
	return 0;
}

/*
 * A single operation, checked against the arena size. Bounds are
 * checked here for the device side of every opcode; the user side of a
 * H2D or D2H copy is the kernel's problem, not something a shared
 * header can decide.
 */
static inline int
cnuasgpu_host_op_check(const struct cnuasgpu_host_op *op, __u64 devmem_size)
{
	__u64 end;

	if (op->flags)
		return -EINVAL;

	switch (op->opcode) {
	case CNUASGPU_HOST_OP_BARRIER:
	case CNUASGPU_HOST_OP_NOP:
		/* No operands. Accepting a stray offset here would let a
		 * caller believe a barrier had been scoped to a range. */
		if (op->dev_offset || op->src || op->size)
			return -EINVAL;
		return 0;
	case CNUASGPU_HOST_OP_COPY_H2D:
	case CNUASGPU_HOST_OP_COPY_D2H:
	case CNUASGPU_HOST_OP_COPY_D2D:
	case CNUASGPU_HOST_OP_FILL:
		break;
	default:
		return -EINVAL;
	}

	if (op->size == 0)
		return -EINVAL;

	end = op->dev_offset + op->size;
	if (end < op->dev_offset)
		return -EOVERFLOW;
	if (end > devmem_size)
		return -ERANGE;

	if (op->opcode == CNUASGPU_HOST_OP_COPY_D2D) {
		__u64 src_end = op->src + op->size;

		if (src_end < op->src)
			return -EOVERFLOW;
		if (src_end > devmem_size)
			return -ERANGE;
		/* Overlap is refused rather than quietly turned into a
		 * memmove: the PCI driver copies through MMIO, where an
		 * overlapping copy is undefined, and a host node that
		 * accepted it would let code pass here and corrupt data
		 * against real hardware. */
		if (op->dev_offset < src_end && op->src < end)
			return -EINVAL;
	} else if (op->opcode == CNUASGPU_HOST_OP_FILL) {
		if (op->src & ~(__u64)0xff)
			return -EINVAL;
	} else if (op->src == 0) {
		/* H2D and D2H address host memory; a null source or
		 * destination is always a caller bug. */
		return -EFAULT;
	}

	return 0;
}

static inline int
cnuasgpu_host_submit_check(const struct cnuasgpu_host_submit *r,
			   __u32 batch_max)
{
	if (r->abi_version != CNUASGPU_HOST_ASYNC_ABI_VERSION)
		return -EINVAL;
	if (r->flags)
		return -EINVAL;
	if (r->reserved[0] || r->reserved[1])
		return -EINVAL;
	if (r->count == 0)
		return -EINVAL;
	if (batch_max && r->count > batch_max)
		return -E2BIG;
	if (r->ops == 0)
		return -EFAULT;
	return 0;
}

static inline int
cnuasgpu_host_wait_check(const struct cnuasgpu_host_wait *r)
{
	if (r->abi_version != CNUASGPU_HOST_ASYNC_ABI_VERSION)
		return -EINVAL;
	if (r->flags || r->reserved0 || r->reserved[0])
		return -EINVAL;
	if (r->count == 0)
		return -EINVAL;
	if (r->min_count > r->count)
		return -EINVAL;
	if (r->entries == 0)
		return -EFAULT;
	return 0;
}

#if defined(__KERNEL__) && !defined(CNUASGPU_HOST_UAPI_ONLY)

struct cnuasgpu_host_device;
struct cnuasgpu_host_fctx;

/*
 * One allocation.
 *
 * Reference counting mirrors the PCI driver's, for the same reasons:
 *
 *   ref == 1 while the owning descriptor holds the allocation, +1 per
 *   live dma-buf export and +1 per queued or running async operation
 *   that names it.
 *
 *   CNUASGPU_IOC_FREE refuses (-EBUSY) while exports exist, because an
 *   explicit free of an exported range is a consumer bug worth
 *   reporting. Closing the descriptor is not: the allocation is
 *   orphaned and reclaimed when the last reference goes away.
 */
struct cnuasgpu_host_alloc_node {
	struct list_head node;	/* hd->allocs   */
	struct list_head fnode;	/* fctx->allocs */
	struct kref ref;
	struct cnuasgpu_host_device *hd;
	u64 offset;
	u64 size;
	unsigned int export_count;
	bool pinned;
	/*
	 * A pinned allocation is linked here before its pages are
	 * populated, because populating sleeps and the node has to be
	 * findable by a racing free while that happens. Until this is set
	 * the range is not yet backed, so a dma-buf export of it is
	 * refused rather than publishing a page list with holes in it.
	 * An unpinned allocation is ready as soon as it exists.
	 */
	bool ready;
	bool owner_gone;
};

/*
 * One queued asynchronous operation.
 *
 * @mm is held with mmget() from submission until completion so that a
 * workqueue worker can borrow the submitter's address space to service
 * a H2D or D2H copy. Without it the worker has no user mapping at all
 * and every copy_from_user() would fail. Only copies take it.
 */
struct cnuasgpu_host_work {
	struct list_head node;
	struct cnuasgpu_host_fctx *fctx;
	struct cnuasgpu_host_alloc_node *dst_node;
	struct cnuasgpu_host_alloc_node *src_node;
	struct mm_struct *mm;
	u64 seq;
	u64 user_data;
	u64 dev_offset;
	u64 src;
	u64 size;
	u32 opcode;
};

struct cnuasgpu_host_fctx {
	struct cnuasgpu_host_device *hd;
	struct list_head allocs;

	/* Async state. wq is NULL when the feature is off. */
	struct workqueue_struct *wq;
	struct work_struct work;
	spinlock_t qlock;
	struct list_head pending;	/* struct cnuasgpu_host_work */
	struct cnuasgpu_host_completion *ring;
	unsigned int ring_head;
	unsigned int ring_count;
	unsigned int ring_size;
	unsigned int inflight;
	u64 next_seq;
	bool draining;
	wait_queue_head_t cq_wq;
	/* Serialises completion reaping so a peek, the copy out and the
	 * consume that follows cannot interleave with a second reaper. */
	struct mutex wait_lock;
};

struct cnuasgpu_host_device {
	int index;
	int minor;
	struct cdev cdev;
	struct device *dev;

	/*
	 * The arena. @pages is an array of arena_npages slots that are
	 * NULL until the page behind them is needed; see
	 * cnuasgpu_host_page(). Populated pages are retained until the
	 * device is torn down, which is what keeps every mapping,
	 * export and copy of a given offset looking at the same page.
	 */
	struct page **pages;
	u64 arena_size;
	unsigned long arena_npages;
	struct mutex page_lock;
	u64 resident_bytes;

	struct mutex alloc_lock;
	struct list_head allocs;
	u64 next_offset;
	u64 used_bytes;
	u64 pinned_bytes;
	u64 pinned_max_bytes;

	atomic_t export_count;
	atomic_t open_count;
};

#endif /* __KERNEL__ && !CNUASGPU_HOST_UAPI_ONLY */

#endif /* CNUASGPU_HOST_H */
