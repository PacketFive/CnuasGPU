/*
 * CnuasGPU - kernel driver header.
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef CNUASGPU_H
#define CNUASGPU_H

/*
 * CNUASGPU_UAPI_ONLY lets an in-kernel consumer take the ABI without
 * the PCI driver's private state. cnuasgpu_host.c is the case: it is
 * a second module that speaks the same character-device ABI over host
 * pages and has no pci_dev, no BAR and no struct cnuasgpu_device of
 * its own kind. Defining it drops the <linux/pci.h> include and the
 * driver-private structures at the bottom of this file; the ioctl
 * numbers, request structures and the shared validator stay.
 */
#ifdef __KERNEL__
#include <linux/errno.h>
#include <linux/ioctl.h>
#include <linux/types.h>
#ifndef CNUASGPU_UAPI_ONLY
#include <linux/atomic.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/kref.h>
#include <linux/list.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/rwsem.h>
#include <linux/wait.h>
#endif
#else
#include <linux/types.h>
#include <errno.h>
#include <sys/ioctl.h>
#endif

/*
 * PCI identity. Must match the emulated cnuasgpu device in QEMU.
 * EXPERIMENTAL IDs (QEMU 1af4:10f0-10ff range); replace with an assigned
 * 1b36 device ID before upstream submission or product shipment.
 */
#define CNUASGPU_VENDOR_ID    0x1AF4
#define CNUASGPU_DEVICE_ID    0x10F1

#define CNUASGPU_DRV_NAME     "cnuasgpu"
#define CNUASGPU_DRV_VERSION  "0.1.0"
#define CNUASGPU_MAX_DEVICES  8

#define CNUASGPU_REG_VENDOR_ID       0x000
#define CNUASGPU_REG_DEVICE_ID       0x004
#define CNUASGPU_REG_REVISION        0x008
#define CNUASGPU_REG_FW_VERSION      0x00C
#define CNUASGPU_REG_GPU_ID          0x010
#define CNUASGPU_REG_SM_COUNT        0x014
#define CNUASGPU_REG_LANES_PER_SM    0x018
#define CNUASGPU_REG_TENSOR_SIZE     0x01C
#define CNUASGPU_REG_DEVMEM_SIZE_LO  0x020
#define CNUASGPU_REG_DEVMEM_SIZE_HI  0x024
#define CNUASGPU_REG_IRQ_STATUS      0x100
#define CNUASGPU_REG_IRQ_MASK        0x104

/* CnuasLink ring registers (Phase 2). */
#define CNUASGPU_REG_LINK_STATUS         0x200
#define CNUASGPU_REG_LINK_TX_OFFSET_LO   0x204
#define CNUASGPU_REG_LINK_TX_OFFSET_HI   0x208
#define CNUASGPU_REG_LINK_TX_LEN         0x20C
#define CNUASGPU_REG_LINK_TX_DOORBELL    0x210
#define CNUASGPU_REG_LINK_RX_OFFSET_LO   0x214
#define CNUASGPU_REG_LINK_RX_OFFSET_HI   0x218
#define CNUASGPU_REG_LINK_RX_BUF_SIZE    0x21C
#define CNUASGPU_REG_LINK_RX_LEN         0x220
#define CNUASGPU_REG_LINK_RX_CONSUME     0x224

#define CNUASGPU_LINK_STATUS_UP        (1u << 0)
#define CNUASGPU_LINK_STATUS_RX_READY  (1u << 1)

#define CNUASGPU_IRQ_LINK_TX_DONE      (1u << 0)
#define CNUASGPU_IRQ_LINK_RX_AVAIL     (1u << 1)

#define CNUASGPU_LINK_MAX_FRAME        (64u * 1024u)

/*
 * The driver reserves the top of BAR1 for CnuasLink staging:
 *   [bar1_size - 128 KiB ... bar1_size - 64 KiB)  -> TX staging
 *   [bar1_size - 64  KiB ... bar1_size)           -> RX staging
 */
#define CNUASGPU_LINK_STAGING_BYTES    (128u * 1024u)
#define CNUASGPU_LINK_TX_STAGING_BYTES (64u * 1024u)
#define CNUASGPU_LINK_RX_STAGING_BYTES (64u * 1024u)

struct cnuasgpu_alloc {
	__u64 size;
	__u64 dev_offset;
};

struct cnuasgpu_memcpy {
	__u64 dev_offset;
	__u64 user_ptr;
	__u64 size;
	__u32 direction;
	__u32 reserved;
};

#define CNUASGPU_MEMCPY_H2D 0
#define CNUASGPU_MEMCPY_D2H 1
#define CNUASGPU_MEMCPY_D2D 2

struct cnuasgpu_info {
	__u32 gpu_id;
	__u32 sm_count;
	__u32 lanes_per_sm;
	__u32 tensor_size;
	__u64 devmem_size;
	__u64 devmem_used;
	__u32 fw_version;
	__u32 revision;
};

struct cnuasgpu_link_xfer {
	__u64 user_ptr;
	__u32 size;
	__u32 timeout_ms;   /* RECV only; 0 = nonblock, ~0 = forever */
};

struct cnuasgpu_link_status {
	__u32 link_up;
	__u32 rx_ready;
	__u64 reserved;
};

/*
 * Peer-memory export (CnuasGPU -> dma-buf).
 *
 * EXPORT_DMABUF hands back a dma-buf file descriptor covering a
 * page-aligned subrange of an allocation the calling file already
 * owns. The dma-buf is a *peer memory* export in the modern
 * (dma-buf) sense: it describes a window of the device's PCI BAR1,
 * not pinned host RAM. It is deliberately NOT the legacy
 * out-of-tree ib_register_peer_memory_client interface; importers
 * use the standard dma-buf API, and RDMA importers use
 * ibv_reg_dmabuf_mr() / ib_device_ops.reg_user_mr_dmabuf.
 *
 * The exported fd is independent of the /dev/cnuasgpuN fd it was
 * created from: closing the GPU fd leaves the export (and the
 * device-memory range behind it) valid until the last dma-buf
 * reference goes away.
 */
#define CNUASGPU_EXPORT_ABI_VERSION 1

/* Export a read-only window.
 *
 * mmap(PROT_WRITE) is refused (and VM_MAYWRITE cleared so a later
 * mprotect cannot re-acquire it), map_dma_buf in a writing direction
 * is refused, and begin_cpu_access in a writing direction is refused.
 *
 * That last one is how a CPU-access importer learns the window is
 * read-only: dma-buf has no read-only vmap, so an importer that
 * ignored begin_cpu_access could still write through the mapping.
 * cnuas_ib.ko probes with DMA_BIDIRECTIONAL, falls back to
 * DMA_FROM_DEVICE, and refuses write access flags on the resulting
 * MR. An importer that does neither is not constrained by this flag.
 */
#define CNUASGPU_EXPORT_F_RDONLY   (1u << 0)
/* Set O_CLOEXEC on the returned descriptor. */
#define CNUASGPU_EXPORT_F_CLOEXEC  (1u << 1)
#define CNUASGPU_EXPORT_F_ALL \
	(CNUASGPU_EXPORT_F_RDONLY | CNUASGPU_EXPORT_F_CLOEXEC)

struct cnuasgpu_export_dmabuf {
	__u32 abi_version;	/* in:  CNUASGPU_EXPORT_ABI_VERSION      */
	__u32 flags;		/* in:  CNUASGPU_EXPORT_F_*              */
	__u64 dev_offset;	/* in:  BAR1 offset, page aligned        */
	__u64 size;		/* in:  bytes, page aligned, non-zero    */
	__s32 fd;		/* out: dma-buf descriptor               */
	__u32 reserved0;	/* in:  must be zero                     */
	__u64 reserved[2];	/* in:  must be zero                     */
};

/*
 * Device capability report.
 *
 * struct cnuasgpu_info has no spare field and its size is baked
 * into CNUASGPU_IOC_INFO's ioctl number, so capabilities get their
 * own versioned ioctl rather than a silent struct extension. The
 * same information is available without an open fd through the
 * per-device sysfs attributes `peer_rdma` and `export_align`.
 */
#define CNUASGPU_CAPS_ABI_VERSION 1

/* dma-buf peer-memory export is compiled in and functional. */
#define CNUASGPU_CAP_PEER_RDMA_DMABUF (1u << 0)
/* CnuasLink GPU-to-GPU staging path is present. */
#define CNUASGPU_CAP_LINK             (1u << 1)

struct cnuasgpu_caps {
	__u32 abi_version;	/* in:  CNUASGPU_CAPS_ABI_VERSION
				 * out: version the driver answered with */
	__u32 caps;		/* out: CNUASGPU_CAP_*                   */
	__u64 export_align;	/* out: required export alignment, bytes */
	__u64 export_max;	/* out: largest exportable range, bytes  */
	__u64 reserved[2];	/* in:  must be zero                     */
};

#define CNUASGPU_IOCTL_BASE 'H'
#define CNUASGPU_IOC_INFO          _IOR(CNUASGPU_IOCTL_BASE, 0, struct cnuasgpu_info)
#define CNUASGPU_IOC_ALLOC         _IOWR(CNUASGPU_IOCTL_BASE, 1, struct cnuasgpu_alloc)
#define CNUASGPU_IOC_FREE          _IOW(CNUASGPU_IOCTL_BASE, 2, __u64)
#define CNUASGPU_IOC_MEMCPY        _IOW(CNUASGPU_IOCTL_BASE, 3, struct cnuasgpu_memcpy)
#define CNUASGPU_IOC_LINK_STATUS   _IOR(CNUASGPU_IOCTL_BASE, 4, struct cnuasgpu_link_status)
#define CNUASGPU_IOC_LINK_SEND     _IOW(CNUASGPU_IOCTL_BASE, 5, struct cnuasgpu_link_xfer)
#define CNUASGPU_IOC_LINK_RECV     _IOWR(CNUASGPU_IOCTL_BASE, 6, struct cnuasgpu_link_xfer)
#define CNUASGPU_IOC_EXPORT_DMABUF _IOWR(CNUASGPU_IOCTL_BASE, 7, struct cnuasgpu_export_dmabuf)
#define CNUASGPU_IOC_CAPS          _IOWR(CNUASGPU_IOCTL_BASE, 8, struct cnuasgpu_caps)

/*
 * Pure argument validation for CNUASGPU_IOC_EXPORT_DMABUF.
 *
 * Deliberately free of any kernel dependency so the host-side ABI
 * tests exercise the exact same code the driver runs, rather than a
 * re-implementation that can drift. @page_size and @bar1_size are
 * passed in because neither is a constant the caller can assume.
 *
 * Returns 0 when the request is well formed, else a negative errno.
 * Ownership of the range (does the caller actually hold an
 * allocation covering it?) is deliberately NOT checked here: that
 * needs driver state.
 */
static inline int
cnuasgpu_export_check(const struct cnuasgpu_export_dmabuf *r,
		      __u64 page_size, __u64 bar1_size)
{
	__u64 end;

	if (r->abi_version != CNUASGPU_EXPORT_ABI_VERSION)
		return -EINVAL;
	if (r->flags & ~(__u32)CNUASGPU_EXPORT_F_ALL)
		return -EINVAL;
	if (r->reserved0 || r->reserved[0] || r->reserved[1])
		return -EINVAL;
	if (r->size == 0)
		return -EINVAL;
	if (page_size == 0 || (page_size & (page_size - 1)) != 0)
		return -EINVAL;
	if (r->dev_offset & (page_size - 1))
		return -EINVAL;
	if (r->size & (page_size - 1))
		return -EINVAL;

	/* Reject the wrap before it can be laundered into a
	 * plausible-looking in-range end offset. */
	end = r->dev_offset + r->size;
	if (end < r->dev_offset)
		return -EOVERFLOW;
	if (end > bar1_size)
		return -ERANGE;

	return 0;
}

#if defined(__KERNEL__) && !defined(CNUASGPU_UAPI_ONLY)

/*
 * One device-memory allocation.
 *
 * Reference counting (peer-memory export, Phase P1):
 *
 *   ref == 1 while the owning struct cnuasgpu_fctx still holds the
 *   allocation, +1 for every live dma-buf export of any subrange.
 *
 *   CNUASGPU_IOC_FREE refuses (-EBUSY) while exports exist, because
 *   an explicit free of an actively-exported range is a consumer
 *   bug worth reporting. Closing the /dev/cnuasgpuN fd is not: the
 *   allocation is simply orphaned (owner_gone = true, unlinked from
 *   fctx->allocs) and reclaimed when the last export goes away.
 */
struct cnuasgpu_alloc_node {
	struct list_head node;
	struct list_head fnode;
	struct kref ref;
	struct cnuasgpu_device *hd;
	u64 offset;
	u64 size;
	unsigned int export_count;
	bool owner_gone;
};

struct cnuasgpu_fctx {
	struct cnuasgpu_device *hd;
	struct list_head allocs;
};

struct cnuasgpu_device {
	struct pci_dev *pdev;
	void __iomem *bar0;
	void __iomem *bar1;
	resource_size_t bar1_phys;
	u64 bar1_size;

	int minor;
	struct cdev cdev;
	struct device *dev;

	int irq;

	struct mutex alloc_lock;
	struct list_head allocs;
	u64 next_offset;
	u64 used_bytes;

	/* CnuasLink */
	struct mutex link_tx_lock;
	struct mutex link_rx_lock;
	wait_queue_head_t link_tx_wq;
	wait_queue_head_t link_rx_wq;
	atomic_t link_tx_done;
	atomic_t link_rx_avail;
	u64 link_tx_staging_off;  /* offset in BAR1 */
	u64 link_rx_staging_off;

	/*
	 * Device lifetime (peer-memory export, Phase P1).
	 *
	 * hd is refcounted rather than devm-allocated because a
	 * dma-buf export can outlive both the file that created it
	 * and the PCI bind. Each live export holds one reference;
	 * cnuasgpu_remove() drops the driver's. BAR1 stays iomapped
	 * (and its PCI regions stay claimed) until the last
	 * reference goes away, so an already-established iomem
	 * mapping can never dangle into freed page tables or a
	 * BAR reclaimed by another driver.
	 *
	 * removed_sem/removed gate every new dma-buf operation:
	 * once the PCI device is gone, vmap/mmap/attach/CPU-access
	 * all fail with -ENODEV instead of touching dead MMIO.
	 */
	struct kref ref;
	struct rw_semaphore removed_sem;
	bool removed;
	bool regions_held;
	atomic_t export_count;
};

#endif

#endif
