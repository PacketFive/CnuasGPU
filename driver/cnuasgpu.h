/*
 * CnuasGPU - kernel driver header.
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#ifndef CNUASGPU_H
#define CNUASGPU_H

#ifdef __KERNEL__
#include <linux/atomic.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/list.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/types.h>
#include <linux/wait.h>
#else
#include <linux/types.h>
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

#define CNUASGPU_IOCTL_BASE 'H'
#define CNUASGPU_IOC_INFO          _IOR(CNUASGPU_IOCTL_BASE, 0, struct cnuasgpu_info)
#define CNUASGPU_IOC_ALLOC         _IOWR(CNUASGPU_IOCTL_BASE, 1, struct cnuasgpu_alloc)
#define CNUASGPU_IOC_FREE          _IOW(CNUASGPU_IOCTL_BASE, 2, __u64)
#define CNUASGPU_IOC_MEMCPY        _IOW(CNUASGPU_IOCTL_BASE, 3, struct cnuasgpu_memcpy)
#define CNUASGPU_IOC_LINK_STATUS   _IOR(CNUASGPU_IOCTL_BASE, 4, struct cnuasgpu_link_status)
#define CNUASGPU_IOC_LINK_SEND     _IOW(CNUASGPU_IOCTL_BASE, 5, struct cnuasgpu_link_xfer)
#define CNUASGPU_IOC_LINK_RECV     _IOWR(CNUASGPU_IOCTL_BASE, 6, struct cnuasgpu_link_xfer)

#ifdef __KERNEL__

struct cnuasgpu_alloc_node {
	struct list_head node;
	struct list_head fnode;
	u64 offset;
	u64 size;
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
};

#endif

#endif
