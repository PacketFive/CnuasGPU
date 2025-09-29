/*
 * libcnuasdev - low-level userspace shim over /dev/cnuasgpuN.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * This is the thin ioctl wrapper layer. Upper layers (libcnuasrt and
 * friends) build on top of this. Mirrors the role of NVIDIA's
 * libnvidia-ml / kernel UAPI shim, not CUDA's runtime.
 */
#ifndef CNUASDEV_H
#define CNUASDEV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CNUASDEV_VERSION_MAJOR 0
#define CNUASDEV_VERSION_MINOR 1
#define CNUASDEV_VERSION_PATCH 0

typedef enum {
	CNUASDEV_OK              =  0,
	CNUASDEV_ERR_INVAL       = -1,
	CNUASDEV_ERR_NODEV       = -2,
	CNUASDEV_ERR_IO          = -3,
	CNUASDEV_ERR_NOMEM       = -4,
	CNUASDEV_ERR_PERM        = -5,
	CNUASDEV_ERR_UNSUPPORTED = -6,
	/*
	 * Added for the CnuasLink transport. These are conditions the
	 * memory ioctls never produce but the fabric routinely does, and
	 * a caller has to tell them apart: a timeout on a barrier means
	 * retry, a message too large means the buffer was wrong, and the
	 * link being down means the switch is not running.
	 */
	CNUASDEV_ERR_AGAIN       = -7,
	CNUASDEV_ERR_TIMEDOUT    = -8,
	CNUASDEV_ERR_MSGSIZE     = -9,
	CNUASDEV_ERR_NOTCONN     = -10,
	/*
	 * Added for the host character-device backend. A pinned
	 * allocation refused by the configured ceiling is not the same
	 * condition as a machine out of memory, and a caller has to be
	 * able to tell them apart to decide whether retrying smaller is
	 * worth anything. Appended rather than inserted: the numeric
	 * values above are compiled into consumers.
	 */
	CNUASDEV_ERR_QUOTA       = -11,
	CNUASDEV_ERR_BUSY        = -12,
	CNUASDEV_ERR_CANCELED    = -13,
	CNUASDEV_ERR_FAULT       = -14,
	CNUASDEV_ERR_RANGE       = -15,
} cnuasdev_status_t;

typedef enum {
	CNUASDEV_MEMCPY_H2D = 0,
	CNUASDEV_MEMCPY_D2H = 1,
	CNUASDEV_MEMCPY_D2D = 2,
} cnuasdev_memcpy_kind_t;

struct cnuasdev_device_info {
	uint32_t gpu_id;
	uint32_t sm_count;
	uint32_t lanes_per_sm;
	uint32_t tensor_size;
	uint64_t devmem_size;
	uint64_t devmem_used;
	uint32_t fw_version;
	uint32_t revision;
};

typedef struct cnuasdev_device cnuasdev_device_t;

int          cnuasdev_get_device_count(void);
cnuasdev_status_t  cnuasdev_open(int index, cnuasdev_device_t **out);
void         cnuasdev_close(cnuasdev_device_t *dev);

cnuasdev_status_t  cnuasdev_query_info(cnuasdev_device_t *dev, struct cnuasdev_device_info *info);

cnuasdev_status_t  cnuasdev_alloc(cnuasdev_device_t *dev, size_t size, uint64_t *dev_offset);
cnuasdev_status_t  cnuasdev_free(cnuasdev_device_t *dev, uint64_t dev_offset);

cnuasdev_status_t  cnuasdev_memcpy(cnuasdev_device_t *dev,
                       uint64_t dev_offset,
                       void *host_ptr,
                       size_t size,
                       cnuasdev_memcpy_kind_t kind);

cnuasdev_status_t  cnuasdev_mmap(cnuasdev_device_t *dev,
                     uint64_t dev_offset,
                     size_t size,
                     void **out);
cnuasdev_status_t  cnuasdev_munmap(void *addr, size_t size);

/* ------------------------------------------------------------------ *
 * Backends
 *
 * Three device backends exist and all three are supported:
 *
 *   CNUASDEV_BACKEND_HOST_ARENA  in-process memory, no node, no kernel
 *                                module. The Soft-GPU form.
 *   CNUASDEV_BACKEND_PCI_CDEV    /dev/cnuasgpuN, served by cnuasgpu.ko
 *                                against the emulated PCI function.
 *   CNUASDEV_BACKEND_HOST_CDEV   /dev/cnuasgpu_hostN, served by
 *                                cnuasgpu_host.ko from host pages with
 *                                no PCI function.
 *
 * CNUAS_DEVICE_BACKEND selects one explicitly: `host`, `device` and
 * `hostdev` respectively. Unset, the search order is PCI node, then
 * host node, then the in-process arena, so a real emulated device is
 * never passed over in favour of a host node.
 * ------------------------------------------------------------------ */

typedef enum {
	CNUASDEV_BACKEND_HOST_ARENA = 0,
	CNUASDEV_BACKEND_PCI_CDEV   = 1,
	CNUASDEV_BACKEND_HOST_CDEV  = 2,
} cnuasdev_backend_t;

cnuasdev_backend_t cnuasdev_backend(const cnuasdev_device_t *dev);
const char        *cnuasdev_backend_name(cnuasdev_backend_t backend);

/* ------------------------------------------------------------------ *
 * Capabilities
 *
 * Every bit is a feature the backend behind this handle will actually
 * perform. A backend that does not implement a feature reports the bit
 * clear and refuses the call with CNUASDEV_ERR_UNSUPPORTED; there is
 * no silent substitution.
 * ------------------------------------------------------------------ */

/* mmap hands back the same memory the copy calls touch. */
#define CNUASDEV_CAP_ZEROCOPY (1u << 0)
/* cnuasdev_alloc_flags accepts CNUASDEV_ALLOC_F_PINNED. */
#define CNUASDEV_CAP_PINNED   (1u << 1)
/* cnuasdev_export_dmabuf works on pinned allocations. */
#define CNUASDEV_CAP_DMABUF   (1u << 2)
/* The cnuasdev_async_* family works. */
#define CNUASDEV_CAP_ASYNC    (1u << 3)

struct cnuasdev_caps {
	uint32_t caps;         /* CNUASDEV_CAP_*                       */
	uint32_t queue_depth;  /* operations outstanding, 0 if no async */
	uint32_t batch_max;    /* operations per submit, 0 if no async  */
	uint32_t reserved0;
	uint64_t devmem_size;
	uint64_t pinned_max;   /* ceiling on pinned bytes, 0 if none    */
	uint64_t pinned_used;
	uint64_t alloc_align;
};

cnuasdev_status_t  cnuasdev_query_caps(cnuasdev_device_t *dev,
                       struct cnuasdev_caps *out);

/*
 * Pinned allocation. The pages behind the range are committed now and
 * held for its lifetime, which is what a stable mapping or a dma-buf
 * importer needs; an ordinary allocation is populated when it is first
 * touched. Refused with CNUASDEV_ERR_QUOTA when the backend's
 * configured pinned ceiling would be exceeded, which is deliberately
 * distinct from CNUASDEV_ERR_NOMEM.
 */
#define CNUASDEV_ALLOC_F_PINNED (1u << 0)

cnuasdev_status_t  cnuasdev_alloc_flags(cnuasdev_device_t *dev, size_t size,
                       uint32_t flags, uint64_t *dev_offset);

/*
 * Export a page-aligned subrange as a dma-buf descriptor.
 *
 * This, not mmap, is the cross-process sharing mechanism: mmap is
 * zero-copy into one process, whereas the descriptor returned here can
 * be sent over a unix socket and imported by another process or by a
 * kernel subsystem. The descriptor is independent of @dev: closing the
 * device handle leaves it, and the memory behind it, valid until the
 * last reference to the descriptor goes away.
 */
#define CNUASDEV_EXPORT_F_RDONLY  (1u << 0)
#define CNUASDEV_EXPORT_F_CLOEXEC (1u << 1)

cnuasdev_status_t  cnuasdev_export_dmabuf(cnuasdev_device_t *dev,
                       uint64_t dev_offset, size_t size, uint32_t flags,
                       int *out_fd);

/* ------------------------------------------------------------------ *
 * Batched asynchronous operations
 *
 * Operations submitted on one handle execute in submission order, and
 * each produces exactly one completion carrying its sequence number,
 * the caller's cookie and a result. Submission stops at the first
 * operation it cannot take and reports how many it took, so a caller
 * that ignores *accepted loses work rather than having it silently
 * executed later.
 *
 * There is no synchronous fallback. A backend without
 * CNUASDEV_CAP_ASYNC refuses these calls with
 * CNUASDEV_ERR_UNSUPPORTED, and the caller uses cnuasdev_memcpy.
 * ------------------------------------------------------------------ */

typedef enum {
	CNUASDEV_OP_COPY_H2D = 1,  /* src is a host pointer            */
	CNUASDEV_OP_COPY_D2H = 2,  /* src is a host pointer            */
	CNUASDEV_OP_COPY_D2D = 3,  /* src is a device offset           */
	CNUASDEV_OP_FILL     = 4,  /* src is a byte value, 0..255      */
	CNUASDEV_OP_BARRIER  = 5,  /* completes after everything prior */
	CNUASDEV_OP_NOP      = 6,
} cnuasdev_op_kind_t;

struct cnuasdev_op {
	uint32_t opcode;      /* cnuasdev_op_kind_t                    */
	uint32_t flags;       /* must be zero                          */
	uint64_t dev_offset;  /* destination device offset             */
	uint64_t src;         /* see the opcode comments above         */
	uint64_t size;        /* bytes; zero for BARRIER and NOP       */
	uint64_t user_data;   /* echoed back in the completion         */
};

struct cnuasdev_completion {
	uint64_t seq;
	uint64_t user_data;
	int32_t  result;      /* 0, or a negative cnuasdev_status_t    */
	uint32_t opcode;
};

cnuasdev_status_t  cnuasdev_async_submit(cnuasdev_device_t *dev,
                       const struct cnuasdev_op *ops, size_t count,
                       size_t *accepted, uint64_t *first_seq);

/* Non-blocking reap. Returns CNUASDEV_OK with *count == 0 when nothing
 * is ready. */
cnuasdev_status_t  cnuasdev_async_poll(cnuasdev_device_t *dev,
                       struct cnuasdev_completion *out, size_t cap,
                       size_t *count);

/*
 * Reap, waiting for at least @min_count completions. timeout_ms below
 * zero waits without limit; zero returns CNUASDEV_ERR_AGAIN rather than
 * sleeping; a positive value returns CNUASDEV_ERR_TIMEDOUT on expiry.
 * On either of those the completions stay queued and are not lost.
 */
cnuasdev_status_t  cnuasdev_async_wait(cnuasdev_device_t *dev,
                       struct cnuasdev_completion *out, size_t cap,
                       size_t min_count, int timeout_ms, size_t *count);

/*
 * Submit a barrier and wait for it, discarding the completions it
 * drains. Returns the first failing result among them, so a caller that
 * only wants "did all my work succeed" does not have to reap by hand.
 */
cnuasdev_status_t  cnuasdev_synchronize(cnuasdev_device_t *dev,
                       int timeout_ms);

/* A descriptor that becomes readable when a completion is ready, for a
 * caller running its own event loop. Negative when the backend has no
 * such descriptor. */
int                cnuasdev_async_fd(cnuasdev_device_t *dev);

/* ------------------------------------------------------------------ *
 * CnuasLink transport
 *
 * A thin, synchronous wrapper over the three LINK ioctls. It is the
 * lowest layer that speaks frames rather than bytes, and it is what
 * CnuasCCL is expected to build on. See docs/CnuasCCL_Bootstrap_Design.md
 * for the fabric properties that constrain anything layered above it,
 * in particular that receive is not demultiplexed by peer: a frame from
 * any sender satisfies any waiting receive, so a caller expecting a
 * specific peer must check src_gpu itself and be prepared to handle a
 * frame it did not ask for.
 *
 * The frame layer (cnuaslink_frame.h) is separate and needs no device,
 * so encoding and decoding can be tested off target.
 * ------------------------------------------------------------------ */

struct cnuasdev_link_state {
	uint32_t link_up;   /* switch reachable */
	uint32_t rx_ready;  /* a frame is staged and ready to read */
};

/* Local fabric identifier, cached after the first call. This is the
 * gpu_id assigned out of band by scripts/vm-manager.sh, not something
 * this library chooses. */
cnuasdev_status_t  cnuasdev_link_id(cnuasdev_device_t *dev, uint16_t *out_gpu_id);

cnuasdev_status_t  cnuasdev_link_status(cnuasdev_device_t *dev,
                       struct cnuasdev_link_state *out);

/* Send an already encoded frame. len must be the whole frame. */
cnuasdev_status_t  cnuasdev_link_send_raw(cnuasdev_device_t *dev,
                       const void *frame, size_t len);

/*
 * Receive one frame into buf. timeout_ms of 0 polls and returns
 * CNUASDEV_ERR_AGAIN if nothing is staged; UINT32_MAX waits forever;
 * anything else returns CNUASDEV_ERR_TIMEDOUT on expiry. On success
 * *out_len is the frame size. A frame larger than cap yields
 * CNUASDEV_ERR_MSGSIZE and is dropped, so cap should be
 * CNUASLINK_MAX_FRAME unless the caller controls both ends.
 */
cnuasdev_status_t  cnuasdev_link_recv_raw(cnuasdev_device_t *dev,
                       void *buf, size_t cap, uint32_t timeout_ms,
                       size_t *out_len);

/*
 * Encode and send in one step, filling src_gpu from cnuasdev_link_id.
 * Note that the switch never forwards DISCOVERY or KEEPALIVE frames,
 * so sending one reaches no peer even though the call succeeds.
 */
cnuasdev_status_t  cnuasdev_link_send(cnuasdev_device_t *dev,
                       uint8_t type, uint16_t dst_gpu,
                       const void *payload, size_t payload_len);

/*
 * Receive and decode. buf must stay live while out is used, because
 * out->payload points into it rather than copying. A frame that fails
 * validation is consumed, not re-queued.
 */
struct cnuaslink_frame;
cnuasdev_status_t  cnuasdev_link_recv(cnuasdev_device_t *dev,
                       void *buf, size_t cap, uint32_t timeout_ms,
                       struct cnuaslink_frame *out);

const char  *cnuasdev_status_str(cnuasdev_status_t s);

#ifdef __cplusplus
}
#endif

#endif
