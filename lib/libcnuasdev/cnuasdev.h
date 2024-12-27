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
