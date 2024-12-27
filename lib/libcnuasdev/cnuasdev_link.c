/*
 * libcnuasdev - CnuasLink transport over the LINK ioctls.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Kept apart from cnuasdev.c because the two have different testing
 * stories: the memory paths are exercised by the driver test on a live
 * device, whereas the frame format underneath this file is pure and is
 * tested on the build host. Mixing them would drag the fabric into
 * every unrelated build.
 */
#include "cnuasdev.h"
#include "cnuasdev_priv.h"
#include "cnuaslink_frame.h"
#include "../../driver/cnuasgpu.h"

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

/*
 * The link ioctls report conditions the generic mapping folds into
 * CNUASDEV_ERR_IO, and the difference matters to a collective: EAGAIN
 * means poll again, ETIMEDOUT means the peer is slow or gone, and
 * ENOTCONN means the switch is not there at all.
 */
static cnuasdev_status_t link_errno_to_status(int e)
{
	switch (e) {
	case EAGAIN:     return CNUASDEV_ERR_AGAIN;
	case ETIMEDOUT:  return CNUASDEV_ERR_TIMEDOUT;
	case EMSGSIZE:   return CNUASDEV_ERR_MSGSIZE;
	case ENOTCONN:   return CNUASDEV_ERR_NOTCONN;
	case EINTR:      return CNUASDEV_ERR_AGAIN;
	default:         return cnuasdev_errno_to_status(e);
	}
}

cnuasdev_status_t cnuasdev_link_id(cnuasdev_device_t *dev, uint16_t *out_gpu_id)
{
	struct cnuasdev_device_info info;
	cnuasdev_status_t s;

	if (!dev || !out_gpu_id)
		return CNUASDEV_ERR_INVAL;

	if (dev->gpu_id_cached) {
		*out_gpu_id = dev->gpu_id;
		return CNUASDEV_OK;
	}

	s = cnuasdev_query_info(dev, &info);
	if (s != CNUASDEV_OK)
		return s;

	/*
	 * The register is 32 bits but the wire field is 16, and the two
	 * reserved values cannot appear on the wire. Catching a bad id
	 * here rather than letting it be truncated into a valid looking
	 * one is the difference between a clear failure at open time and
	 * frames quietly going to the wrong rank.
	 */
	if (info.gpu_id == 0 || info.gpu_id >= CNUASLINK_GPU_BROADCAST)
		return CNUASDEV_ERR_UNSUPPORTED;

	dev->gpu_id = (uint16_t)info.gpu_id;
	dev->gpu_id_cached = 1;
	*out_gpu_id = dev->gpu_id;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_link_status(cnuasdev_device_t *dev,
                                       struct cnuasdev_link_state *out)
{
	struct cnuasgpu_link_status k;

	if (!dev || !out)
		return CNUASDEV_ERR_INVAL;

	memset(&k, 0, sizeof(k));
	if (ioctl(dev->fd, CNUASGPU_IOC_LINK_STATUS, &k) < 0)
		return link_errno_to_status(errno);

	out->link_up  = k.link_up;
	out->rx_ready = k.rx_ready;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_link_send_raw(cnuasdev_device_t *dev,
                                         const void *frame, size_t len)
{
	struct cnuasgpu_link_xfer x;

	if (!dev || !frame)
		return CNUASDEV_ERR_INVAL;
	if (len < CNUASLINK_HDR_SIZE)
		return CNUASDEV_ERR_INVAL;
	if (len > CNUASLINK_MAX_FRAME)
		return CNUASDEV_ERR_MSGSIZE;

	memset(&x, 0, sizeof(x));
	x.user_ptr   = (uint64_t)(uintptr_t)frame;
	x.size       = (uint32_t)len;
	x.timeout_ms = 0;

	if (ioctl(dev->fd, CNUASGPU_IOC_LINK_SEND, &x) < 0)
		return link_errno_to_status(errno);
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_link_recv_raw(cnuasdev_device_t *dev,
                                         void *buf, size_t cap,
                                         uint32_t timeout_ms,
                                         size_t *out_len)
{
	struct cnuasgpu_link_xfer x;

	if (!dev || !buf || !out_len)
		return CNUASDEV_ERR_INVAL;
	if (cap == 0)
		return CNUASDEV_ERR_INVAL;
	/* The ioctl size field is 32 bit and the driver rejects anything
	 * over the staging area, so clamp rather than truncate. */
	if (cap > CNUASLINK_MAX_FRAME)
		cap = CNUASLINK_MAX_FRAME;

	memset(&x, 0, sizeof(x));
	x.user_ptr   = (uint64_t)(uintptr_t)buf;
	x.size       = (uint32_t)cap;
	x.timeout_ms = timeout_ms;

	if (ioctl(dev->fd, CNUASGPU_IOC_LINK_RECV, &x) < 0)
		return link_errno_to_status(errno);

	/* The driver writes the actual length back into size. Guard the
	 * write back anyway: trusting it would hand the caller a length
	 * past the end of their own buffer. */
	if (x.size == 0 || x.size > cap)
		return CNUASDEV_ERR_IO;

	*out_len = x.size;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_link_send(cnuasdev_device_t *dev,
                                     uint8_t type, uint16_t dst_gpu,
                                     const void *payload, size_t payload_len)
{
	uint8_t stack_buf[512];
	uint8_t *frame = stack_buf;
	uint8_t *heap = NULL;
	uint16_t src_gpu = 0;
	cnuasdev_status_t s;
	long flen;

	if (!dev)
		return CNUASDEV_ERR_INVAL;

	s = cnuasdev_link_id(dev, &src_gpu);
	if (s != CNUASDEV_OK)
		return s;

	if (payload_len > CNUASLINK_MAX_PAYLOAD)
		return CNUASDEV_ERR_MSGSIZE;

	/* Small frames, which is every control frame a bootstrap sends,
	 * avoid the allocator entirely. */
	if (payload_len + CNUASLINK_HDR_SIZE > sizeof(stack_buf)) {
		heap = malloc(payload_len + CNUASLINK_HDR_SIZE);
		if (!heap)
			return CNUASDEV_ERR_NOMEM;
		frame = heap;
	}

	flen = cnuaslink_frame_encode(frame, payload_len + CNUASLINK_HDR_SIZE,
	                              type, src_gpu, dst_gpu,
	                              payload, payload_len);
	if (flen < 0) {
		free(heap);
		return (cnuasdev_status_t)flen;
	}

	s = cnuasdev_link_send_raw(dev, frame, (size_t)flen);
	free(heap);
	return s;
}

cnuasdev_status_t cnuasdev_link_recv(cnuasdev_device_t *dev,
                                     void *buf, size_t cap,
                                     uint32_t timeout_ms,
                                     struct cnuaslink_frame *out)
{
	size_t len = 0;
	cnuasdev_status_t s;
	int rc;

	if (!out)
		return CNUASDEV_ERR_INVAL;

	s = cnuasdev_link_recv_raw(dev, buf, cap, timeout_ms, &len);
	if (s != CNUASDEV_OK)
		return s;

	rc = cnuaslink_frame_decode(buf, len, out);
	if (rc != CNUASDEV_OK)
		return (cnuasdev_status_t)rc;
	return CNUASDEV_OK;
}
