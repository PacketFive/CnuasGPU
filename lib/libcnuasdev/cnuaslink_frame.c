/*
 * CnuasLink frame encode and decode.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * These are pure functions over byte buffers with no device and no
 * ioctl, which is deliberate: the fabric only runs inside a guest, so
 * anything that needed one could not be tested on a build machine.
 * Keeping the wire format separate from the transport means the part
 * most likely to be wrong is also the part that is always tested.
 *
 * Encoding and decoding are byte wise rather than a cast over a packed
 * struct. The receive buffer comes from an ioctl with no alignment
 * guarantee, and the format is defined as little endian regardless of
 * host byte order, so a cast would be wrong on both counts even where
 * it happens to work today.
 */
#include "cnuaslink_frame.h"
#include "cnuasdev.h"

#include <string.h>

static void put_le16(uint8_t *p, uint16_t v)
{
	p[0] = (uint8_t)(v & 0xFFu);
	p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_le32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v & 0xFFu);
	p[1] = (uint8_t)((v >> 8) & 0xFFu);
	p[2] = (uint8_t)((v >> 16) & 0xFFu);
	p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint16_t get_le16(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_le32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int type_is_known(uint8_t type)
{
	switch (type) {
	case CNUASLINK_TYPE_DATA:
	case CNUASLINK_TYPE_DOORBELL:
	case CNUASLINK_TYPE_ATOMIC:
	case CNUASLINK_TYPE_COLLECTIVE_REDUCE:
	case CNUASLINK_TYPE_COLLECTIVE_GATHER:
	case CNUASLINK_TYPE_DISCOVERY:
	case CNUASLINK_TYPE_LINK_KEEPALIVE:
		return 1;
	default:
		return 0;
	}
}

/*
 * DISCOVERY and KEEPALIVE are consumed by the switch to train the
 * forwarding table and are never forwarded, so they have no
 * destination and carry dst 0. Every other type must name one.
 */
static int type_is_unrouted(uint8_t type)
{
	return type == CNUASLINK_TYPE_DISCOVERY ||
	       type == CNUASLINK_TYPE_LINK_KEEPALIVE;
}

long cnuaslink_frame_encode(void *buf, size_t cap,
                            uint8_t type, uint16_t src_gpu, uint16_t dst_gpu,
                            const void *payload, size_t payload_len)
{
	uint8_t *p = (uint8_t *)buf;

	if (!buf)
		return CNUASDEV_ERR_INVAL;
	if (!payload && payload_len)
		return CNUASDEV_ERR_INVAL;
	if (!type_is_known(type))
		return CNUASDEV_ERR_INVAL;
	if (payload_len > CNUASLINK_MAX_PAYLOAD)
		return CNUASDEV_ERR_INVAL;

	/* A frame from an unnamed source cannot be replied to, and the
	 * switch will not learn a route back to it. */
	if (src_gpu == CNUASLINK_GPU_INVALID || src_gpu == CNUASLINK_GPU_BROADCAST)
		return CNUASDEV_ERR_INVAL;
	if (dst_gpu == CNUASLINK_GPU_INVALID && !type_is_unrouted(type))
		return CNUASDEV_ERR_INVAL;

	/* Written as a subtraction rather than cap < hdr + payload so it
	 * stays correct if payload_len is close to the size_t limit. */
	if (cap < CNUASLINK_HDR_SIZE ||
	    cap - CNUASLINK_HDR_SIZE < payload_len)
		return CNUASDEV_ERR_INVAL;

	put_le16(p + 0, (uint16_t)CNUASLINK_MAGIC);
	p[2] = (uint8_t)CNUASLINK_VERSION;
	p[3] = type;
	put_le16(p + 4, src_gpu);
	put_le16(p + 6, dst_gpu);
	put_le32(p + 8, (uint32_t)payload_len);
	if (payload_len)
		memcpy(p + CNUASLINK_HDR_SIZE, payload, payload_len);

	return (long)(CNUASLINK_HDR_SIZE + payload_len);
}

int cnuaslink_frame_decode(const void *buf, size_t len,
                           struct cnuaslink_frame *out)
{
	const uint8_t *p = (const uint8_t *)buf;
	uint32_t payload_len;

	if (!buf || !out)
		return CNUASDEV_ERR_INVAL;
	if (len < CNUASLINK_HDR_SIZE)
		return CNUASDEV_ERR_IO;

	if (get_le16(p + 0) != (uint16_t)CNUASLINK_MAGIC)
		return CNUASDEV_ERR_IO;
	if (p[2] != (uint8_t)CNUASLINK_VERSION)
		return CNUASDEV_ERR_UNSUPPORTED;
	if (!type_is_known(p[3]))
		return CNUASDEV_ERR_UNSUPPORTED;

	payload_len = get_le32(p + 8);
	if (payload_len > CNUASLINK_MAX_PAYLOAD)
		return CNUASDEV_ERR_IO;
	/*
	 * Exact rather than "at least", matching cnuaslink_loop.c, which
	 * drops any frame where length plus the header is not the frame
	 * size. Accepting trailing bytes here would let a frame decode
	 * locally that the switch would silently discard, which is the
	 * worst of both. len is the byte count the receive path reported,
	 * so a caller with a larger buffer passes the count, not the
	 * capacity.
	 */
	if (len - CNUASLINK_HDR_SIZE != payload_len)
		return CNUASDEV_ERR_IO;

	out->version     = p[2];
	out->type        = p[3];
	out->src_gpu     = get_le16(p + 4);
	out->dst_gpu     = get_le16(p + 6);
	out->payload_len = payload_len;
	out->payload     = payload_len ? p + CNUASLINK_HDR_SIZE : NULL;

	if (out->src_gpu == CNUASLINK_GPU_INVALID ||
	    out->src_gpu == CNUASLINK_GPU_BROADCAST)
		return CNUASDEV_ERR_IO;
	if (out->dst_gpu == CNUASLINK_GPU_INVALID && !type_is_unrouted(out->type))
		return CNUASDEV_ERR_IO;

	return CNUASDEV_OK;
}

const char *cnuaslink_frame_type_str(uint8_t type)
{
	switch (type) {
	case CNUASLINK_TYPE_DATA:              return "data";
	case CNUASLINK_TYPE_DOORBELL:          return "doorbell";
	case CNUASLINK_TYPE_ATOMIC:            return "atomic";
	case CNUASLINK_TYPE_COLLECTIVE_REDUCE: return "collective-reduce";
	case CNUASLINK_TYPE_COLLECTIVE_GATHER: return "collective-gather";
	case CNUASLINK_TYPE_DISCOVERY:         return "discovery";
	case CNUASLINK_TYPE_LINK_KEEPALIVE:    return "keepalive";
	default:                               return "unknown";
	}
}
