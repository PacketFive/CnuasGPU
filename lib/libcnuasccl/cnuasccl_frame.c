/*
 * libcnuasccl - collective payload envelope.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * The envelope is written into the payload of a CnuasLink data frame
 * and is what the receive path uses to demultiplex traffic. The fabric
 * header carries (src_gpu, dst_gpu, type) only, and receive is not
 * demultiplexed by peer, so a frame from any sender satisfies any
 * waiting receive. The envelope adds the fields the collective needs
 * to decide whether the frame in hand is the one it was expecting, and
 * every one of those fields is validated on decode.
 *
 * Encoding is byte wise little endian rather than a cast over a packed
 * struct: two ranks may be separate processes built by separate
 * compilers, and the receive buffer comes from a transport with no
 * alignment guarantee. A cast would be wrong on both counts even where
 * it happened to work.
 */
#include <string.h>

#include "cnuasccl.h"
#include "cnuasccl_priv.h"

static void put_u16(uint8_t *p, uint16_t v)
{
	p[0] = (uint8_t)(v & 0xFFu);
	p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v & 0xFFu);
	p[1] = (uint8_t)((v >> 8) & 0xFFu);
	p[2] = (uint8_t)((v >> 16) & 0xFFu);
	p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_u64(uint8_t *p, uint64_t v)
{
	put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
	put_u32(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFu));
}

static uint16_t get_u16(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_u32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t get_u64(const uint8_t *p)
{
	return (uint64_t)get_u32(p) | ((uint64_t)get_u32(p + 4) << 32);
}

static int coll_kind_is_valid(uint8_t k)
{
	return k == CNUASCCL_COLL_BROADCAST ||
	       k == CNUASCCL_COLL_ALL_REDUCE ||
	       k == CNUASCCL_COLL_ALL_GATHER;
}

long cnuasccl_envelope_encode(uint8_t *buf, size_t cap,
			      uint8_t coll_kind, uint32_t comm_id,
			      uint32_t seq, uint16_t src_rank,
			      uint16_t dst_rank, uint32_t chunk_index,
			      uint32_t chunk_count, uint32_t chunk_bytes,
			      uint64_t total_bytes,
			      const void *payload, size_t payload_len)
{
	if (buf == NULL)
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;
	if (payload == NULL && payload_len != 0)
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;
	if (!coll_kind_is_valid(coll_kind))
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;
	if (chunk_count == 0 && chunk_bytes != 0)
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;
	if (chunk_count != 0 && chunk_index >= chunk_count)
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;
	if (chunk_bytes != payload_len)
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;
	if (payload_len > CNUASCCL_CHUNK_MAX_BYTES)
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;

	/* cap must hold envelope plus payload. Written as a subtraction
	 * so it stays right when payload_len is near the size_t limit. */
	if (cap < CNUASCCL_ENVELOPE_BYTES ||
	    cap - CNUASCCL_ENVELOPE_BYTES < payload_len)
		return -(long)CNUASCCL_STATUS_INVALID_VALUE;

	put_u32(buf + 0, CNUASCCL_ENVELOPE_MAGIC);
	buf[4] = (uint8_t)CNUASCCL_ENVELOPE_VERSION;
	buf[5] = coll_kind;
	put_u16(buf + 6, 0u);
	put_u32(buf + 8, comm_id);
	put_u32(buf + 12, seq);
	put_u16(buf + 16, src_rank);
	put_u16(buf + 18, dst_rank);
	put_u32(buf + 20, chunk_index);
	put_u32(buf + 24, chunk_count);
	put_u32(buf + 28, chunk_bytes);
	put_u64(buf + 32, total_bytes);
	if (payload_len)
		memcpy(buf + CNUASCCL_ENVELOPE_BYTES, payload, payload_len);
	return (long)(CNUASCCL_ENVELOPE_BYTES + payload_len);
}

cnuasccl_status_t cnuasccl_envelope_decode(const void *buf, size_t len,
					   struct cnuasccl_envelope *out)
{
	const uint8_t *p = (const uint8_t *)buf;
	uint32_t chunk_bytes;

	if (buf == NULL || out == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (len < CNUASCCL_ENVELOPE_BYTES)
		return CNUASCCL_STATUS_BAD_FRAME;

	if (get_u32(p + 0) != CNUASCCL_ENVELOPE_MAGIC)
		return CNUASCCL_STATUS_BAD_FRAME;
	if (p[4] != (uint8_t)CNUASCCL_ENVELOPE_VERSION)
		return CNUASCCL_STATUS_BAD_FRAME;
	if (!coll_kind_is_valid(p[5]))
		return CNUASCCL_STATUS_BAD_FRAME;
	if (get_u16(p + 6) != 0u)
		return CNUASCCL_STATUS_BAD_FRAME;

	chunk_bytes = get_u32(p + 28);
	if (chunk_bytes > CNUASCCL_CHUNK_MAX_BYTES)
		return CNUASCCL_STATUS_BAD_FRAME;
	if (len - CNUASCCL_ENVELOPE_BYTES != chunk_bytes)
		return CNUASCCL_STATUS_BAD_FRAME;

	out->version     = p[4];
	out->coll_kind   = p[5];
	out->comm_id     = get_u32(p + 8);
	out->seq         = get_u32(p + 12);
	out->src_rank    = get_u16(p + 16);
	out->dst_rank    = get_u16(p + 18);
	out->chunk_index = get_u32(p + 20);
	out->chunk_count = get_u32(p + 24);
	out->chunk_bytes = chunk_bytes;
	out->total_bytes = get_u64(p + 32);
	out->payload     = chunk_bytes ? p + CNUASCCL_ENVELOPE_BYTES : NULL;

	/* chunk_index must fit inside chunk_count; a chunk_count of zero
	 * is only legal for a zero byte payload with chunk_index also
	 * zero. */
	if (out->chunk_count == 0) {
		if (out->chunk_index != 0 || out->chunk_bytes != 0 ||
		    out->total_bytes != 0)
			return CNUASCCL_STATUS_BAD_FRAME;
	} else if (out->chunk_index >= out->chunk_count) {
		return CNUASCCL_STATUS_BAD_FRAME;
	}

	return CNUASCCL_STATUS_SUCCESS;
}
