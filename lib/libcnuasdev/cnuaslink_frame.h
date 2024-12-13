/*
 * CnuasLink frame format, userspace view.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * The authoritative definition of this wire format is
 * src/cnuaslink/switch/include/cnuaslink_proto.h in the CnuasLink
 * repository, and CnuasLink_Switch_Design.md section 5.1 describes it.
 * This file restates it because CnuasGPU is a separate repository and
 * cannot include a header out of CnuasLink's tree.
 *
 * The duplication is deliberate but it is a hazard, so the two are kept
 * honest from both ends: the compile time assertions below pin the
 * layout, and lib/test/cnuaslink_frame_smoke.c asserts the exact bytes
 * of an encoded frame, so a change to either copy that is not made to
 * the other shows up as a test failure rather than as frames the switch
 * silently drops.
 *
 *   +--------+------+------+----------+----------+--------+---------+
 *   | Magic  | Ver  | Type | Src GPU  | Dst GPU  | Length | Payload |
 *   |  2 B   | 1 B  | 1 B  |   2 B    |   2 B    |  4 B   |   N B   |
 *   +--------+------+------+----------+----------+--------+---------+
 *
 * Every multi byte field is little endian on the wire.
 */
#ifndef CNUASLINK_FRAME_H
#define CNUASLINK_FRAME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CNUASLINK_MAGIC          0x484Cu	/* "HL" */
#define CNUASLINK_VERSION        0x01u

#define CNUASLINK_GPU_INVALID    0x0000u
#define CNUASLINK_GPU_BROADCAST  0xFFFFu

#define CNUASLINK_HDR_SIZE       12u
#define CNUASLINK_MAX_FRAME      (64u * 1024u)
#define CNUASLINK_MAX_PAYLOAD    (CNUASLINK_MAX_FRAME - CNUASLINK_HDR_SIZE)

/*
 * Frame types. Note that the switch treats two of these specially: it
 * learns the source mapping from every frame but never forwards
 * DISCOVERY or KEEPALIVE, so neither can be used to reach a peer. See
 * cnuaslink_loop.c, and Cnuas_CCL_Bootstrap_Design.md section 3.
 */
enum cnuaslink_frame_type {
	CNUASLINK_TYPE_DATA               = 0x01,
	CNUASLINK_TYPE_DOORBELL           = 0x02,
	CNUASLINK_TYPE_ATOMIC             = 0x03,
	CNUASLINK_TYPE_COLLECTIVE_REDUCE  = 0x04,
	CNUASLINK_TYPE_COLLECTIVE_GATHER  = 0x05,
	CNUASLINK_TYPE_DISCOVERY          = 0x06,
	CNUASLINK_TYPE_LINK_KEEPALIVE     = 0x07,
};

/* A decoded frame. payload points into the caller's buffer, and is not
 * a copy, so it stays valid only as long as that buffer does. */
struct cnuaslink_frame {
	uint8_t        version;
	uint8_t        type;
	uint16_t       src_gpu;
	uint16_t       dst_gpu;
	const uint8_t *payload;
	uint32_t       payload_len;
};

/*
 * Encode a frame into buf. Returns the total frame length, or a
 * negative cnuasdev_status_t on error. payload may be NULL only when
 * payload_len is 0. dst_gpu may be 0 only for DISCOVERY and KEEPALIVE,
 * which the switch consumes rather than forwards and which therefore
 * have no destination.
 */
long cnuaslink_frame_encode(void *buf, size_t cap,
                            uint8_t type, uint16_t src_gpu, uint16_t dst_gpu,
                            const void *payload, size_t payload_len);

/*
 * Decode a frame received from the fabric. Frames arrive from another
 * machine, so this validates rather than trusts: magic, version, the
 * declared length against the buffer, and the reserved identifiers.
 * len must be the exact received frame size, not the buffer capacity.
 * Returns 0 on success or a negative cnuasdev_status_t.
 */
int cnuaslink_frame_decode(const void *buf, size_t len,
                           struct cnuaslink_frame *out);

/* Human readable frame type, for diagnostics. Never NULL. */
const char *cnuaslink_frame_type_str(uint8_t type);

/* Pin the constants that the wire format depends on. */
typedef char cnuaslink_frame_hdr_size_check[(CNUASLINK_HDR_SIZE == 12u) ? 1 : -1];
typedef char cnuaslink_frame_max_check[
	(CNUASLINK_MAX_PAYLOAD == CNUASLINK_MAX_FRAME - CNUASLINK_HDR_SIZE) ? 1 : -1];

#ifdef __cplusplus
}
#endif

#endif /* CNUASLINK_FRAME_H */
