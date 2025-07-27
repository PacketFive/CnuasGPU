/*
 * libcnuasccl - internal definitions.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Not installed. The communicator is opaque to callers so that the
 * membership table can change shape without breaking them.
 */
#ifndef CNUASCCL_PRIV_H
#define CNUASCCL_PRIV_H

#include <stdint.h>

#include "cnuasccl.h"

/*
 * A communicator here spans the accelerators of a rack or two, not a
 * cluster. The cap exists so that a nonsense n_ranks is refused at the
 * door rather than turning into a huge allocation.
 */
#define CNUASCCL_MAX_RANKS 4096

struct cnuasccl_member {
	int      rank;
	uint16_t gpu_id;
};

struct cnuasccl_comm {
	int                     n_ranks;
	int                     rank;
	struct cnuasccl_member *members;	/* n_ranks entries, rank ordered */

	/*
	 * The bootstrap channel is retained for two things and nothing
	 * else: the membership allgather at init time, and the comm_id
	 * nonce allgather at init time. Every collective payload byte
	 * moves over the link transport below. The struct is copied
	 * rather than pointed at, since the caller's may be a local that
	 * has gone out of scope by the first collective; context stays
	 * the caller's to keep alive.
	 */
	struct cnuasccl_bootstrap boot;

	/*
	 * Payload transport. When NULL every collective returns
	 * NOT_SUPPORTED rather than reusing boot. See the comment on
	 * cnuasccl_comm_init_rank_ex.
	 */
	struct cnuasccl_link_transport transport;
	int                            has_transport;

	/* Nonce that peers stamp on every frame belonging to this
	 * communicator. Two communicators over the same fabric will hold
	 * two different comm_ids with high probability, so a frame from
	 * one cannot be misread by the other. */
	uint32_t comm_id;

	/*
	 * Sequence number of the next collective operation. Every rank
	 * bumps this in lock step, once per collective, and every
	 * outbound frame is stamped with the resulting value. A frame
	 * whose seq does not match what the receiver expected is
	 * refused with WRONG_SEQ, which is what turns two ranks calling
	 * different collectives into an error instead of silent
	 * corruption.
	 */
	uint32_t next_seq;

	/*
	 * Per source pending FIFOs. The underlying transport recv is any
	 * source with no ordering guarantees across sources: two peers
	 * that both send to us can interleave in any order at the
	 * mailbox. The collective schedules however expect the next
	 * frame from source X to be the next frame X sent. We restore
	 * that expectation here by demultiplexing frames into per source
	 * FIFOs before the collective layer looks at them, so ordering
	 * within a single (src, dst) pair is preserved and the receiver
	 * can decline frames from the wrong peer without having to buffer
	 * across the whole communicator.
	 */
	struct cnuasccl_pending **pending_head;	/* [n_ranks] arrays */
	struct cnuasccl_pending **pending_tail;
};

/* A single buffered frame in one of the per source FIFOs. Owns its
 * bytes; freed on pop or on comm destroy. */
struct cnuasccl_pending {
	struct cnuasccl_pending *next;
	uint16_t src_gpu;
	size_t   len;
	uint8_t *bytes;	/* envelope + payload */
};

/* Exposed to the test, which checks the wire layout byte by byte. Two
 * ranks may be separate processes built by separate compilers, so the
 * record is serialised rather than copied as a struct. */
void cnuasccl_record_encode(uint8_t *out, uint16_t gpu_id, uint32_t rank);
cnuasccl_status_t cnuasccl_record_decode(const uint8_t *in, uint16_t *out_gpu,
					 uint32_t *out_rank);

/* Envelope encode / decode, also exposed to the test so a golden byte
 * comparison can pin the wire layout the same way the CnuasLink frame
 * test pins the fabric header. */
long cnuasccl_envelope_encode(uint8_t *buf, size_t cap,
			      uint8_t coll_kind, uint32_t comm_id,
			      uint32_t seq, uint16_t src_rank,
			      uint16_t dst_rank, uint32_t chunk_index,
			      uint32_t chunk_count, uint32_t chunk_bytes,
			      uint64_t total_bytes,
			      const void *payload, size_t payload_len);

struct cnuasccl_envelope {
	uint8_t  version;
	uint8_t  coll_kind;
	uint32_t comm_id;
	uint32_t seq;
	uint16_t src_rank;
	uint16_t dst_rank;
	uint32_t chunk_index;
	uint32_t chunk_count;
	uint32_t chunk_bytes;
	uint64_t total_bytes;
	const uint8_t *payload;	/* points into the caller's buffer */
};

cnuasccl_status_t cnuasccl_envelope_decode(const void *buf, size_t len,
					   struct cnuasccl_envelope *out);

/*
 * Chunk size cap for the collective layer. Every frame carries the
 * envelope plus at most this many payload bytes, so a chunk plus
 * envelope always fits the fabric maximum, and there is room left over
 * for the CnuasLink frame header the transport wraps around it. The
 * cap is deliberately below the fabric maximum so a chunk sized here
 * does not depend on a transport that rounds to nice values.
 */
#define CNUASCCL_CHUNK_MAX_BYTES (60u * 1024u)

#endif
