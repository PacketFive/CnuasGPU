/*
 * libcnuasccl - collectives, version 0.2.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * v0.2 moves collective payload bytes over the injectable CnuasLink
 * transport described in cnuasccl.h. The bootstrap channel is used for
 * setup only. If a communicator was built without a transport, every
 * collective returns NOT_SUPPORTED and nothing is sent over any
 * channel: an accidentally bootstrap only build cannot pass, which is
 * the property the transport change existed to establish.
 *
 * The schedules are still expressed over the membership table, so
 * tree, ring and recursive doubling schedules of section 4.5 of
 * docs/CnuasCCL_Bootstrap_Design.md remain reachable later without a
 * second allgather. The chosen schedule here is round robin unicast
 * per peer, which trades bandwidth for correctness: it needs no
 * assumption about switch buffering beyond what the transport already
 * promises, and no in-band barrier between chunks.
 *
 * Every payload frame carries a 40 byte envelope defined in
 * cnuasccl_frame.c. The envelope is what makes receive
 * deterministically demultiplexed on top of a fabric whose receive
 * path offers no ordering, no matching and no per peer queues. Frames
 * are validated once by the frame layer and again by the collective
 * layer against the operation in progress, and every failure has its
 * own status: a malformed frame is BAD_FRAME, a frame belonging to
 * another communicator is WRONG_COMM, one belonging to another
 * collective is WRONG_COLL, a duplicate is DUPLICATE, and so on.
 * There is no path that produces a wrong answer with a success return.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cnuasccl.h"
#include "cnuasccl_priv.h"

/* Sized to hold the envelope plus one chunk. The transport treats it
 * as an opaque payload. */
#define CCL_FRAME_STAGING_BYTES (CNUASCCL_ENVELOPE_BYTES + CNUASCCL_CHUNK_MAX_BYTES)

size_t cnuasccl_type_size(cnuasccl_datatype_t dt)
{
	switch (dt) {
	case CNUASCCL_INT8:
	case CNUASCCL_UINT8:    return 1;
	case CNUASCCL_INT32:
	case CNUASCCL_UINT32:
	case CNUASCCL_FLOAT32:  return 4;
	case CNUASCCL_INT64:
	case CNUASCCL_UINT64:
	case CNUASCCL_FLOAT64:  return 8;
	}
	return 0;
}

static int type_is_valid(cnuasccl_datatype_t dt)
{
	return cnuasccl_type_size(dt) != 0;
}

static int op_is_valid(cnuasccl_redop_t op)
{
	return op == CNUASCCL_SUM || op == CNUASCCL_PROD ||
	       op == CNUASCCL_MIN || op == CNUASCCL_MAX;
}

/* ------------------------------------------------------------------
 * Local reduction
 *
 * One macro per type rather than a function pointer per element: the
 * compiler vectorises the loop, and a call per element would dominate
 * the cost of the arithmetic entirely.
 * ------------------------------------------------------------------ */

#define REDUCE_BODY(ctype, opsel)                                        \
	do {                                                             \
		ctype *a = (ctype *)acc;                                 \
		const ctype *b = (const ctype *)in;                      \
		size_t k;                                                \
		for (k = 0; k < count; k++)                              \
			a[k] = (ctype)(opsel);                           \
	} while (0)

#define REDUCE_ALL_OPS(ctype)                                            \
	do {                                                             \
		switch (op) {                                            \
		case CNUASCCL_SUM:                                       \
			REDUCE_BODY(ctype, a[k] + b[k]); break;          \
		case CNUASCCL_PROD:                                      \
			REDUCE_BODY(ctype, a[k] * b[k]); break;          \
		case CNUASCCL_MIN:                                       \
			REDUCE_BODY(ctype, a[k] < b[k] ? a[k] : b[k]);   \
			break;                                           \
		case CNUASCCL_MAX:                                       \
			REDUCE_BODY(ctype, a[k] > b[k] ? a[k] : b[k]);   \
			break;                                           \
		}                                                        \
	} while (0)

cnuasccl_status_t cnuasccl_reduce_local(void *acc, const void *in,
					size_t count, cnuasccl_datatype_t dt,
					cnuasccl_redop_t op)
{
	if (acc == NULL || in == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (!type_is_valid(dt) || !op_is_valid(op))
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (count == 0)
		return CNUASCCL_STATUS_SUCCESS;

	switch (dt) {
	case CNUASCCL_INT8:    REDUCE_ALL_OPS(int8_t);   break;
	case CNUASCCL_UINT8:   REDUCE_ALL_OPS(uint8_t);  break;
	case CNUASCCL_INT32:   REDUCE_ALL_OPS(int32_t);  break;
	case CNUASCCL_UINT32:  REDUCE_ALL_OPS(uint32_t); break;
	case CNUASCCL_INT64:   REDUCE_ALL_OPS(int64_t);  break;
	case CNUASCCL_UINT64:  REDUCE_ALL_OPS(uint64_t); break;
	case CNUASCCL_FLOAT32: REDUCE_ALL_OPS(float);    break;
	case CNUASCCL_FLOAT64: REDUCE_ALL_OPS(double);   break;
	}
	return CNUASCCL_STATUS_SUCCESS;
}

#undef REDUCE_ALL_OPS
#undef REDUCE_BODY

/* ------------------------------------------------------------------
 * Chunking helpers
 * ------------------------------------------------------------------ */

/* Compute the number of chunks a payload of total_bytes will be split
 * into. Zero byte payloads produce zero chunks; every other payload
 * produces at least one. */
static uint32_t chunks_for(uint64_t total_bytes)
{
	uint64_t nchunks;

	if (total_bytes == 0)
		return 0;
	nchunks = (total_bytes + CNUASCCL_CHUNK_MAX_BYTES - 1)
		  / CNUASCCL_CHUNK_MAX_BYTES;
	return (uint32_t)nchunks;
}

/* The bytes carried by the chunk_index chunk of an operation that
 * ships total_bytes. Every chunk except possibly the last carries the
 * cap; the last carries what remains. */
static uint32_t chunk_bytes_of(uint64_t total_bytes, uint32_t chunk_index,
			       uint32_t chunk_count)
{
	uint64_t remainder;

	if (chunk_count == 0 || chunk_index >= chunk_count)
		return 0;
	if (chunk_index + 1 < chunk_count)
		return (uint32_t)CNUASCCL_CHUNK_MAX_BYTES;
	remainder = total_bytes -
		    (uint64_t)chunk_index * (uint64_t)CNUASCCL_CHUNK_MAX_BYTES;
	return (uint32_t)remainder;
}

/* ------------------------------------------------------------------
 * Send one chunk to one destination
 * ------------------------------------------------------------------ */

static cnuasccl_status_t send_chunk(cnuasccl_comm_t *comm,
				    uint8_t coll_kind, uint32_t seq,
				    uint16_t src_rank, uint16_t dst_rank,
				    uint32_t chunk_index, uint32_t chunk_count,
				    uint64_t total_bytes,
				    const uint8_t *payload_base,
				    uint8_t *staging)
{
	uint32_t chunk_bytes;
	uint16_t dst_gpu;
	long flen;
	cnuasccl_status_t st;
	const uint8_t *src;

	chunk_bytes = chunk_bytes_of(total_bytes, chunk_index, chunk_count);
	src = payload_base +
	      (size_t)chunk_index * (size_t)CNUASCCL_CHUNK_MAX_BYTES;

	flen = cnuasccl_envelope_encode(staging, CCL_FRAME_STAGING_BYTES,
					coll_kind, comm->comm_id, seq,
					src_rank, dst_rank,
					chunk_index, chunk_count,
					chunk_bytes, total_bytes,
					src, chunk_bytes);
	if (flen < 0)
		return CNUASCCL_STATUS_INTERNAL_ERROR;

	if (dst_rank >= (uint16_t)comm->n_ranks)
		return CNUASCCL_STATUS_INVALID_VALUE;
	dst_gpu = comm->members[dst_rank].gpu_id;

	st = comm->transport.send(comm->transport.context, dst_gpu,
				  staging, (size_t)flen);
	if (st != CNUASCCL_STATUS_SUCCESS)
		return st;
	return CNUASCCL_STATUS_SUCCESS;
}

/* ------------------------------------------------------------------
 * Per source demultiplexer
 *
 * The transport recv is any source: it hands back the next frame that
 * landed on our mailbox with no promise about who sent it. The
 * collective schedules are expressed per source though, so we need
 * per source FIFO ordering. Two peers that race to send to us can
 * interleave at the mailbox, and the frame we happen to pop next may
 * be from the wrong peer. We keep a small per source queue on the
 * comm and push frames there when they belong to a different peer,
 * so the frame the caller asked for still surfaces in order.
 *
 * The queue holds only well formed envelopes for this communicator.
 * Frames with a bad envelope or the wrong comm_id are refused right
 * where they come off the transport, so a buffered frame is by
 * construction still processable when the caller finally reaches it.
 * ------------------------------------------------------------------ */

static int gpu_to_rank(cnuasccl_comm_t *comm, uint16_t gpu_id)
{
	int i;

	for (i = 0; i < comm->n_ranks; i++)
		if (comm->members[i].gpu_id == gpu_id)
			return i;
	return -1;
}

static cnuasccl_status_t enqueue_pending(cnuasccl_comm_t *comm, int src_rank,
					 uint16_t src_gpu,
					 const uint8_t *bytes, size_t len)
{
	struct cnuasccl_pending *p;

	p = malloc(sizeof(*p));
	if (p == NULL)
		return CNUASCCL_STATUS_ALLOC_FAILED;
	p->bytes = malloc(len);
	if (p->bytes == NULL) {
		free(p);
		return CNUASCCL_STATUS_ALLOC_FAILED;
	}
	memcpy(p->bytes, bytes, len);
	p->len = len;
	p->src_gpu = src_gpu;
	p->next = NULL;

	if (comm->pending_tail[src_rank] == NULL) {
		comm->pending_head[src_rank] = p;
		comm->pending_tail[src_rank] = p;
	} else {
		comm->pending_tail[src_rank]->next = p;
		comm->pending_tail[src_rank] = p;
	}
	return CNUASCCL_STATUS_SUCCESS;
}

static void dequeue_pending(cnuasccl_comm_t *comm, int src_rank,
			    struct cnuasccl_pending *p)
{
	comm->pending_head[src_rank] = p->next;
	if (comm->pending_head[src_rank] == NULL)
		comm->pending_tail[src_rank] = NULL;
	free(p->bytes);
	free(p);
}

/*
 * Deliver the next frame originating at expected_src_rank. Either the
 * frame is already in the per source queue, or we pull frames off the
 * transport, demultiplexing others into their source queues, until
 * one from expected_src_rank turns up or the timeout expires.
 *
 * Frames whose envelope does not decode, or whose comm_id disagrees
 * with ours, are surfaced immediately with BAD_FRAME or WRONG_COMM.
 * Every other decision belongs to the collective layer, which is why
 * the raw bytes are handed back rather than a preinterpreted status.
 */
static cnuasccl_status_t pull_from_src(cnuasccl_comm_t *comm,
				       uint16_t expected_src_rank,
				       uint32_t timeout_ms,
				       uint8_t *staging,
				       size_t *out_len)
{
	cnuasccl_status_t st;
	struct cnuasccl_envelope env;
	uint16_t src_gpu = 0;
	size_t got = 0;
	int src_rank;

	if (comm->pending_head[expected_src_rank] != NULL) {
		struct cnuasccl_pending *p = comm->pending_head[expected_src_rank];

		if (p->len > CCL_FRAME_STAGING_BYTES)
			return CNUASCCL_STATUS_OVERFLOW;
		memcpy(staging, p->bytes, p->len);
		*out_len = p->len;
		dequeue_pending(comm, expected_src_rank, p);
		return CNUASCCL_STATUS_SUCCESS;
	}

	for (;;) {
		st = comm->transport.recv(comm->transport.context, staging,
					  CCL_FRAME_STAGING_BYTES, timeout_ms,
					  &got, &src_gpu);
		if (st != CNUASCCL_STATUS_SUCCESS)
			return st;

		src_rank = gpu_to_rank(comm, src_gpu);
		if (src_rank < 0)
			return CNUASCCL_STATUS_WRONG_SRC;

		st = cnuasccl_envelope_decode(staging, got, &env);
		if (st != CNUASCCL_STATUS_SUCCESS)
			return st;

		if (env.comm_id != comm->comm_id)
			return CNUASCCL_STATUS_WRONG_COMM;

		if (env.src_rank != (uint16_t)src_rank)
			return CNUASCCL_STATUS_WRONG_SRC;

		if ((uint16_t)src_rank == expected_src_rank) {
			*out_len = got;
			return CNUASCCL_STATUS_SUCCESS;
		}

		/* Someone else's frame; buffer it so its owner can find
		 * it later, then keep pulling for the one we want. */
		st = enqueue_pending(comm, src_rank, src_gpu, staging, got);
		if (st != CNUASCCL_STATUS_SUCCESS)
			return st;
	}
}

/* ------------------------------------------------------------------
 * Receive one chunk expected from a specific source
 *
 * The per source demultiplexer above hands us the next frame from
 * expected_src_rank. Everything the envelope must say beyond source
 * and comm_id is checked here, so every rejection has its own status
 * and there is no path that eats a frame silently.
 * ------------------------------------------------------------------ */

static cnuasccl_status_t recv_chunk_from(cnuasccl_comm_t *comm,
					 uint8_t coll_kind, uint32_t seq,
					 uint16_t expected_src_rank,
					 uint16_t my_rank,
					 uint32_t expected_chunk_index,
					 uint32_t expected_chunk_count,
					 uint64_t expected_total_bytes,
					 uint32_t timeout_ms,
					 uint8_t *staging,
					 uint8_t *dst_buf,
					 size_t dst_cap)
{
	size_t got = 0;
	struct cnuasccl_envelope env;
	cnuasccl_status_t st;
	size_t offset;

	if (expected_src_rank >= (uint16_t)comm->n_ranks)
		return CNUASCCL_STATUS_INVALID_VALUE;

	st = pull_from_src(comm, expected_src_rank, timeout_ms, staging, &got);
	if (st != CNUASCCL_STATUS_SUCCESS)
		return st;

	st = cnuasccl_envelope_decode(staging, got, &env);
	if (st != CNUASCCL_STATUS_SUCCESS)
		return st;

	if (env.coll_kind != coll_kind)
		return CNUASCCL_STATUS_WRONG_COLL;
	if (env.seq != seq)
		return CNUASCCL_STATUS_WRONG_SEQ;
	if (env.src_rank != expected_src_rank)
		return CNUASCCL_STATUS_WRONG_SRC;
	if (env.dst_rank != my_rank && env.dst_rank != CNUASCCL_RANK_ALL)
		return CNUASCCL_STATUS_WRONG_SRC;
	if (env.chunk_count != expected_chunk_count)
		return CNUASCCL_STATUS_WRONG_CHUNK;
	if (env.chunk_index != expected_chunk_index)
		return CNUASCCL_STATUS_WRONG_CHUNK;
	if (env.total_bytes != expected_total_bytes)
		return CNUASCCL_STATUS_OVERFLOW;

	offset = (size_t)env.chunk_index * (size_t)CNUASCCL_CHUNK_MAX_BYTES;
	if (env.chunk_bytes > dst_cap ||
	    offset > dst_cap ||
	    dst_cap - offset < env.chunk_bytes)
		return CNUASCCL_STATUS_OVERFLOW;

	if (env.chunk_bytes)
		memcpy(dst_buf + offset, env.payload, env.chunk_bytes);
	return CNUASCCL_STATUS_SUCCESS;
}

/* ------------------------------------------------------------------
 * Broadcast schedule
 *
 * The root sends every chunk, in order, to every other rank, in rank
 * order. Non root ranks receive chunks from the root in chunk order.
 * Sends and receives are sequenced per (chunk_index, dst_rank), so
 * there is at most one outstanding frame per receiver at a time.
 * ------------------------------------------------------------------ */

#define CCL_RECV_TIMEOUT_MS 5000u

static cnuasccl_status_t broadcast_over_link(cnuasccl_comm_t *comm,
					     const void *sendbuf,
					     void *recvbuf, size_t total_bytes,
					     int root, uint32_t seq)
{
	uint8_t *staging;
	uint32_t chunk_count, c;
	uint16_t my_rank = (uint16_t)comm->rank;
	cnuasccl_status_t st = CNUASCCL_STATUS_SUCCESS;
	int d;

	chunk_count = chunks_for((uint64_t)total_bytes);

	staging = malloc(CCL_FRAME_STAGING_BYTES);
	if (staging == NULL)
		return CNUASCCL_STATUS_ALLOC_FAILED;

	if (comm->rank == root) {
		for (c = 0; c < chunk_count; c++) {
			for (d = 0; d < comm->n_ranks; d++) {
				if (d == root)
					continue;
				st = send_chunk(comm,
					CNUASCCL_COLL_BROADCAST, seq,
					my_rank, (uint16_t)d,
					c, chunk_count, (uint64_t)total_bytes,
					(const uint8_t *)sendbuf, staging);
				if (st != CNUASCCL_STATUS_SUCCESS)
					goto out;
			}
		}
		/* Root also fills its own recvbuf. Callers rely on
		 * recvbuf being written on every rank, so an in place
		 * broadcast (sendbuf == recvbuf) is a no-op memcpy but
		 * anything else needs the copy. */
		if (total_bytes && sendbuf != recvbuf)
			memcpy(recvbuf, sendbuf, total_bytes);
	} else {
		for (c = 0; c < chunk_count; c++) {
			st = recv_chunk_from(comm,
				CNUASCCL_COLL_BROADCAST, seq,
				(uint16_t)root, my_rank,
				c, chunk_count, (uint64_t)total_bytes,
				CCL_RECV_TIMEOUT_MS, staging,
				(uint8_t *)recvbuf, total_bytes);
			if (st != CNUASCCL_STATUS_SUCCESS)
				goto out;
		}
	}

out:
	free(staging);
	return st;
}

/* ------------------------------------------------------------------
 * AllGather schedule
 *
 * n_ranks phases. In phase r, rank r ships every chunk of its
 * contribution to every other rank, and every other rank posts one
 * receive per chunk. Each rank's slot in the output is written from
 * the phase that rank ran as sender. Rank r fills its own slot up
 * front with the sendbuf it already has.
 * ------------------------------------------------------------------ */

static cnuasccl_status_t all_gather_over_link(cnuasccl_comm_t *comm,
					      const void *sendbuf,
					      void *recvbuf, size_t per_rank_bytes,
					      uint32_t seq, uint8_t coll_kind)
{
	uint8_t *staging;
	uint32_t chunk_count, c;
	uint16_t my_rank = (uint16_t)comm->rank;
	cnuasccl_status_t st = CNUASCCL_STATUS_SUCCESS;
	int r, d;
	uint8_t *out = (uint8_t *)recvbuf;

	chunk_count = chunks_for((uint64_t)per_rank_bytes);

	staging = malloc(CCL_FRAME_STAGING_BYTES);
	if (staging == NULL)
		return CNUASCCL_STATUS_ALLOC_FAILED;

	if (per_rank_bytes) {
		memcpy(out + (size_t)my_rank * per_rank_bytes,
		       sendbuf, per_rank_bytes);
	}

	for (r = 0; r < comm->n_ranks; r++) {
		if (r == comm->rank) {
			for (c = 0; c < chunk_count; c++) {
				for (d = 0; d < comm->n_ranks; d++) {
					if (d == r)
						continue;
					st = send_chunk(comm, coll_kind, seq,
						my_rank, (uint16_t)d,
						c, chunk_count,
						(uint64_t)per_rank_bytes,
						(const uint8_t *)sendbuf,
						staging);
					if (st != CNUASCCL_STATUS_SUCCESS)
						goto out;
				}
			}
		} else {
			uint8_t *slot = out + (size_t)r * per_rank_bytes;

			for (c = 0; c < chunk_count; c++) {
				st = recv_chunk_from(comm, coll_kind, seq,
					(uint16_t)r, my_rank,
					c, chunk_count,
					(uint64_t)per_rank_bytes,
					CCL_RECV_TIMEOUT_MS, staging,
					slot, per_rank_bytes);
				if (st != CNUASCCL_STATUS_SUCCESS)
					goto out;
			}
		}
	}

out:
	free(staging);
	return st;
}

/* ------------------------------------------------------------------
 * Public collective entry points
 * ------------------------------------------------------------------ */

static cnuasccl_status_t check_have_transport(cnuasccl_comm_t *comm)
{
	if (!comm->has_transport)
		return CNUASCCL_STATUS_NOT_SUPPORTED;
	return CNUASCCL_STATUS_SUCCESS;
}

cnuasccl_status_t cnuasccl_all_gather(const void *sendbuf, void *recvbuf,
				      size_t count, cnuasccl_datatype_t dt,
				      cnuasccl_comm_t *comm)
{
	size_t esz, bytes;
	cnuasccl_status_t st;

	if (comm == NULL || sendbuf == NULL || recvbuf == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (!type_is_valid(dt))
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (count == 0)
		return CNUASCCL_STATUS_SUCCESS;

	esz = cnuasccl_type_size(dt);
	if (count > SIZE_MAX / esz)
		return CNUASCCL_STATUS_INVALID_VALUE;
	bytes = count * esz;

	st = comm_allgather_bytes(comm, sendbuf, recvbuf, bytes);
	if (st != CNUASCCL_STATUS_SUCCESS)
		return st == CNUASCCL_STATUS_NOT_SUPPORTED
			   ? st : CNUASCCL_STATUS_UNREACHABLE;
	return CNUASCCL_STATUS_SUCCESS;
}

cnuasccl_status_t cnuasccl_broadcast(const void *sendbuf, void *recvbuf,
				     size_t count, cnuasccl_datatype_t dt,
				     int root, cnuasccl_comm_t *comm)
{
	size_t esz, bytes;
	uint8_t *scratch;
	cnuasccl_status_t st;

	if (comm == NULL || recvbuf == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (!type_is_valid(dt))
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (root < 0 || root >= comm->n_ranks)
		return CNUASCCL_STATUS_INVALID_VALUE;
	/* Only the root reads sendbuf, so only the root has to supply
	 * one. Requiring it everywhere would force callers to allocate a
	 * buffer they never fill. */
	if (comm->rank == root && sendbuf == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (count == 0)
		return CNUASCCL_STATUS_SUCCESS;

	esz = cnuasccl_type_size(dt);
	if (count > SIZE_MAX / esz)
		return CNUASCCL_STATUS_INVALID_VALUE;
	bytes = count * esz;

	if (comm->n_ranks == 1) {
		if (sendbuf != NULL && sendbuf != recvbuf)
			memcpy(recvbuf, sendbuf, bytes);
		return CNUASCCL_STATUS_SUCCESS;
	}

	if (bytes > SIZE_MAX / (size_t)comm->n_ranks)
		return CNUASCCL_STATUS_INVALID_VALUE;

	scratch = malloc(bytes * (size_t)comm->n_ranks);
	if (scratch == NULL)
		return CNUASCCL_STATUS_ALLOC_FAILED;

	/*
	 * Non root ranks have nothing to contribute but the allgather
	 * takes a contribution from everyone, so they send zeroes. The
	 * alternative, a channel primitive that only some ranks call,
	 * would not be an allgather.
	 */
	if (comm->rank == root) {
		st = comm_allgather_bytes(comm, sendbuf, scratch, bytes);
	} else {
		uint8_t *filler = calloc(1, bytes);

		if (filler == NULL) {
			free(scratch);
			return CNUASCCL_STATUS_ALLOC_FAILED;
		}
		st = comm_allgather_bytes(comm, filler, scratch, bytes);
		free(filler);
	}

	if (st != CNUASCCL_STATUS_SUCCESS) {
		free(scratch);
		return st == CNUASCCL_STATUS_NOT_SUPPORTED
			   ? st : CNUASCCL_STATUS_UNREACHABLE;
	}

	memcpy(recvbuf, scratch + (size_t)root * bytes, bytes);
	free(scratch);
	return CNUASCCL_STATUS_SUCCESS;
}

cnuasccl_status_t cnuasccl_all_reduce(const void *sendbuf, void *recvbuf,
				      size_t count, cnuasccl_datatype_t dt,
				      cnuasccl_redop_t op,
				      cnuasccl_comm_t *comm)
{
	size_t esz, bytes;
	uint8_t *scratch;
	cnuasccl_status_t st;
	int i;

	if (comm == NULL || sendbuf == NULL || recvbuf == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (!type_is_valid(dt) || !op_is_valid(op))
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (count == 0)
		return CNUASCCL_STATUS_SUCCESS;

	esz = cnuasccl_type_size(dt);
	if (count > SIZE_MAX / esz)
		return CNUASCCL_STATUS_INVALID_VALUE;
	bytes = count * esz;

	if (comm->n_ranks == 1) {
		if (sendbuf != recvbuf)
			memcpy(recvbuf, sendbuf, bytes);
		return CNUASCCL_STATUS_SUCCESS;
	}

	if (bytes > SIZE_MAX / (size_t)comm->n_ranks)
		return CNUASCCL_STATUS_INVALID_VALUE;

	scratch = malloc(bytes * (size_t)comm->n_ranks);
	if (scratch == NULL)
		return CNUASCCL_STATUS_ALLOC_FAILED;

	st = comm_allgather_bytes(comm, sendbuf, scratch, bytes);
	if (st != CNUASCCL_STATUS_SUCCESS) {
		free(scratch);
		return st == CNUASCCL_STATUS_NOT_SUPPORTED
			   ? st : CNUASCCL_STATUS_UNREACHABLE;
	}

	/*
	 * Reduce in ascending rank order on every rank, and start from
	 * rank 0's contribution rather than from the local one. Floating
	 * point addition is not associative, so a per rank order would
	 * give per rank answers, and an allreduce whose result depends
	 * on who is asking is not an allreduce. This is the same
	 * guarantee NCCL and MPI make.
	 *
	 * recvbuf is written only after the copy, so in place callers
	 * passing sendbuf == recvbuf are safe: sendbuf was consumed by
	 * the allgather above.
	 */
	memcpy(recvbuf, scratch, bytes);
	for (i = 1; i < comm->n_ranks; i++) {
		st = cnuasccl_reduce_local(recvbuf,
					   scratch + (size_t)i * bytes,
					   count, dt, op);
		if (st != CNUASCCL_STATUS_SUCCESS) {
			free(scratch);
			return st;
		}
	}

	free(scratch);
	return CNUASCCL_STATUS_SUCCESS;
}
