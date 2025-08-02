/*
 * libcnuasccl - bootstrap and membership table.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * See docs/CnuasCCL_Bootstrap_Design.md for why the bootstrap is a
 * caller supplied allgather rather than a rendezvous, and section 7 of
 * that document for the decisions this file implements.
 *
 * The rank record is serialised by hand rather than memcpy'd as a
 * struct. Two ranks can be separate processes built by separate
 * compilers, so relying on the host's idea of struct layout would work
 * right up until it did not.
 *
 * v0.2 makes two allgather calls during setup rather than one: the
 * first exchanges the membership record as before, the second
 * exchanges a per rank nonce that combines into the communicator's
 * comm_id. Both are control plane. No collective payload byte moves
 * over the bootstrap channel.
 */
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "cnuasccl.h"
#include "cnuasccl_priv.h"

/* The fabric identifier space, restated from cnuaslink_frame.h. This
 * library does not otherwise depend on the transport, and a duplicate
 * of two constants is a smaller cost than the dependency. */
#define CCL_GPU_INVALID   0x0000u
#define CCL_GPU_BROADCAST 0xFFFFu

const char *cnuasccl_status_str(cnuasccl_status_t s)
{
	switch (s) {
	case CNUASCCL_STATUS_SUCCESS:        return "success";
	case CNUASCCL_STATUS_INVALID_VALUE:  return "invalid value";
	case CNUASCCL_STATUS_ALLOC_FAILED:   return "allocation failed";
	case CNUASCCL_STATUS_BOOTSTRAP_FAIL: return "bootstrap allgather failed";
	case CNUASCCL_STATUS_DUPLICATE_RANK: return "duplicate rank";
	case CNUASCCL_STATUS_DUPLICATE_GPU:  return "duplicate gpu id";
	case CNUASCCL_STATUS_MISSING_RANK:   return "missing rank";
	case CNUASCCL_STATUS_UNREACHABLE:    return "peer unreachable";
	case CNUASCCL_STATUS_TIMEOUT:        return "timed out";
	case CNUASCCL_STATUS_INTERNAL_ERROR: return "internal error";
	case CNUASCCL_STATUS_NOT_SUPPORTED:  return "not supported";
	case CNUASCCL_STATUS_BAD_FRAME:      return "malformed collective frame";
	case CNUASCCL_STATUS_WRONG_COMM:     return "collective frame for a different communicator";
	case CNUASCCL_STATUS_WRONG_COLL:     return "collective frame of the wrong kind";
	case CNUASCCL_STATUS_WRONG_SEQ:      return "collective frame with the wrong sequence number";
	case CNUASCCL_STATUS_WRONG_SRC:      return "collective frame from an unexpected source";
	case CNUASCCL_STATUS_WRONG_CHUNK:    return "collective frame with a wrong chunk index or count";
	case CNUASCCL_STATUS_DUPLICATE:      return "duplicate collective frame";
	case CNUASCCL_STATUS_MISSING_CHUNK:  return "a collective chunk never arrived";
	case CNUASCCL_STATUS_OVERFLOW:       return "peer sent more bytes than declared";
	case CNUASCCL_STATUS_LINK_FAIL:      return "link transport failed";
	}
	return "unknown status";
}

/* ------------------------------------------------------------------
 * Record serialisation, little endian, matching the frame layer.
 * ------------------------------------------------------------------ */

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

static uint16_t get_u16(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_u32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/*
 * Layout, 16 bytes:
 *   0  magic    u32
 *   4  version  u16   major in the high byte, minor in the low
 *   6  gpu_id   u16
 *   8  rank     u32
 *  12  reserved u32   must be zero
 */
void cnuasccl_record_encode(uint8_t *out, uint16_t gpu_id, uint32_t rank)
{
	put_u32(out + 0, CNUASCCL_RECORD_MAGIC);
	put_u16(out + 4, (uint16_t)((CNUASCCL_VERSION_MAJOR << 8) |
				    CNUASCCL_VERSION_MINOR));
	put_u16(out + 6, gpu_id);
	put_u32(out + 8, rank);
	put_u32(out + 12, 0u);
}

cnuasccl_status_t cnuasccl_record_decode(const uint8_t *in, uint16_t *out_gpu,
					 uint32_t *out_rank)
{
	uint16_t version;

	if (get_u32(in + 0) != CNUASCCL_RECORD_MAGIC)
		return CNUASCCL_STATUS_BOOTSTRAP_FAIL;

	/*
	 * Major must match exactly. A peer built against a different
	 * major has a different idea of what the table means, and
	 * carrying on would produce a communicator whose membership is
	 * silently wrong rather than an error.
	 */
	version = get_u16(in + 4);
	if ((version >> 8) != CNUASCCL_VERSION_MAJOR)
		return CNUASCCL_STATUS_BOOTSTRAP_FAIL;

	if (get_u32(in + 12) != 0u)
		return CNUASCCL_STATUS_BOOTSTRAP_FAIL;

	*out_gpu  = get_u16(in + 6);
	*out_rank = get_u32(in + 8);
	return CNUASCCL_STATUS_SUCCESS;
}

/* ------------------------------------------------------------------
 * Communicator setup
 * ------------------------------------------------------------------ */

/* A per rank nonce, XORed at every rank to produce the comm_id. The
 * value each rank contributes is opaque; the only property that
 * matters is that peers built at the same time on different machines
 * do not agree on it by accident, so two overlapping communicators
 * end up with distinct comm_ids with high probability. */
static uint32_t local_nonce(int rank, uint16_t gpu_id)
{
	struct timespec ts;
	uint32_t v;

	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
		ts.tv_nsec = 0;

	v  = (uint32_t)ts.tv_nsec;
	v ^= (uint32_t)((uint64_t)ts.tv_sec << 12);
	v ^= (uint32_t)((uint32_t)rank + 1u) * 2654435761u;
	v ^= (uint32_t)gpu_id * 40503u;
	v ^= (uint32_t)getpid();
	/* Fold zero away: a zero comm_id would be indistinguishable from
	 * "uninitialised" in a diagnostic, and the XOR would be a no op
	 * from a rank that contributed zero. */
	if (v == 0u)
		v = 0x9E3779B9u ^ (uint32_t)rank ^ (uint32_t)gpu_id;
	return v;
}

cnuasccl_status_t cnuasccl_comm_init_rank_ex(cnuasccl_comm_t **out,
			const struct cnuasccl_bootstrap *boot,
			uint16_t gpu_id,
			const struct cnuasccl_link_transport *transport)
{
	uint8_t mine[CNUASCCL_RECORD_BYTES];
	uint8_t *gathered = NULL;
	uint32_t *nonces = NULL;
	uint32_t my_nonce, comm_id;
	cnuasccl_comm_t *comm = NULL;
	cnuasccl_status_t st;
	int i, j;

	if (out == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	*out = NULL;

	if (boot == NULL || boot->allgather == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (boot->n_ranks <= 0 || boot->n_ranks > CNUASCCL_MAX_RANKS)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (boot->rank < 0 || boot->rank >= boot->n_ranks)
		return CNUASCCL_STATUS_INVALID_VALUE;

	/* 0 and 0xFFFF are the invalid and broadcast identifiers; a rank
	 * claiming either would be unaddressable or would poison the
	 * switch forwarding table. */
	if (gpu_id == CCL_GPU_INVALID || gpu_id == CCL_GPU_BROADCAST)
		return CNUASCCL_STATUS_INVALID_VALUE;

	/* If a transport is offered, cross check the local gpu_id it will
	 * send from against what the caller declared. A mismatch here
	 * catches a common configuration bug at init time rather than as
	 * frames the switch silently discards. */
	if (transport != NULL) {
		uint16_t link_gpu = 0;

		if (transport->send == NULL || transport->recv == NULL ||
		    transport->local_gpu == NULL)
			return CNUASCCL_STATUS_INVALID_VALUE;

		st = transport->local_gpu(transport->context, &link_gpu);
		if (st != CNUASCCL_STATUS_SUCCESS)
			return st;
		if (link_gpu != gpu_id)
			return CNUASCCL_STATUS_INVALID_VALUE;
	}

	gathered = calloc((size_t)boot->n_ranks, CNUASCCL_RECORD_BYTES);
	if (gathered == NULL)
		return CNUASCCL_STATUS_ALLOC_FAILED;

	cnuasccl_record_encode(mine, gpu_id, (uint32_t)boot->rank);

	st = boot->allgather(mine, gathered, CNUASCCL_RECORD_BYTES,
			     boot->context);
	if (st != CNUASCCL_STATUS_SUCCESS) {
		free(gathered);
		return CNUASCCL_STATUS_BOOTSTRAP_FAIL;
	}

	comm = calloc(1, sizeof(*comm));
	if (comm == NULL) {
		free(gathered);
		return CNUASCCL_STATUS_ALLOC_FAILED;
	}

	comm->n_ranks = boot->n_ranks;
	comm->rank    = boot->rank;
	comm->boot    = *boot;
	comm->members = calloc((size_t)boot->n_ranks, sizeof(*comm->members));
	if (comm->members == NULL) {
		free(comm);
		free(gathered);
		return CNUASCCL_STATUS_ALLOC_FAILED;
	}

	/*
	 * Two per source FIFOs, one head and one tail per peer, are set
	 * to NULL until the first frame is enqueued. Allocated at the
	 * same time as members so a failed init frees them together.
	 */
	comm->pending_head = calloc((size_t)boot->n_ranks, sizeof(*comm->pending_head));
	comm->pending_tail = calloc((size_t)boot->n_ranks, sizeof(*comm->pending_tail));
	if (comm->pending_head == NULL || comm->pending_tail == NULL) {
		free(comm->pending_head);
		free(comm->pending_tail);
		free(comm->members);
		free(comm);
		free(gathered);
		return CNUASCCL_STATUS_ALLOC_FAILED;
	}

	/*
	 * The callback promises rank order, but a table built on that
	 * promise alone would corrupt silently when it is broken. Each
	 * record carries its own rank and it is checked against the slot
	 * it arrived in.
	 */
	for (i = 0; i < boot->n_ranks; i++) {
		uint16_t g;
		uint32_t r;

		st = cnuasccl_record_decode(gathered + (size_t)i * CNUASCCL_RECORD_BYTES,
					    &g, &r);
		if (st != CNUASCCL_STATUS_SUCCESS)
			goto fail;

		if (r != (uint32_t)i) {
			st = CNUASCCL_STATUS_DUPLICATE_RANK;
			goto fail;
		}
		if (g == CCL_GPU_INVALID || g == CCL_GPU_BROADCAST) {
			st = CNUASCCL_STATUS_INVALID_VALUE;
			goto fail;
		}

		comm->members[i].rank   = i;
		comm->members[i].gpu_id = g;
	}

	/*
	 * Two ranks on one accelerator would make rank_of ambiguous and
	 * every point to point send race. O(n^2) is fine: n is tens.
	 */
	for (i = 0; i < boot->n_ranks; i++) {
		for (j = i + 1; j < boot->n_ranks; j++) {
			if (comm->members[i].gpu_id == comm->members[j].gpu_id) {
				st = CNUASCCL_STATUS_DUPLICATE_GPU;
				goto fail;
			}
		}
	}

	/* The local record must agree with what was passed in, which
	 * catches a callback that returns another rank's contribution in
	 * this rank's slot. */
	if (comm->members[boot->rank].gpu_id != gpu_id) {
		st = CNUASCCL_STATUS_MISSING_RANK;
		goto fail;
	}

	free(gathered);
	gathered = NULL;

	/*
	 * Second allgather: distribute the per rank nonce. Every rank
	 * XORs the result into a single comm_id, so every rank ends up
	 * with the same identifier regardless of the input order. This
	 * is control plane, not payload: four bytes per rank.
	 */
	nonces = calloc((size_t)boot->n_ranks, sizeof(*nonces));
	if (nonces == NULL) {
		st = CNUASCCL_STATUS_ALLOC_FAILED;
		goto fail;
	}
	my_nonce = local_nonce(boot->rank, gpu_id);
	st = boot->allgather(&my_nonce, nonces, sizeof(my_nonce),
			     boot->context);
	if (st != CNUASCCL_STATUS_SUCCESS) {
		free(nonces);
		st = CNUASCCL_STATUS_BOOTSTRAP_FAIL;
		goto fail;
	}
	comm_id = 0;
	for (i = 0; i < boot->n_ranks; i++)
		comm_id ^= nonces[i];
	if (comm_id == 0u)
		comm_id = 0xA5A5A5A5u ^ my_nonce;
	free(nonces);
	comm->comm_id = comm_id;
	comm->next_seq = 0;

	if (transport != NULL) {
		comm->transport = *transport;
		comm->has_transport = 1;
	} else {
		comm->has_transport = 0;
	}

	*out = comm;
	return CNUASCCL_STATUS_SUCCESS;

fail:
	free(comm->members);
	free(comm);
	free(gathered);
	return st;
}

cnuasccl_status_t cnuasccl_comm_init_rank(cnuasccl_comm_t **out,
					  const struct cnuasccl_bootstrap *boot,
					  uint16_t gpu_id)
{
	return cnuasccl_comm_init_rank_ex(out, boot, gpu_id, NULL);
}

uint32_t cnuasccl_comm_id(const cnuasccl_comm_t *comm)
{
	return comm != NULL ? comm->comm_id : 0u;
}

void cnuasccl_comm_destroy(cnuasccl_comm_t *comm)
{
	int i;

	if (comm == NULL)
		return;
	/* Drain the per source FIFOs. Anything left is a peer that
	 * outran us; drop the bytes on shutdown. */
	if (comm->pending_head != NULL) {
		for (i = 0; i < comm->n_ranks; i++) {
			struct cnuasccl_pending *p = comm->pending_head[i];

			while (p != NULL) {
				struct cnuasccl_pending *n = p->next;

				free(p->bytes);
				free(p);
				p = n;
			}
		}
		free(comm->pending_head);
	}
	free(comm->pending_tail);
	free(comm->members);
	free(comm);
}

/* ------------------------------------------------------------------
 * Membership views
 * ------------------------------------------------------------------ */

int cnuasccl_comm_rank(const cnuasccl_comm_t *comm)
{
	return comm != NULL ? comm->rank : -1;
}

int cnuasccl_comm_size(const cnuasccl_comm_t *comm)
{
	return comm != NULL ? comm->n_ranks : -1;
}

cnuasccl_status_t cnuasccl_comm_gpu_of(const cnuasccl_comm_t *comm, int rank,
				       uint16_t *out_gpu_id)
{
	if (comm == NULL || out_gpu_id == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (rank < 0 || rank >= comm->n_ranks)
		return CNUASCCL_STATUS_INVALID_VALUE;

	*out_gpu_id = comm->members[rank].gpu_id;
	return CNUASCCL_STATUS_SUCCESS;
}

cnuasccl_status_t cnuasccl_comm_rank_of(const cnuasccl_comm_t *comm,
					uint16_t gpu_id, int *out_rank)
{
	int i;

	if (comm == NULL || out_rank == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;

	for (i = 0; i < comm->n_ranks; i++) {
		if (comm->members[i].gpu_id == gpu_id) {
			*out_rank = i;
			return CNUASCCL_STATUS_SUCCESS;
		}
	}
	return CNUASCCL_STATUS_MISSING_RANK;
}

cnuasccl_status_t cnuasccl_comm_ring_next(const cnuasccl_comm_t *comm,
					  int *out_rank)
{
	if (comm == NULL || out_rank == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	*out_rank = (comm->rank + 1) % comm->n_ranks;
	return CNUASCCL_STATUS_SUCCESS;
}

cnuasccl_status_t cnuasccl_comm_ring_prev(const cnuasccl_comm_t *comm,
					  int *out_rank)
{
	if (comm == NULL || out_rank == NULL)
		return CNUASCCL_STATUS_INVALID_VALUE;
	*out_rank = (comm->rank + comm->n_ranks - 1) % comm->n_ranks;
	return CNUASCCL_STATUS_SUCCESS;
}
