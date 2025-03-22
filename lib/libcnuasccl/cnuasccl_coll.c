/*
 * libcnuasccl - collectives, version 0.1.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * The schedules here are expressed over the membership table rather
 * than over a ring fixed at bootstrap, which is what section 7 of
 * docs/CnuasCCL_Bootstrap_Design.md decided and what leaves the tree
 * and recursive doubling families of section 4.5 available later.
 *
 * v0.1 moves data with the same out of band allgather the bootstrap
 * used, not over CnuasLink. That is a deliberate staging decision, not
 * an oversight: section 3 of the design document records that the
 * receive path has no demultiplexing, no ordering and no delivery
 * guarantee, so an in band collective must first grow sequencing,
 * retransmission and peer matching. Building the API and its semantics
 * against a channel that already works means the transport can be
 * swapped underneath without touching a caller.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cnuasccl.h"
#include "cnuasccl_priv.h"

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
 * Transport for v0.1
 *
 * Every collective below is expressed as one allgather plus local
 * work. That is not the bandwidth optimal schedule, and it is not
 * meant to be; it is the schedule that can be written against a
 * channel with no ordering guarantees. Section 4.5 of the design
 * document covers what replaces it.
 * ------------------------------------------------------------------ */

static cnuasccl_status_t comm_allgather_bytes(cnuasccl_comm_t *comm,
					      const void *send, void *recv,
					      size_t bytes)
{
	if (comm->boot.allgather == NULL)
		return CNUASCCL_STATUS_NOT_SUPPORTED;
	return comm->boot.allgather(send, recv, bytes, comm->boot.context);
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
