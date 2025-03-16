/*
 * libcnuasccl - Cnuas collective communication library, version 0.1.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Naming and calling convention mirror NCCL, with the "cnuasccl"
 * prefix, because a ported NCCL program should need a rename and
 * little else.
 *
 * The bootstrap follows the callback pattern that UCC uses rather than
 * NCCL's unique-id-plus-rendezvous, so that a communicator can be built
 * with no control plane and no fabric at all. The decisions behind that
 * and the prior art surveyed are in docs/CnuasCCL_Bootstrap_Design.md.
 *
 * v0.1 implements the bootstrap, the membership table and the
 * collectives named below over host buffers. Anything it cannot express
 * it refuses with CNUASCCL_STATUS_NOT_SUPPORTED rather than quietly
 * computing something else.
 */
#ifndef CNUASCCL_H
#define CNUASCCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CNUASCCL_VERSION_MAJOR 0
#define CNUASCCL_VERSION_MINOR 1
#define CNUASCCL_VERSION_PATCH 0

/*
 * Every entry point returns one of these. Note what is absent: there is
 * no path that aborts the process. The surveyed libraries mostly do,
 * and section 7 of the design document explains why this one does not.
 */
typedef enum {
	CNUASCCL_STATUS_SUCCESS        = 0,
	CNUASCCL_STATUS_INVALID_VALUE  = 1,
	CNUASCCL_STATUS_ALLOC_FAILED   = 2,
	CNUASCCL_STATUS_BOOTSTRAP_FAIL = 3,	/* the caller's allgather failed */
	CNUASCCL_STATUS_DUPLICATE_RANK = 4,	/* two participants claimed one rank */
	CNUASCCL_STATUS_DUPLICATE_GPU  = 5,	/* two ranks claimed one gpu_id */
	CNUASCCL_STATUS_MISSING_RANK   = 6,	/* a rank in 0..n-1 never reported */
	CNUASCCL_STATUS_UNREACHABLE    = 7,	/* a peer did not answer */
	CNUASCCL_STATUS_TIMEOUT        = 8,
	CNUASCCL_STATUS_INTERNAL_ERROR = 9,
	CNUASCCL_STATUS_NOT_SUPPORTED  = 10,
} cnuasccl_status_t;

const char *cnuasccl_status_str(cnuasccl_status_t s);

/* ------------------------------------------------------------------
 * Bootstrap
 * ------------------------------------------------------------------ */

/*
 * Supplied by the caller. Contributes send_bytes from send_buf and
 * fills recv_buf, which is n_ranks * send_bytes long, with every rank's
 * contribution in rank order.
 *
 * Blocking: it must not return until every rank's contribution is in
 * recv_buf. That is the whole contract, and it is deliberately the same
 * shape as ucc_oob_coll so that an existing out of band channel can be
 * adapted rather than replaced.
 *
 * Returning anything other than CNUASCCL_STATUS_SUCCESS aborts the
 * communicator setup with CNUASCCL_STATUS_BOOTSTRAP_FAIL.
 */
typedef cnuasccl_status_t (*cnuasccl_oob_allgather_fn)(
		const void *send_buf, void *recv_buf, size_t send_bytes,
		void *context);

struct cnuasccl_bootstrap {
	cnuasccl_oob_allgather_fn allgather;
	void       *context;
	int         n_ranks;
	int         rank;	/* this participant, in 0 .. n_ranks-1 */
};

/*
 * The record each rank contributes. Exchanged as bytes, so it is fixed
 * width and explicitly padded; a struct whose layout depends on the
 * compiler would break the moment two ranks are built differently.
 */
#define CNUASCCL_RECORD_MAGIC 0x43434C52u	/* "CCLR" */

#define CNUASCCL_RECORD_BYTES 16u

typedef struct cnuasccl_comm cnuasccl_comm_t;

/*
 * Build a communicator. gpu_id is this rank's fabric identifier, which
 * is assigned out of band and can be read with cnuasdev_link_id.
 *
 * One allgather of a CNUASCCL_RECORD_BYTES record per rank is enough to
 * build the whole membership table, so this makes exactly one call to
 * boot->allgather.
 *
 * On any failure *out is left NULL and nothing is allocated.
 */
cnuasccl_status_t cnuasccl_comm_init_rank(cnuasccl_comm_t **out,
			const struct cnuasccl_bootstrap *boot,
			uint16_t gpu_id);

void cnuasccl_comm_destroy(cnuasccl_comm_t *comm);

/* ------------------------------------------------------------------
 * Membership
 *
 * All of these are views over the one table built at bootstrap. None
 * of them communicates.
 * ------------------------------------------------------------------ */

int  cnuasccl_comm_rank(const cnuasccl_comm_t *comm);
int  cnuasccl_comm_size(const cnuasccl_comm_t *comm);

/* gpu_id of a rank, and the reverse. The reverse is a linear scan, on
 * the grounds that a communicator here spans tens of ranks, not
 * thousands, and a hash table would be more code than it saves. */
cnuasccl_status_t cnuasccl_comm_gpu_of(const cnuasccl_comm_t *comm, int rank,
			uint16_t *out_gpu_id);
cnuasccl_status_t cnuasccl_comm_rank_of(const cnuasccl_comm_t *comm,
			uint16_t gpu_id, int *out_rank);

/*
 * Ring neighbours, derived from the table rather than baked in at
 * bootstrap. A ring is one schedule over the membership, not the
 * membership itself, which is what leaves tree and recursive doubling
 * available later without a second allgather.
 */
cnuasccl_status_t cnuasccl_comm_ring_next(const cnuasccl_comm_t *comm,
			int *out_rank);
cnuasccl_status_t cnuasccl_comm_ring_prev(const cnuasccl_comm_t *comm,
			int *out_rank);

/* ------------------------------------------------------------------
 * Collectives
 * ------------------------------------------------------------------ */

typedef enum {
	CNUASCCL_INT8    = 0,
	CNUASCCL_UINT8   = 1,
	CNUASCCL_INT32   = 2,
	CNUASCCL_UINT32  = 3,
	CNUASCCL_INT64   = 4,
	CNUASCCL_UINT64  = 5,
	CNUASCCL_FLOAT32 = 6,
	CNUASCCL_FLOAT64 = 7,
} cnuasccl_datatype_t;

typedef enum {
	CNUASCCL_SUM  = 0,
	CNUASCCL_PROD = 1,
	CNUASCCL_MIN  = 2,
	CNUASCCL_MAX  = 3,
} cnuasccl_redop_t;

size_t cnuasccl_type_size(cnuasccl_datatype_t dt);

/*
 * Broadcast count elements of dt from root to every rank.
 * sendbuf is read only on root and may be NULL elsewhere; recvbuf is
 * written on every rank including root, so an in place call passes the
 * same pointer for both.
 */
cnuasccl_status_t cnuasccl_broadcast(const void *sendbuf, void *recvbuf,
			size_t count, cnuasccl_datatype_t dt, int root,
			cnuasccl_comm_t *comm);

/*
 * Reduce count elements of dt with op across every rank, leaving the
 * result on every rank. In place is allowed: sendbuf may equal recvbuf.
 */
cnuasccl_status_t cnuasccl_all_reduce(const void *sendbuf, void *recvbuf,
			size_t count, cnuasccl_datatype_t dt,
			cnuasccl_redop_t op, cnuasccl_comm_t *comm);

/*
 * Gather count elements from every rank into recvbuf, which is
 * n_ranks * count elements long and ordered by rank.
 */
cnuasccl_status_t cnuasccl_all_gather(const void *sendbuf, void *recvbuf,
			size_t count, cnuasccl_datatype_t dt,
			cnuasccl_comm_t *comm);

/*
 * Applies the reduction locally. Exposed because the collectives are
 * defined in terms of it and a test that cannot see it would have to
 * reimplement it to check the result, which proves nothing.
 */
cnuasccl_status_t cnuasccl_reduce_local(void *acc, const void *in,
			size_t count, cnuasccl_datatype_t dt,
			cnuasccl_redop_t op);

#ifdef __cplusplus
}
#endif

#endif
