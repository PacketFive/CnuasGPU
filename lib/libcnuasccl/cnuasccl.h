/*
 * libcnuasccl - Cnuas collective communication library, version 0.2.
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
 * v0.2 keeps the bootstrap for rank discovery, membership assembly and
 * a per operation control barrier only. Collective payload bytes move
 * over CnuasLink through a small injectable link transport, described
 * in docs/CnuasCCL_Bootstrap_Design.md section 3 and encoded with the
 * envelope defined in this header. Anything the library cannot express
 * it refuses with CNUASCCL_STATUS_NOT_SUPPORTED rather than quietly
 * computing something else, and a communicator built without a link
 * transport refuses every collective the same way rather than silently
 * dropping back to the bootstrap channel.
 */
#ifndef CNUASCCL_H
#define CNUASCCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CNUASCCL_VERSION_MAJOR 0
#define CNUASCCL_VERSION_MINOR 2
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
	/*
	 * Added for the CnuasLink payload transport. Each names a
	 * distinct condition on the wire so a caller can distinguish
	 * "malformed frame from a peer" from "one rank got out of step
	 * with the others" without pattern matching on strings.
	 */
	CNUASCCL_STATUS_BAD_FRAME      = 11,	/* magic/version/length off */
	CNUASCCL_STATUS_WRONG_COMM     = 12,	/* comm_id disagrees */
	CNUASCCL_STATUS_WRONG_COLL     = 13,	/* coll_kind disagrees */
	CNUASCCL_STATUS_WRONG_SEQ      = 14,	/* seq out of order */
	CNUASCCL_STATUS_WRONG_SRC      = 15,	/* src_rank unexpected */
	CNUASCCL_STATUS_WRONG_CHUNK    = 16,	/* chunk_idx/count wrong */
	CNUASCCL_STATUS_DUPLICATE      = 17,	/* same chunk seen twice */
	CNUASCCL_STATUS_MISSING_CHUNK  = 18,	/* a chunk never arrived */
	CNUASCCL_STATUS_OVERFLOW       = 19,	/* peer sent more than declared */
	CNUASCCL_STATUS_LINK_FAIL      = 20,	/* transport layer error */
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

/* ------------------------------------------------------------------
 * Link payload transport
 *
 * The interface CnuasCCL uses to move collective payload frames over
 * the accelerator fabric. Kept behind a small vtable so the library
 * can be tested off target, against a fake that implements the same
 * semantics without a device. Version 0.2 deliberately exposes only
 * this vtable: callers adapt cnuasdev_link_send / cnuasdev_link_recv
 * or provide another transport. There is no convenience constructor
 * in the delivered API.
 *
 * A NULL transport is a legal argument to cnuasccl_comm_init_rank_ex.
 * The resulting communicator has full membership views and can be
 * destroyed, but every collective returns NOT_SUPPORTED rather than
 * silently falling back to the bootstrap channel. That is what makes a
 * bootstrap only payload path detectable rather than merely slow.
 *
 * All entry points are blocking, and every error condition has its own
 * status. There is no return code that means "something went wrong".
 * ------------------------------------------------------------------ */

struct cnuasccl_link_transport {
	/*
	 * Send one payload as a data frame with the specified destination.
	 * The transport takes the source identifier from its own context;
	 * a caller of this function neither knows nor cares which local
	 * gpu_id is in use. dst_gpu is a fabric identifier, not a rank;
	 * the collective layer resolves ranks to gpu_ids before calling.
	 *
	 * Must return NOT_SUPPORTED if the payload will not fit the fabric
	 * maximum, not INVALID_VALUE: chunking is the collective layer's
	 * job and it must be able to tell "impossible" from "too big".
	 */
	cnuasccl_status_t (*send)(void *context, uint16_t dst_gpu,
				  const void *payload, size_t payload_bytes);

	/*
	 * Receive one payload with timeout_ms. On success writes at most
	 * cap bytes into buf, sets *out_len to the number of bytes copied,
	 * and *out_src_gpu to the sender's fabric identifier. Timeout is
	 * reported as CNUASCCL_STATUS_TIMEOUT; anything else is a real
	 * transport failure. cap of 0 or NULL buf is refused with
	 * INVALID_VALUE.
	 */
	cnuasccl_status_t (*recv)(void *context, void *buf, size_t cap,
				  uint32_t timeout_ms, size_t *out_len,
				  uint16_t *out_src_gpu);

	/*
	 * Local fabric identifier. Called during communicator setup to
	 * cross check that the gpu_id the caller passed to init_rank
	 * matches the one the transport will send from.
	 */
	cnuasccl_status_t (*local_gpu)(void *context, uint16_t *out_gpu_id);

	void *context;
};

/*
 * The payload envelope written into every CnuasLink data frame that
 * carries a collective. The envelope, not the CnuasLink frame header,
 * is what makes payload demultiplexing deterministic: the fabric header
 * carries only (src_gpu, dst_gpu, type) and a receive from any peer
 * satisfies any waiting receive. The envelope adds (comm_id, seq,
 * coll_kind, src_rank, dst_rank, chunk_index, chunk_count, chunk_bytes,
 * total_bytes) and lets the receive path refuse a frame that does not
 * belong to the collective it is running.
 *
 * The layout is fixed and little endian on the wire, so two ranks
 * built by different compilers can agree on it. Every field is
 * validated on decode; there is no field a peer can leave garbage in.
 *
 *    0  magic         u32  0x454C4343 ('C','C','L','E')
 *    4  version       u8   1
 *    5  coll_kind     u8   broadcast=1, allreduce=2, allgather=3
 *    6  reserved      u16  0
 *    8  comm_id       u32  per communicator nonce, negotiated at init
 *   12  seq           u32  sequence number of this collective op
 *   16  src_rank      u16  sender rank in the communicator
 *   18  dst_rank      u16  0..n-1, or 0xFFFF for every rank
 *   20  chunk_index   u32  0..chunk_count-1
 *   24  chunk_count   u32  total chunks in this op
 *   28  chunk_bytes   u32  payload bytes in this chunk
 *   32  total_bytes   u64  total payload bytes across all chunks
 *   40  payload       ...
 */
#define CNUASCCL_ENVELOPE_MAGIC 0x454C4343u	/* "CCLE" */
#define CNUASCCL_ENVELOPE_BYTES 40u
#define CNUASCCL_ENVELOPE_VERSION 1u

typedef enum {
	CNUASCCL_COLL_BROADCAST   = 1,
	CNUASCCL_COLL_ALL_REDUCE  = 2,
	CNUASCCL_COLL_ALL_GATHER  = 3,
} cnuasccl_coll_kind_t;

#define CNUASCCL_RANK_ALL 0xFFFFu

/*
 * Build a communicator. gpu_id is this rank's fabric identifier, which
 * is assigned out of band and can be read with cnuasdev_link_id.
 *
 * The bootstrap is called exactly twice, once to allgather the
 * membership record and once to allgather a per-communicator nonce that
 * becomes the comm_id used to demultiplex fabric traffic. Neither call
 * carries collective payload; both are control plane.
 *
 * When transport is NULL the resulting communicator supports every
 * membership view but refuses every collective with NOT_SUPPORTED. A
 * bootstrap only build cannot pass a test that reaches a collective.
 *
 * On any failure *out is left NULL and nothing is allocated.
 */
cnuasccl_status_t cnuasccl_comm_init_rank_ex(cnuasccl_comm_t **out,
			const struct cnuasccl_bootstrap *boot,
			uint16_t gpu_id,
			const struct cnuasccl_link_transport *transport);

/*
 * The v0.1 signature, retained for source compatibility. Equivalent to
 * cnuasccl_comm_init_rank_ex with a NULL transport, so it builds a
 * communicator whose collectives will refuse rather than silently
 * dropping to bootstrap. Callers that want payload over CnuasLink must
 * use the _ex form and supply a transport.
 */
cnuasccl_status_t cnuasccl_comm_init_rank(cnuasccl_comm_t **out,
			const struct cnuasccl_bootstrap *boot,
			uint16_t gpu_id);

void cnuasccl_comm_destroy(cnuasccl_comm_t *comm);

/*
 * The comm_id the communicator negotiated. Exposed for tests and for
 * diagnostics; a caller that wants to check that two ends of a job are
 * on the same communicator has a value to compare.
 */
uint32_t cnuasccl_comm_id(const cnuasccl_comm_t *comm);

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
