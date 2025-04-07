/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasCCL bootstrap and collectives smoke test (roadmap 8.2b, 8.2c).
 *
 * The bootstrap callback is exercised with real threads rather than a
 * loop that pretends to be several ranks. A single threaded stand in
 * would let a rank observe the table before its peers had contributed,
 * and would therefore pass whether or not the allgather is genuinely a
 * rendezvous. The barrier based allgather below is what a caller would
 * plausibly write, so the library is tested against its actual
 * contract.
 *
 * The failure paths matter as much as the happy one here. Section 7 of
 * docs/CnuasCCL_Bootstrap_Design.md decided that a malformed
 * membership is reported rather than aborted, which is only true if
 * every one of those paths is reached and returns the right status.
 */

#include "../libcnuasccl/cnuasccl.h"
#include "../libcnuasccl/cnuasccl_priv.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void check(int cond, const char *what)
{
	if (cond) {
		printf("  ok   %s\n", what);
	} else {
		printf("  FAIL %s\n", what);
		failures++;
	}
}

static void check_status(long got, long want, const char *what)
{
	if (got == want) {
		printf("  ok   %s\n", what);
	} else {
		printf("  FAIL %s (got %ld, want %ld)\n", what, got, want);
		failures++;
	}
}

/* ------------------------------------------------------------------
 * A real out of band allgather over threads.
 * ------------------------------------------------------------------ */

struct oob {
	pthread_mutex_t  lock;
	pthread_cond_t   cv;
	int              n_ranks;
	int              arrived;
	int              departed;
	unsigned         generation;
	unsigned char   *staging;
	size_t           stride;
	int              corrupt_rank;	/* -1 for none, see below */
	int              fail;		/* make the callback fail */
};

struct oob_ctx {
	struct oob *shared;
	int         rank;
};

/*
 * Two barriers, not one. The obvious single barrier version is wrong:
 * a rank that has copied its result out is free to call the next
 * collective, and that call resizes the staging buffer for a different
 * payload size while a slower peer is still reading the previous
 * result out of it. The second barrier holds everyone until the last
 * reader is done. This bit the test before it bit anything else, which
 * is the point of running the ranks as real threads.
 */
static cnuasccl_status_t oob_allgather(const void *send, void *recv,
				       size_t bytes, void *context)
{
	struct oob_ctx *ctx = context;
	struct oob *s = ctx->shared;
	unsigned my_gen;

	if (s->fail)
		return CNUASCCL_STATUS_UNREACHABLE;

	pthread_mutex_lock(&s->lock);

	if (s->staging == NULL || s->stride != bytes) {
		free(s->staging);
		s->stride  = bytes;
		s->staging = calloc((size_t)s->n_ranks, bytes);
		if (s->staging == NULL) {
			pthread_mutex_unlock(&s->lock);
			return CNUASCCL_STATUS_ALLOC_FAILED;
		}
	}

	memcpy(s->staging + (size_t)ctx->rank * bytes, send, bytes);

	my_gen = s->generation;
	if (++s->arrived == s->n_ranks) {
		s->arrived = 0;
		s->generation++;
		pthread_cond_broadcast(&s->cv);
	} else {
		while (s->generation == my_gen)
			pthread_cond_wait(&s->cv, &s->lock);
	}

	memcpy(recv, s->staging, (size_t)s->n_ranks * bytes);

	/* Used to prove the library does not trust the callback: rewrite
	 * one slot's rank field after the rendezvous. */
	if (s->corrupt_rank >= 0 && bytes == CNUASCCL_RECORD_BYTES) {
		unsigned char *slot = (unsigned char *)recv +
				      (size_t)s->corrupt_rank * bytes;
		slot[8] = 0x7F;
	}

	my_gen = s->generation;
	if (++s->departed == s->n_ranks) {
		s->departed = 0;
		s->generation++;
		pthread_cond_broadcast(&s->cv);
	} else {
		while (s->generation == my_gen)
			pthread_cond_wait(&s->cv, &s->lock);
	}

	pthread_mutex_unlock(&s->lock);
	return CNUASCCL_STATUS_SUCCESS;
}

static void oob_init(struct oob *s, int n_ranks)
{
	memset(s, 0, sizeof(*s));
	pthread_mutex_init(&s->lock, NULL);
	pthread_cond_init(&s->cv, NULL);
	s->n_ranks      = n_ranks;
	s->corrupt_rank = -1;
}

static void oob_fini(struct oob *s)
{
	free(s->staging);
	pthread_mutex_destroy(&s->lock);
	pthread_cond_destroy(&s->cv);
}

/* ------------------------------------------------------------------
 * Worker: build a communicator, then run the collectives.
 * ------------------------------------------------------------------ */

#define NRANKS  4
#define COUNT   8

struct worker_arg {
	struct oob        *shared;
	int                rank;
	uint16_t           gpu_id;
	cnuasccl_status_t  init_status;

	int      size_seen;
	int      rank_seen;
	uint16_t gpu_of_last;
	int      ring_next;
	int      ring_prev;

	float    reduced[COUNT];
	float    bcast[COUNT];
	float    gathered[NRANKS * COUNT];
	cnuasccl_status_t coll_status;
};

static void *worker(void *argp)
{
	struct worker_arg *a = argp;
	struct oob_ctx ctx = { a->shared, a->rank };
	struct cnuasccl_bootstrap boot;
	cnuasccl_comm_t *comm = NULL;
	float contrib[COUNT];
	cnuasccl_status_t st;
	int i;

	boot.allgather = oob_allgather;
	boot.context   = &ctx;
	boot.n_ranks   = NRANKS;
	boot.rank      = a->rank;

	a->init_status = cnuasccl_comm_init_rank(&comm, &boot, a->gpu_id);
	if (a->init_status != CNUASCCL_STATUS_SUCCESS)
		return NULL;

	a->size_seen = cnuasccl_comm_size(comm);
	a->rank_seen = cnuasccl_comm_rank(comm);
	cnuasccl_comm_gpu_of(comm, NRANKS - 1, &a->gpu_of_last);
	cnuasccl_comm_ring_next(comm, &a->ring_next);
	cnuasccl_comm_ring_prev(comm, &a->ring_prev);

	/* Values chosen so the sum is exact in binary floating point and
	 * so a rank that reduced only its own contribution would differ. */
	for (i = 0; i < COUNT; i++)
		contrib[i] = (float)(a->rank + 1) * (float)(i + 1);

	st = cnuasccl_all_reduce(contrib, a->reduced, COUNT, CNUASCCL_FLOAT32,
				 CNUASCCL_SUM, comm);
	if (st != CNUASCCL_STATUS_SUCCESS) {
		a->coll_status = st;
		cnuasccl_comm_destroy(comm);
		return NULL;
	}

	for (i = 0; i < COUNT; i++)
		a->bcast[i] = (float)(a->rank * 1000 + i);
	st = cnuasccl_broadcast(a->bcast, a->bcast, COUNT, CNUASCCL_FLOAT32,
				2, comm);
	if (st != CNUASCCL_STATUS_SUCCESS) {
		a->coll_status = st;
		cnuasccl_comm_destroy(comm);
		return NULL;
	}

	st = cnuasccl_all_gather(contrib, a->gathered, COUNT,
				 CNUASCCL_FLOAT32, comm);
	a->coll_status = st;

	cnuasccl_comm_destroy(comm);
	return NULL;
}

static void run_group(struct oob *s, struct worker_arg *args,
		      const uint16_t *gpu_ids)
{
	pthread_t th[NRANKS];
	int i;

	for (i = 0; i < NRANKS; i++) {
		memset(&args[i], 0, sizeof(args[i]));
		args[i].shared = s;
		args[i].rank   = i;
		args[i].gpu_id = gpu_ids[i];
		pthread_create(&th[i], NULL, worker, &args[i]);
	}
	for (i = 0; i < NRANKS; i++)
		pthread_join(th[i], NULL);
}

/* ------------------------------------------------------------------ */

static void test_record_format(void)
{
	uint8_t rec[CNUASCCL_RECORD_BYTES];
	uint16_t gpu;
	uint32_t rank;
	int ok;

	puts("record wire format");

	check(sizeof(rec) == 16, "the record is 16 bytes");

	cnuasccl_record_encode(rec, 0x1234u, 7u);

	/* Pinned against literals. The record crosses between processes
	 * that may be built by different compilers, so a change to field
	 * order, width or endianness has to fail here rather than as an
	 * unexplained bootstrap failure on a peer. */
	ok = rec[0] == 0x52 && rec[1] == 0x4C && rec[2] == 0x43 && rec[3] == 0x43;
	check(ok, "magic is CCLR little endian at offset 0");
	check(rec[4] == CNUASCCL_VERSION_MINOR && rec[5] == CNUASCCL_VERSION_MAJOR,
	      "version is minor then major at offset 4");
	check(rec[6] == 0x34 && rec[7] == 0x12, "gpu_id little endian at offset 6");
	check(rec[8] == 7 && rec[9] == 0 && rec[10] == 0 && rec[11] == 0,
	      "rank little endian at offset 8");
	check(rec[12] == 0 && rec[13] == 0 && rec[14] == 0 && rec[15] == 0,
	      "reserved is zero at offset 12");

	check_status(cnuasccl_record_decode(rec, &gpu, &rank),
		     CNUASCCL_STATUS_SUCCESS, "a well formed record decodes");
	check(gpu == 0x1234u && rank == 7u, "the round trip preserves both fields");

	cnuasccl_record_encode(rec, 5u, 1u);
	rec[0] ^= 0xFFu;
	check_status(cnuasccl_record_decode(rec, &gpu, &rank),
		     CNUASCCL_STATUS_BOOTSTRAP_FAIL, "a bad magic is refused");

	cnuasccl_record_encode(rec, 5u, 1u);
	rec[5] = CNUASCCL_VERSION_MAJOR + 1;
	check_status(cnuasccl_record_decode(rec, &gpu, &rank),
		     CNUASCCL_STATUS_BOOTSTRAP_FAIL,
		     "a different major version is refused");

	/* A peer that sets reserved is a peer using a field this build
	 * does not know about; carrying on would misread it later. */
	cnuasccl_record_encode(rec, 5u, 1u);
	rec[12] = 1u;
	check_status(cnuasccl_record_decode(rec, &gpu, &rank),
		     CNUASCCL_STATUS_BOOTSTRAP_FAIL,
		     "a non zero reserved field is refused");
}

static void test_argument_rejection(void)
{
	struct oob s;
	struct oob_ctx ctx;
	struct cnuasccl_bootstrap boot;
	cnuasccl_comm_t *comm = (cnuasccl_comm_t *)0x1;

	puts("");
	puts("bootstrap argument checking");

	oob_init(&s, 1);
	ctx.shared = &s;
	ctx.rank   = 0;

	boot.allgather = oob_allgather;
	boot.context   = &ctx;
	boot.n_ranks   = 1;
	boot.rank      = 0;

	check_status(cnuasccl_comm_init_rank(NULL, &boot, 1),
		     CNUASCCL_STATUS_INVALID_VALUE, "a NULL out pointer is refused");

	check_status(cnuasccl_comm_init_rank(&comm, NULL, 1),
		     CNUASCCL_STATUS_INVALID_VALUE, "a NULL bootstrap is refused");
	check(comm == NULL, "out is cleared even when the arguments are refused");

	boot.allgather = NULL;
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 1),
		     CNUASCCL_STATUS_INVALID_VALUE, "a NULL callback is refused");
	boot.allgather = oob_allgather;

	boot.n_ranks = 0;
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 1),
		     CNUASCCL_STATUS_INVALID_VALUE, "n_ranks of zero is refused");

	boot.n_ranks = CNUASCCL_MAX_RANKS + 1;
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 1),
		     CNUASCCL_STATUS_INVALID_VALUE, "n_ranks past the cap is refused");
	boot.n_ranks = 1;

	boot.rank = 1;
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 1),
		     CNUASCCL_STATUS_INVALID_VALUE, "a rank outside 0..n-1 is refused");
	boot.rank = -1;
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 1),
		     CNUASCCL_STATUS_INVALID_VALUE, "a negative rank is refused");
	boot.rank = 0;

	/* 0 is CNUASLINK_GPU_INVALID and 0xFFFF is the broadcast
	 * identifier. A rank claiming either is unaddressable. */
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 0),
		     CNUASCCL_STATUS_INVALID_VALUE, "gpu_id 0 is refused");
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 0xFFFFu),
		     CNUASCCL_STATUS_INVALID_VALUE, "the broadcast gpu_id is refused");

	s.fail = 1;
	check_status(cnuasccl_comm_init_rank(&comm, &boot, 1),
		     CNUASCCL_STATUS_BOOTSTRAP_FAIL,
		     "a failing callback surfaces as a bootstrap failure");
	s.fail = 0;

	oob_fini(&s);
}

static void test_happy_path(void)
{
	struct oob s;
	struct worker_arg args[NRANKS];
	static const uint16_t ids[NRANKS] = { 40, 10, 30, 20 };
	int i, all_ok = 1, agree = 1;
	float want[COUNT];

	puts("");
	puts("four ranks bootstrap and run collectives");

	oob_init(&s, NRANKS);
	run_group(&s, args, ids);

	for (i = 0; i < NRANKS; i++)
		if (args[i].init_status != CNUASCCL_STATUS_SUCCESS)
			all_ok = 0;
	check(all_ok, "every rank built a communicator");

	for (i = 0; i < NRANKS; i++)
		if (args[i].size_seen != NRANKS || args[i].rank_seen != i)
			agree = 0;
	check(agree, "every rank sees the same size and its own rank");

	/* gpu_ids are deliberately not in rank order. Section 7 decided
	 * rank order need not follow gpu_id order, so a table that had
	 * quietly sorted them would break communicator splitting later. */
	agree = 1;
	for (i = 0; i < NRANKS; i++)
		if (args[i].gpu_of_last != ids[NRANKS - 1])
			agree = 0;
	check(agree, "rank order is the caller's, not sorted by gpu_id");

	check(args[0].ring_next == 1 && args[0].ring_prev == NRANKS - 1,
	      "ring neighbours wrap at rank 0");
	check(args[NRANKS - 1].ring_next == 0,
	      "ring neighbours wrap at the last rank");

	for (i = 0; i < NRANKS; i++)
		if (args[i].coll_status != CNUASCCL_STATUS_SUCCESS)
			all_ok = 0;
	check(all_ok, "every collective succeeded on every rank");

	/* sum over ranks of (rank+1)*(i+1) = (i+1) * n(n+1)/2 */
	for (i = 0; i < COUNT; i++)
		want[i] = (float)(i + 1) * (float)(NRANKS * (NRANKS + 1) / 2);

	agree = 1;
	for (i = 0; i < NRANKS; i++)
		if (memcmp(args[i].reduced, want, sizeof(want)) != 0)
			agree = 0;
	check(agree, "all_reduce sums correctly");

	/* Bit identical, not merely close. An allreduce whose result
	 * depends on which rank asked is not an allreduce, and float
	 * addition is not associative, so this is a real constraint. */
	agree = 1;
	for (i = 1; i < NRANKS; i++)
		if (memcmp(args[i].reduced, args[0].reduced,
			   sizeof(args[0].reduced)) != 0)
			agree = 0;
	check(agree, "every rank gets bit identical all_reduce output");

	agree = 1;
	for (i = 0; i < NRANKS; i++) {
		int k;

		for (k = 0; k < COUNT; k++)
			if (args[i].bcast[k] != (float)(2 * 1000 + k))
				agree = 0;
	}
	check(agree, "broadcast delivers the root's data everywhere, in place");

	agree = 1;
	for (i = 0; i < NRANKS; i++) {
		int r, k;

		for (r = 0; r < NRANKS; r++)
			for (k = 0; k < COUNT; k++)
				if (args[i].gathered[r * COUNT + k] !=
				    (float)((r + 1) * (k + 1)))
					agree = 0;
	}
	check(agree, "all_gather lays contributions out in rank order");

	oob_fini(&s);
}

static void test_membership_rejection(void)
{
	struct oob s;
	struct worker_arg args[NRANKS];
	static const uint16_t dup[NRANKS] = { 11, 22, 22, 44 };
	static const uint16_t ok_ids[NRANKS] = { 11, 22, 33, 44 };
	int i, saw_dup = 0, saw_bad = 0;

	puts("");
	puts("a malformed membership is reported, not aborted");

	oob_init(&s, NRANKS);
	run_group(&s, args, dup);
	for (i = 0; i < NRANKS; i++)
		if (args[i].init_status == CNUASCCL_STATUS_DUPLICATE_GPU)
			saw_dup++;
	check(saw_dup == NRANKS,
	      "two ranks on one gpu_id is refused on every rank");
	oob_fini(&s);

	/*
	 * The callback promises rank order. This one breaks the promise
	 * after the rendezvous. A library that trusted the slot index
	 * would build a table mapping the wrong rank to the wrong
	 * accelerator and every later send would go to the wrong peer.
	 */
	oob_init(&s, NRANKS);
	s.corrupt_rank = 1;
	run_group(&s, args, ok_ids);
	for (i = 0; i < NRANKS; i++)
		if (args[i].init_status == CNUASCCL_STATUS_DUPLICATE_RANK)
			saw_bad++;
	check(saw_bad == NRANKS,
	      "a record whose rank disagrees with its slot is refused");
	oob_fini(&s);
}

static void test_single_rank(void)
{
	struct oob s;
	struct oob_ctx ctx;
	struct cnuasccl_bootstrap boot;
	cnuasccl_comm_t *comm = NULL;
	float src[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
	float dst[4] = { 0 };
	int next = -1, prev = -1, rank_of = -1;

	puts("");
	puts("a communicator of one");

	oob_init(&s, 1);
	ctx.shared = &s;
	ctx.rank   = 0;
	boot.allgather = oob_allgather;
	boot.context   = &ctx;
	boot.n_ranks   = 1;
	boot.rank      = 0;

	check_status(cnuasccl_comm_init_rank(&comm, &boot, 99),
		     CNUASCCL_STATUS_SUCCESS, "one rank bootstraps");

	cnuasccl_comm_ring_next(comm, &next);
	cnuasccl_comm_ring_prev(comm, &prev);
	check(next == 0 && prev == 0, "a ring of one is its own neighbour");

	check_status(cnuasccl_comm_rank_of(comm, 99, &rank_of),
		     CNUASCCL_STATUS_SUCCESS, "rank_of finds a known gpu_id");
	check(rank_of == 0, "rank_of returns the right rank");
	check_status(cnuasccl_comm_rank_of(comm, 98, &rank_of),
		     CNUASCCL_STATUS_MISSING_RANK,
		     "rank_of reports an unknown gpu_id");

	/* The n_ranks == 1 shortcut skips the channel entirely, so it
	 * needs its own coverage or a broken copy would go unseen. */
	check_status(cnuasccl_all_reduce(src, dst, 4, CNUASCCL_FLOAT32,
					 CNUASCCL_SUM, comm),
		     CNUASCCL_STATUS_SUCCESS, "all_reduce over one rank");
	check(memcmp(src, dst, sizeof(src)) == 0,
	      "all_reduce over one rank copies the input");

	memset(dst, 0, sizeof(dst));
	check_status(cnuasccl_broadcast(src, dst, 4, CNUASCCL_FLOAT32, 0, comm),
		     CNUASCCL_STATUS_SUCCESS, "broadcast over one rank");
	check(memcmp(src, dst, sizeof(src)) == 0,
	      "broadcast over one rank copies the input");

	check_status(cnuasccl_all_reduce(src, src, 4, CNUASCCL_FLOAT32,
					 CNUASCCL_SUM, comm),
		     CNUASCCL_STATUS_SUCCESS,
		     "an in place all_reduce over one rank is a no op");
	check(src[0] == 1.0f && src[3] == 4.0f,
	      "the in place no op did not double the values");

	cnuasccl_comm_destroy(comm);
	cnuasccl_comm_destroy(NULL);
	check(1, "destroying NULL is safe");

	check(cnuasccl_comm_rank(NULL) == -1 && cnuasccl_comm_size(NULL) == -1,
	      "rank and size of NULL report -1");

	oob_fini(&s);
}

static void test_reduce_local(void)
{
	int32_t ai[4] = { 5, -3, 7, 0 };
	int32_t bi[4] = { 2, 4, -1, 9 };
	double  ad[3] = { 1.5, 2.5, 3.5 };
	double  bd[3] = { 0.5, 0.5, 0.5 };
	uint8_t au[3] = { 250, 10, 3 };
	uint8_t bu[3] = { 10, 20, 30 };

	puts("");
	puts("local reduction, every type and operator");

	check_status(cnuasccl_reduce_local(ai, bi, 4, CNUASCCL_INT32, CNUASCCL_SUM),
		     CNUASCCL_STATUS_SUCCESS, "int32 sum runs");
	check(ai[0] == 7 && ai[1] == 1 && ai[2] == 6 && ai[3] == 9,
	      "int32 sum is correct, including negatives");

	check_status(cnuasccl_reduce_local(ad, bd, 3, CNUASCCL_FLOAT64, CNUASCCL_PROD),
		     CNUASCCL_STATUS_SUCCESS, "float64 product runs");
	check(ad[0] == 0.75 && ad[1] == 1.25 && ad[2] == 1.75,
	      "float64 product is correct");

	/* Unsigned wraps rather than saturating, which is what every
	 * comparable library does; asserting it stops a later change to
	 * saturation passing unnoticed. */
	check_status(cnuasccl_reduce_local(au, bu, 3, CNUASCCL_UINT8, CNUASCCL_SUM),
		     CNUASCCL_STATUS_SUCCESS, "uint8 sum runs");
	check(au[0] == 4, "uint8 sum wraps rather than saturating");

	{
		int64_t a[3] = { 1, 5, 9 };
		int64_t b[3] = { 4, 2, 9 };

		cnuasccl_reduce_local(a, b, 3, CNUASCCL_INT64, CNUASCCL_MIN);
		check(a[0] == 1 && a[1] == 2 && a[2] == 9, "int64 min is correct");
	}
	{
		float a[3] = { 1.0f, 5.0f, -2.0f };
		float b[3] = { 4.0f, 2.0f, -9.0f };

		cnuasccl_reduce_local(a, b, 3, CNUASCCL_FLOAT32, CNUASCCL_MAX);
		check(a[0] == 4.0f && a[1] == 5.0f && a[2] == -2.0f,
		      "float32 max is correct");
	}

	check_status(cnuasccl_reduce_local(NULL, bi, 1, CNUASCCL_INT32, CNUASCCL_SUM),
		     CNUASCCL_STATUS_INVALID_VALUE, "a NULL accumulator is refused");
	check_status(cnuasccl_reduce_local(ai, bi, 1, (cnuasccl_datatype_t)99,
					   CNUASCCL_SUM),
		     CNUASCCL_STATUS_INVALID_VALUE, "an unknown datatype is refused");
	check_status(cnuasccl_reduce_local(ai, bi, 1, CNUASCCL_INT32,
					   (cnuasccl_redop_t)99),
		     CNUASCCL_STATUS_INVALID_VALUE, "an unknown operator is refused");
	check_status(cnuasccl_reduce_local(ai, bi, 0, CNUASCCL_INT32, CNUASCCL_SUM),
		     CNUASCCL_STATUS_SUCCESS, "a count of zero is a no op");

	check(cnuasccl_type_size(CNUASCCL_INT8) == 1 &&
	      cnuasccl_type_size(CNUASCCL_FLOAT32) == 4 &&
	      cnuasccl_type_size(CNUASCCL_FLOAT64) == 8,
	      "type sizes are reported correctly");
	check(cnuasccl_type_size((cnuasccl_datatype_t)99) == 0,
	      "an unknown type has size zero");
}

static void test_collective_rejection(void)
{
	struct oob s;
	struct oob_ctx ctx;
	struct cnuasccl_bootstrap boot;
	cnuasccl_comm_t *comm = NULL;
	float buf[4] = { 0 };

	puts("");
	puts("collective argument checking");

	oob_init(&s, 1);
	ctx.shared = &s;
	ctx.rank   = 0;
	boot.allgather = oob_allgather;
	boot.context   = &ctx;
	boot.n_ranks   = 1;
	boot.rank      = 0;
	cnuasccl_comm_init_rank(&comm, &boot, 1);

	check_status(cnuasccl_all_reduce(NULL, buf, 4, CNUASCCL_FLOAT32,
					 CNUASCCL_SUM, comm),
		     CNUASCCL_STATUS_INVALID_VALUE, "all_reduce refuses a NULL send");
	check_status(cnuasccl_all_reduce(buf, buf, 4, CNUASCCL_FLOAT32,
					 CNUASCCL_SUM, NULL),
		     CNUASCCL_STATUS_INVALID_VALUE, "all_reduce refuses a NULL comm");
	check_status(cnuasccl_all_reduce(buf, buf, 4, (cnuasccl_datatype_t)99,
					 CNUASCCL_SUM, comm),
		     CNUASCCL_STATUS_INVALID_VALUE, "all_reduce refuses a bad type");

	check_status(cnuasccl_broadcast(buf, buf, 4, CNUASCCL_FLOAT32, 1, comm),
		     CNUASCCL_STATUS_INVALID_VALUE,
		     "broadcast refuses a root outside the communicator");
	check_status(cnuasccl_broadcast(buf, buf, 4, CNUASCCL_FLOAT32, -1, comm),
		     CNUASCCL_STATUS_INVALID_VALUE, "broadcast refuses a negative root");
	check_status(cnuasccl_broadcast(NULL, buf, 4, CNUASCCL_FLOAT32, 0, comm),
		     CNUASCCL_STATUS_INVALID_VALUE,
		     "broadcast refuses a NULL send buffer on the root");

	check_status(cnuasccl_all_gather(buf, buf, 0, CNUASCCL_FLOAT32, comm),
		     CNUASCCL_STATUS_SUCCESS, "a count of zero is a no op");

	/* count * sizeof(element) must not wrap, or the allocation
	 * below it would be far smaller than the copy that follows. */
	check_status(cnuasccl_all_gather(buf, buf, SIZE_MAX / 2,
					 CNUASCCL_FLOAT64, comm),
		     CNUASCCL_STATUS_INVALID_VALUE,
		     "a count that would overflow the byte size is refused");

	cnuasccl_comm_destroy(comm);
	oob_fini(&s);
}

static void test_status_strings(void)
{
	int i, ok = 1;

	puts("");
	puts("status strings");

	for (i = 0; i <= CNUASCCL_STATUS_NOT_SUPPORTED; i++) {
		const char *s = cnuasccl_status_str((cnuasccl_status_t)i);

		if (s == NULL || strcmp(s, "unknown status") == 0)
			ok = 0;
	}
	check(ok, "every status has its own string");
	check(strcmp(cnuasccl_status_str((cnuasccl_status_t)999),
		     "unknown status") == 0,
	      "an out of range status is named rather than crashing");
}

int main(void)
{
	puts("CnuasCCL bootstrap and collectives smoke test");
	puts("");

	test_record_format();
	test_argument_rejection();
	test_happy_path();
	test_membership_rejection();
	test_single_rank();
	test_reduce_local();
	test_collective_rejection();
	test_status_strings();

	puts("");
	if (failures == 0) {
		puts("PASSED");
		return 0;
	}
	printf("FAILED, %d check(s)\n", failures);
	return 1;
}
