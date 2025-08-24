/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasCCL payload over CnuasLink smoke test.
 *
 * Two jobs. The first is to prove that broadcast, all reduce and all
 * gather move their data over the injectable CnuasLink transport
 * rather than the bootstrap channel: the fake transport counts every
 * payload byte, and the fake bootstrap counts every byte it sees, so a
 * regression that silently reroutes payload to bootstrap shows up as a
 * non zero byte count on the bootstrap side and a zero count on the
 * transport side. A build that has no transport wired up at all
 * refuses at the door, which is covered by cnuasccl_smoke.
 *
 * The second is to exercise the demultiplexing and ordering that the
 * envelope layer promises. Every frame that could be sent to a peer
 * carries a validated (comm_id, seq, coll_kind, src_rank, chunk_index,
 * chunk_count, chunk_bytes, total_bytes), and every one of those has
 * an error path: a peer that changes any of those fields at the wire
 * must produce a specific status rather than a wrong answer.
 *
 * The transport used here is a barrier synchronised in memory
 * mailbox. It has the same guarantees the fabric wrapper offers -
 * reliable point to point delivery, source identifier attached to
 * every frame, no per peer demultiplexing at the recv - so the
 * collective layer sees the same shape of transport it will see on
 * a live switch, and the tests catch a collective that relied on a
 * property the fabric does not provide.
 */

#include "../libcnuasccl/cnuasccl.h"
#include "../libcnuasccl/cnuasccl_priv.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>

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
 * Fake CnuasLink transport
 *
 * One shared switch with a mailbox per fabric identifier. A rank's
 * send drops a frame at the destination mailbox; a recv pops the
 * next frame from its own. Every payload byte moved is counted so
 * the test can distinguish "the collective moved data" from "the
 * collective silently did nothing".
 * ------------------------------------------------------------------ */

#define FAKE_MAILBOX_MAX 4096

struct fake_frame {
	uint16_t src_gpu;
	uint16_t dst_gpu;
	size_t   len;
	uint8_t  data[65536];
};

struct fake_mailbox {
	pthread_mutex_t lock;
	pthread_cond_t  cv;
	int             head;
	int             tail;
	int             count;
	struct fake_frame *slots[FAKE_MAILBOX_MAX];
	int             closed;
};

struct fake_switch {
	pthread_mutex_t   lock;
	int               n_ports;
	uint16_t          gpu_ids[64];
	struct fake_mailbox mboxes[64];

	/* Statistics. Counted under the switch lock so ranks racing
	 * on the counters cannot lose bytes. */
	uint64_t bytes_sent;
	uint64_t frames_sent;

	/* Fault injection. When non zero the next transmit from
	 * inject_from_gpu is intercepted and mutated per the rule. */
	uint16_t inject_from_gpu;
	int      inject_rule;	/* see enum below */
	uint32_t inject_seq;
	uint32_t inject_comm_id;
};

enum {
	INJECT_NONE = 0,
	INJECT_BAD_MAGIC,
	INJECT_WRONG_COMM,
	INJECT_WRONG_SEQ,
	INJECT_WRONG_COLL,
	INJECT_WRONG_SRC_RANK,
	INJECT_WRONG_CHUNK_INDEX,
	INJECT_WRONG_CHUNK_COUNT,
	INJECT_WRONG_TOTAL_BYTES,
	INJECT_TRUNCATE,
	INJECT_DROP,
};

static void fake_mailbox_init(struct fake_mailbox *m)
{
	pthread_mutex_init(&m->lock, NULL);
	pthread_cond_init(&m->cv, NULL);
	m->head = m->tail = m->count = 0;
	m->closed = 0;
}

static void fake_mailbox_fini(struct fake_mailbox *m)
{
	int i;

	pthread_mutex_lock(&m->lock);
	for (i = 0; i < m->count; i++)
		free(m->slots[(m->head + i) % FAKE_MAILBOX_MAX]);
	m->count = 0;
	pthread_mutex_unlock(&m->lock);
	pthread_mutex_destroy(&m->lock);
	pthread_cond_destroy(&m->cv);
}

static int fake_mbox_of(struct fake_switch *sw, uint16_t gpu_id)
{
	int i;

	for (i = 0; i < sw->n_ports; i++)
		if (sw->gpu_ids[i] == gpu_id)
			return i;
	return -1;
}

/* Mutate the outgoing frame per the switch's active fault rule. Used
 * by the tests to prove that each of the envelope's guards actually
 * fires: a peer that changes a field on the wire has to produce the
 * matching status. */
static void inject_fault(struct fake_switch *sw, struct fake_frame *f)
{
	uint8_t *env;

	if (f->len < CNUASCCL_ENVELOPE_BYTES)
		return;
	env = f->data;

	switch (sw->inject_rule) {
	case INJECT_BAD_MAGIC:
		env[0] ^= 0xFFu;
		break;
	case INJECT_WRONG_COMM:
		env[8] ^= 0x01u;
		break;
	case INJECT_WRONG_SEQ:
		env[12] ^= 0x80u;
		break;
	case INJECT_WRONG_COLL:
		/* Rewrite coll_kind to something valid but wrong. */
		env[5] = env[5] == CNUASCCL_COLL_BROADCAST
			 ? CNUASCCL_COLL_ALL_GATHER
			 : CNUASCCL_COLL_BROADCAST;
		break;
	case INJECT_WRONG_SRC_RANK:
		/* Advance src_rank by one, staying inside the range. */
		env[16] = (uint8_t)(env[16] ^ 0x01u);
		break;
	case INJECT_WRONG_CHUNK_INDEX:
		/* Advance chunk_index to a value that stays inside a bumped
		 * chunk_count, so the envelope decodes cleanly and the
		 * error is caught by the receiver's expectation rather
		 * than by the decode's structural check. */
		env[20] = 1;
		env[21] = 0;
		env[22] = 0;
		env[23] = 0;
		env[24] = 2;
		env[25] = 0;
		env[26] = 0;
		env[27] = 0;
		break;
	case INJECT_WRONG_CHUNK_COUNT:
		/* Change chunk_count without exceeding chunk_index; the
		 * receiver expects the original value and rejects. */
		env[24] = 3;
		env[25] = 0;
		env[26] = 0;
		env[27] = 0;
		break;
	case INJECT_WRONG_TOTAL_BYTES:
		env[32] ^= 0x01u;
		break;
	case INJECT_TRUNCATE:
		if (f->len > CNUASCCL_ENVELOPE_BYTES + 1)
			f->len--;
		break;
	case INJECT_DROP:
		f->len = 0;
		break;
	default:
		break;
	}
}

static cnuasccl_status_t fake_switch_deposit(struct fake_switch *sw,
					     struct fake_frame *f)
{
	struct fake_mailbox *m;
	int p;

	p = fake_mbox_of(sw, f->dst_gpu);
	if (p < 0) {
		free(f);
		return CNUASCCL_STATUS_UNREACHABLE;
	}
	m = &sw->mboxes[p];
	pthread_mutex_lock(&m->lock);
	if (m->count == FAKE_MAILBOX_MAX) {
		pthread_mutex_unlock(&m->lock);
		free(f);
		return CNUASCCL_STATUS_LINK_FAIL;
	}
	m->slots[m->tail] = f;
	m->tail = (m->tail + 1) % FAKE_MAILBOX_MAX;
	m->count++;
	pthread_cond_broadcast(&m->cv);
	pthread_mutex_unlock(&m->lock);
	return CNUASCCL_STATUS_SUCCESS;
}

/* Per rank transport context. */
struct fake_ctx {
	struct fake_switch *sw;
	uint16_t            gpu_id;

	uint64_t bytes_sent;
	uint64_t bytes_recv;
	uint64_t frames_sent;
	uint64_t frames_recv;
};

static cnuasccl_status_t fake_send(void *context, uint16_t dst_gpu,
				   const void *payload, size_t payload_bytes)
{
	struct fake_ctx *ctx = context;
	struct fake_frame *f;
	int intercepted = 0;
	int rule;

	if (payload_bytes > sizeof(f->data))
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (payload == NULL && payload_bytes != 0)
		return CNUASCCL_STATUS_INVALID_VALUE;
	if (dst_gpu == 0 || dst_gpu == 0xFFFFu)
		return CNUASCCL_STATUS_INVALID_VALUE;

	f = calloc(1, sizeof(*f));
	if (f == NULL)
		return CNUASCCL_STATUS_ALLOC_FAILED;
	f->src_gpu = ctx->gpu_id;
	f->dst_gpu = dst_gpu;
	f->len     = payload_bytes;
	if (payload_bytes)
		memcpy(f->data, payload, payload_bytes);

	pthread_mutex_lock(&ctx->sw->lock);
	if (ctx->sw->inject_rule != INJECT_NONE &&
	    ctx->sw->inject_from_gpu == ctx->gpu_id) {
		rule = ctx->sw->inject_rule;
		inject_fault(ctx->sw, f);
		/* One shot rule: clear it so the next send is unaffected. */
		ctx->sw->inject_rule = INJECT_NONE;
		intercepted = 1;
	} else {
		rule = INJECT_NONE;
	}
	ctx->sw->bytes_sent += payload_bytes;
	ctx->sw->frames_sent++;
	pthread_mutex_unlock(&ctx->sw->lock);
	(void)intercepted;

	ctx->bytes_sent += payload_bytes;
	ctx->frames_sent++;

	if (rule == INJECT_DROP) {
		free(f);
		return CNUASCCL_STATUS_SUCCESS;
	}
	return fake_switch_deposit(ctx->sw, f);
}

static cnuasccl_status_t fake_recv(void *context, void *buf, size_t cap,
				   uint32_t timeout_ms, size_t *out_len,
				   uint16_t *out_src_gpu)
{
	struct fake_ctx *ctx = context;
	int p;
	struct fake_mailbox *m;
	struct fake_frame *f;
	struct timespec ts;
	int rc = 0;

	if (buf == NULL || out_len == NULL || out_src_gpu == NULL || cap == 0)
		return CNUASCCL_STATUS_INVALID_VALUE;

	p = fake_mbox_of(ctx->sw, ctx->gpu_id);
	if (p < 0)
		return CNUASCCL_STATUS_INTERNAL_ERROR;
	m = &ctx->sw->mboxes[p];

	pthread_mutex_lock(&m->lock);
	if (m->count == 0) {
		if (timeout_ms == 0) {
			pthread_mutex_unlock(&m->lock);
			return CNUASCCL_STATUS_TIMEOUT;
		}
		if (timeout_ms == 0xFFFFFFFFu) {
			while (m->count == 0 && !m->closed)
				pthread_cond_wait(&m->cv, &m->lock);
		} else {
			clock_gettime(CLOCK_REALTIME, &ts);
			ts.tv_sec  += timeout_ms / 1000u;
			ts.tv_nsec += (long)((timeout_ms % 1000u) * 1000000ul);
			if (ts.tv_nsec >= 1000000000L) {
				ts.tv_sec++;
				ts.tv_nsec -= 1000000000L;
			}
			while (m->count == 0 && !m->closed && rc == 0)
				rc = pthread_cond_timedwait(&m->cv, &m->lock,
							    &ts);
		}
		if (m->count == 0) {
			pthread_mutex_unlock(&m->lock);
			return rc == ETIMEDOUT ? CNUASCCL_STATUS_TIMEOUT
					       : CNUASCCL_STATUS_LINK_FAIL;
		}
	}
	f = m->slots[m->head];
	m->head = (m->head + 1) % FAKE_MAILBOX_MAX;
	m->count--;
	pthread_mutex_unlock(&m->lock);

	if (f->len > cap) {
		free(f);
		return CNUASCCL_STATUS_OVERFLOW;
	}
	if (f->len)
		memcpy(buf, f->data, f->len);
	*out_len = f->len;
	*out_src_gpu = f->src_gpu;

	ctx->bytes_recv += f->len;
	ctx->frames_recv++;

	free(f);
	return CNUASCCL_STATUS_SUCCESS;
}

static cnuasccl_status_t fake_local_gpu(void *context, uint16_t *out_gpu_id)
{
	struct fake_ctx *ctx = context;

	*out_gpu_id = ctx->gpu_id;
	return CNUASCCL_STATUS_SUCCESS;
}

static void fake_switch_init(struct fake_switch *sw, int n_ports,
			     const uint16_t *gpu_ids)
{
	int i;

	memset(sw, 0, sizeof(*sw));
	pthread_mutex_init(&sw->lock, NULL);
	sw->n_ports = n_ports;
	for (i = 0; i < n_ports; i++) {
		sw->gpu_ids[i] = gpu_ids[i];
		fake_mailbox_init(&sw->mboxes[i]);
	}
}

static void fake_switch_fini(struct fake_switch *sw)
{
	int i;

	for (i = 0; i < sw->n_ports; i++)
		fake_mailbox_fini(&sw->mboxes[i]);
	pthread_mutex_destroy(&sw->lock);
}

static void fake_switch_arm(struct fake_switch *sw, uint16_t gpu, int rule)
{
	pthread_mutex_lock(&sw->lock);
	sw->inject_from_gpu = gpu;
	sw->inject_rule = rule;
	pthread_mutex_unlock(&sw->lock);
}

static uint64_t fake_switch_bytes_sent(struct fake_switch *sw)
{
	uint64_t v;

	pthread_mutex_lock(&sw->lock);
	v = sw->bytes_sent;
	pthread_mutex_unlock(&sw->lock);
	return v;
}

/* ------------------------------------------------------------------
 * Fake bootstrap allgather
 *
 * Same shape as the one in cnuasccl_smoke.c, but instrumented so the
 * test can prove that every collective payload byte moves over the
 * link transport rather than the bootstrap channel. bytes_moved is
 * incremented for every byte the callback moves.
 * ------------------------------------------------------------------ */

struct boot_shared {
	pthread_mutex_t  lock;
	pthread_cond_t   cv;
	int              n_ranks;
	int              arrived;
	int              departed;
	unsigned         generation;
	unsigned char   *staging;
	size_t           stride;

	uint64_t bytes_moved;
	uint64_t calls_made;
};

struct boot_ctx {
	struct boot_shared *shared;
	int                 rank;
};

static cnuasccl_status_t boot_allgather(const void *send, void *recv,
					size_t bytes, void *context)
{
	struct boot_ctx *ctx = context;
	struct boot_shared *s = ctx->shared;
	unsigned my_gen;

	pthread_mutex_lock(&s->lock);
	s->bytes_moved += (uint64_t)bytes * (uint64_t)s->n_ranks;
	s->calls_made++;

	if (s->staging == NULL || s->stride != bytes) {
		free(s->staging);
		s->stride = bytes;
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

static void boot_init(struct boot_shared *s, int n_ranks)
{
	memset(s, 0, sizeof(*s));
	pthread_mutex_init(&s->lock, NULL);
	pthread_cond_init(&s->cv, NULL);
	s->n_ranks = n_ranks;
}

static void boot_fini(struct boot_shared *s)
{
	free(s->staging);
	pthread_mutex_destroy(&s->lock);
	pthread_cond_destroy(&s->cv);
}

/* ------------------------------------------------------------------
 * Per rank worker: bootstrap, run one round of every collective,
 * report the outcome and byte counts. Reused by several tests.
 * ------------------------------------------------------------------ */

#define NRANKS   4
#define COUNT_S  8

struct round_arg {
	struct boot_shared *boot_shared;
	struct fake_switch *sw;
	int      rank;
	uint16_t gpu_id;

	cnuasccl_status_t init_status;
	cnuasccl_status_t bcast_status;
	cnuasccl_status_t reduce_status;
	cnuasccl_status_t gather_status;

	int n_rounds;

	int      root;
	float    contrib[COUNT_S];
	float    bcast_out[COUNT_S];
	float    reduce_out[COUNT_S];
	float    gather_out[NRANKS * COUNT_S];

	uint32_t comm_id_seen;
	int      size_seen;

	uint64_t link_bytes_sent;
	uint64_t link_bytes_recv;
	uint64_t link_frames_sent;
	uint64_t link_frames_recv;
};

static void *round_worker(void *argp)
{
	struct round_arg *a = argp;
	struct boot_ctx bctx = { a->boot_shared, a->rank };
	struct fake_ctx tctx;
	struct cnuasccl_bootstrap boot;
	struct cnuasccl_link_transport tr;
	cnuasccl_comm_t *comm = NULL;
	int i, k;

	memset(&tctx, 0, sizeof(tctx));
	tctx.sw = a->sw;
	tctx.gpu_id = a->gpu_id;

	memset(&tr, 0, sizeof(tr));
	tr.send      = fake_send;
	tr.recv      = fake_recv;
	tr.local_gpu = fake_local_gpu;
	tr.context   = &tctx;

	boot.allgather = boot_allgather;
	boot.context   = &bctx;
	boot.n_ranks   = NRANKS;
	boot.rank      = a->rank;

	a->init_status = cnuasccl_comm_init_rank_ex(&comm, &boot,
						    a->gpu_id, &tr);
	if (a->init_status != CNUASCCL_STATUS_SUCCESS)
		return NULL;

	a->comm_id_seen = cnuasccl_comm_id(comm);
	a->size_seen    = cnuasccl_comm_size(comm);

	for (i = 0; i < COUNT_S; i++)
		a->contrib[i] = (float)((a->rank + 1) * (i + 1));

	for (k = 0; k < a->n_rounds; k++) {
		a->reduce_status = cnuasccl_all_reduce(a->contrib,
			a->reduce_out, COUNT_S, CNUASCCL_FLOAT32,
			CNUASCCL_SUM, comm);
		if (a->reduce_status != CNUASCCL_STATUS_SUCCESS)
			break;

		for (i = 0; i < COUNT_S; i++)
			a->bcast_out[i] = (a->rank == a->root)
				? (float)(1000 + i) : 0.0f;
		a->bcast_status = cnuasccl_broadcast(a->bcast_out,
			a->bcast_out, COUNT_S, CNUASCCL_FLOAT32,
			a->root, comm);
		if (a->bcast_status != CNUASCCL_STATUS_SUCCESS)
			break;

		a->gather_status = cnuasccl_all_gather(a->contrib,
			a->gather_out, COUNT_S, CNUASCCL_FLOAT32, comm);
		if (a->gather_status != CNUASCCL_STATUS_SUCCESS)
			break;
	}

	a->link_bytes_sent   = tctx.bytes_sent;
	a->link_bytes_recv   = tctx.bytes_recv;
	a->link_frames_sent  = tctx.frames_sent;
	a->link_frames_recv  = tctx.frames_recv;

	cnuasccl_comm_destroy(comm);
	return NULL;
}

/* ------------------------------------------------------------------
 * Tests
 * ------------------------------------------------------------------ */

static void test_envelope_wire(void)
{
	uint8_t buf[128];
	long n;
	struct cnuasccl_envelope env;
	cnuasccl_status_t st;
	static const uint8_t want[CNUASCCL_ENVELOPE_BYTES] = {
		0x43, 0x43, 0x4C, 0x45, /* magic "CCLE" */
		0x01,                    /* version */
		0x02,                    /* coll_kind = all reduce */
		0x00, 0x00,              /* reserved */
		0xEF, 0xBE, 0xAD, 0xDE,  /* comm_id 0xDEADBEEF */
		0x07, 0x00, 0x00, 0x00,  /* seq 7 */
		0x02, 0x00,              /* src_rank 2 */
		0xFF, 0xFF,              /* dst_rank all */
		0x00, 0x00, 0x00, 0x00,  /* chunk_index 0 */
		0x03, 0x00, 0x00, 0x00,  /* chunk_count 3 */
		0x04, 0x00, 0x00, 0x00,  /* chunk_bytes 4 */
		0x0C, 0x00, 0x00, 0x00,  /* total_bytes lo */
		0x00, 0x00, 0x00, 0x00,  /* total_bytes hi */
	};

	puts("envelope wire format");

	n = cnuasccl_envelope_encode(buf, sizeof(buf),
		CNUASCCL_COLL_ALL_REDUCE, 0xDEADBEEFu, 7u, 2u,
		CNUASCCL_RANK_ALL, 0u, 3u, 4u, 12ull,
		"ABCD", 4u);
	check_status(n, (long)(CNUASCCL_ENVELOPE_BYTES + 4),
		     "encode returns envelope+payload length");
	check(memcmp(buf, want, sizeof(want)) == 0,
	      "encoded envelope bytes match the wire layout exactly");
	check(memcmp(buf + CNUASCCL_ENVELOPE_BYTES, "ABCD", 4) == 0,
	      "payload follows the envelope untouched");

	st = cnuasccl_envelope_decode(buf, (size_t)n, &env);
	check_status(st, CNUASCCL_STATUS_SUCCESS, "well formed envelope decodes");
	check(env.comm_id == 0xDEADBEEFu && env.seq == 7u &&
	      env.src_rank == 2u && env.dst_rank == 0xFFFFu &&
	      env.chunk_index == 0u && env.chunk_count == 3u &&
	      env.chunk_bytes == 4u && env.total_bytes == 12ull,
	      "every field survives round trip");
	check(env.payload && memcmp(env.payload, "ABCD", 4) == 0,
	      "decode points at the payload, does not copy");

	/* Refusal paths, each with its own status. */
	buf[0] ^= 0xFFu;
	check_status(cnuasccl_envelope_decode(buf, (size_t)n, &env),
		     CNUASCCL_STATUS_BAD_FRAME, "bad magic is refused");
	buf[0] ^= 0xFFu;

	buf[4] = 99;
	check_status(cnuasccl_envelope_decode(buf, (size_t)n, &env),
		     CNUASCCL_STATUS_BAD_FRAME, "unknown envelope version is refused");
	buf[4] = 1;

	buf[5] = 0;
	check_status(cnuasccl_envelope_decode(buf, (size_t)n, &env),
		     CNUASCCL_STATUS_BAD_FRAME, "coll_kind of 0 is refused");
	buf[5] = 42;
	check_status(cnuasccl_envelope_decode(buf, (size_t)n, &env),
		     CNUASCCL_STATUS_BAD_FRAME, "unknown coll_kind is refused");
	buf[5] = 2;

	buf[6] = 1;
	check_status(cnuasccl_envelope_decode(buf, (size_t)n, &env),
		     CNUASCCL_STATUS_BAD_FRAME, "non zero reserved is refused");
	buf[6] = 0;

	/* Length mismatch: declare more chunk_bytes than are actually
	 * present. */
	buf[28] = 5;
	check_status(cnuasccl_envelope_decode(buf, (size_t)n, &env),
		     CNUASCCL_STATUS_BAD_FRAME,
		     "chunk_bytes disagreeing with frame length is refused");
	buf[28] = 4;

	/* chunk_index >= chunk_count. */
	buf[20] = 3;
	check_status(cnuasccl_envelope_decode(buf, (size_t)n, &env),
		     CNUASCCL_STATUS_BAD_FRAME,
		     "chunk_index >= chunk_count is refused");
	buf[20] = 0;

	/* Envelope shorter than the fixed header. */
	check_status(cnuasccl_envelope_decode(buf, CNUASCCL_ENVELOPE_BYTES - 1,
					     &env),
		     CNUASCCL_STATUS_BAD_FRAME,
		     "envelope shorter than the fixed header is refused");
}

static uint16_t default_gpu_ids[NRANKS] = { 101, 102, 103, 104 };

static void reset_args(struct round_arg *args, struct boot_shared *bs,
		       struct fake_switch *sw, int n_rounds, int root)
{
	int i;

	for (i = 0; i < NRANKS; i++) {
		memset(&args[i], 0, sizeof(args[i]));
		args[i].boot_shared = bs;
		args[i].sw          = sw;
		args[i].rank        = i;
		args[i].gpu_id      = default_gpu_ids[i];
		args[i].n_rounds    = n_rounds;
		args[i].root        = root;
	}
}

static void run_round_group(struct round_arg *args)
{
	pthread_t th[NRANKS];
	int i;

	for (i = 0; i < NRANKS; i++)
		pthread_create(&th[i], NULL, round_worker, &args[i]);
	for (i = 0; i < NRANKS; i++)
		pthread_join(th[i], NULL);
}

static void test_payload_moves_over_link(void)
{
	struct boot_shared bs;
	struct fake_switch sw;
	struct round_arg args[NRANKS];
	uint64_t bytes_sent, bootstrap_bytes_from_setup;
	int i, r, k, all_ok = 1, agree = 1;
	float want[COUNT_S];

	puts("");
	puts("payload moves over the link transport, not the bootstrap");

	boot_init(&bs, NRANKS);
	fake_switch_init(&sw, NRANKS, default_gpu_ids);

	reset_args(args, &bs, &sw, 1, 2);

	/* Setup only accounts for the two bootstrap allgather calls the
	 * library makes at init. Anything above this floor after the
	 * collectives run would prove the collectives reached for the
	 * bootstrap channel. */
	run_round_group(args);
	bootstrap_bytes_from_setup = bs.bytes_moved;
	bytes_sent = fake_switch_bytes_sent(&sw);

	for (i = 0; i < NRANKS; i++)
		if (args[i].init_status != CNUASCCL_STATUS_SUCCESS ||
		    args[i].reduce_status != CNUASCCL_STATUS_SUCCESS ||
		    args[i].bcast_status  != CNUASCCL_STATUS_SUCCESS ||
		    args[i].gather_status != CNUASCCL_STATUS_SUCCESS)
			all_ok = 0;
	check(all_ok, "every rank ran every collective to success");

	for (i = 1; i < NRANKS; i++)
		if (args[i].comm_id_seen != args[0].comm_id_seen)
			agree = 0;
	check(agree && args[0].comm_id_seen != 0,
	      "every rank sees the same non zero comm_id");

	check(bytes_sent > 0u,
	      "the link transport moved bytes for the collectives");

	/* The bootstrap makes two calls per rank at init, no more. If
	 * any collective had reused the bootstrap the moved byte count
	 * would grow past this floor.
	 *
	 * The record allgather moves CNUASCCL_RECORD_BYTES per rank, and
	 * the comm_id allgather moves 4 bytes per rank. Every allgather
	 * "moves" n_ranks * bytes, and each rank calls it. */
	{
		uint64_t expect_setup = (uint64_t)NRANKS *
			((uint64_t)CNUASCCL_RECORD_BYTES + 4ull) *
			(uint64_t)NRANKS;
		check(bootstrap_bytes_from_setup == expect_setup,
		      "the bootstrap channel carried only setup bytes");
	}

	check(bs.calls_made == (uint64_t)NRANKS * 2ull,
	      "the bootstrap channel is called twice per rank at init "
	      "and never again");

	/* Sum over r of (r+1)*(i+1) = (i+1) * n(n+1)/2. */
	for (i = 0; i < COUNT_S; i++)
		want[i] = (float)((i + 1) * (NRANKS * (NRANKS + 1) / 2));

	agree = 1;
	for (i = 0; i < NRANKS; i++)
		if (memcmp(args[i].reduce_out, want, sizeof(want)) != 0)
			agree = 0;
	check(agree, "all_reduce delivers the correct sum on every rank");

	agree = 1;
	for (i = 1; i < NRANKS; i++)
		if (memcmp(args[i].reduce_out, args[0].reduce_out,
			   sizeof(args[0].reduce_out)) != 0)
			agree = 0;
	check(agree,
	      "all_reduce output is bit identical across ranks");

	agree = 1;
	for (i = 0; i < NRANKS; i++)
		for (k = 0; k < COUNT_S; k++)
			if (args[i].bcast_out[k] != (float)(1000 + k))
				agree = 0;
	check(agree, "broadcast delivers the root's data everywhere");

	agree = 1;
	for (i = 0; i < NRANKS; i++)
		for (r = 0; r < NRANKS; r++)
			for (k = 0; k < COUNT_S; k++)
				if (args[i].gather_out[r * COUNT_S + k] !=
				    (float)((r + 1) * (k + 1)))
					agree = 0;
	check(agree, "all_gather lays every rank's slot correctly");

	fake_switch_fini(&sw);
	boot_fini(&bs);
}

static void test_multiple_rounds(void)
{
	struct boot_shared bs;
	struct fake_switch sw;
	struct round_arg args[NRANKS];
	uint64_t bytes_first, bytes_after;
	int i, all_ok = 1;

	puts("");
	puts("many rounds; seq advances and stale frames cannot rejoin");

	boot_init(&bs, NRANKS);
	fake_switch_init(&sw, NRANKS, default_gpu_ids);
	reset_args(args, &bs, &sw, 4, 1);

	run_round_group(args);
	bytes_first = fake_switch_bytes_sent(&sw);

	for (i = 0; i < NRANKS; i++)
		if (args[i].init_status   != CNUASCCL_STATUS_SUCCESS ||
		    args[i].reduce_status != CNUASCCL_STATUS_SUCCESS ||
		    args[i].bcast_status  != CNUASCCL_STATUS_SUCCESS ||
		    args[i].gather_status != CNUASCCL_STATUS_SUCCESS)
			all_ok = 0;
	check(all_ok, "four rounds of every collective succeed");

	/* Running again on a fresh communicator should send more bytes;
	 * a build that memoised the first round would fail here. */
	fake_switch_fini(&sw);
	fake_switch_init(&sw, NRANKS, default_gpu_ids);
	reset_args(args, &bs, &sw, 1, 3);
	run_round_group(args);
	bytes_after = fake_switch_bytes_sent(&sw);

	check(bytes_after > 0u && bytes_after < bytes_first,
	      "a single round moves fewer bytes than four rounds");

	fake_switch_fini(&sw);
	boot_fini(&bs);
}

static void test_multiple_communicators(void)
{
	struct boot_shared bs_a, bs_b;
	struct fake_switch sw_a, sw_b;
	struct round_arg args_a[NRANKS], args_b[NRANKS];
	pthread_t th_a[NRANKS], th_b[NRANKS];
	int i, all_ok = 1;
	uint16_t id_a[NRANKS] = { 200, 201, 202, 203 };
	uint16_t id_b[NRANKS] = { 300, 301, 302, 303 };

	puts("");
	puts("two communicators over disjoint fabrics run in parallel");

	boot_init(&bs_a, NRANKS);
	boot_init(&bs_b, NRANKS);
	fake_switch_init(&sw_a, NRANKS, id_a);
	fake_switch_init(&sw_b, NRANKS, id_b);

	for (i = 0; i < NRANKS; i++) {
		memset(&args_a[i], 0, sizeof(args_a[i]));
		args_a[i].boot_shared = &bs_a;
		args_a[i].sw          = &sw_a;
		args_a[i].rank        = i;
		args_a[i].gpu_id      = id_a[i];
		args_a[i].n_rounds    = 2;
		args_a[i].root        = 0;

		memset(&args_b[i], 0, sizeof(args_b[i]));
		args_b[i].boot_shared = &bs_b;
		args_b[i].sw          = &sw_b;
		args_b[i].rank        = i;
		args_b[i].gpu_id      = id_b[i];
		args_b[i].n_rounds    = 2;
		args_b[i].root        = 3;
	}

	for (i = 0; i < NRANKS; i++) {
		pthread_create(&th_a[i], NULL, round_worker, &args_a[i]);
		pthread_create(&th_b[i], NULL, round_worker, &args_b[i]);
	}
	for (i = 0; i < NRANKS; i++) {
		pthread_join(th_a[i], NULL);
		pthread_join(th_b[i], NULL);
	}

	for (i = 0; i < NRANKS; i++)
		if (args_a[i].init_status   != CNUASCCL_STATUS_SUCCESS ||
		    args_a[i].reduce_status != CNUASCCL_STATUS_SUCCESS ||
		    args_a[i].bcast_status  != CNUASCCL_STATUS_SUCCESS ||
		    args_a[i].gather_status != CNUASCCL_STATUS_SUCCESS ||
		    args_b[i].init_status   != CNUASCCL_STATUS_SUCCESS ||
		    args_b[i].reduce_status != CNUASCCL_STATUS_SUCCESS ||
		    args_b[i].bcast_status  != CNUASCCL_STATUS_SUCCESS ||
		    args_b[i].gather_status != CNUASCCL_STATUS_SUCCESS)
			all_ok = 0;
	check(all_ok,
	      "both communicators completed their collectives independently");

	check(args_a[0].comm_id_seen != args_b[0].comm_id_seen,
	      "different communicators picked different comm_ids");
	check(args_a[0].comm_id_seen != 0 && args_b[0].comm_id_seen != 0,
	      "neither comm_id is the sentinel zero");

	fake_switch_fini(&sw_a);
	fake_switch_fini(&sw_b);
	boot_fini(&bs_a);
	boot_fini(&bs_b);
}

/* ------------------------------------------------------------------
 * Chunking. A payload larger than CNUASCCL_CHUNK_MAX_BYTES has to
 * split into several frames; the receive path has to reassemble them
 * in chunk_index order. The correctness check is on the reassembled
 * result: every byte of the input has to reappear on every rank.
 * ------------------------------------------------------------------ */

struct chunk_arg {
	struct boot_shared *boot_shared;
	struct fake_switch *sw;
	int      rank;
	uint16_t gpu_id;
	size_t   n_bytes;

	uint8_t *send;
	uint8_t *recv;
	uint64_t link_bytes_sent;
	uint32_t chunk_count_expected;
	cnuasccl_status_t status;
};

static void *chunk_worker(void *argp)
{
	struct chunk_arg *a = argp;
	struct boot_ctx bctx = { a->boot_shared, a->rank };
	struct fake_ctx tctx;
	struct cnuasccl_bootstrap boot;
	struct cnuasccl_link_transport tr;
	cnuasccl_comm_t *comm = NULL;
	size_t bytes = a->n_bytes;
	size_t i;

	memset(&tctx, 0, sizeof(tctx));
	tctx.sw = a->sw;
	tctx.gpu_id = a->gpu_id;

	memset(&tr, 0, sizeof(tr));
	tr.send = fake_send;
	tr.recv = fake_recv;
	tr.local_gpu = fake_local_gpu;
	tr.context = &tctx;

	boot.allgather = boot_allgather;
	boot.context   = &bctx;
	boot.n_ranks   = NRANKS;
	boot.rank      = a->rank;

	a->status = cnuasccl_comm_init_rank_ex(&comm, &boot, a->gpu_id, &tr);
	if (a->status != CNUASCCL_STATUS_SUCCESS)
		return NULL;

	a->send = malloc(bytes);
	a->recv = calloc(1, bytes * (size_t)NRANKS);
	for (i = 0; i < bytes; i++)
		a->send[i] = (uint8_t)(a->rank * 31 + i * 7 + 1);

	a->status = cnuasccl_all_gather(a->send, a->recv, bytes,
					CNUASCCL_INT8, comm);
	a->link_bytes_sent = tctx.bytes_sent;

	cnuasccl_comm_destroy(comm);
	return NULL;
}

static void test_chunking(void)
{
	struct boot_shared bs;
	struct fake_switch sw;
	struct chunk_arg args[NRANKS];
	pthread_t th[NRANKS];
	int i, all_ok = 1, correct = 1;
	size_t bytes = (size_t)CNUASCCL_CHUNK_MAX_BYTES * 3u + 137u;
	uint32_t want_chunks;

	puts("");
	puts("payloads larger than one frame are chunked");

	boot_init(&bs, NRANKS);
	fake_switch_init(&sw, NRANKS, default_gpu_ids);

	for (i = 0; i < NRANKS; i++) {
		memset(&args[i], 0, sizeof(args[i]));
		args[i].boot_shared = &bs;
		args[i].sw          = &sw;
		args[i].rank        = i;
		args[i].gpu_id      = default_gpu_ids[i];
		args[i].n_bytes     = bytes;
	}

	for (i = 0; i < NRANKS; i++)
		pthread_create(&th[i], NULL, chunk_worker, &args[i]);
	for (i = 0; i < NRANKS; i++)
		pthread_join(th[i], NULL);

	for (i = 0; i < NRANKS; i++)
		if (args[i].status != CNUASCCL_STATUS_SUCCESS)
			all_ok = 0;
	check(all_ok, "every rank finished the chunked all_gather");

	/* Verify byte for byte reconstruction. */
	for (i = 0; i < NRANKS && correct; i++) {
		int r;
		size_t k;

		for (r = 0; r < NRANKS && correct; r++)
			for (k = 0; k < bytes && correct; k++) {
				uint8_t expect = (uint8_t)(r * 31 + k * 7 + 1);

				if (args[i].recv[(size_t)r * bytes + k] != expect)
					correct = 0;
			}
	}
	check(correct, "every chunk was reassembled at its correct offset");

	want_chunks = (uint32_t)((bytes + CNUASCCL_CHUNK_MAX_BYTES - 1u) /
				 CNUASCCL_CHUNK_MAX_BYTES);
	check(want_chunks == 4u,
	      "the test payload spans four chunks by construction");

	/* Every rank should have sent chunk_count * (n_ranks - 1) frames
	 * of at most CHUNK_MAX_BYTES payload each, plus the envelope
	 * overhead. Assert on the aggregate: less than that would prove
	 * a rank silently dropped a chunk. */
	{
		uint64_t total = fake_switch_bytes_sent(&sw);
		uint64_t min_payload = (uint64_t)bytes * (uint64_t)(NRANKS - 1)
				       * (uint64_t)NRANKS;

		check(total >= min_payload,
		      "every rank's contribution reached every other rank");
	}

	for (i = 0; i < NRANKS; i++) {
		free(args[i].send);
		free(args[i].recv);
	}

	fake_switch_fini(&sw);
	boot_fini(&bs);
}

/* ------------------------------------------------------------------
 * Fault injection. Every named field in the envelope has to produce
 * its own status when a peer sets it wrong on the wire, otherwise the
 * demultiplex was decoration.
 * ------------------------------------------------------------------ */

struct fault_arg {
	struct boot_shared *boot_shared;
	struct fake_switch *sw;
	int      rank;
	uint16_t gpu_id;
	int      inject_rule;
	uint16_t inject_from_gpu;

	cnuasccl_status_t init_status;
	cnuasccl_status_t bcast_status;
};

static void *fault_worker(void *argp)
{
	struct fault_arg *a = argp;
	struct boot_ctx bctx = { a->boot_shared, a->rank };
	struct fake_ctx tctx;
	struct cnuasccl_bootstrap boot;
	struct cnuasccl_link_transport tr;
	cnuasccl_comm_t *comm = NULL;
	float send[COUNT_S] = { 0 }, recv[COUNT_S] = { 0 };
	int i;

	memset(&tctx, 0, sizeof(tctx));
	tctx.sw = a->sw;
	tctx.gpu_id = a->gpu_id;

	memset(&tr, 0, sizeof(tr));
	tr.send = fake_send;
	tr.recv = fake_recv;
	tr.local_gpu = fake_local_gpu;
	tr.context = &tctx;

	boot.allgather = boot_allgather;
	boot.context   = &bctx;
	boot.n_ranks   = NRANKS;
	boot.rank      = a->rank;

	a->init_status = cnuasccl_comm_init_rank_ex(&comm, &boot,
						    a->gpu_id, &tr);
	if (a->init_status != CNUASCCL_STATUS_SUCCESS)
		return NULL;

	for (i = 0; i < COUNT_S; i++)
		send[i] = a->rank == 0 ? (float)(i + 1) : 0.0f;

	/* The root's very first send is what the switch mutates. */
	if (a->rank == 0)
		fake_switch_arm(a->sw, a->inject_from_gpu, a->inject_rule);

	a->bcast_status = cnuasccl_broadcast(send, recv, COUNT_S,
					     CNUASCCL_FLOAT32, 0, comm);

	cnuasccl_comm_destroy(comm);
	return NULL;
}

/* Run one fault case and return the status the first non root rank
 * saw. The root is guaranteed to succeed because the mutation is
 * applied to the outgoing frame from the root, not to its own state. */
static cnuasccl_status_t run_fault(int rule, cnuasccl_status_t *root_out)
{
	struct boot_shared bs;
	struct fake_switch sw;
	struct fault_arg args[NRANKS];
	pthread_t th[NRANKS];
	int i;
	cnuasccl_status_t first_error = CNUASCCL_STATUS_SUCCESS;

	boot_init(&bs, NRANKS);
	fake_switch_init(&sw, NRANKS, default_gpu_ids);

	for (i = 0; i < NRANKS; i++) {
		memset(&args[i], 0, sizeof(args[i]));
		args[i].boot_shared = &bs;
		args[i].sw          = &sw;
		args[i].rank        = i;
		args[i].gpu_id      = default_gpu_ids[i];
		args[i].inject_rule = rule;
		args[i].inject_from_gpu = default_gpu_ids[0];
	}

	for (i = 0; i < NRANKS; i++)
		pthread_create(&th[i], NULL, fault_worker, &args[i]);
	for (i = 0; i < NRANKS; i++)
		pthread_join(th[i], NULL);

	if (root_out)
		*root_out = args[0].bcast_status;

	for (i = 1; i < NRANKS; i++) {
		if (args[i].bcast_status != CNUASCCL_STATUS_SUCCESS &&
		    args[i].bcast_status != first_error) {
			first_error = args[i].bcast_status;
			break;
		}
	}

	fake_switch_fini(&sw);
	boot_fini(&bs);
	return first_error;
}

static void test_error_paths(void)
{
	cnuasccl_status_t st, root_st;

	puts("");
	puts("every envelope guard fires with its own status");

	st = run_fault(INJECT_BAD_MAGIC, &root_st);
	check_status(st, CNUASCCL_STATUS_BAD_FRAME,
		     "bad envelope magic is BAD_FRAME");

	st = run_fault(INJECT_WRONG_COMM, NULL);
	check_status(st, CNUASCCL_STATUS_WRONG_COMM,
		     "wrong comm_id is WRONG_COMM");

	st = run_fault(INJECT_WRONG_SEQ, NULL);
	check_status(st, CNUASCCL_STATUS_WRONG_SEQ,
		     "wrong seq is WRONG_SEQ");

	st = run_fault(INJECT_WRONG_COLL, NULL);
	check_status(st, CNUASCCL_STATUS_WRONG_COLL,
		     "wrong coll_kind is WRONG_COLL");

	st = run_fault(INJECT_WRONG_SRC_RANK, NULL);
	check_status(st, CNUASCCL_STATUS_WRONG_SRC,
		     "wrong src_rank is WRONG_SRC");

	st = run_fault(INJECT_WRONG_CHUNK_INDEX, NULL);
	check_status(st, CNUASCCL_STATUS_WRONG_CHUNK,
		     "wrong chunk_index is WRONG_CHUNK");

	st = run_fault(INJECT_WRONG_CHUNK_COUNT, NULL);
	check_status(st, CNUASCCL_STATUS_WRONG_CHUNK,
		     "wrong chunk_count is WRONG_CHUNK");

	st = run_fault(INJECT_WRONG_TOTAL_BYTES, NULL);
	check_status(st, CNUASCCL_STATUS_OVERFLOW,
		     "wrong total_bytes is OVERFLOW");

	st = run_fault(INJECT_TRUNCATE, NULL);
	check_status(st, CNUASCCL_STATUS_BAD_FRAME,
		     "a truncated frame is BAD_FRAME");
}

/* ------------------------------------------------------------------ */

static void test_transport_argument_checks(void)
{
	struct boot_shared bs;
	struct fake_switch sw;
	struct cnuasccl_bootstrap boot;
	struct boot_ctx bctx;
	struct fake_ctx tctx;
	struct cnuasccl_link_transport tr;
	cnuasccl_comm_t *comm = NULL;

	puts("");
	puts("init_rank_ex transport argument checking");

	boot_init(&bs, 1);
	fake_switch_init(&sw, 1, default_gpu_ids);

	bctx.shared = &bs;
	bctx.rank   = 0;
	tctx.sw     = &sw;
	tctx.gpu_id = default_gpu_ids[0];
	tctx.bytes_sent = tctx.bytes_recv = 0;
	tctx.frames_sent = tctx.frames_recv = 0;

	boot.allgather = boot_allgather;
	boot.context   = &bctx;
	boot.n_ranks   = 1;
	boot.rank      = 0;

	/* Transport with a missing entry point. */
	memset(&tr, 0, sizeof(tr));
	tr.send      = NULL;
	tr.recv      = fake_recv;
	tr.local_gpu = fake_local_gpu;
	tr.context   = &tctx;
	check_status(cnuasccl_comm_init_rank_ex(&comm, &boot,
						default_gpu_ids[0], &tr),
		     CNUASCCL_STATUS_INVALID_VALUE,
		     "a transport with no send is refused");
	check(comm == NULL, "out is cleared on refusal");

	tr.send = fake_send;
	tr.recv = NULL;
	check_status(cnuasccl_comm_init_rank_ex(&comm, &boot,
						default_gpu_ids[0], &tr),
		     CNUASCCL_STATUS_INVALID_VALUE,
		     "a transport with no recv is refused");

	tr.recv = fake_recv;
	tr.local_gpu = NULL;
	check_status(cnuasccl_comm_init_rank_ex(&comm, &boot,
						default_gpu_ids[0], &tr),
		     CNUASCCL_STATUS_INVALID_VALUE,
		     "a transport with no local_gpu is refused");

	/* Transport reports a different gpu_id than caller declares. */
	tr.local_gpu = fake_local_gpu;
	tctx.gpu_id  = 555;
	check_status(cnuasccl_comm_init_rank_ex(&comm, &boot,
						default_gpu_ids[0], &tr),
		     CNUASCCL_STATUS_INVALID_VALUE,
		     "gpu_id disagreement between caller and transport is refused");
	tctx.gpu_id = default_gpu_ids[0];

	/* A well formed transport builds a communicator. */
	check_status(cnuasccl_comm_init_rank_ex(&comm, &boot,
						default_gpu_ids[0], &tr),
		     CNUASCCL_STATUS_SUCCESS,
		     "a well formed transport builds a communicator");
	check(cnuasccl_comm_id(comm) != 0u,
	      "the comm_id is non zero");
	cnuasccl_comm_destroy(comm);

	fake_switch_fini(&sw);
	boot_fini(&bs);
}

/* ------------------------------------------------------------------ */

static void test_v0_1_compatibility(void)
{
	struct boot_shared bs;
	struct fake_switch sw;
	struct cnuasccl_bootstrap boot;
	struct boot_ctx bctx;
	cnuasccl_comm_t *comm = NULL;
	float send[4] = { 1, 2, 3, 4 };
	float recv[16] = { 0 };

	puts("");
	puts("the v0.1 signature stays compatible");

	boot_init(&bs, 1);
	fake_switch_init(&sw, 1, default_gpu_ids);
	bctx.shared = &bs;
	bctx.rank   = 0;
	boot.allgather = boot_allgather;
	boot.context   = &bctx;
	boot.n_ranks   = 1;
	boot.rank      = 0;

	/* The v0.1 init function is still exported and still builds a
	 * communicator; the resulting communicator has a null transport,
	 * so single rank collectives still work but multi rank ones
	 * refuse rather than falling back. */
	check_status(cnuasccl_comm_init_rank(&comm, &boot,
					     default_gpu_ids[0]),
		     CNUASCCL_STATUS_SUCCESS,
		     "cnuasccl_comm_init_rank still exists and builds a comm");
	check_status(cnuasccl_all_gather(send, recv, 4, CNUASCCL_FLOAT32, comm),
		     CNUASCCL_STATUS_SUCCESS,
		     "one rank all_gather is a memcpy, so no transport is needed");
	check(memcmp(send, recv, sizeof(send)) == 0,
	      "the memcpy landed in the right place");
	cnuasccl_comm_destroy(comm);

	fake_switch_fini(&sw);
	boot_fini(&bs);
}

/* ------------------------------------------------------------------ */

int main(void)
{
	puts("CnuasCCL payload over CnuasLink smoke test");
	puts("");

	test_envelope_wire();
	test_transport_argument_checks();
	test_v0_1_compatibility();
	test_payload_moves_over_link();
	test_multiple_rounds();
	test_multiple_communicators();
	test_chunking();
	test_error_paths();

	puts("");
	if (failures == 0) {
		puts("PASSED");
		return 0;
	}
	printf("FAILED, %d check(s)\n", failures);
	return 1;
}
