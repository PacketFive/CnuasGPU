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

