/*
 * cnuasdev_hostdev_fake_smoke - host character-device backend against a
 * fake driver.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * The library half of the host character-device path, exercised on a
 * build machine with no kernel module. libcnuasdev routes that backend
 * through the syscall table in cnuasdev_priv.h, so this file supplies a
 * table that implements the driver's documented semantics in process
 * memory: the same ioctl numbers, the same request structures, the same
 * validators (taken from the driver header, not restated) and the same
 * error vocabulary.
 *
 * What this proves that the gated integration test cannot: every error
 * and refusal path, on every machine, in the ordinary host suite. What
 * it deliberately does not prove: that the kernel behaves this way. The
 * gated test cnuasgpu_host_device_smoke does that against the real
 * module, and the shared validators are what keep the two honest about
 * the same rules.
 *
 * The library sources are compiled directly rather than linked from the
 * shared object, for the same reason the other unit tests do it: a
 * failure is then attributable to the code under test rather than to a
 * stale artefact.
 */
#include "../libcnuasdev/cnuasdev.h"
#include "../libcnuasdev/cnuasdev_priv.h"

#define CNUASGPU_HOST_UAPI_ONLY
#include "../../driver/cnuasgpu_host.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int checks;
static int failures;

#define CHECK(cond, what)                                                 \
	do {                                                              \
		checks++;                                                 \
		if (!(cond)) {                                            \
			printf("FAIL %s (%s:%d)\n", what, __FILE__,       \
			       __LINE__);                                 \
			failures++;                                       \
		}                                                         \
	} while (0)

#define FAKE_FD       77
#define FAKE_ARENA    (1u << 20)
#define FAKE_PAGE     4096u
#define FAKE_CQ_SLOTS 64

/* ---- The fake driver ------------------------------------------------- */

static struct fake_driver {
	unsigned char arena[FAKE_ARENA];
	uint64_t next_offset;
	uint64_t used;
	uint64_t pinned;
	uint64_t pinned_max;
	uint32_t caps;
	uint32_t queue_depth;
	uint32_t batch_max;

	struct cnuasgpu_host_completion cq[FAKE_CQ_SLOTS];
	unsigned int cq_count;
	uint64_t next_seq;

	int pci_node_present;
	int host_node_present;
	int open_calls;
	int close_calls;
	int caps_answers;      /* fail the caps ioctl when zero */
	uint64_t busy_offset;  /* free of this offset reports EBUSY */
	int last_export_fd;
} fake;

static void fake_reset(void)
{
	memset(&fake, 0, sizeof(fake));
	fake.pinned_max = 64u * 1024u;
	fake.caps = CNUASGPU_HOST_CAP_ZEROCOPY | CNUASGPU_HOST_CAP_PINNED |
	            CNUASGPU_HOST_CAP_DMABUF | CNUASGPU_HOST_CAP_ASYNC;
	fake.queue_depth = 8;
	fake.batch_max = 4;
	fake.host_node_present = 1;
	fake.caps_answers = 1;
	fake.busy_offset = UINT64_MAX;
	fake.last_export_fd = -1;
}

static int fake_exists(const char *path)
{
	if (strncmp(path, "/dev/cnuasgpu_host", 18) == 0)
		return fake.host_node_present;
	if (strncmp(path, "/dev/cnuasgpu", 13) == 0)
		return fake.pci_node_present;
	return 0;
}

static int fake_open(const char *path, int flags)
{
	(void)flags;
	if (!fake_exists(path)) {
		errno = ENOENT;
		return -1;
	}
	fake.open_calls++;
	return FAKE_FD;
}

static int fake_close(int fd)
{
	if (fd != FAKE_FD) {
		errno = EBADF;
		return -1;
	}
	fake.close_calls++;
	return 0;
}

static void *fake_mmap(void *addr, size_t length, int prot, int flags, int fd,
                       off_t offset)
{
	(void)addr;
	(void)prot;
	(void)flags;
	if (fd != FAKE_FD || (uint64_t)offset + length > FAKE_ARENA) {
		errno = EINVAL;
		return MAP_FAILED;
	}
	/* An interior pointer into the fake arena, which is what makes a
	 * mapping and a copy visibly the same memory. It is not a real
	 * mapping, so nothing here calls cnuasdev_munmap on it; the gated
	 * test covers the real one. */
	return fake.arena + offset;
}

static int fake_munmap(void *addr, size_t length)
{
	(void)addr;
	(void)length;
	return 0;
}

static int fake_cq_push(uint64_t seq, uint64_t user_data, uint32_t opcode,
                        int32_t result)
{
	if (fake.cq_count >= FAKE_CQ_SLOTS)
		return -1;
	fake.cq[fake.cq_count].seq = seq;
	fake.cq[fake.cq_count].user_data = user_data;
	fake.cq[fake.cq_count].opcode = opcode;
	fake.cq[fake.cq_count].result = result;
	fake.cq_count++;
	return 0;
}

static int32_t fake_exec(const struct cnuasgpu_host_op *op)
{
	switch (op->opcode) {
	case CNUASGPU_HOST_OP_NOP:
	case CNUASGPU_HOST_OP_BARRIER:
		return 0;
	case CNUASGPU_HOST_OP_COPY_H2D:
		memcpy(fake.arena + op->dev_offset,
		       (const void *)(uintptr_t)op->src, op->size);
		return 0;
	case CNUASGPU_HOST_OP_COPY_D2H:
		memcpy((void *)(uintptr_t)op->src, fake.arena + op->dev_offset,
		       op->size);
		return 0;
	case CNUASGPU_HOST_OP_COPY_D2D:
		memcpy(fake.arena + op->dev_offset, fake.arena + op->src,
		       op->size);
		return 0;
	case CNUASGPU_HOST_OP_FILL:
		memset(fake.arena + op->dev_offset, (int)(op->src & 0xff),
		       op->size);
		return 0;
	default:
		return -EINVAL;
	}
}

static int fake_ioctl_caps(struct cnuasgpu_host_caps *c)
{
	int rc = cnuasgpu_host_caps_check(c);

	if (!fake.caps_answers) {
		errno = ENOTTY;
		return -1;
	}
	if (rc) {
		errno = -rc;
		return -1;
	}
	memset(c, 0, sizeof(*c));
	c->abi_version = CNUASGPU_HOST_CAPS_ABI_VERSION;
	c->caps = fake.caps;
	c->devmem_size = FAKE_ARENA;
	c->pinned_max = (fake.caps & CNUASGPU_HOST_CAP_PINNED) ?
	                fake.pinned_max : 0;
	c->pinned_used = fake.pinned;
	c->queue_depth = (fake.caps & CNUASGPU_HOST_CAP_ASYNC) ?
	                 fake.queue_depth : 0;
	c->batch_max = (fake.caps & CNUASGPU_HOST_CAP_ASYNC) ?
	               fake.batch_max : 0;
	c->alloc_align = FAKE_PAGE;
	return 0;
}

static __u64 fake_align(__u64 v)
{
	return (v + FAKE_PAGE - 1) & ~(__u64)(FAKE_PAGE - 1);
}

static int fake_ioctl_alloc(__u64 size, __u32 flags, __u64 *out)
{
	__u64 need = fake_align(size);

	if (need == 0 || need > FAKE_ARENA - fake.next_offset) {
		errno = ENOMEM;
		return -1;
	}
	if (flags & CNUASGPU_HOST_ALLOC_F_PINNED) {
		if (!(fake.caps & CNUASGPU_HOST_CAP_PINNED)) {
			errno = EOPNOTSUPP;
			return -1;
		}
		if (fake.pinned + need > fake.pinned_max) {
			/* A configured ceiling, not an exhausted machine. */
			errno = EDQUOT;
			return -1;
		}
		fake.pinned += need;
	}
	*out = fake.next_offset;
	fake.next_offset += need;
	fake.used += need;
	return 0;
}

static int fake_ioctl_submit(struct cnuasgpu_host_submit *s)
{
	const struct cnuasgpu_host_op *ops =
		(const struct cnuasgpu_host_op *)(uintptr_t)s->ops;
	unsigned int built = 0;
	unsigned int room;
	unsigned int accepted;
	int rc;

	if (!(fake.caps & CNUASGPU_HOST_CAP_ASYNC)) {
		errno = EOPNOTSUPP;
		return -1;
	}
	rc = cnuasgpu_host_submit_check(s, fake.batch_max);
	if (rc) {
		errno = -rc;
		return -1;
	}

	/* Stop at the first entry that cannot be taken, exactly as the
	 * driver does, so that partial acceptance is exercised. */
	for (unsigned int i = 0; i < s->count; i++) {
		rc = cnuasgpu_host_op_check(&ops[i], FAKE_ARENA);
		if (rc)
			break;
		built++;
	}
	if (!built) {
		errno = rc ? -rc : EINVAL;
		return -1;
	}

	room = fake.queue_depth - fake.cq_count;
	accepted = built < room ? built : room;
	if (!accepted) {
		errno = EAGAIN;
		return -1;
	}

	s->first_seq = fake.next_seq;
	for (unsigned int i = 0; i < accepted; i++) {
		int32_t result = fake_exec(&ops[i]);

		fake_cq_push(fake.next_seq++, ops[i].user_data, ops[i].opcode,
		             result);
	}
	s->accepted = accepted;
	return 0;
}

static int fake_ioctl_wait(struct cnuasgpu_host_wait *w)
{
	struct cnuasgpu_host_completion *out =
		(struct cnuasgpu_host_completion *)(uintptr_t)w->entries;
	unsigned int n;
	int rc;

	if (!(fake.caps & CNUASGPU_HOST_CAP_ASYNC)) {
		errno = EOPNOTSUPP;
		return -1;
	}
	rc = cnuasgpu_host_wait_check(w);
	if (rc) {
		errno = -rc;
		return -1;
	}
	if (w->min_count > fake.queue_depth) {
		errno = EINVAL;
		return -1;
	}
	if (w->min_count && fake.cq_count < w->min_count) {
		/* Nothing in this fake ever completes later, so a wait
		 * that cannot be satisfied now reports the same thing the
		 * driver reports at expiry. */
		errno = w->timeout_ms == 0 ? EAGAIN : ETIMEDOUT;
		return -1;
	}

	n = w->count < fake.cq_count ? w->count : fake.cq_count;
	memcpy(out, fake.cq, n * sizeof(*out));
	memmove(fake.cq, fake.cq + n, (fake.cq_count - n) * sizeof(*out));
	fake.cq_count -= n;
	w->count = n;
	w->inflight = 0;
	return 0;
}

static int fake_ioctl(int fd, unsigned long request, void *arg)
{
	if (fd != FAKE_FD) {
		errno = EBADF;
		return -1;
	}

	switch (request) {
	case CNUASGPU_HOST_IOC_CAPS:
		return fake_ioctl_caps(arg);
	case CNUASGPU_IOC_INFO: {
		struct cnuasgpu_info *i = arg;

		memset(i, 0, sizeof(*i));
		i->gpu_id = 0;
		i->sm_count = 4;
		i->lanes_per_sm = 1;
		i->devmem_size = FAKE_ARENA;
		i->devmem_used = fake.used;
		return 0;
	}
	case CNUASGPU_IOC_ALLOC: {
		struct cnuasgpu_alloc *a = arg;

		return fake_ioctl_alloc(a->size, 0, &a->dev_offset);
	}
	case CNUASGPU_HOST_IOC_ALLOC: {
		struct cnuasgpu_host_alloc *a = arg;
		int rc = cnuasgpu_host_alloc_check(a, FAKE_PAGE, FAKE_ARENA);

		if (rc) {
			errno = -rc;
			return -1;
		}
		return fake_ioctl_alloc(a->size, a->flags, &a->dev_offset);
	}
	case CNUASGPU_IOC_FREE: {
		__u64 off = *(__u64 *)arg;

		if (off == fake.busy_offset) {
			errno = EBUSY;
			return -1;
		}
		if (off >= FAKE_ARENA) {
			errno = EINVAL;
			return -1;
		}
		return 0;
	}
	case CNUASGPU_IOC_MEMCPY: {
		struct cnuasgpu_memcpy *m = arg;

		if (m->size == 0 || m->dev_offset > FAKE_ARENA ||
		    m->size > FAKE_ARENA - m->dev_offset) {
			errno = EINVAL;
			return -1;
		}
		switch (m->direction) {
		case CNUASGPU_MEMCPY_H2D:
			memcpy(fake.arena + m->dev_offset,
			       (const void *)(uintptr_t)m->user_ptr, m->size);
			return 0;
		case CNUASGPU_MEMCPY_D2H:
			memcpy((void *)(uintptr_t)m->user_ptr,
			       fake.arena + m->dev_offset, m->size);
			return 0;
		case CNUASGPU_MEMCPY_D2D:
			memmove(fake.arena + m->dev_offset,
				fake.arena + m->user_ptr, m->size);
			return 0;
		default:
			errno = EINVAL;
			return -1;
		}
	}
	case CNUASGPU_IOC_EXPORT_DMABUF: {
		struct cnuasgpu_export_dmabuf *e = arg;
		int rc = cnuasgpu_export_check(e, FAKE_PAGE, FAKE_ARENA);

		if (!(fake.caps & CNUASGPU_HOST_CAP_DMABUF)) {
			errno = EOPNOTSUPP;
			return -1;
		}
		if (rc) {
			errno = -rc;
			return -1;
		}
		/* A real descriptor, so a caller that closes what it is
		 * handed behaves the same way it would against the
		 * driver. */
		e->fd = dup(STDERR_FILENO);
		if (e->fd < 0) {
			errno = EMFILE;
			return -1;
		}
		fake.last_export_fd = e->fd;
		return 0;
	}
	case CNUASGPU_HOST_IOC_SUBMIT:
		return fake_ioctl_submit(arg);
	case CNUASGPU_HOST_IOC_WAIT:
		return fake_ioctl_wait(arg);
	default:
		errno = ENOTTY;
		return -1;
	}
}

