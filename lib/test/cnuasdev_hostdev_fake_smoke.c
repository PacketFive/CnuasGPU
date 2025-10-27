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

static const struct cnuasdev_syscalls fake_syscalls = {
	.open   = fake_open,
	.close  = fake_close,
	.ioctl  = fake_ioctl,
	.mmap   = fake_mmap,
	.munmap = fake_munmap,
	.exists = fake_exists,
};

/* ---- Tests ----------------------------------------------------------- */

static void test_backend_selection(void)
{
	fake_reset();

	unsetenv("CNUAS_DEVICE_BACKEND");
	fake.pci_node_present = 0;
	fake.host_node_present = 0;
	CHECK(cnuasdev_selected_backend() == CNUASDEV_BACKEND_HOST_ARENA,
	      "with no node at all the in-process arena is chosen");

	fake.host_node_present = 1;
	CHECK(cnuasdev_selected_backend() == CNUASDEV_BACKEND_HOST_CDEV,
	      "with only a host node the host character device is chosen");

	fake.pci_node_present = 1;
	CHECK(cnuasdev_selected_backend() == CNUASDEV_BACKEND_PCI_CDEV,
	      "an emulated device is never passed over for a host node");

	setenv("CNUAS_DEVICE_BACKEND", "host", 1);
	CHECK(cnuasdev_selected_backend() == CNUASDEV_BACKEND_HOST_ARENA,
	      "host forces the in-process arena even with both nodes present");

	setenv("CNUAS_DEVICE_BACKEND", "hostdev", 1);
	CHECK(cnuasdev_selected_backend() == CNUASDEV_BACKEND_HOST_CDEV,
	      "hostdev forces the host character device");

	setenv("CNUAS_DEVICE_BACKEND", "device", 1);
	CHECK(cnuasdev_selected_backend() == CNUASDEV_BACKEND_PCI_CDEV,
	      "device forces the emulated character device");

	setenv("CNUAS_DEVICE_BACKEND", "nonsense", 1);
	fake.pci_node_present = 0;
	CHECK(cnuasdev_selected_backend() == CNUASDEV_BACKEND_HOST_CDEV,
	      "an unrecognised value falls back to the automatic order");

	CHECK(strcmp(cnuasdev_backend_name(CNUASDEV_BACKEND_HOST_ARENA),
	             "host") == 0, "backend name: host");
	CHECK(strcmp(cnuasdev_backend_name(CNUASDEV_BACKEND_PCI_CDEV),
	             "device") == 0, "backend name: device");
	CHECK(strcmp(cnuasdev_backend_name(CNUASDEV_BACKEND_HOST_CDEV),
	             "hostdev") == 0, "backend name: hostdev");

	setenv("CNUAS_DEVICE_BACKEND", "hostdev", 1);
}

static cnuasdev_device_t *open_fake(void)
{
	cnuasdev_device_t *dev = NULL;

	if (cnuasdev_open(0, &dev) != CNUASDEV_OK)
		return NULL;
	return dev;
}

static void test_open_and_caps(void)
{
	cnuasdev_device_t *dev;
	struct cnuasdev_caps caps;

	fake_reset();
	setenv("CNUAS_DEVICE_BACKEND", "hostdev", 1);

	CHECK(cnuasdev_get_device_count() >= 1,
	      "the host character device is enumerated");

	dev = open_fake();
	CHECK(dev != NULL, "the host character device opens");
	if (!dev)
		return;

	CHECK(cnuasdev_backend(dev) == CNUASDEV_BACKEND_HOST_CDEV,
	      "the handle reports the backend it came from");
	CHECK(cnuasdev_query_caps(dev, &caps) == CNUASDEV_OK,
	      "capabilities are readable");
	CHECK(caps.caps == (CNUASDEV_CAP_ZEROCOPY | CNUASDEV_CAP_PINNED |
	                    CNUASDEV_CAP_DMABUF | CNUASDEV_CAP_ASYNC),
	      "every capability the driver reported survives translation");
	CHECK(caps.devmem_size == FAKE_ARENA, "arena size is reported");
	CHECK(caps.queue_depth == fake.queue_depth, "queue depth is reported");
	CHECK(caps.batch_max == fake.batch_max, "batch limit is reported");
	CHECK(caps.pinned_max == fake.pinned_max, "pinned ceiling is reported");
	CHECK(caps.alloc_align == FAKE_PAGE, "allocation alignment is reported");
	CHECK(cnuasdev_async_fd(dev) >= 0,
	      "an async-capable handle offers a pollable descriptor");

	cnuasdev_close(dev);
	CHECK(fake.close_calls == 1, "closing the handle closes the node once");
}

static void test_open_rejects_a_foreign_node(void)
{
	cnuasdev_device_t *dev = NULL;

	fake_reset();
	/* A node that does not answer the host capability ioctl is not a
	 * host node, and saying nothing would leave the caller with a
	 * handle whose capabilities all read absent. */
	fake.caps_answers = 0;
	CHECK(cnuasdev_open(0, &dev) == CNUASDEV_ERR_UNSUPPORTED,
	      "a node that does not answer the capability ioctl is refused");
	CHECK(dev == NULL, "no handle is returned for a refused open");
	CHECK(fake.close_calls == 1,
	      "the descriptor is closed when the open is refused");
}

static void test_memory(void)
{
	cnuasdev_device_t *dev;
	uint64_t plain = 0, pinned = 0, huge = 0;
	unsigned char src[256], back[256];
	void *mapped = NULL;

	fake_reset();
	dev = open_fake();
	CHECK(dev != NULL, "handle for the memory tests");
	if (!dev)
		return;

	CHECK(cnuasdev_alloc(dev, 1024, &plain) == CNUASDEV_OK,
	      "an ordinary allocation succeeds");
	CHECK(plain % FAKE_PAGE == 0, "allocations are page aligned");

	CHECK(cnuasdev_alloc_flags(dev, 1024, CNUASDEV_ALLOC_F_PINNED,
	                           &pinned) == CNUASDEV_OK,
	      "a pinned allocation succeeds within the ceiling");
	CHECK(pinned != plain, "a second allocation gets a distinct offset");

	/* The ceiling is a configured policy limit, so it has to report
	 * something a caller can tell apart from a machine out of memory. */
	CHECK(cnuasdev_alloc_flags(dev, fake.pinned_max, CNUASDEV_ALLOC_F_PINNED,
	                           &huge) == CNUASDEV_ERR_QUOTA,
	      "exceeding the pinned ceiling reports quota, not out of memory");

	CHECK(cnuasdev_alloc_flags(dev, 1024, 0x8, &huge) == CNUASDEV_ERR_INVAL,
	      "an undefined allocation flag is refused by the library");

	for (size_t i = 0; i < sizeof(src); i++)
		src[i] = (unsigned char)(i * 7 + 1);
	CHECK(cnuasdev_memcpy(dev, plain, src, sizeof(src),
	                      CNUASDEV_MEMCPY_H2D) == CNUASDEV_OK,
	      "host to device copy succeeds");
	memset(back, 0, sizeof(back));
	CHECK(cnuasdev_memcpy(dev, plain, back, sizeof(back),
	                      CNUASDEV_MEMCPY_D2H) == CNUASDEV_OK,
	      "device to host copy succeeds");
	CHECK(memcmp(src, back, sizeof(src)) == 0,
	      "the bytes survive the round trip");

	CHECK(cnuasdev_mmap(dev, plain, FAKE_PAGE, &mapped) == CNUASDEV_OK &&
	      mapped != NULL, "the arena maps");
	CHECK(mapped && memcmp(mapped, src, sizeof(src)) == 0,
	      "the mapping shows the bytes the copy wrote, with no copy");

	fake.busy_offset = plain;
	CHECK(cnuasdev_free(dev, plain) == CNUASDEV_ERR_BUSY,
	      "freeing an exported allocation reports busy");
	fake.busy_offset = UINT64_MAX;
	CHECK(cnuasdev_free(dev, plain) == CNUASDEV_OK,
	      "freeing an unexported allocation succeeds");

	cnuasdev_close(dev);
}

static void test_export(void)
{
	cnuasdev_device_t *dev;
	uint64_t off = 0;
	int fd = -1;

	fake_reset();
	dev = open_fake();
	CHECK(dev != NULL, "handle for the export tests");
	if (!dev)
		return;

	CHECK(cnuasdev_alloc_flags(dev, FAKE_PAGE, CNUASDEV_ALLOC_F_PINNED,
	                           &off) == CNUASDEV_OK,
	      "pinned allocation for export");
	CHECK(cnuasdev_export_dmabuf(dev, off, FAKE_PAGE,
	                             CNUASDEV_EXPORT_F_CLOEXEC,
	                             &fd) == CNUASDEV_OK,
	      "a pinned page-aligned window exports");
	CHECK(fd >= 0, "the export hands back a descriptor");
	if (fd >= 0)
		close(fd);

	CHECK(cnuasdev_export_dmabuf(dev, off, FAKE_PAGE - 1, 0, &fd) ==
	      CNUASDEV_ERR_INVAL,
	      "an unaligned export size is refused");
	CHECK(cnuasdev_export_dmabuf(dev, off, FAKE_PAGE, 0x40, &fd) ==
	      CNUASDEV_ERR_INVAL,
	      "an undefined export flag is refused by the library");

	cnuasdev_close(dev);

	/* With the capability withdrawn the call has to refuse rather
	 * than fall back to something that looks similar. */
	fake_reset();
	fake.caps &= ~(uint32_t)CNUASGPU_HOST_CAP_DMABUF;
	dev = open_fake();
	CHECK(dev != NULL, "handle with dma-buf disabled");
	if (!dev)
		return;
	CHECK(cnuasdev_export_dmabuf(dev, 0, FAKE_PAGE, 0, &fd) ==
	      CNUASDEV_ERR_UNSUPPORTED,
	      "export is refused when the capability is absent");
	cnuasdev_close(dev);
}

static void test_async(void)
{
	cnuasdev_device_t *dev;
	struct cnuasdev_op ops[8];
	struct cnuasdev_completion done[8];
	uint64_t off = 0;
	uint64_t first_seq = 0;
	size_t accepted = 0;
	size_t n = 0;
	unsigned char src[128], back[128];

	fake_reset();
	dev = open_fake();
	CHECK(dev != NULL, "handle for the async tests");
	if (!dev)
		return;

	CHECK(cnuasdev_alloc(dev, 8192, &off) == CNUASDEV_OK,
	      "allocation for the async tests");

	for (size_t i = 0; i < sizeof(src); i++)
		src[i] = (unsigned char)(i ^ 0x5a);

	memset(ops, 0, sizeof(ops));
	ops[0].opcode = CNUASDEV_OP_FILL;
	ops[0].dev_offset = off;
	ops[0].src = 0xcc;
	ops[0].size = 256;
	ops[0].user_data = 0x11;
	ops[1].opcode = CNUASDEV_OP_COPY_H2D;
	ops[1].dev_offset = off;
	ops[1].src = (uint64_t)(uintptr_t)src;
	ops[1].size = sizeof(src);
	ops[1].user_data = 0x22;
	ops[2].opcode = CNUASDEV_OP_COPY_D2D;
	ops[2].dev_offset = off + 4096;
	ops[2].src = off;
	ops[2].size = sizeof(src);
	ops[2].user_data = 0x33;
	ops[3].opcode = CNUASDEV_OP_BARRIER;
	ops[3].user_data = 0x44;

	CHECK(cnuasdev_async_submit(dev, ops, 4, &accepted, &first_seq) ==
	      CNUASDEV_OK, "a four-operation batch submits");
	CHECK(accepted == 4, "all four operations are accepted");
	CHECK(first_seq == 0, "the first sequence number is zero");

	CHECK(cnuasdev_async_wait(dev, done, 8, 4, 1000, &n) == CNUASDEV_OK,
	      "waiting for four completions succeeds");
	CHECK(n == 4, "four completions are reaped");
	CHECK(n == 4 && done[0].seq == 0 && done[1].seq == 1 &&
	      done[2].seq == 2 && done[3].seq == 3,
	      "completions arrive in submission order");
	CHECK(n == 4 && done[0].user_data == 0x11 && done[3].user_data == 0x44,
	      "each completion carries its own cookie");
	CHECK(n == 4 && done[0].result == 0 && done[1].result == 0 &&
	      done[2].result == 0 && done[3].result == 0,
	      "every operation reports success");
	CHECK(n == 4 && done[3].opcode == (uint32_t)CNUASDEV_OP_BARRIER,
	      "the completion carries the opcode it came from");

	memset(back, 0, sizeof(back));
	CHECK(cnuasdev_memcpy(dev, off + 4096, back, sizeof(back),
	                      CNUASDEV_MEMCPY_D2H) == CNUASDEV_OK &&
	      memcmp(back, src, sizeof(src)) == 0,
	      "the batch ran in order: the fill, then the copy, then the "
	      "device copy of the result");

	/* An empty reap has to be a success with nothing in it, not an
	 * error: a caller polling an idle queue is not in trouble. */
	CHECK(cnuasdev_async_poll(dev, done, 8, &n) == CNUASDEV_OK && n == 0,
	      "polling an empty completion queue reports nothing ready");

	/* Submission stops at the first entry it cannot take and says how
	 * many it took, rather than silently reordering or dropping. */
	memset(ops, 0, sizeof(ops));
	ops[0].opcode = CNUASDEV_OP_NOP;
	ops[1].opcode = CNUASDEV_OP_COPY_H2D;
	ops[1].dev_offset = FAKE_ARENA - 8;
	ops[1].src = (uint64_t)(uintptr_t)src;
	ops[1].size = sizeof(src);
	ops[2].opcode = CNUASDEV_OP_NOP;
	CHECK(cnuasdev_async_submit(dev, ops, 3, &accepted, &first_seq) ==
	      CNUASDEV_OK, "a batch with a bad entry in the middle submits");
	CHECK(accepted == 1, "only the operations before the bad one are taken");
	CHECK(cnuasdev_async_wait(dev, done, 8, 1, 1000, &n) == CNUASDEV_OK &&
	      n == 1, "the accepted prefix completes");

	/* A batch longer than the driver's limit is refused by the
	 * library before it reaches the ioctl. */
	memset(ops, 0, sizeof(ops));
	for (int i = 0; i < 8; i++)
		ops[i].opcode = CNUASDEV_OP_NOP;
	CHECK(cnuasdev_async_submit(dev, ops, 8, &accepted, &first_seq) ==
	      CNUASDEV_ERR_INVAL,
	      "a batch longer than the reported limit is refused");

	/* An entirely invalid batch is an error, not a zero-length
	 * success that the caller would read as "queued". */
	memset(ops, 0, sizeof(ops));
	ops[0].opcode = 4242;
	CHECK(cnuasdev_async_submit(dev, ops, 1, &accepted, &first_seq) ==
	      CNUASDEV_ERR_INVAL, "a batch with nothing valid in it fails");

	CHECK(cnuasdev_async_wait(dev, done, 8, 1, 0, &n) == CNUASDEV_ERR_AGAIN,
	      "a non-blocking wait with nothing ready reports try again");
	CHECK(cnuasdev_async_wait(dev, done, 8, 1, 5, &n) ==
	      CNUASDEV_ERR_TIMEDOUT,
	      "a bounded wait with nothing coming reports a timeout");

	cnuasdev_close(dev);
}

static void test_synchronize_reports_failure(void)
{
	cnuasdev_device_t *dev;
	struct cnuasdev_op ops[2];
	size_t accepted = 0;

	fake_reset();
	dev = open_fake();
	CHECK(dev != NULL, "handle for the synchronise test");
	if (!dev)
		return;

	memset(ops, 0, sizeof(ops));
	ops[0].opcode = CNUASDEV_OP_NOP;
	CHECK(cnuasdev_async_submit(dev, ops, 1, &accepted, NULL) ==
	      CNUASDEV_OK && accepted == 1, "one operation queued");
	CHECK(cnuasdev_synchronize(dev, 1000) == CNUASDEV_OK,
	      "synchronise drains a clean queue and reports success");

	/* A completion that failed must not be lost just because the
	 * caller asked for a barrier rather than reaping by hand. */
	CHECK(cnuasdev_async_submit(dev, ops, 1, &accepted, NULL) ==
	      CNUASDEV_OK, "one more operation queued");
	fake.cq[fake.cq_count - 1].result = -ECANCELED;
	CHECK(cnuasdev_synchronize(dev, 1000) == CNUASDEV_ERR_CANCELED,
	      "synchronise reports the first failing result it drained");

	cnuasdev_close(dev);
}

static void test_capability_gating(void)
{
	cnuasdev_device_t *dev;
	struct cnuasdev_op op;
	struct cnuasdev_completion done[2];
	uint64_t off = 0;
	size_t n = 0;
	void *mapped = NULL;

	fake_reset();
	fake.caps = CNUASGPU_HOST_CAP_ZEROCOPY;
	dev = open_fake();
	CHECK(dev != NULL, "handle with only zero-copy enabled");
	if (!dev)
		return;

	memset(&op, 0, sizeof(op));
	op.opcode = CNUASDEV_OP_NOP;
	CHECK(cnuasdev_async_submit(dev, &op, 1, NULL, NULL) ==
	      CNUASDEV_ERR_UNSUPPORTED,
	      "submit is refused when async is disabled");
	CHECK(cnuasdev_async_poll(dev, done, 2, &n) == CNUASDEV_ERR_UNSUPPORTED,
	      "poll is refused when async is disabled");
	CHECK(cnuasdev_synchronize(dev, 100) == CNUASDEV_ERR_UNSUPPORTED,
	      "synchronise is refused when async is disabled");
	CHECK(cnuasdev_async_fd(dev) < 0,
	      "no pollable descriptor is offered when async is disabled");
	CHECK(cnuasdev_alloc_flags(dev, 4096, CNUASDEV_ALLOC_F_PINNED, &off) ==
	      CNUASDEV_ERR_UNSUPPORTED,
	      "pinned allocation is refused when pinning is disabled");
	cnuasdev_close(dev);

	fake_reset();
	fake.caps = CNUASGPU_HOST_CAP_ASYNC;
	dev = open_fake();
	CHECK(dev != NULL, "handle with zero-copy disabled");
	if (!dev)
		return;
	CHECK(cnuasdev_mmap(dev, 0, FAKE_PAGE, &mapped) ==
	      CNUASDEV_ERR_UNSUPPORTED,
	      "mmap is refused when zero-copy is disabled");
	cnuasdev_close(dev);
}

static void test_other_backends_refuse(void)
{
	cnuasdev_device_t *dev = NULL;
	struct cnuasdev_caps caps;
	struct cnuasdev_op op;
	uint64_t off = 0;
	int fd = -1;

	fake_reset();
	setenv("CNUAS_DEVICE_BACKEND", "host", 1);
	setenv("CNUAS_HOST_ARENA_MB", "4", 1);
	CHECK(cnuasdev_open(0, &dev) == CNUASDEV_OK && dev != NULL,
	      "the in-process arena still opens with the new backend present");
	if (!dev)
		return;

	CHECK(cnuasdev_backend(dev) == CNUASDEV_BACKEND_HOST_ARENA,
	      "the arena handle reports its own backend");
	CHECK(cnuasdev_query_caps(dev, &caps) == CNUASDEV_OK &&
	      caps.caps == CNUASDEV_CAP_ZEROCOPY,
	      "the arena reports zero-copy and nothing it cannot do");

	memset(&op, 0, sizeof(op));
	op.opcode = CNUASDEV_OP_NOP;
	CHECK(cnuasdev_async_submit(dev, &op, 1, NULL, NULL) ==
	      CNUASDEV_ERR_UNSUPPORTED,
	      "the arena refuses async rather than emulating it");
	CHECK(cnuasdev_export_dmabuf(dev, 0, FAKE_PAGE, 0, &fd) ==
	      CNUASDEV_ERR_UNSUPPORTED,
	      "the arena refuses dma-buf export rather than faking a handle");
	CHECK(cnuasdev_alloc_flags(dev, 4096, CNUASDEV_ALLOC_F_PINNED, &off) ==
	      CNUASDEV_ERR_UNSUPPORTED,
	      "the arena refuses a pinned allocation");
	CHECK(cnuasdev_alloc_flags(dev, 4096, 0, &off) == CNUASDEV_OK,
	      "the arena still serves an ordinary allocation through the "
	      "flagged entry point");

	cnuasdev_close(dev);
	unsetenv("CNUAS_HOST_ARENA_MB");
}

int main(void)
{
	cnuasdev_set_syscalls(&fake_syscalls);

	test_backend_selection();
	test_open_and_caps();
	test_open_rejects_a_foreign_node();
	test_memory();
	test_export();
	test_async();
	test_synchronize_reports_failure();
	test_capability_gating();
	test_other_backends_refuse();

	cnuasdev_set_syscalls(NULL);

	printf("%d check(s), %d failure(s)\n%s\n", checks, failures,
	       failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
