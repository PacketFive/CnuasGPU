/*
 * cnuasgpu_host_abi_smoke - host character-device ABI, no module needed.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Locks down the parts of the ABI that a compiled consumer depends on:
 * struct layout, ioctl numbers, flag and opcode values, the agreement
 * between the kernel's flag space and libcnuasdev's, and the shared
 * validators. If any of these drift, a consumer built against one
 * version silently talks past a driver built against another, and no
 * kernel module is needed to catch that.
 *
 * The validators are exercised through the same inline functions the
 * driver calls, not a re-implementation, so a change to the rules
 * cannot pass here and fail in the kernel.
 */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>

#include "../../driver/cnuasgpu_host.h"
#include "../libcnuasdev/cnuasdev.h"

static int failures;
static int checks;

#define CHECK(cond, fmt, ...)                                            \
	do {                                                             \
		checks++;                                                \
		if (!(cond)) {                                           \
			fprintf(stderr, "FAIL %s:%d: " fmt "\n",         \
				__FILE__, __LINE__, ##__VA_ARGS__);      \
			failures++;                                      \
		}                                                        \
	} while (0)

#define CHECK_EQ(got, want, what)                                        \
	do {                                                             \
		unsigned long long g = (unsigned long long)(got);        \
		unsigned long long w = (unsigned long long)(want);       \
		CHECK(g == w, "%s: got %llu (0x%llx), want %llu (0x%llx)",\
		      what, g, g, w, w);                                 \
	} while (0)

#define PAGE 4096ull

static void test_layout(void)
{
	struct cnuasgpu_host_caps c;
	struct cnuasgpu_host_alloc a;
	struct cnuasgpu_host_op o;
	struct cnuasgpu_host_submit s;
	struct cnuasgpu_host_completion k;
	struct cnuasgpu_host_wait w;

	/*
	 * Fixed layout, explicitly. The kernel copies each of these
	 * verbatim, so a reordered or repadded field is a silent
	 * wire-format break that compiles cleanly on both sides.
	 */
	CHECK_EQ(sizeof(c), 64u, "sizeof(struct cnuasgpu_host_caps)");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, abi_version), 0u,
		 "caps.abi_version");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, caps), 4u, "caps.caps");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, devmem_size), 8u,
		 "caps.devmem_size");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, pinned_max), 16u,
		 "caps.pinned_max");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, pinned_used), 24u,
		 "caps.pinned_used");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, queue_depth), 32u,
		 "caps.queue_depth");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, batch_max), 36u,
		 "caps.batch_max");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, alloc_align), 40u,
		 "caps.alloc_align");
	CHECK_EQ(offsetof(struct cnuasgpu_host_caps, reserved), 48u,
		 "caps.reserved");

	CHECK_EQ(sizeof(a), 40u, "sizeof(struct cnuasgpu_host_alloc)");
	CHECK_EQ(offsetof(struct cnuasgpu_host_alloc, abi_version), 0u,
		 "alloc.abi_version");
	CHECK_EQ(offsetof(struct cnuasgpu_host_alloc, flags), 4u,
		 "alloc.flags");
	CHECK_EQ(offsetof(struct cnuasgpu_host_alloc, size), 8u, "alloc.size");
	CHECK_EQ(offsetof(struct cnuasgpu_host_alloc, dev_offset), 16u,
		 "alloc.dev_offset");
	CHECK_EQ(offsetof(struct cnuasgpu_host_alloc, reserved), 24u,
		 "alloc.reserved");

	CHECK_EQ(sizeof(o), 40u, "sizeof(struct cnuasgpu_host_op)");
	CHECK_EQ(offsetof(struct cnuasgpu_host_op, opcode), 0u, "op.opcode");
	CHECK_EQ(offsetof(struct cnuasgpu_host_op, flags), 4u, "op.flags");
	CHECK_EQ(offsetof(struct cnuasgpu_host_op, dev_offset), 8u,
		 "op.dev_offset");
	CHECK_EQ(offsetof(struct cnuasgpu_host_op, src), 16u, "op.src");
	CHECK_EQ(offsetof(struct cnuasgpu_host_op, size), 24u, "op.size");
	CHECK_EQ(offsetof(struct cnuasgpu_host_op, user_data), 32u,
		 "op.user_data");

	CHECK_EQ(sizeof(s), 48u, "sizeof(struct cnuasgpu_host_submit)");
	CHECK_EQ(offsetof(struct cnuasgpu_host_submit, abi_version), 0u,
		 "submit.abi_version");
	CHECK_EQ(offsetof(struct cnuasgpu_host_submit, flags), 4u,
		 "submit.flags");
	CHECK_EQ(offsetof(struct cnuasgpu_host_submit, count), 8u,
		 "submit.count");
	CHECK_EQ(offsetof(struct cnuasgpu_host_submit, accepted), 12u,
		 "submit.accepted");
	CHECK_EQ(offsetof(struct cnuasgpu_host_submit, ops), 16u, "submit.ops");
	CHECK_EQ(offsetof(struct cnuasgpu_host_submit, first_seq), 24u,
		 "submit.first_seq");
	CHECK_EQ(offsetof(struct cnuasgpu_host_submit, reserved), 32u,
		 "submit.reserved");

	CHECK_EQ(sizeof(k), 32u, "sizeof(struct cnuasgpu_host_completion)");
	CHECK_EQ(offsetof(struct cnuasgpu_host_completion, seq), 0u,
		 "completion.seq");
	CHECK_EQ(offsetof(struct cnuasgpu_host_completion, user_data), 8u,
		 "completion.user_data");
	CHECK_EQ(offsetof(struct cnuasgpu_host_completion, result), 16u,
		 "completion.result");
	CHECK_EQ(offsetof(struct cnuasgpu_host_completion, opcode), 20u,
		 "completion.opcode");

	CHECK_EQ(sizeof(w), 48u, "sizeof(struct cnuasgpu_host_wait)");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, abi_version), 0u,
		 "wait.abi_version");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, flags), 4u, "wait.flags");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, count), 8u, "wait.count");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, min_count), 12u,
		 "wait.min_count");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, entries), 16u,
		 "wait.entries");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, timeout_ms), 24u,
		 "wait.timeout_ms");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, reserved0), 28u,
		 "wait.reserved0");
	CHECK_EQ(offsetof(struct cnuasgpu_host_wait, inflight), 32u,
		 "wait.inflight");

	/* result and timeout_ms are signed: a driver reporting -EINVAL
	 * must not read back as 4294967274. */
	k.result = -22;
	CHECK(k.result < 0, "completion.result must be signed");
	w.timeout_ms = -1;
	CHECK(w.timeout_ms < 0, "wait.timeout_ms must be signed");
}

static void test_ioctl_numbers(void)
{
	/*
	 * The host commands live above the PCI driver's in the same 'H'
	 * space, so a single descriptor can carry both and neither can
	 * be mistaken for the other. Nailing the encoded values down
	 * catches a struct size change that would otherwise silently
	 * renumber the command.
	 */
	CHECK_EQ(CNUASGPU_HOST_IOC_CAPS, 0xc0404820ul,
		 "CNUASGPU_HOST_IOC_CAPS");
	CHECK_EQ(CNUASGPU_HOST_IOC_ALLOC, 0xc0284821ul,
		 "CNUASGPU_HOST_IOC_ALLOC");
	CHECK_EQ(CNUASGPU_HOST_IOC_SUBMIT, 0xc0304822ul,
		 "CNUASGPU_HOST_IOC_SUBMIT");
	CHECK_EQ(CNUASGPU_HOST_IOC_WAIT, 0xc0304823ul,
		 "CNUASGPU_HOST_IOC_WAIT");

	/* No overlap with anything cnuasgpu.ko already owns. */
	CHECK(CNUASGPU_HOST_IOC_CAPS != CNUASGPU_IOC_CAPS,
	      "host caps must not collide with the PCI caps ioctl");
	CHECK(CNUASGPU_HOST_IOC_ALLOC != CNUASGPU_IOC_ALLOC,
	      "host alloc must not collide with the PCI alloc ioctl");
}

static void test_flag_values(void)
{
	CHECK_EQ(CNUASGPU_HOST_CAP_ZEROCOPY, 1u, "CAP_ZEROCOPY");
	CHECK_EQ(CNUASGPU_HOST_CAP_PINNED, 2u, "CAP_PINNED");
	CHECK_EQ(CNUASGPU_HOST_CAP_DMABUF, 4u, "CAP_DMABUF");
	CHECK_EQ(CNUASGPU_HOST_CAP_ASYNC, 8u, "CAP_ASYNC");
	CHECK_EQ(CNUASGPU_HOST_CAP_ALL, 0xfu, "CAP_ALL");
	CHECK_EQ(CNUASGPU_HOST_ALLOC_F_PINNED, 1u, "ALLOC_F_PINNED");

	CHECK_EQ(CNUASGPU_HOST_OP_NONE, 0u, "OP_NONE");
	CHECK_EQ(CNUASGPU_HOST_OP_COPY_H2D, 1u, "OP_COPY_H2D");
	CHECK_EQ(CNUASGPU_HOST_OP_COPY_D2H, 2u, "OP_COPY_D2H");
	CHECK_EQ(CNUASGPU_HOST_OP_COPY_D2D, 3u, "OP_COPY_D2D");
	CHECK_EQ(CNUASGPU_HOST_OP_FILL, 4u, "OP_FILL");
	CHECK_EQ(CNUASGPU_HOST_OP_BARRIER, 5u, "OP_BARRIER");
	CHECK_EQ(CNUASGPU_HOST_OP_NOP, 6u, "OP_NOP");

	/*
	 * libcnuasdev translates field by field but passes these values
	 * straight through, so the two spaces have to agree. A mismatch
	 * would turn a pinned allocation into an unpinned one, or a
	 * device-to-device copy into a host copy, with no error anywhere.
	 */
	CHECK_EQ(CNUASDEV_CAP_ZEROCOPY, CNUASGPU_HOST_CAP_ZEROCOPY,
		 "CNUASDEV_CAP_ZEROCOPY tracks the kernel bit");
	CHECK_EQ(CNUASDEV_CAP_PINNED, CNUASGPU_HOST_CAP_PINNED,
		 "CNUASDEV_CAP_PINNED tracks the kernel bit");
	CHECK_EQ(CNUASDEV_CAP_DMABUF, CNUASGPU_HOST_CAP_DMABUF,
		 "CNUASDEV_CAP_DMABUF tracks the kernel bit");
	CHECK_EQ(CNUASDEV_CAP_ASYNC, CNUASGPU_HOST_CAP_ASYNC,
		 "CNUASDEV_CAP_ASYNC tracks the kernel bit");
	CHECK_EQ(CNUASDEV_ALLOC_F_PINNED, CNUASGPU_HOST_ALLOC_F_PINNED,
		 "CNUASDEV_ALLOC_F_PINNED tracks the kernel flag");
	CHECK_EQ(CNUASDEV_EXPORT_F_RDONLY, CNUASGPU_EXPORT_F_RDONLY,
		 "CNUASDEV_EXPORT_F_RDONLY tracks the kernel flag");
	CHECK_EQ(CNUASDEV_EXPORT_F_CLOEXEC, CNUASGPU_EXPORT_F_CLOEXEC,
		 "CNUASDEV_EXPORT_F_CLOEXEC tracks the kernel flag");
	CHECK_EQ(CNUASDEV_OP_COPY_H2D, CNUASGPU_HOST_OP_COPY_H2D,
		 "CNUASDEV_OP_COPY_H2D tracks the kernel opcode");
	CHECK_EQ(CNUASDEV_OP_COPY_D2H, CNUASGPU_HOST_OP_COPY_D2H,
		 "CNUASDEV_OP_COPY_D2H tracks the kernel opcode");
	CHECK_EQ(CNUASDEV_OP_COPY_D2D, CNUASGPU_HOST_OP_COPY_D2D,
		 "CNUASDEV_OP_COPY_D2D tracks the kernel opcode");
	CHECK_EQ(CNUASDEV_OP_FILL, CNUASGPU_HOST_OP_FILL,
		 "CNUASDEV_OP_FILL tracks the kernel opcode");
	CHECK_EQ(CNUASDEV_OP_BARRIER, CNUASGPU_HOST_OP_BARRIER,
		 "CNUASDEV_OP_BARRIER tracks the kernel opcode");
	CHECK_EQ(CNUASDEV_OP_NOP, CNUASGPU_HOST_OP_NOP,
		 "CNUASDEV_OP_NOP tracks the kernel opcode");
}

static void test_param_bounds(void)
{
	/* Documented in the module parameter descriptions and enforced at
	 * load; a consumer sizes its expectations from these. */
	CHECK_EQ(CNUASGPU_HOST_DEVMEM_MB_MIN, 1u, "devmem_mb minimum");
	CHECK_EQ(CNUASGPU_HOST_DEVMEM_MB_MAX, 65536u, "devmem_mb maximum");
	CHECK_EQ(CNUASGPU_HOST_DEVMEM_MB_DEFAULT, 64u, "devmem_mb default");
	CHECK_EQ(CNUASGPU_HOST_PINNED_MB_DEFAULT, 32u, "pinned_max_mb default");
	CHECK_EQ(CNUASGPU_HOST_QDEPTH_MIN, 1u, "queue_depth minimum");
	CHECK_EQ(CNUASGPU_HOST_QDEPTH_MAX, 4096u, "queue_depth maximum");
	CHECK_EQ(CNUASGPU_HOST_QDEPTH_DEFAULT, 64u, "queue_depth default");
	CHECK_EQ(CNUASGPU_HOST_BATCH_MIN, 1u, "batch_max minimum");
	CHECK_EQ(CNUASGPU_HOST_BATCH_MAX, 1024u, "batch_max maximum");
	CHECK_EQ(CNUASGPU_HOST_BATCH_DEFAULT, 32u, "batch_max default");
	CHECK_EQ(CNUASGPU_HOST_MAX_DEVICES, 8u, "device count maximum");
}

static void test_caps_check(void)
{
	struct cnuasgpu_host_caps c;

	memset(&c, 0, sizeof(c));
	c.abi_version = CNUASGPU_HOST_CAPS_ABI_VERSION;
	CHECK_EQ(cnuasgpu_host_caps_check(&c), 0, "well-formed caps request");

	c.abi_version = CNUASGPU_HOST_CAPS_ABI_VERSION + 1;
	CHECK_EQ(cnuasgpu_host_caps_check(&c), -EINVAL,
		 "caps rejects an unknown abi version");

	c.abi_version = CNUASGPU_HOST_CAPS_ABI_VERSION;
	c.reserved[1] = 1;
	CHECK_EQ(cnuasgpu_host_caps_check(&c), -EINVAL,
		 "caps rejects a dirty reserved field");
}

static void test_alloc_check(void)
{
	struct cnuasgpu_host_alloc a;
	const uint64_t arena = 8ull * 1024 * 1024;

	memset(&a, 0, sizeof(a));
	a.abi_version = CNUASGPU_HOST_ALLOC_ABI_VERSION;
	a.size = PAGE;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), 0,
		 "well-formed pinned-capable allocation");

	a.flags = CNUASGPU_HOST_ALLOC_F_PINNED;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), 0,
		 "the pinned flag is accepted by the validator");

	a.flags = 0x2;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), -EINVAL,
		 "an undefined allocation flag is refused");

	a.flags = 0;
	a.size = 0;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), -EINVAL,
		 "a zero-sized allocation is refused");

	/* A size whose page-aligned form wraps must be caught before the
	 * wrapped value passes for something small. */
	a.size = UINT64_MAX;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), -EOVERFLOW,
		 "a size that wraps when rounded up is refused");

	a.size = arena + 1;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), -ENOMEM,
		 "an allocation larger than the arena is refused");

	a.size = PAGE;
	a.reserved[0] = 1;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), -EINVAL,
		 "alloc rejects a dirty reserved field");

	a.reserved[0] = 0;
	a.abi_version = 99;
	CHECK_EQ(cnuasgpu_host_alloc_check(&a, PAGE, arena), -EINVAL,
		 "alloc rejects an unknown abi version");
}

static void op_reset(struct cnuasgpu_host_op *op, uint32_t opcode)
{
	memset(op, 0, sizeof(*op));
	op->opcode = opcode;
}

static void test_op_check(void)
{
	struct cnuasgpu_host_op op;
	const uint64_t arena = 1ull << 20;

	op_reset(&op, CNUASGPU_HOST_OP_NONE);
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "a zeroed operation is not a valid request");

	op_reset(&op, 99);
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "an unknown opcode is refused");

	op_reset(&op, CNUASGPU_HOST_OP_BARRIER);
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), 0,
		 "a barrier with no operands is accepted");
	op.size = 1;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "a barrier carrying a size is refused");
	op_reset(&op, CNUASGPU_HOST_OP_BARRIER);
	op.dev_offset = PAGE;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "a barrier scoped to an offset is refused");

	op_reset(&op, CNUASGPU_HOST_OP_NOP);
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), 0, "a nop is accepted");

	op_reset(&op, CNUASGPU_HOST_OP_COPY_H2D);
	op.src = 0x1000;
	op.size = 64;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), 0,
		 "a well-formed H2D copy is accepted");
	op.flags = 1;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "an undefined operation flag is refused");

	op_reset(&op, CNUASGPU_HOST_OP_COPY_H2D);
	op.size = 64;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EFAULT,
		 "a H2D copy from a null host address is refused");

	op_reset(&op, CNUASGPU_HOST_OP_COPY_D2H);
	op.src = 0x1000;
	op.size = 0;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "a zero-sized copy is refused");

	op_reset(&op, CNUASGPU_HOST_OP_COPY_D2H);
	op.src = 0x1000;
	op.dev_offset = arena - 8;
	op.size = 64;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -ERANGE,
		 "a copy running off the end of the arena is refused");

	op_reset(&op, CNUASGPU_HOST_OP_COPY_D2H);
	op.src = 0x1000;
	op.dev_offset = UINT64_MAX - 4;
	op.size = 64;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EOVERFLOW,
		 "a device range that wraps is refused before it looks small");

	op_reset(&op, CNUASGPU_HOST_OP_COPY_D2D);
	op.dev_offset = 0;
	op.src = 4096;
	op.size = 4096;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), 0,
		 "a disjoint device-to-device copy is accepted");
	op.size = 4097;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "an overlapping device-to-device copy is refused");

	op_reset(&op, CNUASGPU_HOST_OP_COPY_D2D);
	op.dev_offset = 0;
	op.src = arena - 8;
	op.size = 64;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -ERANGE,
		 "a device-to-device source off the end is refused");

	op_reset(&op, CNUASGPU_HOST_OP_FILL);
	op.src = 0xab;
	op.size = 128;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), 0,
		 "a fill with a byte pattern is accepted");
	op.src = 0x100;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), -EINVAL,
		 "a fill pattern wider than a byte is refused");
	op.src = 0;
	CHECK_EQ(cnuasgpu_host_op_check(&op, arena), 0,
		 "a fill with zero is accepted, unlike a null copy address");
}

static void test_submit_wait_check(void)
{
	struct cnuasgpu_host_submit s;
	struct cnuasgpu_host_wait w;

	memset(&s, 0, sizeof(s));
	s.abi_version = CNUASGPU_HOST_ASYNC_ABI_VERSION;
	s.count = 4;
	s.ops = 0x1000;
	CHECK_EQ(cnuasgpu_host_submit_check(&s, 32), 0,
		 "a well-formed submission is accepted");

	s.count = 33;
	CHECK_EQ(cnuasgpu_host_submit_check(&s, 32), -E2BIG,
		 "a submission longer than batch_max is refused");
	CHECK_EQ(cnuasgpu_host_submit_check(&s, 0), 0,
		 "batch_max of zero means the validator does not bound it");

	s.count = 0;
	CHECK_EQ(cnuasgpu_host_submit_check(&s, 32), -EINVAL,
		 "an empty submission is refused");

	s.count = 1;
	s.ops = 0;
	CHECK_EQ(cnuasgpu_host_submit_check(&s, 32), -EFAULT,
		 "a submission with no operation array is refused");

	s.ops = 0x1000;
	s.flags = 1;
	CHECK_EQ(cnuasgpu_host_submit_check(&s, 32), -EINVAL,
		 "an undefined submission flag is refused");
	s.flags = 0;
	s.reserved[1] = 1;
	CHECK_EQ(cnuasgpu_host_submit_check(&s, 32), -EINVAL,
		 "submit rejects a dirty reserved field");

	memset(&w, 0, sizeof(w));
	w.abi_version = CNUASGPU_HOST_ASYNC_ABI_VERSION;
	w.count = 8;
	w.min_count = 8;
	w.entries = 0x2000;
	w.timeout_ms = -1;
	CHECK_EQ(cnuasgpu_host_wait_check(&w), 0,
		 "a well-formed unbounded wait is accepted");

	w.min_count = 9;
	CHECK_EQ(cnuasgpu_host_wait_check(&w), -EINVAL,
		 "waiting for more completions than fit is refused");

	w.min_count = 0;
	w.count = 0;
	CHECK_EQ(cnuasgpu_host_wait_check(&w), -EINVAL,
		 "a wait with no room for a completion is refused");

	w.count = 8;
	w.entries = 0;
	CHECK_EQ(cnuasgpu_host_wait_check(&w), -EFAULT,
		 "a wait with no completion array is refused");

	w.entries = 0x2000;
	w.reserved0 = 1;
	CHECK_EQ(cnuasgpu_host_wait_check(&w), -EINVAL,
		 "wait rejects a dirty reserved field");
}

/*
 * The host module reuses cnuasgpu.ko's export request verbatim rather
 * than defining a parallel one, so the same validator has to accept the
 * same things against a host arena size.
 */
static void test_export_check_reuse(void)
{
	struct cnuasgpu_export_dmabuf e;
	const uint64_t arena = 4ull * 1024 * 1024;

	memset(&e, 0, sizeof(e));
	e.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
	e.dev_offset = 0;
	e.size = PAGE;
	CHECK_EQ(cnuasgpu_export_check(&e, PAGE, arena), 0,
		 "the shared export validator accepts a host-arena window");

	e.size = PAGE - 1;
	CHECK_EQ(cnuasgpu_export_check(&e, PAGE, arena), -EINVAL,
		 "an unaligned export size is refused");

	e.size = arena;
	e.dev_offset = PAGE;
	CHECK_EQ(cnuasgpu_export_check(&e, PAGE, arena), -ERANGE,
		 "an export past the end of the arena is refused");
}

int main(void)
{
	test_layout();
	test_ioctl_numbers();
	test_flag_values();
	test_param_bounds();
	test_caps_check();
	test_alloc_check();
	test_op_check();
	test_submit_wait_check();
	test_export_check_reuse();

	printf("%d check(s), %d failure(s)\n%s\n", checks, failures,
	       failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
