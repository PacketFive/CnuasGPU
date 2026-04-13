/*
 * peermem_abi_smoke - kernel ABI checks that need no module.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Locks down the parts of the CnuasGPU peer-memory ABI that a
 * userspace consumer compiles against: struct layout, ioctl numbers,
 * flag values, and the shared argument validator. If any of these
 * drift, a compiled consumer silently talks to the wrong ioctl or
 * misreads the reply, and no device is needed to catch that.
 */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>

#include "../../driver/cnuasgpu.h"

static int failures;

#define CHECK(cond, fmt, ...)                                            \
	do {                                                             \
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

static void test_struct_layout(void)
{
	struct cnuasgpu_export_dmabuf e;
	struct cnuasgpu_caps c;

	/*
	 * Fixed layout, explicitly. These offsets are the ABI: the
	 * kernel copies the struct verbatim, so a reordered or
	 * repadded field is a silent wire-format break.
	 */
	CHECK_EQ(sizeof(e), 48u, "sizeof(struct cnuasgpu_export_dmabuf)");
	CHECK_EQ(offsetof(struct cnuasgpu_export_dmabuf, abi_version), 0u,
		 "export.abi_version offset");
	CHECK_EQ(offsetof(struct cnuasgpu_export_dmabuf, flags), 4u,
		 "export.flags offset");
	CHECK_EQ(offsetof(struct cnuasgpu_export_dmabuf, dev_offset), 8u,
		 "export.dev_offset offset");
	CHECK_EQ(offsetof(struct cnuasgpu_export_dmabuf, size), 16u,
		 "export.size offset");
	CHECK_EQ(offsetof(struct cnuasgpu_export_dmabuf, fd), 24u,
		 "export.fd offset");
	CHECK_EQ(offsetof(struct cnuasgpu_export_dmabuf, reserved0), 28u,
		 "export.reserved0 offset");
	CHECK_EQ(offsetof(struct cnuasgpu_export_dmabuf, reserved), 32u,
		 "export.reserved offset");
	CHECK_EQ(sizeof(e.reserved), 16u, "export.reserved size");

	CHECK_EQ(sizeof(c), 40u, "sizeof(struct cnuasgpu_caps)");
	CHECK_EQ(offsetof(struct cnuasgpu_caps, abi_version), 0u,
		 "caps.abi_version offset");
	CHECK_EQ(offsetof(struct cnuasgpu_caps, caps), 4u, "caps.caps offset");
	CHECK_EQ(offsetof(struct cnuasgpu_caps, export_align), 8u,
		 "caps.export_align offset");
	CHECK_EQ(offsetof(struct cnuasgpu_caps, export_max), 16u,
		 "caps.export_max offset");
	CHECK_EQ(offsetof(struct cnuasgpu_caps, reserved), 24u,
		 "caps.reserved offset");

	/* fd is signed: a driver that returns -1 must not read as 4G-1. */
	e.fd = -1;
	CHECK(e.fd < 0, "export.fd must be signed");
}

static void test_ioctl_numbers(void)
{
	/*
	 * Recomputed from first principles rather than from the macro
	 * under test, so a change to the base letter, the sequence
	 * number, or the struct size is caught here instead of at
	 * runtime against a mismatched driver.
	 */
	unsigned long want_export =
		_IOC(_IOC_READ | _IOC_WRITE, 'H', 7,
		     sizeof(struct cnuasgpu_export_dmabuf));
	unsigned long want_caps =
		_IOC(_IOC_READ | _IOC_WRITE, 'H', 8,
		     sizeof(struct cnuasgpu_caps));

	CHECK_EQ(CNUASGPU_IOC_EXPORT_DMABUF, want_export,
		 "CNUASGPU_IOC_EXPORT_DMABUF");
	CHECK_EQ(CNUASGPU_IOC_CAPS, want_caps, "CNUASGPU_IOC_CAPS");

	/* The pre-existing commands must not have moved. */
	CHECK_EQ(_IOC_NR(CNUASGPU_IOC_INFO), 0u, "INFO nr");
	CHECK_EQ(_IOC_NR(CNUASGPU_IOC_ALLOC), 1u, "ALLOC nr");
	CHECK_EQ(_IOC_NR(CNUASGPU_IOC_FREE), 2u, "FREE nr");
	CHECK_EQ(_IOC_NR(CNUASGPU_IOC_MEMCPY), 3u, "MEMCPY nr");
	CHECK_EQ(_IOC_NR(CNUASGPU_IOC_LINK_STATUS), 4u, "LINK_STATUS nr");
	CHECK_EQ(_IOC_NR(CNUASGPU_IOC_LINK_SEND), 5u, "LINK_SEND nr");
	CHECK_EQ(_IOC_NR(CNUASGPU_IOC_LINK_RECV), 6u, "LINK_RECV nr");

	/* New commands must not collide with old ones. */
	CHECK(CNUASGPU_IOC_EXPORT_DMABUF != CNUASGPU_IOC_LINK_RECV,
	      "EXPORT_DMABUF collides with LINK_RECV");
	CHECK(CNUASGPU_IOC_CAPS != CNUASGPU_IOC_EXPORT_DMABUF,
	      "CAPS collides with EXPORT_DMABUF");
}

static void test_flag_values(void)
{
	CHECK_EQ(CNUASGPU_EXPORT_ABI_VERSION, 1u, "export ABI version");
	CHECK_EQ(CNUASGPU_CAPS_ABI_VERSION, 1u, "caps ABI version");

	CHECK_EQ(CNUASGPU_EXPORT_F_RDONLY, 1u, "F_RDONLY");
	CHECK_EQ(CNUASGPU_EXPORT_F_CLOEXEC, 2u, "F_CLOEXEC");
	CHECK_EQ(CNUASGPU_EXPORT_F_ALL, 3u, "F_ALL");
	CHECK((CNUASGPU_EXPORT_F_RDONLY & CNUASGPU_EXPORT_F_CLOEXEC) == 0,
	      "export flags must not overlap");

	CHECK_EQ(CNUASGPU_CAP_PEER_RDMA_DMABUF, 1u, "CAP_PEER_RDMA_DMABUF");
	CHECK_EQ(CNUASGPU_CAP_LINK, 2u, "CAP_LINK");
	CHECK((CNUASGPU_CAP_PEER_RDMA_DMABUF & CNUASGPU_CAP_LINK) == 0,
	      "cap bits must not overlap");
}

static struct cnuasgpu_export_dmabuf good(uint64_t off, uint64_t size)
{
	struct cnuasgpu_export_dmabuf r;

	memset(&r, 0, sizeof(r));
	r.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
	r.dev_offset = off;
	r.size = size;
	r.fd = -1;
	return r;
}

static void test_export_check(void)
{
	const uint64_t PAGE = 4096;
	const uint64_t BAR = 1024ull * 1024ull;
	struct cnuasgpu_export_dmabuf r;

	r = good(0, PAGE);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), 0, "minimal valid");

	r = good(PAGE * 3, PAGE * 5);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), 0, "aligned subrange");

	r = good(0, PAGE);
	r.flags = CNUASGPU_EXPORT_F_RDONLY | CNUASGPU_EXPORT_F_CLOEXEC;
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), 0, "all known flags");

	/* Version. */
	r = good(0, PAGE);
	r.abi_version = 0;
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "abi_version 0");
	r.abi_version = CNUASGPU_EXPORT_ABI_VERSION + 1;
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "abi_version from the future");

	/* Unknown flags. */
	r = good(0, PAGE);
	r.flags = 1u << 31;
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "unknown flag bit");
	r.flags = CNUASGPU_EXPORT_F_ALL | (1u << 2);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "known flags plus one unknown");

	/* Reserved fields must be zero, or a future field silently
	 * inherits garbage from an old binary. */
	r = good(0, PAGE);
	r.reserved0 = 1;
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL, "reserved0");
	r = good(0, PAGE);
	r.reserved[0] = 1;
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL, "reserved[0]");
	r = good(0, PAGE);
	r.reserved[1] = 0x8000000000000000ull;
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL, "reserved[1]");

	/* Size. */
	r = good(0, 0);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL, "zero size");

	/* Alignment. */
	r = good(1, PAGE);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "unaligned offset");
	r = good(PAGE - 1, PAGE);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "offset one byte short of a page");
	r = good(0, PAGE + 1);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "unaligned size");
	r = good(0, PAGE / 2);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EINVAL,
		 "sub-page size");

	/* Overflow must be rejected as overflow, not laundered into a
	 * small in-range end offset. */
	r = good(0xffffffffffffe000ull, 0x4000);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EOVERFLOW,
		 "offset+size wraps");
	r = good(PAGE, 0xfffffffffffff000ull);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -EOVERFLOW,
		 "huge size wraps");

	/* Bounds. */
	r = good(BAR, PAGE);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -ERANGE,
		 "offset at end of BAR");
	r = good(BAR - PAGE, PAGE * 2);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), -ERANGE,
		 "range straddles the end of BAR");
	r = good(BAR - PAGE, PAGE);
	CHECK_EQ(cnuasgpu_export_check(&r, PAGE, BAR), 0,
		 "last page of BAR is valid");

	/* A caller that passes a nonsense page size gets EINVAL rather
	 * than a divide-by-zero or a mask of all ones. */
	r = good(0, PAGE);
	CHECK_EQ(cnuasgpu_export_check(&r, 0, BAR), -EINVAL, "zero page size");
	CHECK_EQ(cnuasgpu_export_check(&r, 3000, BAR), -EINVAL,
		 "non-power-of-two page size");

	/* Larger page sizes shift what is acceptable. */
	r = good(PAGE, PAGE);
	CHECK_EQ(cnuasgpu_export_check(&r, 65536, BAR), -EINVAL,
		 "4K-aligned request on a 64K-page host");
	r = good(65536, 65536);
	CHECK_EQ(cnuasgpu_export_check(&r, 65536, BAR), 0,
		 "64K-aligned request on a 64K-page host");
}

int main(void)
{
	test_struct_layout();
	test_ioctl_numbers();
	test_flag_values();
	test_export_check();

	if (failures) {
		fprintf(stderr, "peermem_abi_smoke: %d failure(s)\n", failures);
		return 1;
	}
	printf("peermem_abi_smoke: OK\n");
	return 0;
}
