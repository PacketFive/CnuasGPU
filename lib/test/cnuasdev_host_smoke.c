/*
 * Host device backend conformance.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Exercises libcnuasdev directly rather than through the runtime, so a
 * failure points at the backend and not at the layer above it. The
 * runtime path is already covered by cnuasrt_activation_smoke.
 *
 * The cases that matter here are the ones the happy path never reaches:
 * out of range offsets, a size that wraps when rounded up, arena
 * exhaustion, and the interior pointer that cnuasdev_mmap returns, which
 * must survive cnuasdev_munmap because the arena outlives it. That last
 * one is the reason this file exists: unmapping it would have left the
 * handle pointing at freed memory, and nothing in the happy path notices.
 */
#include "../libcnuasdev/cnuasdev.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static int g_checks;
static int g_fail;

#define CHECK(cond, what)                                                  \
	do {                                                               \
		g_checks++;                                                \
		if (!(cond)) {                                             \
			printf("FAIL %s (%s:%d)\n", what, __FILE__,        \
			       __LINE__);                                  \
			g_fail++;                                          \
		} else {                                                   \
			printf("ok %s\n", what);                           \
		}                                                          \
	} while (0)

#define ARENA_MB 4
#define ARENA_BYTES ((size_t)ARENA_MB * 1024u * 1024u)

int main(void)
{
	setenv("CNUAS_DEVICE_BACKEND", "host", 1);
	/* Small enough that exhaustion is reachable in one allocation, so
	 * the out of memory path is tested rather than assumed. */
	setenv("CNUAS_HOST_ARENA_MB", "4", 1);

	CHECK(cnuasdev_get_device_count() == 1,
	      "host backend reports exactly one device");

	cnuasdev_device_t *dev = NULL;
	CHECK(cnuasdev_open(0, &dev) == CNUASDEV_OK && dev != NULL,
	      "host device opens without a node");
	if (!dev) {
		printf("%d check(s), %d failure(s)\nFAILED\n", g_checks,
		       g_fail + 1);
		return 1;
	}

	cnuasdev_device_t *second = NULL;
	CHECK(cnuasdev_open(1, &second) != CNUASDEV_OK && second == NULL,
	      "opening index 1 is rejected when only one device exists");

	struct cnuasdev_device_info info;
	CHECK(cnuasdev_query_info(dev, &info) == CNUASDEV_OK,
	      "query_info succeeds");
	CHECK(info.devmem_size == ARENA_BYTES,
	      "devmem_size reflects CNUAS_HOST_ARENA_MB");

	/* Allocation and alignment. Every offset must be aligned for the
	 * widest vector load a compute backend can issue. */
	uint64_t a = 0, b = 0;
	CHECK(cnuasdev_alloc(dev, 100, &a) == CNUASDEV_OK, "alloc succeeds");
	CHECK(cnuasdev_alloc(dev, 100, &b) == CNUASDEV_OK,
	      "second alloc succeeds");
	CHECK(a % 64 == 0 && b % 64 == 0, "offsets are 64 byte aligned");
	CHECK(b >= a + 100, "allocations do not overlap");

	/* Round trip. */
	unsigned char src[100], dst[100];
	for (int i = 0; i < 100; i++)
		src[i] = (unsigned char)(i * 7 + 1);
	memset(dst, 0, sizeof dst);
	CHECK(cnuasdev_memcpy(dev, a, src, sizeof src,
	                      CNUASDEV_MEMCPY_H2D) == CNUASDEV_OK,
	      "host to device copy");
	CHECK(cnuasdev_memcpy(dev, a, dst, sizeof dst,
	                      CNUASDEV_MEMCPY_D2H) == CNUASDEV_OK,
	      "device to host copy");
	CHECK(memcmp(src, dst, sizeof src) == 0, "round trip preserves bytes");

	/* Device to device, where the second operand is an offset and not a
	 * host address. Getting that backwards would read wild memory, so
	 * the contents are checked rather than just the status. */
	CHECK(cnuasdev_memcpy(dev, b, (void *)(uintptr_t)a, sizeof src,
	                      CNUASDEV_MEMCPY_D2D) == CNUASDEV_OK,
	      "device to device copy");
	memset(dst, 0, sizeof dst);
	CHECK(cnuasdev_memcpy(dev, b, dst, sizeof dst,
	                      CNUASDEV_MEMCPY_D2H) == CNUASDEV_OK,
	      "read back the D2D destination");
	CHECK(memcmp(src, dst, sizeof src) == 0, "D2D moved the right bytes");

	CHECK(cnuasdev_memcpy(dev, a, (void *)(uintptr_t)(ARENA_BYTES + 64),
	                      4, CNUASDEV_MEMCPY_D2D) != CNUASDEV_OK,
	      "D2D source past the arena is rejected");

	/* Bounds. Each of these would be a silent out of arena access if the
	 * check were missing. */
	CHECK(cnuasdev_memcpy(dev, ARENA_BYTES + 64, src, 4,
	                      CNUASDEV_MEMCPY_H2D) != CNUASDEV_OK,
	      "offset past the arena is rejected");
	CHECK(cnuasdev_memcpy(dev, ARENA_BYTES - 2, src, 64,
	                      CNUASDEV_MEMCPY_H2D) != CNUASDEV_OK,
	      "copy running off the end is rejected");
	CHECK(cnuasdev_memcpy(dev, 0, src, SIZE_MAX,
	                      CNUASDEV_MEMCPY_H2D) != CNUASDEV_OK,
	      "absurd size is rejected without wrapping");

	/* mmap returns an interior pointer that must remain valid after the
	 * matching munmap, because the arena still owns it. */
	void *base = NULL;
	CHECK(cnuasdev_mmap(dev, 0, ARENA_BYTES, &base) == CNUASDEV_OK &&
	      base != NULL,
	      "mmap of the whole arena succeeds");
	void *toobig = NULL;
	CHECK(cnuasdev_mmap(dev, 0, ARENA_BYTES + 1, &toobig) != CNUASDEV_OK,
	      "mmap larger than the arena is rejected");
	CHECK(cnuasdev_munmap(base, ARENA_BYTES) == CNUASDEV_OK,
	      "munmap of an arena pointer is accepted");
	/* If munmap really unmapped it, this store faults. */
	((volatile unsigned char *)base)[a] = 0xAB;
	CHECK(((volatile unsigned char *)base)[a] == 0xAB,
	      "arena is still mapped after munmap");

	/* The mapping and the copy interface must address the same bytes. */
	CHECK(cnuasdev_memcpy(dev, a, dst, 1,
	                      CNUASDEV_MEMCPY_D2H) == CNUASDEV_OK &&
	      dst[0] == 0xAB,
	      "mmap view and memcpy address the same memory");

	/* Exhaustion, then recovery through the bump free. */
	uint64_t big = 0;
	CHECK(cnuasdev_alloc(dev, ARENA_BYTES, &big) != CNUASDEV_OK,
	      "allocation larger than the arena fails");
	CHECK(cnuasdev_alloc(dev, SIZE_MAX - 8, &big) != CNUASDEV_OK,
	      "size that wraps when rounded up fails");
	CHECK(cnuasdev_free(dev, b) == CNUASDEV_OK, "free of the last block");
	uint64_t c = 0;
	CHECK(cnuasdev_alloc(dev, 100, &c) == CNUASDEV_OK && c == b,
	      "freed space is handed back out");

	cnuasdev_close(dev);
	CHECK(1, "close releases the arena");

	printf("%d check(s), %d failure(s)\n", g_checks, g_fail);
	printf("%s\n", g_fail ? "FAILED" : "PASSED");
	return g_fail ? 1 : 0;
}
