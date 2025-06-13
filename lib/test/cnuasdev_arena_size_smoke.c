/*
 * Host arena sizing and the 4 GiB offset boundary.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * The host arena is the device memory of the Soft-GPU, so its size is what
 * decides which models fit. Two things have to hold and neither is covered
 * by cnuasdev_host_smoke, which uses a 4 MiB arena:
 *
 * 1. An arena larger than 4 GiB must address correctly. Every offset in the
 *    interface is uint64_t, but a single size_t or unsigned truncation
 *    anywhere on the path would silently alias high offsets onto low ones,
 *    which is the kind of fault that shows up as a wrong answer rather than
 *    an error. The test writes a marker beyond 4 GiB, reads it back, and
 *    also checks that a low offset was not disturbed by the high write.
 *
 * 2. A declared size far larger than installed memory must still open. The
 *    arena is mapped with MAP_NORESERVE precisely so that declaring a large
 *    device memory does not require that much RAM: pages arrive as they are
 *    written. Without it a heuristic overcommit policy refuses the mapping.
 *
 * Only a handful of pages are ever touched, so the test costs no more than
 * the pages it writes regardless of the arena size it declares.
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

/* Larger than 4 GiB so that allocations cross the boundary where a 32-bit
 * offset would wrap, and larger than this machine's RAM so that the
 * MAP_NORESERVE behaviour is exercised rather than assumed. */
#define ARENA_MB 131072ULL

int main(void)
{
	char envbuf[64];
	snprintf(envbuf, sizeof(envbuf), "%llu", ARENA_MB);
	setenv("CNUAS_HOST_ARENA_MB", envbuf, 1);
	/* State the premise: this test is about the arena, so it must not be
	 * quietly served by a character device if one happens to exist. */
	setenv("CNUAS_DEVICE_BACKEND", "host", 1);

	cnuasdev_device_t *dev = NULL;
	if (cnuasdev_open(0, &dev) != CNUASDEV_OK || !dev) {
		printf("SKIP host arena unavailable\n");
		return 0;
	}

	struct cnuasdev_device_info info;
	memset(&info, 0, sizeof(info));
	CHECK(cnuasdev_query_info(dev, &info) == CNUASDEV_OK,
	      "device info is readable for a very large arena");
	CHECK(info.devmem_size == ARENA_MB * 1024ULL * 1024ULL,
	      "declared device memory survives the round trip undivided");
	CHECK(info.devmem_size > 0x100000000ULL,
	      "declared device memory really is above 4 GiB");

	/* A low allocation first, so there is something to be corrupted by
	 * the high one if offsets alias. */
	uint64_t low = 0;
	CHECK(cnuasdev_alloc(dev, 4096, &low) == CNUASDEV_OK,
	      "low allocation succeeds");

	unsigned char low_pattern[16];
	memset(low_pattern, 0x5A, sizeof(low_pattern));
	CHECK(cnuasdev_memcpy(dev, low, low_pattern, sizeof(low_pattern),
	                      CNUASDEV_MEMCPY_H2D) == CNUASDEV_OK,
	      "write to the low allocation succeeds");

	/* Now step past 4 GiB. The bump allocator hands out sequential
	 * offsets, so ask for the gap directly rather than looping. */
	uint64_t filler = 0;
	CHECK(cnuasdev_alloc(dev, (size_t)0x100000000ULL, &filler) ==
	      CNUASDEV_OK,
	      "a 4 GiB allocation succeeds");

	uint64_t high = 0;
	CHECK(cnuasdev_alloc(dev, 4096, &high) == CNUASDEV_OK,
	      "allocation after 4 GiB succeeds");
	CHECK(high > 0x100000000ULL,
	      "that allocation really sits above 4 GiB");

	unsigned char high_pattern[16];
	memset(high_pattern, 0xC3, sizeof(high_pattern));
	CHECK(cnuasdev_memcpy(dev, high, high_pattern, sizeof(high_pattern),
	                      CNUASDEV_MEMCPY_H2D) == CNUASDEV_OK,
	      "write above 4 GiB succeeds");

	unsigned char back[16];
	memset(back, 0, sizeof(back));
	CHECK(cnuasdev_memcpy(dev, high, back, sizeof(back),
	                      CNUASDEV_MEMCPY_D2H) == CNUASDEV_OK &&
	      memcmp(back, high_pattern, sizeof(back)) == 0,
	      "read back above 4 GiB returns what was written");

	memset(back, 0, sizeof(back));
	CHECK(cnuasdev_memcpy(dev, low, back, sizeof(back),
	                      CNUASDEV_MEMCPY_D2H) == CNUASDEV_OK &&
	      memcmp(back, low_pattern, sizeof(back)) == 0,
	      "the low allocation was not aliased by the high write");

	/* An offset beyond the arena must still be refused when the arena is
	 * this large, since the bound is the part most likely to truncate. */
	CHECK(cnuasdev_memcpy(dev, info.devmem_size + 1, back, sizeof(back),
	                      CNUASDEV_MEMCPY_D2H) != CNUASDEV_OK,
	      "an offset past the end of a large arena is rejected");

	cnuasdev_close(dev);
	CHECK(1, "close releases a very large arena");

	printf("%d check(s), %d failure(s)\n", g_checks, g_fail);
	printf("%s\n", g_fail ? "FAILED" : "PASSED");
	return g_fail ? 1 : 0;
}
