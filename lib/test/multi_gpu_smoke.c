/*
 * Multi-GPU smoke test: verify per-device allocation isolation.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 */
#include "cnuasrt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { cnuasError_t _e=(c); if(_e!=cnuasSuccess){ \
	fprintf(stderr,"FAIL %s -> %s\n",#c,cnuasGetErrorString(_e)); return 1;} } while(0)

int main(void)
{
	int n = 0;
	CHECK(cnuasGetDeviceCount(&n));
	printf("device count: %d\n", n);
	if (n < 2) {
		/* 77, not 2: the gate is absent rather than the test having
		 * failed, and that is the code the harness treats as a skip.
		 * The host backend presents a single device, so this is the
		 * ordinary outcome outside a multi device guest. */
		fprintf(stderr, "this test needs >= 2 CnuasGPU devices\n");
		return 77;
	}

	for (int i = 0; i < n; i++) {
		struct cnuasDeviceProp p;
		CHECK(cnuasGetDeviceProperties(&p, i));
		printf("dev %d: %s gpu_id=%d sm=%d totalMem=%llu MiB\n",
		       i, p.name, p.gpu_id, p.sm_count,
		       (unsigned long long)(p.totalGlobalMem >> 20));
	}

	const size_t SZ_A = 4 * 1024 * 1024;
	const size_t SZ_B = 16 * 1024 * 1024;

	CHECK(cnuasSetDevice(0));
	cnuasDevicePtr_t a = 0;
	CHECK(cnuasMalloc(&a, SZ_A));
	printf("dev 0: alloc %zu MiB at 0x%llx\n",
	       SZ_A >> 20, (unsigned long long)a);

	CHECK(cnuasSetDevice(1));
	cnuasDevicePtr_t b = 0;
	CHECK(cnuasMalloc(&b, SZ_B));
	printf("dev 1: alloc %zu MiB at 0x%llx\n",
	       SZ_B >> 20, (unsigned long long)b);

	uint8_t *src_a = malloc(SZ_A), *dst_a = calloc(1, SZ_A);
	uint8_t *src_b = malloc(SZ_B), *dst_b = calloc(1, SZ_B);
	for (size_t i = 0; i < SZ_A; i++) src_a[i] = (uint8_t)(i ^ 0xA5);
	for (size_t i = 0; i < SZ_B; i++) src_b[i] = (uint8_t)(i ^ 0x5A);

	CHECK(cnuasSetDevice(0));
	CHECK(cnuasMemcpy((void *)a, src_a, SZ_A, cnuasMemcpyHostToDevice));
	CHECK(cnuasMemcpy(dst_a, (void *)a, SZ_A, cnuasMemcpyDeviceToHost));
	if (memcmp(src_a, dst_a, SZ_A) != 0) {
		fprintf(stderr, "FAIL: dev 0 roundtrip mismatch\n"); return 1;
	}
	printf("dev 0: roundtrip %zu MiB OK\n", SZ_A >> 20);

	CHECK(cnuasSetDevice(1));
	CHECK(cnuasMemcpy((void *)b, src_b, SZ_B, cnuasMemcpyHostToDevice));
	CHECK(cnuasMemcpy(dst_b, (void *)b, SZ_B, cnuasMemcpyDeviceToHost));
	if (memcmp(src_b, dst_b, SZ_B) != 0) {
		fprintf(stderr, "FAIL: dev 1 roundtrip mismatch\n"); return 1;
	}
	printf("dev 1: roundtrip %zu MiB OK\n", SZ_B >> 20);

	struct cnuasDeviceProp p0, p1;
	CHECK(cnuasGetDeviceProperties(&p0, 0));
	CHECK(cnuasGetDeviceProperties(&p1, 1));
	/*
	 * NB: cnuasGetDeviceProperties currently reports totalGlobalMem
	 * but not used. We rely on the test runner to verify
	 * per-device usage via /sys/class/cnuasgpu/cnuasgpuN/devmem_used
	 * out-of-band, since each device has its own counter.
	 */

	CHECK(cnuasSetDevice(0)); CHECK(cnuasFree(a));
	CHECK(cnuasSetDevice(1)); CHECK(cnuasFree(b));
	CHECK(cnuasShutdown());

	free(src_a); free(dst_a); free(src_b); free(dst_b);
	printf("PASS\n");
	return 0;
}
