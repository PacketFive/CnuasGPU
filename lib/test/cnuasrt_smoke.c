/*
 * libcnuasrt smoke test.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Mirrors the canonical CUDA "Hello, GPU" pattern:
 *   1. cnuasGetDeviceCount + cnuasSetDevice(0)
 *   2. cnuasGetDeviceProperties
 *   3. cnuasMalloc / cnuasMemcpy(H2D) / cnuasMemcpy(D2H) / cnuasFree
 *   4. Verify byte-for-byte roundtrip on 1 MiB buffer
 */
#include "cnuasrt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do {                                                  \
	cnuasError_t _e = (call);                                          \
	if (_e != cnuasSuccess) {                                          \
		fprintf(stderr, "FAIL %s:%d: %s -> %s\n",                 \
		        __FILE__, __LINE__, #call,                        \
		        cnuasGetErrorString(_e));                          \
		return 1;                                                 \
	}                                                                 \
} while (0)

int main(void)
{
	int n = 0;
	CHECK(cnuasGetDeviceCount(&n));
	printf("cnuasGetDeviceCount: %d\n", n);
	if (n == 0) {
		fprintf(stderr, "no CnuasGPU devices visible\n");
		return 1;
	}

	CHECK(cnuasSetDevice(0));

	struct cnuasDeviceProp prop = {0};
	CHECK(cnuasGetDeviceProperties(&prop, 0));
	printf("device 0: name='%s' gpu_id=%d sm=%d lanes=%d tensor=%d "
	       "totalGlobalMem=%llu MiB fw=0x%08x rev=%u\n",
	       prop.name, prop.gpu_id, prop.sm_count, prop.lanes_per_sm,
	       prop.tensor_size,
	       (unsigned long long)(prop.totalGlobalMem >> 20),
	       prop.fw_version, prop.revision);

	const size_t N = 1 * 1024 * 1024;
	uint8_t *h_src = malloc(N);
	uint8_t *h_dst = calloc(1, N);
	if (!h_src || !h_dst)
		return 1;
	for (size_t i = 0; i < N; i++)
		h_src[i] = (uint8_t)(i * 31 + 7);

	cnuasDevicePtr_t d_a = 0, d_b = 0;
	CHECK(cnuasMalloc(&d_a, N));
	CHECK(cnuasMalloc(&d_b, N));
	printf("cnuasMalloc: d_a=0x%llx d_b=0x%llx\n",
	       (unsigned long long)d_a, (unsigned long long)d_b);

	CHECK(cnuasMemcpy((void *)d_a, h_src, N, cnuasMemcpyHostToDevice));
	CHECK(cnuasMemcpy((void *)d_b, (void *)d_a, N, cnuasMemcpyDeviceToDevice));
	CHECK(cnuasMemcpy(h_dst, (void *)d_b, N, cnuasMemcpyDeviceToHost));
	CHECK(cnuasDeviceSynchronize());

	if (memcmp(h_src, h_dst, N) != 0) {
		fprintf(stderr, "FAIL: roundtrip mismatch\n");
		return 1;
	}
	printf("roundtrip OK: H2D -> D2D -> D2H, %zu bytes match\n", N);

	CHECK(cnuasFree(d_a));
	CHECK(cnuasFree(d_b));
	CHECK(cnuasShutdown());

	free(h_src);
	free(h_dst);
	printf("PASS\n");
	return 0;
}
