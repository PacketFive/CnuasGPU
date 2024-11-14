/*
 * libcnuasrt compute primitives smoke test.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 */
#include "cnuasrt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(c) do { cnuasError_t _e=(c); if(_e!=cnuasSuccess){ \
	fprintf(stderr,"FAIL %s -> %s\n",#c,cnuasGetErrorString(_e)); return 1;} } while(0)

static double now_s(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(void)
{
	CHECK(cnuasInit(0));
	CHECK(cnuasSetDevice(0));

	const size_t N = 1u << 20;  /* 1 Mi elements -> 4 MiB per buffer */
	const size_t BYTES = N * sizeof(float);

	cnuasDevicePtr_t dA, dB, dC;
	CHECK(cnuasMalloc(&dA, BYTES));
	CHECK(cnuasMalloc(&dB, BYTES));
	CHECK(cnuasMalloc(&dC, BYTES));

	float *hA = aligned_alloc(64, BYTES);
	float *hB = aligned_alloc(64, BYTES);
	float *hC = aligned_alloc(64, BYTES);
	float *hRef = aligned_alloc(64, BYTES);
	if (!hA || !hB || !hC || !hRef) {
		fprintf(stderr, "FAIL: aligned_alloc\n"); return 1;
	}
	for (size_t i = 0; i < N; i++) {
		hA[i] = (float)((i % 1024) - 512) * 0.001f;
		hB[i] = (float)((i % 2048) - 1024) * 0.0005f;
	}

	CHECK(cnuasMemcpy((void *)dA, hA, BYTES, cnuasMemcpyHostToDevice));
	CHECK(cnuasMemcpy((void *)dB, hB, BYTES, cnuasMemcpyHostToDevice));

	/* VectorAdd */
	double t0 = now_s();
	CHECK(cnuasVectorAddF32(dC, dA, dB, N));
	double t1 = now_s();
	CHECK(cnuasMemcpy(hC, (void *)dC, BYTES, cnuasMemcpyDeviceToHost));

	for (size_t i = 0; i < N; i++) hRef[i] = hA[i] + hB[i];
	double maxerr = 0.0;
	for (size_t i = 0; i < N; i++) {
		double e = fabs((double)hC[i] - (double)hRef[i]);
		if (e > maxerr) maxerr = e;
	}
	printf("VectorAdd:   N=%zu time=%.3f ms throughput=%.2f GB/s "
	       "maxerr=%g\n",
	       N, (t1 - t0) * 1e3,
	       (3.0 * BYTES) / ((t1 - t0) * 1e9), maxerr);
	if (maxerr > 1e-5) {
		fprintf(stderr, "FAIL: VectorAdd precision\n"); return 1;
	}

	/* VectorScale */
	float alpha = 2.5f;
	t0 = now_s();
	CHECK(cnuasVectorScaleF32(dC, dA, alpha, N));
	t1 = now_s();
	CHECK(cnuasMemcpy(hC, (void *)dC, BYTES, cnuasMemcpyDeviceToHost));
	for (size_t i = 0; i < N; i++) hRef[i] = alpha * hA[i];
	maxerr = 0.0;
	for (size_t i = 0; i < N; i++) {
		double e = fabs((double)hC[i] - (double)hRef[i]);
		if (e > maxerr) maxerr = e;
	}
	printf("VectorScale: N=%zu time=%.3f ms throughput=%.2f GB/s "
	       "maxerr=%g\n",
	       N, (t1 - t0) * 1e3,
	       (2.0 * BYTES) / ((t1 - t0) * 1e9), maxerr);
	if (maxerr > 1e-5) {
		fprintf(stderr, "FAIL: VectorScale precision\n"); return 1;
	}

	/* VectorDot */
	float dot = 0.0f;
	t0 = now_s();
	CHECK(cnuasVectorDotF32(dA, dB, N, &dot));
	t1 = now_s();
	double dot_ref = 0.0;
	for (size_t i = 0; i < N; i++) dot_ref += (double)hA[i] * (double)hB[i];
	double rel = fabs((double)dot - dot_ref) / (fabs(dot_ref) + 1e-30);
	printf("VectorDot:   N=%zu time=%.3f ms throughput=%.2f GB/s "
	       "result=%g (ref=%g rel_err=%g)\n",
	       N, (t1 - t0) * 1e3,
	       (2.0 * BYTES) / ((t1 - t0) * 1e9), dot, dot_ref, rel);
	if (rel > 1e-4) {
		fprintf(stderr, "FAIL: VectorDot precision\n"); return 1;
	}

	CHECK(cnuasFree(dA));
	CHECK(cnuasFree(dB));
	CHECK(cnuasFree(dC));
	CHECK(cnuasShutdown());
	free(hA); free(hB); free(hC); free(hRef);
	printf("PASS\n");
	return 0;
}
