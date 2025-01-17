/*
 * libcnuasrt SGEMM test.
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

static void ref_sgemm(int M, int N, int K, float alpha,
                      const float *A, const float *B,
                      float beta, float *C)
{
	for (int i = 0; i < M; i++) {
		for (int j = 0; j < N; j++) {
			double acc = 0.0;
			for (int k = 0; k < K; k++)
				acc += (double)A[i*K + k] * (double)B[k*N + j];
			C[i*N + j] = alpha * (float)acc + beta * C[i*N + j];
		}
	}
}

static int run_case(int M, int N, int K, float alpha, float beta,
                    int do_ref)
{
	const size_t Abytes = (size_t)M * K * sizeof(float);
	const size_t Bbytes = (size_t)K * N * sizeof(float);
	const size_t Cbytes = (size_t)M * N * sizeof(float);

	cnuasDevicePtr_t dA, dB, dC;
	CHECK(cnuasMalloc(&dA, Abytes));
	CHECK(cnuasMalloc(&dB, Bbytes));
	CHECK(cnuasMalloc(&dC, Cbytes));

	float *hA = aligned_alloc(64, Abytes);
	float *hB = aligned_alloc(64, Bbytes);
	float *hC = aligned_alloc(64, Cbytes);
	float *hCinit = aligned_alloc(64, Cbytes);
	float *hRef = aligned_alloc(64, Cbytes);
	if (!hA || !hB || !hC || !hCinit || !hRef)
		return 1;

	for (size_t i = 0; i < (size_t)M*K; i++)
		hA[i] = ((float)(rand() & 0xFFFF) / 65535.0f) - 0.5f;
	for (size_t i = 0; i < (size_t)K*N; i++)
		hB[i] = ((float)(rand() & 0xFFFF) / 65535.0f) - 0.5f;
	for (size_t i = 0; i < (size_t)M*N; i++)
		hCinit[i] = ((float)(rand() & 0xFFFF) / 65535.0f) - 0.5f;
	memcpy(hC, hCinit, Cbytes);

	CHECK(cnuasMemcpy((void *)dA, hA, Abytes, cnuasMemcpyHostToDevice));
	CHECK(cnuasMemcpy((void *)dB, hB, Bbytes, cnuasMemcpyHostToDevice));
	CHECK(cnuasMemcpy((void *)dC, hC, Cbytes, cnuasMemcpyHostToDevice));

	double t0 = now_s();
	CHECK(cnuasSgemm(dC, dA, dB, M, N, K, alpha, beta));
	double t1 = now_s();
	CHECK(cnuasDeviceSynchronize());

	CHECK(cnuasMemcpy(hC, (void *)dC, Cbytes, cnuasMemcpyDeviceToHost));

	double gflops = (2.0 * M * N * K) / ((t1 - t0) * 1e9);
	printf("SGEMM M=%d N=%d K=%d alpha=%g beta=%g  time=%.2f ms  %.2f GFLOP/s",
	       M, N, K, alpha, beta, (t1 - t0) * 1e3, gflops);

	if (do_ref) {
		memcpy(hRef, hCinit, Cbytes);
		ref_sgemm(M, N, K, alpha, hA, hB, beta, hRef);
		double maxerr = 0.0, refmax = 0.0;
		for (size_t i = 0; i < (size_t)M*N; i++) {
			double e = fabs((double)hC[i] - (double)hRef[i]);
			if (e > maxerr) maxerr = e;
			double r = fabs((double)hRef[i]);
			if (r > refmax) refmax = r;
		}
		double rel = maxerr / (refmax + 1e-30);
		printf("  maxerr=%g rel=%g", maxerr, rel);
		if (rel > 1e-4) {
			fprintf(stderr, "\nFAIL: precision\n");
			return 1;
		}
	}
	printf("\n");

	CHECK(cnuasFree(dA));
	CHECK(cnuasFree(dB));
	CHECK(cnuasFree(dC));
	free(hA); free(hB); free(hC); free(hCinit); free(hRef);
	return 0;
}

int main(int argc, char **argv)
{
	CHECK(cnuasInit(0));
	CHECK(cnuasSetDevice(0));

	srand(42);

	/* Correctness cases - verify against scalar reference. */
	if (run_case(8, 8, 8, 1.0f, 0.0f, 1)) return 1;
	if (run_case(8, 8, 8, 2.5f, -1.0f, 1)) return 1;
	if (run_case(64, 64, 64, 1.0f, 0.0f, 1)) return 1;
	if (run_case(128, 128, 128, 1.0f, 0.0f, 1)) return 1;
	/* Non-multiple-of-MR sizes to exercise edge tile. */
	if (run_case(13, 17, 19, 1.0f, 0.0f, 1)) return 1;
	if (run_case(257, 191, 333, 1.7f, 0.3f, 1)) return 1;

	/* Performance case (no reference - too slow at this size). */
	int big = (argc > 1) ? atoi(argv[1]) : 1024;
	if (run_case(big, big, big, 1.0f, 0.0f, 0)) return 1;

	CHECK(cnuasShutdown());
	printf("PASS\n");
	return 0;
}
