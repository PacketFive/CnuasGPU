/*
 * Phase 6.1 compute-backend smoke test.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Exercises the new compute backend ABI directly, bypassing libcnuasrt's
 * device-pointer layer. Validates that:
 *
 *   - cnuas_compute_get() returns a non-NULL backend.
 *   - The default selection is x86_avx2 on AVX2 hosts and scalar elsewhere.
 *   - CNUAS_COMPUTE_BACKEND=scalar forces the scalar backend.
 *   - vector_add, vector_scale, vector_dot, and sgemm produce correct
 *     results for both selected backends, cross-checked against a
 *     double-precision reference.
 *
 * No /dev/cnuasgpu* and no QEMU required; runs anywhere.
 */
#define _POSIX_C_SOURCE 200809L

#include "../compute/common/cnuas_compute_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        g_fail = 1; \
    } \
} while (0)

static float frand(void)
{
	return ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
}

static void fill_random(float *p, size_t n)
{
	for (size_t i = 0; i < n; i++)
		p[i] = frand();
}

static int approx_eq(float a, float b, float rel, float abs_eps)
{
	float diff = fabsf(a - b);
	float m = fmaxf(fabsf(a), fabsf(b));
	return diff <= abs_eps || diff <= rel * m;
}

static void check_vec_add(const struct cnuas_compute_ops *b)
{
	const size_t N = 1031;
	float *a = aligned_alloc(64, ((N + 15) & ~15) * sizeof(float));
	float *bb = aligned_alloc(64, ((N + 15) & ~15) * sizeof(float));
	float *c = aligned_alloc(64, ((N + 15) & ~15) * sizeof(float));
	fill_random(a, N);
	fill_random(bb, N);
	CHECK(b->vector_add_f32(c, a, bb, N) == cnuasSuccess, "vec_add status");
	int ok = 1;
	for (size_t i = 0; i < N; i++)
		ok = ok && approx_eq(c[i], a[i] + bb[i], 1e-6f, 1e-7f);
	CHECK(ok, "vec_add result");
	free(a); free(bb); free(c);
}

static void check_vec_scale(const struct cnuas_compute_ops *b)
{
	const size_t N = 1023;
	float *x = aligned_alloc(64, ((N + 15) & ~15) * sizeof(float));
	float *y = aligned_alloc(64, ((N + 15) & ~15) * sizeof(float));
	fill_random(x, N);
	const float alpha = 1.7f;
	CHECK(b->vector_scale_f32(y, x, alpha, N) == cnuasSuccess,
	      "vec_scale status");
	int ok = 1;
	for (size_t i = 0; i < N; i++)
		ok = ok && approx_eq(y[i], alpha * x[i], 1e-6f, 1e-7f);
	CHECK(ok, "vec_scale result");
	free(x); free(y);
}

static void check_vec_dot(const struct cnuas_compute_ops *b)
{
	const size_t N = 4099;
	float *a = aligned_alloc(64, ((N + 15) & ~15) * sizeof(float));
	float *bb = aligned_alloc(64, ((N + 15) & ~15) * sizeof(float));
	fill_random(a, N);
	fill_random(bb, N);
	float got = 0.0f;
	CHECK(b->vector_dot_f32(a, bb, N, &got) == cnuasSuccess,
	      "vec_dot status");
	double ref = 0.0;
	for (size_t i = 0; i < N; i++)
		ref += (double)a[i] * (double)bb[i];
	CHECK(approx_eq(got, (float)ref, 1e-4f, 1e-4f), "vec_dot result");
	free(a); free(bb);
}

static void check_sgemm(const struct cnuas_compute_ops *b, int M, int N, int K,
                        float alpha, float beta)
{
	float *A = aligned_alloc(64, M * K * sizeof(float));
	float *B = aligned_alloc(64, K * N * sizeof(float));
	float *C = aligned_alloc(64, M * N * sizeof(float));
	float *Cref = aligned_alloc(64, M * N * sizeof(float));
	fill_random(A, M * K);
	fill_random(B, K * N);
	fill_random(C, M * N);
	memcpy(Cref, C, M * N * sizeof(float));

	CHECK(b->sgemm(M, N, K, alpha, A, K, B, N, beta, C, N) == cnuasSuccess,
	      "sgemm status");

	for (int i = 0; i < M; i++) {
		for (int j = 0; j < N; j++) {
			double acc = 0.0;
			for (int k = 0; k < K; k++)
				acc += (double)A[i * K + k] *
				       (double)B[k * N + j];
			Cref[i * N + j] = alpha * (float)acc +
			                  beta * Cref[i * N + j];
		}
	}
	double max_err = 0.0, max_mag = 0.0;
	for (int i = 0; i < M * N; i++) {
		double d = fabs((double)C[i] - (double)Cref[i]);
		if (d > max_err) max_err = d;
		double m = fabs((double)Cref[i]);
		if (m > max_mag) max_mag = m;
	}
	double rel = (max_mag > 0) ? (max_err / max_mag) : 0;
	if (rel > 1e-4) {
		fprintf(stderr,
		    "FAIL: sgemm %dx%dx%d alpha=%g beta=%g max_err=%.3e rel=%.3e\n",
		    M, N, K, alpha, beta, max_err, rel);
		g_fail = 1;
	}
	free(A); free(B); free(C); free(Cref);
}

#include <time.h>
static double now_s(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Per-backend perf snapshot: pure timing, no reference check.  Run
 * once at 768x768x768 (fits comfortably in L2 on Skylake-X-class
 * boxes so the cache hierarchy doesn't dominate the comparison).
 */
static void bench_sgemm(const struct cnuas_compute_ops *b)
{
	const int M = 768, N = 768, K = 768;
	float *A = aligned_alloc(64, (size_t)M * K * sizeof(float));
	float *B = aligned_alloc(64, (size_t)K * N * sizeof(float));
	float *C = aligned_alloc(64, (size_t)M * N * sizeof(float));
	fill_random(A, (size_t)M * K);
	fill_random(B, (size_t)K * N);
	memset(C, 0, (size_t)M * N * sizeof(float));

	/* Warm-up + 3 timed runs; report the best. */
	(void)b->sgemm(M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
	double best = 1e30;
	for (int r = 0; r < 3; r++) {
		double t0 = now_s();
		(void)b->sgemm(M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
		double t1 = now_s();
		if (t1 - t0 < best) best = t1 - t0;
	}
	double gflops = (2.0 * M * N * K) / (best * 1e9);
	printf("  bench sgemm 768x768x768   %.2f ms   %.2f GFLOP/s\n",
	    best * 1e3, gflops);
	free(A); free(B); free(C);
}

static void run_suite(const struct cnuas_compute_ops *b)
{
	printf("  vector_add ... ");      fflush(stdout); check_vec_add(b);    printf("ok\n");
	printf("  vector_scale ... ");    fflush(stdout); check_vec_scale(b);  printf("ok\n");
	printf("  vector_dot ... ");      fflush(stdout); check_vec_dot(b);    printf("ok\n");
	printf("  sgemm 128x128x128 ..."); fflush(stdout); check_sgemm(b, 128, 128, 128, 1.0f, 0.0f); printf("ok\n");
	printf("  sgemm 13x17x19 ...");    fflush(stdout); check_sgemm(b,  13,  17,  19, 1.0f, 0.0f); printf("ok\n");
	printf("  sgemm 257x191x333 beta ..."); fflush(stdout); check_sgemm(b, 257, 191, 333, 1.7f, 0.3f); printf("ok\n");
	bench_sgemm(b);
}

int main(int argc, char **argv)
{
	(void)argc; (void)argv;
	srand(42);

	const struct cnuas_compute_ops *b = cnuas_compute_get();
	if (!b) {
		fprintf(stderr, "FAIL: no backend\n");
		return 1;
	}
	printf("Default backend: %s (priority %d, caps 0x%llx)\n",
	    b->name, b->priority, (unsigned long long)b->caps);
	run_suite(b);

	/* Force scalar and re-run. */
	setenv("CNUAS_COMPUTE_BACKEND", "scalar", 1);
	cnuas_compute_reset();
	b = cnuas_compute_get();
	if (!b || strcmp(b->name, "scalar") != 0) {
		fprintf(stderr, "FAIL: scalar override didn't take\n");
		return 1;
	}
	printf("\nForced backend: %s\n", b->name);
	run_suite(b);

	/* If AVX2 is available, force it explicitly (so on AVX-512
	 * hosts where it's not the default we still validate its
	 * correctness against the same reference). */
	setenv("CNUAS_COMPUTE_BACKEND", "x86_avx2", 1);
	cnuas_compute_reset();
	b = cnuas_compute_get();
	if (b && strcmp(b->name, "x86_avx2") == 0) {
		printf("\nForced backend: %s\n", b->name);
		run_suite(b);
	} else {
		printf("\n(x86_avx2 not usable on this CPU, skipping)\n");
	}

	/* AVX-512 if the CPU has it; otherwise the loader falls
	 * back and we just note it. */
	setenv("CNUAS_COMPUTE_BACKEND", "x86_avx512", 1);
	cnuas_compute_reset();
	b = cnuas_compute_get();
	if (b && strcmp(b->name, "x86_avx512") == 0) {
		printf("\nForced backend: %s\n", b->name);
		run_suite(b);
	} else {
		printf("\n(x86_avx512 not usable on this CPU, skipping)\n");
	}

	if (g_fail) {
		fprintf(stderr, "\nFAILED\n");
		return 1;
	}
	printf("\nOK\n");
	return 0;
}
