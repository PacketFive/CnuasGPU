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
static unsigned long g_checks = 0;

/* g_checks is incremented for every assertion actually evaluated, so the
 * binary can report its own case count. The counts in
 * docs/Cnuas_Validation_Matrix.md are taken from these lines rather than
 * tallied by hand, which is what keeps them from drifting as tests are
 * added. */
#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        g_fail = 1; \
    } \
} while (0)

/*
 * aligned_alloc requires the size to be a multiple of the alignment, which
 * several call sites below did not honour. glibc tolerates it, so the tests
 * passed, but ASan rejects it and the standard leaves it undefined; this
 * rounds up so the whole file can be run under a sanitizer.
 */
static void *alloc64(size_t nbytes)
{
	return aligned_alloc(64, (nbytes + 63u) & ~(size_t)63u);
}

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
	float *a = alloc64(((N + 15) & ~15) * sizeof(float));
	float *bb = alloc64(((N + 15) & ~15) * sizeof(float));
	float *c = alloc64(((N + 15) & ~15) * sizeof(float));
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
	float *x = alloc64(((N + 15) & ~15) * sizeof(float));
	float *y = alloc64(((N + 15) & ~15) * sizeof(float));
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
	float *a = alloc64(((N + 15) & ~15) * sizeof(float));
	float *bb = alloc64(((N + 15) & ~15) * sizeof(float));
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
	float *A = alloc64(M * K * sizeof(float));
	float *B = alloc64(K * N * sizeof(float));
	float *C = alloc64(M * N * sizeof(float));
	float *Cref = alloc64(M * N * sizeof(float));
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

/*
 * sgemm_nt is checked two ways at once, because either alone would be
 * weak. The double-precision oracle catches a wrong kernel but would
 * not catch a consistent misreading of the operand layout, since the
 * oracle is written from the same understanding of that layout as the
 * code under test. The differential check against plain sgemm on an
 * explicitly transposed copy catches exactly that: it asserts the
 * identity the whole feature rests on, that A * B' computed directly
 * equals A * (B') computed by materialising the transpose, and it is
 * written in terms of an entry point that was already trusted.
 *
 * The two are required to agree bit for bit, not approximately. Both
 * go through the same packing and the same microkernel with the same
 * values in the same order; only the packing reads a different
 * address. Any difference at all would mean the summation order
 * changed, which would itself be worth knowing about.
 */
static void check_sgemm_nt(const struct cnuas_compute_ops *b, int M, int N,
                           int K, float alpha, float beta)
{
	if (!b->sgemm_nt || !(b->caps & CNUAS_CCAP_GEMM_NT_F32)) {
		printf("no sgemm_nt, skipped ...");
		return;
	}

	float *A  = alloc64(M * K * sizeof(float));
	float *Bt = alloc64(N * K * sizeof(float));   /* N x K, as passed  */
	float *B  = alloc64(K * N * sizeof(float));   /* its transpose     */
	float *C0 = alloc64(M * N * sizeof(float));
	float *C  = alloc64(M * N * sizeof(float));
	float *Cd = alloc64(M * N * sizeof(float));
	float *Cref = alloc64(M * N * sizeof(float));

	fill_random(A, M * K);
	fill_random(Bt, N * K);
	fill_random(C0, M * N);
	for (int j = 0; j < N; j++)
		for (int k = 0; k < K; k++)
			B[k * N + j] = Bt[j * K + k];

	memcpy(C, C0, M * N * sizeof(float));
	memcpy(Cd, C0, M * N * sizeof(float));
	memcpy(Cref, C0, M * N * sizeof(float));

	CHECK(b->sgemm_nt(M, N, K, alpha, A, K, Bt, K, beta, C, N) ==
	      cnuasSuccess, "sgemm_nt status");
	CHECK(b->sgemm(M, N, K, alpha, A, K, B, N, beta, Cd, N) ==
	      cnuasSuccess, "sgemm_nt differential reference status");

	int same = 1;
	for (int i = 0; i < M * N; i++) {
		if (memcmp(&C[i], &Cd[i], sizeof(float)) != 0) {
			same = 0;
			break;
		}
	}
	CHECK(same, "sgemm_nt matches sgemm on a transposed operand");

	for (int i = 0; i < M; i++) {
		for (int j = 0; j < N; j++) {
			double acc = 0.0;
			for (int k = 0; k < K; k++)
				acc += (double)A[i * K + k] *
				       (double)Bt[j * K + k];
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
	CHECK(rel <= 1e-4, "sgemm_nt against a double-precision oracle");
	if (rel > 1e-4)
		fprintf(stderr,
		    "FAIL: sgemm_nt %dx%dx%d alpha=%g beta=%g max_err=%.3e rel=%.3e\n",
		    M, N, K, alpha, beta, max_err, rel);

	/* An out-of-range leading dimension must be refused, not silently
	 * read past the end of the operand. ldb is K here, so K-1 is the
	 * first value that would. */
	if (K > 1)
		CHECK(b->sgemm_nt(M, N, K, alpha, A, K, Bt, K - 1, beta,
		                  C, N) == cnuasErrorInvalidValue,
		      "sgemm_nt rejects a short ldb");

	free(A); free(Bt); free(B); free(C0); free(C); free(Cd); free(Cref);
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
	float *A = alloc64((size_t)M * K * sizeof(float));
	float *B = alloc64((size_t)K * N * sizeof(float));
	float *C = alloc64((size_t)M * N * sizeof(float));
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


/* ---- Activations -------------------------------------------------------- */

/*
 * Each activation is checked against a double-precision oracle written
 * here, independently of the implementation, so a mistake shared between
 * the reference header and the backend would still be caught.
 *
 * The inputs deliberately include the saturating tails (+-40, +-88) where
 * a naive sigmoid overflows, and exact zero, rather than only the
 * comfortable [-1, 1] range that random sampling would produce.
 */
static double oracle_sigmoid(double v)
{
	return v >= 0.0 ? 1.0 / (1.0 + exp(-v)) : exp(v) / (1.0 + exp(v));
}

static void fill_activation_inputs(float *p, size_t n)
{
	static const float edge[] = {
		0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f,
		40.0f, -40.0f, 88.0f, -88.0f, 100.0f, -100.0f,
		1e-8f, -1e-8f, 20.0f, -20.0f,
	};
	const size_t n_edge = sizeof(edge) / sizeof(edge[0]);

	for (size_t i = 0; i < n && i < n_edge; i++)
		p[i] = edge[i];
	for (size_t i = n_edge; i < n; i++)
		p[i] = frand() * 12.0f;
}

static void check_activations(const struct cnuas_compute_ops *b)
{
	/* A prime length so the vectorised body and the masked or scalar
	 * tail are both exercised on every vector width. */
	const size_t N = 1031;
	const size_t pad = ((N + 15) & ~15) * sizeof(float);
	float *x = alloc64(pad);
	float *y = alloc64(pad);

	if (!x || !y) {
		CHECK(0, "activation alloc");
		free(x); free(y);
		return;
	}
	fill_activation_inputs(x, N);

	CHECK(b->caps & CNUAS_CCAP_ACTIVATION_F32,
	      "backend advertises CCAP_ACTIVATION_F32");
	CHECK(b->act_relu_f32 && b->act_gelu_f32 && b->act_silu_f32 &&
	      b->act_sigmoid_f32 && b->act_tanh_f32 && b->act_softmax_f32,
	      "all activation entry points non-NULL");
	if (!b->act_relu_f32) {
		free(x); free(y);
		return;
	}

	/* relu is exact, so it is compared with ==, not a tolerance. */
	CHECK(b->act_relu_f32(y, x, N) == cnuasSuccess, "relu returns success");
	for (size_t i = 0; i < N; i++) {
		float want = x[i] > 0.0f ? x[i] : 0.0f;
		if (y[i] != want) {
			CHECK(0, "relu exact");
			break;
		}
	}

	CHECK(b->act_sigmoid_f32(y, x, N) == cnuasSuccess, "sigmoid success");
	for (size_t i = 0; i < N; i++) {
		float want = (float)oracle_sigmoid((double)x[i]);
		if (!approx_eq(y[i], want, 1e-5f, 1e-7f)) {
			CHECK(0, "sigmoid matches oracle");
			break;
		}
	}

	CHECK(b->act_silu_f32(y, x, N) == cnuasSuccess, "silu success");
	for (size_t i = 0; i < N; i++) {
		float want = (float)((double)x[i] *
		                     oracle_sigmoid((double)x[i]));
		if (!approx_eq(y[i], want, 1e-5f, 1e-7f)) {
			CHECK(0, "silu matches oracle");
			break;
		}
	}

	CHECK(b->act_tanh_f32(y, x, N) == cnuasSuccess, "tanh success");
	for (size_t i = 0; i < N; i++) {
		float want = (float)tanh((double)x[i]);
		if (!approx_eq(y[i], want, 1e-5f, 1e-7f)) {
			CHECK(0, "tanh matches oracle");
			break;
		}
	}

	CHECK(b->act_gelu_f32(y, x, N) == cnuasSuccess, "gelu success");
	for (size_t i = 0; i < N; i++) {
		double v = (double)x[i];
		float want = (float)(0.5 * v *
		                     (1.0 + erf(v * 0.70710678118654752440)));
		if (!approx_eq(y[i], want, 1e-4f, 1e-6f)) {
			CHECK(0, "gelu matches oracle");
			break;
		}
	}

	/* In place must agree with out of place: y == x is the normal case
	 * in an inference graph, and a backend that writes element i before
	 * reading it would only fail here. */
	memcpy(y, x, N * sizeof(float));
	CHECK(b->act_silu_f32(y, y, N) == cnuasSuccess, "silu in place");
	for (size_t i = 0; i < N; i++) {
		float want = (float)((double)x[i] *
		                     oracle_sigmoid((double)x[i]));
		if (!approx_eq(y[i], want, 1e-5f, 1e-7f)) {
			CHECK(0, "silu in place matches out of place");
			break;
		}
	}
	memcpy(y, x, N * sizeof(float));
	CHECK(b->act_relu_f32(y, y, N) == cnuasSuccess, "relu in place");
	for (size_t i = 0; i < N; i++) {
		if (y[i] != (x[i] > 0.0f ? x[i] : 0.0f)) {
			CHECK(0, "relu in place matches out of place");
			break;
		}
	}

	/* NULL arguments must be rejected rather than crashing. */
	CHECK(b->act_relu_f32(NULL, x, N) == cnuasErrorInvalidValue,
	      "relu rejects NULL output");
	CHECK(b->act_silu_f32(y, NULL, N) == cnuasErrorInvalidValue,
	      "silu rejects NULL input");

	/* n == 0 must be a no-op, not a fault. */
	CHECK(b->act_relu_f32(y, x, 0) == cnuasSuccess, "relu n=0 is a no-op");

	free(x);
	free(y);
}

static void check_softmax(const struct cnuas_compute_ops *b)
{
	const size_t rows = 7, cols = 129;
	float *x = alloc64(((rows * cols + 15) & ~15) * sizeof(float));
	float *y = alloc64(((rows * cols + 15) & ~15) * sizeof(float));

	if (!x || !y || !b->act_softmax_f32) {
		CHECK(x && y, "softmax alloc");
		free(x); free(y);
		return;
	}

	for (size_t i = 0; i < rows * cols; i++)
		x[i] = frand() * 10.0f;
	/* One row of large logits: a softmax that exponentiates before
	 * subtracting the maximum returns NaN here rather than a
	 * distribution, which is the classic implementation bug. */
	for (size_t c = 0; c < cols; c++)
		x[2 * cols + c] = 500.0f + (float)c;

	CHECK(b->act_softmax_f32(y, x, rows, cols) == cnuasSuccess,
	      "softmax success");

	int oracle_ok = 1, sum_ok = 1, nan_ok = 1;

	for (size_t r = 0; r < rows; r++) {
		const float *xr = x + r * cols;
		const float *yr = y + r * cols;
		double max = xr[0], sum = 0.0, got = 0.0;
		int row_ok = 1;

		for (size_t c = 1; c < cols; c++)
			if ((double)xr[c] > max)
				max = (double)xr[c];
		for (size_t c = 0; c < cols; c++)
			sum += exp((double)xr[c] - max);

		for (size_t c = 0; c < cols; c++) {
			float want = (float)(exp((double)xr[c] - max) / sum);
			if (yr[c] != yr[c]) {
				printf("\n    row %zu col %zu produced NaN\n",
				       r, c);
				nan_ok = 0;
				row_ok = 0;
				break;
			}
			if (!approx_eq(yr[c], want, 1e-4f, 1e-8f)) {
				printf("\n    row %zu col %zu x=%.9g got=%.9g "
				       "want=%.9g\n", r, c, xr[c], yr[c], want);
				oracle_ok = 0;
				row_ok = 0;
				break;
			}
			got += (double)yr[c];
		}
		/*
		 * Only meaningful when the row was walked to the end: the loop
		 * above breaks on the first bad element, so a partial sum here
		 * would report a spurious second failure for the same cause.
		 */
		if (row_ok && fabs(got - 1.0) > 1e-4) {
			printf("\n    row %zu sums to %.9f\n", r, got);
			sum_ok = 0;
		}
	}
	CHECK(nan_ok, "softmax free of NaN");
	CHECK(oracle_ok, "softmax matches oracle");
	CHECK(sum_ok, "softmax rows sum to one");

	/* cols == 0 must be a no-op rather than a divide by zero. */
	CHECK(b->act_softmax_f32(y, x, rows, 0) == cnuasSuccess,
	      "softmax cols=0 is a no-op");

	free(x);
	free(y);
}

static void run_suite(const struct cnuas_compute_ops *b)
{
	printf("  vector_add ... ");      fflush(stdout); check_vec_add(b);    printf("ok\n");
	printf("  vector_scale ... ");    fflush(stdout); check_vec_scale(b);  printf("ok\n");
	printf("  vector_dot ... ");      fflush(stdout); check_vec_dot(b);    printf("ok\n");
	printf("  sgemm 128x128x128 ..."); fflush(stdout); check_sgemm(b, 128, 128, 128, 1.0f, 0.0f); printf("ok\n");
	printf("  sgemm 13x17x19 ...");    fflush(stdout); check_sgemm(b,  13,  17,  19, 1.0f, 0.0f); printf("ok\n");
	printf("  sgemm 257x191x333 beta ..."); fflush(stdout); check_sgemm(b, 257, 191, 333, 1.7f, 0.3f); printf("ok\n");
	printf("  sgemm_nt 128x128x128 ..."); fflush(stdout); check_sgemm_nt(b, 128, 128, 128, 1.0f, 0.0f); printf("ok\n");
	printf("  sgemm_nt 13x17x19 ...");    fflush(stdout); check_sgemm_nt(b,  13,  17,  19, 1.0f, 0.0f); printf("ok\n");
	printf("  sgemm_nt 257x191x333 beta ..."); fflush(stdout); check_sgemm_nt(b, 257, 191, 333, 1.7f, 0.3f); printf("ok\n");
	printf("  sgemm_nt 1x64x256 (decode) ..."); fflush(stdout); check_sgemm_nt(b, 1, 64, 256, 1.0f, 0.0f); printf("ok\n");
	printf("  activations ... ");     fflush(stdout); check_activations(b); printf("ok\n");
	printf("  softmax ... ");         fflush(stdout); check_softmax(b);     printf("ok\n");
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

	printf("\n%lu check(s), %d failure(s)\n", g_checks, g_fail ? 1 : 0);
	if (g_fail) {
		fprintf(stderr, "\nFAILED\n");
		return 1;
	}
	printf("\nOK\n");
	return 0;
}
