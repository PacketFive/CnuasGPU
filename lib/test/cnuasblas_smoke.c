/*
 * libcnuasblas v0.1 test.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Needs a cnuasgpu device, because every routine under test ends in a
 * libcnuasrt call against device memory. With no device it exits 77,
 * the conventional skip code, rather than reporting a false pass or a
 * failure that says nothing about the code.
 *
 * The point of interest is the column major convention. cnuasblas is
 * column major like cuBLAS while the underlying cnuasSgemm is row
 * major, so the reference below is written column major and indexes
 * A[i + j*lda] deliberately. If the swap in cnuasblasSgemm were wrong,
 * a square symmetric case would still pass, so the shapes here are
 * chosen non square and the values asymmetric.
 */
#include "cnuasblas.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
static int checks;

static void ok(const char *what, int cond)
{
	checks++;
	if (cond) {
		printf("  ok   %s\n", what);
	} else {
		printf("  FAIL %s\n", what);
		failures++;
	}
}

static void ok_status(const char *what, cnuasblasStatus_t got,
                      cnuasblasStatus_t want)
{
	checks++;
	if (got == want) {
		printf("  ok   %-44s %s\n", what, cnuasblasGetStatusString(got));
	} else {
		printf("  FAIL %-44s got %s, wanted %s\n", what,
		       cnuasblasGetStatusString(got),
		       cnuasblasGetStatusString(want));
		failures++;
	}
}

/* Column major reference: C(m x n) = alpha * A(m x k) * B(k x n) + beta * C. */
static void ref_gemm_cm(int m, int n, int k, float alpha,
                        const float *A, const float *B,
                        float beta, float *C)
{
	for (int j = 0; j < n; j++) {
		for (int i = 0; i < m; i++) {
			double acc = 0.0;
			for (int p = 0; p < k; p++)
				acc += (double)A[i + p*m] * (double)B[p + j*k];
			C[i + j*m] = alpha * (float)acc + beta * C[i + j*m];
		}
	}
}

static float frand(void)
{
	return (float)rand() / (float)RAND_MAX - 0.5f;
}

static int close_enough(const float *got, const float *want, size_t n,
                        float tol)
{
	for (size_t i = 0; i < n; i++) {
		float d = fabsf(got[i] - want[i]);
		float scale = fabsf(want[i]);
		if (d > tol * (scale > 1.0f ? scale : 1.0f))
			return 0;
	}
	return 1;
}

static int upload(cnuasDevicePtr_t *d, const float *h, size_t n)
{
	if (cnuasMalloc(d, n * sizeof(float)) != cnuasSuccess)
		return 1;
	return cnuasMemcpy((void *)(uintptr_t)*d, h, n * sizeof(float),
	                   cnuasMemcpyHostToDevice) != cnuasSuccess;
}

static int download(float *h, cnuasDevicePtr_t d, size_t n)
{
	return cnuasMemcpy(h, (const void *)(uintptr_t)d, n * sizeof(float),
	                   cnuasMemcpyDeviceToHost) != cnuasSuccess;
}

static void test_gemm(cnuasblasHandle_t h, int m, int n, int k,
                      float alpha, float beta)
{
	char label[96];
	float *hA = malloc((size_t)m*k*sizeof(float));
	float *hB = malloc((size_t)k*n*sizeof(float));
	float *hC = malloc((size_t)m*n*sizeof(float));
	float *hRef = malloc((size_t)m*n*sizeof(float));
	float *hOut = malloc((size_t)m*n*sizeof(float));
	cnuasDevicePtr_t dA = 0, dB = 0, dC = 0;
	cnuasblasStatus_t s;

	if (!hA || !hB || !hC || !hRef || !hOut) {
		ok("gemm allocation", 0);
		goto out;
	}
	for (int i = 0; i < m*k; i++) hA[i] = frand();
	for (int i = 0; i < k*n; i++) hB[i] = frand();
	for (int i = 0; i < m*n; i++) hC[i] = frand();
	memcpy(hRef, hC, (size_t)m*n*sizeof(float));
	ref_gemm_cm(m, n, k, alpha, hA, hB, beta, hRef);

	if (upload(&dA, hA, (size_t)m*k) || upload(&dB, hB, (size_t)k*n) ||
	    upload(&dC, hC, (size_t)m*n)) {
		ok("gemm upload", 0);
		goto out;
	}

	s = cnuasblasSgemm(h, CNUASBLAS_OP_N, CNUASBLAS_OP_N, m, n, k,
	                   &alpha, dA, m, dB, k, &beta, dC, m);
	snprintf(label, sizeof(label), "sgemm %dx%dx%d a=%.1f b=%.1f status",
	         m, n, k, (double)alpha, (double)beta);
	ok_status(label, s, CNUASBLAS_STATUS_SUCCESS);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		goto out;

	if (download(hOut, dC, (size_t)m*n)) {
		ok("gemm download", 0);
		goto out;
	}
	snprintf(label, sizeof(label), "sgemm %dx%dx%d column major result",
	         m, n, k);
	ok(label, close_enough(hOut, hRef, (size_t)m*n, 1e-4f));

out:
	if (dA) cnuasFree(dA);
	if (dB) cnuasFree(dB);
	if (dC) cnuasFree(dC);
	free(hA); free(hB); free(hC); free(hRef); free(hOut);
}

/*
 * The same product, but with A supplied already transposed, so it is
 * stored k by m and CnuasBLAS is asked for OP_T. The reference is the
 * untransposed reference applied to the untransposed A, which means a
 * pass is an assertion that the two spellings of the same mathematics
 * agree, and it is checked against ref_gemm_cm rather than against the
 * OP_N call so that a fault common to both paths cannot hide.
 *
 * m, n and k are deliberately distinct in every call: with a square or
 * symmetric case an operand swapped in the wrong order still produces
 * the right numbers, which is the classic way a transpose bug survives
 * its own test.
 */
static void test_gemm_t(cnuasblasHandle_t h, int m, int n, int k,
                        float alpha, float beta)
{
	char label[96];
	float *hA = malloc((size_t)m*k*sizeof(float));
	float *hAt = malloc((size_t)m*k*sizeof(float));
	float *hB = malloc((size_t)k*n*sizeof(float));
	float *hC = malloc((size_t)m*n*sizeof(float));
	float *hRef = malloc((size_t)m*n*sizeof(float));
	float *hOut = malloc((size_t)m*n*sizeof(float));
	cnuasDevicePtr_t dA = 0, dB = 0, dC = 0;
	cnuasblasStatus_t s;

	if (!hA || !hAt || !hB || !hC || !hRef || !hOut) {
		ok("gemm transposed allocation", 0);
		goto out;
	}
	for (int i = 0; i < m*k; i++) hA[i] = frand();
	for (int i = 0; i < k*n; i++) hB[i] = frand();
	for (int i = 0; i < m*n; i++) hC[i] = frand();
	memcpy(hRef, hC, (size_t)m*n*sizeof(float));
	ref_gemm_cm(m, n, k, alpha, hA, hB, beta, hRef);

	/* hA is m by k column major; hAt is the same matrix stored k by m,
	 * which is what OP_T means the caller has. */
	for (int i = 0; i < m; i++)
		for (int p = 0; p < k; p++)
			hAt[p + i*k] = hA[i + p*m];

	if (upload(&dA, hAt, (size_t)m*k) || upload(&dB, hB, (size_t)k*n) ||
	    upload(&dC, hC, (size_t)m*n)) {
		ok("gemm transposed upload", 0);
		goto out;
	}

	s = cnuasblasSgemm(h, CNUASBLAS_OP_T, CNUASBLAS_OP_N, m, n, k,
	                   &alpha, dA, k, dB, k, &beta, dC, m);
	snprintf(label, sizeof(label),
	         "sgemm OP_T %dx%dx%d a=%.1f b=%.1f status",
	         m, n, k, (double)alpha, (double)beta);
	ok_status(label, s, CNUASBLAS_STATUS_SUCCESS);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		goto out;

	if (download(hOut, dC, (size_t)m*n)) {
		ok("gemm transposed download", 0);
		goto out;
	}
	snprintf(label, sizeof(label),
	         "sgemm OP_T %dx%dx%d equals the untransposed product",
	         m, n, k);
	ok(label, close_enough(hOut, hRef, (size_t)m*n, 1e-4f));

out:
	if (dA) cnuasFree(dA);
	if (dB) cnuasFree(dB);
	if (dC) cnuasFree(dC);
	free(hA); free(hAt); free(hB); free(hC); free(hRef); free(hOut);
}

static void test_gemv(cnuasblasHandle_t h, int m, int n)
{
	const float alpha = 1.5f, beta = -0.25f;
	float *hA = malloc((size_t)m*n*sizeof(float));
	float *hx = malloc((size_t)n*sizeof(float));
	float *hy = malloc((size_t)m*sizeof(float));
	float *hRef = malloc((size_t)m*sizeof(float));
	float *hOut = malloc((size_t)m*sizeof(float));
	cnuasDevicePtr_t dA = 0, dx = 0, dy = 0;
	cnuasblasStatus_t s;

	if (!hA || !hx || !hy || !hRef || !hOut) {
		ok("gemv allocation", 0);
		goto out;
	}
	for (int i = 0; i < m*n; i++) hA[i] = frand();
	for (int i = 0; i < n; i++) hx[i] = frand();
	for (int i = 0; i < m; i++) hy[i] = frand();
	memcpy(hRef, hy, (size_t)m*sizeof(float));
	/* A vector is an n by 1 matrix, so gemv is gemm with one column. */
	ref_gemm_cm(m, 1, n, alpha, hA, hx, beta, hRef);

	if (upload(&dA, hA, (size_t)m*n) || upload(&dx, hx, (size_t)n) ||
	    upload(&dy, hy, (size_t)m)) {
		ok("gemv upload", 0);
		goto out;
	}

	s = cnuasblasSgemv(h, CNUASBLAS_OP_N, m, n, &alpha, dA, m, dx, 1,
	                   &beta, dy, 1);
	ok_status("sgemv status", s, CNUASBLAS_STATUS_SUCCESS);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		goto out;

	if (download(hOut, dy, (size_t)m)) {
		ok("gemv download", 0);
		goto out;
	}
	ok("sgemv column major result",
	   close_enough(hOut, hRef, (size_t)m, 1e-4f));

out:
	if (dA) cnuasFree(dA);
	if (dx) cnuasFree(dx);
	if (dy) cnuasFree(dy);
	free(hA); free(hx); free(hy); free(hRef); free(hOut);
}

static void test_level1(cnuasblasHandle_t h)
{
	enum { N = 257 };
	float hx[N], hy[N], hOut[N], hRef[N];
	cnuasDevicePtr_t dx = 0, dy = 0;
	float alpha = 2.5f, dot = 0.0f, nrm = 0.0f;
	double refdot = 0.0;
	cnuasblasStatus_t s;

	for (int i = 0; i < N; i++) { hx[i] = frand(); hy[i] = frand(); }

	if (upload(&dx, hx, N) || upload(&dy, hy, N)) {
		ok("level 1 upload", 0);
		goto out;
	}

	/* sscal, in place */
	for (int i = 0; i < N; i++) hRef[i] = alpha * hx[i];
	s = cnuasblasSscal(h, N, &alpha, dx, 1);
	ok_status("sscal status", s, CNUASBLAS_STATUS_SUCCESS);
	if (!download(hOut, dx, N))
		ok("sscal scales in place", close_enough(hOut, hRef, N, 1e-6f));
	else
		ok("sscal download", 0);

	/* saxpy: y = alpha*x + y, with x now already scaled once */
	memcpy(hx, hRef, sizeof(hx));
	for (int i = 0; i < N; i++) hRef[i] = alpha * hx[i] + hy[i];
	s = cnuasblasSaxpy(h, N, &alpha, dx, 1, dy, 1);
	ok_status("saxpy status", s, CNUASBLAS_STATUS_SUCCESS);
	if (!download(hOut, dy, N))
		ok("saxpy accumulates", close_enough(hOut, hRef, N, 1e-5f));
	else
		ok("saxpy download", 0);

	/* saxpy with alpha == 1 takes the no scratch path */
	memcpy(hy, hRef, sizeof(hy));
	alpha = 1.0f;
	for (int i = 0; i < N; i++) hRef[i] = hx[i] + hy[i];
	s = cnuasblasSaxpy(h, N, &alpha, dx, 1, dy, 1);
	ok_status("saxpy alpha 1 status", s, CNUASBLAS_STATUS_SUCCESS);
	if (!download(hOut, dy, N))
		ok("saxpy alpha 1 matches", close_enough(hOut, hRef, N, 1e-5f));
	else
		ok("saxpy alpha 1 download", 0);

	/* sdot and snrm2 against x, which we still know exactly */
	for (int i = 0; i < N; i++)
		refdot += (double)hx[i] * (double)hx[i];
	s = cnuasblasSdot(h, N, dx, 1, dx, 1, &dot);
	ok_status("sdot status", s, CNUASBLAS_STATUS_SUCCESS);
	ok("sdot value", fabs((double)dot - refdot) < 1e-3 * (refdot + 1.0));

	s = cnuasblasSnrm2(h, N, dx, 1, &nrm);
	ok_status("snrm2 status", s, CNUASBLAS_STATUS_SUCCESS);
	ok("snrm2 is the square root of the dot product",
	   fabs((double)nrm - sqrt(refdot)) < 1e-3 * (sqrt(refdot) + 1.0));

out:
	if (dx) cnuasFree(dx);
	if (dy) cnuasFree(dy);
}

/*
 * v0.1 refuses more than it accepts, so the refusals are as much a part
 * of the contract as the results. A refusal reported as a wrong answer
 * would be far worse than a refusal.
 */
static void test_refusals(cnuasblasHandle_t h)
{
	const float one = 1.0f, zero = 0.0f;
	cnuasDevicePtr_t d = 0;

	if (cnuasMalloc(&d, 64 * sizeof(float)) != cnuasSuccess) {
		ok("refusal fixture allocation", 0);
		return;
	}

	/* OP_T on A is supported now, but only with the packed leading
	 * dimension it implies, which for a k by m operand is k. Passing
	 * the untransposed lda is the mistake a caller porting from the
	 * OP_N path would actually make, so it has to be refused rather
	 * than quietly reinterpreted. */
	ok_status("gemm with transposed A and a padded leading dimension",
	          cnuasblasSgemm(h, CNUASBLAS_OP_T, CNUASBLAS_OP_N, 4, 4, 4,
	                         &one, d, 8, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("gemm with both operands transposed",
	          cnuasblasSgemm(h, CNUASBLAS_OP_T, CNUASBLAS_OP_T, 4, 4, 4,
	                         &one, d, 4, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("gemm with conjugate transposed B",
	          cnuasblasSgemm(h, CNUASBLAS_OP_N, CNUASBLAS_OP_C, 4, 4, 4,
	                         &one, d, 4, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("gemm with a padded leading dimension",
	          cnuasblasSgemm(h, CNUASBLAS_OP_N, CNUASBLAS_OP_N, 4, 4, 4,
	                         &one, d, 8, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("gemm with an invalid operation code",
	          cnuasblasSgemm(h, (cnuasblasOperation_t)99, CNUASBLAS_OP_N,
	                         4, 4, 4, &one, d, 4, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_INVALID_VALUE);
	ok_status("gemm with a negative extent",
	          cnuasblasSgemm(h, CNUASBLAS_OP_N, CNUASBLAS_OP_N, -1, 4, 4,
	                         &one, d, 4, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_INVALID_VALUE);
	ok_status("gemm with a null alpha",
	          cnuasblasSgemm(h, CNUASBLAS_OP_N, CNUASBLAS_OP_N, 4, 4, 4,
	                         NULL, d, 4, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_INVALID_VALUE);
	ok_status("gemm with k of zero is a quick return",
	          cnuasblasSgemm(h, CNUASBLAS_OP_N, CNUASBLAS_OP_N, 4, 4, 0,
	                         &one, d, 4, d, 4, &zero, d, 4),
	          CNUASBLAS_STATUS_SUCCESS);
	ok_status("gemv with a transposed matrix",
	          cnuasblasSgemv(h, CNUASBLAS_OP_T, 4, 4, &one, d, 4, d, 1,
	                         &zero, d, 1),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("sscal with a non unit stride",
	          cnuasblasSscal(h, 8, &one, d, 2),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("saxpy with a non unit stride on y",
	          cnuasblasSaxpy(h, 8, &one, d, 1, d, 3),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("sdot with a non unit stride",
	          cnuasblasSdot(h, 8, d, 2, d, 1, (float []){0}),
	          CNUASBLAS_STATUS_NOT_SUPPORTED);
	ok_status("sdot with a null result",
	          cnuasblasSdot(h, 8, d, 1, d, 1, NULL),
	          CNUASBLAS_STATUS_INVALID_VALUE);
	ok_status("sscal with n of zero is a quick return",
	          cnuasblasSscal(h, 0, &one, d, 1),
	          CNUASBLAS_STATUS_SUCCESS);

	/* A null handle must be caught before anything is dereferenced. */
	ok_status("a null handle is rejected",
	          cnuasblasSscal(NULL, 8, &one, d, 1),
	          CNUASBLAS_STATUS_NOT_INITIALIZED);
	ok_status("destroying a null handle is rejected",
	          cnuasblasDestroy(NULL),
	          CNUASBLAS_STATUS_NOT_INITIALIZED);

	cnuasFree(d);
}

int main(void)
{
	cnuasblasHandle_t h = NULL;
	cnuasblasStatus_t s;
	cnuasError_t e;
	int version = 0;

	printf("CnuasBLAS v0.1\n");

	e = cnuasInit(0);
	if (e != cnuasSuccess) {
		printf("SKIP no cnuasgpu device: %s\n", cnuasGetErrorString(e));
		return 77;
	}
	if ((e = cnuasSetDevice(0)) != cnuasSuccess) {
		printf("SKIP cannot select device 0: %s\n",
		       cnuasGetErrorString(e));
		return 77;
	}

	srand(1234);

	s = cnuasblasCreate(&h);
	ok_status("create a handle", s, CNUASBLAS_STATUS_SUCCESS);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		return 1;

	ok_status("query the version", cnuasblasGetVersion(h, &version),
	          CNUASBLAS_STATUS_SUCCESS);
	ok("version is 0.1.0", version == 100);

	/* Non square and non symmetric, so a wrong operand swap shows up. */
	test_gemm(h, 8, 8, 8, 1.0f, 0.0f);
	test_gemm(h, 5, 9, 7, 1.0f, 0.0f);
	test_gemm(h, 5, 9, 7, 2.5f, -1.0f);
	test_gemm(h, 64, 32, 48, 1.0f, 0.5f);
	test_gemm_t(h, 8, 5, 3, 1.0f, 0.0f);
	test_gemm_t(h, 5, 9, 7, 2.5f, -1.0f);
	test_gemm_t(h, 64, 32, 48, 1.0f, 0.5f);
	test_gemm_t(h, 1, 37, 96, 1.0f, 0.0f);
	test_gemv(h, 37, 23);
	test_level1(h);
	test_refusals(h);

	ok_status("destroy the handle", cnuasblasDestroy(h),
	          CNUASBLAS_STATUS_SUCCESS);

	cnuasShutdown();

	printf("\n%d check(s), %d failure(s)\n", checks, failures);
	if (failures) {
		printf("FAIL\n");
		return 1;
	}
	printf("PASS\n");
	return 0;
}
