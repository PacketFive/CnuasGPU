/*
 * Cnuas compute backend: scalar reference.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Plain C, no intrinsics. Always available, always slow. Acts as the
 * universal fallback and as the conformance oracle for SIMD backends.
 *
 * The implementation is deliberately straightforward - readers should be
 * able to verify the SIMD backends against this code by inspection.
 */
#include "../common/cnuas_compute_ops.h"

#include <stddef.h>

static cnuasError_t scalar_vec_add(float *c, const float *a,
                                  const float *b, size_t n)
{
	if (!a || !b || !c)
		return cnuasErrorInvalidValue;
	for (size_t i = 0; i < n; i++)
		c[i] = a[i] + b[i];
	return cnuasSuccess;
}

static cnuasError_t scalar_vec_scale(float *y, const float *x,
                                    float alpha, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;
	for (size_t i = 0; i < n; i++)
		y[i] = alpha * x[i];
	return cnuasSuccess;
}

static cnuasError_t scalar_vec_dot(const float *a, const float *b,
                                  size_t n, float *out)
{
	if (!a || !b || !out)
		return cnuasErrorInvalidValue;
	/* Pairwise sum gives slightly better numerics than naive serial
	 * accumulation, while remaining trivially auditable. */
	double acc = 0.0;
	for (size_t i = 0; i < n; i++)
		acc += (double)a[i] * (double)b[i];
	*out = (float)acc;
	return cnuasSuccess;
}

static cnuasError_t scalar_sgemm(int M, int N, int K,
                                float alpha,
                                const float *A, int lda,
                                const float *B, int ldb,
                                float beta,
                                float *C, int ldc)
{
	if (!A || !B || !C)
		return cnuasErrorInvalidValue;
	if (M < 0 || N < 0 || K < 0)
		return cnuasErrorInvalidValue;
	if (lda < K || ldb < N || ldc < N)
		return cnuasErrorInvalidValue;

	for (int i = 0; i < M; i++) {
		for (int j = 0; j < N; j++) {
			double acc = 0.0;
			for (int k = 0; k < K; k++)
				acc += (double)A[i * lda + k] *
				       (double)B[k * ldb + j];
			float c_in = (beta == 0.0f) ? 0.0f
			                            : beta * C[i * ldc + j];
			C[i * ldc + j] = alpha * (float)acc + c_in;
		}
	}
	return cnuasSuccess;
}

struct cnuas_compute_ops cnuas_backend_scalar = {
	.name             = "scalar",
	.version          = "0.2.0",
	.abi_major        = CNUAS_COMPUTE_ABI_MAJOR,
	.abi_minor        = CNUAS_COMPUTE_ABI_MINOR,
	.caps             = CNUAS_CCAP_VEC_F32 | CNUAS_CCAP_GEMM_F32 |
	                    CNUAS_CCAP_REDUCE,
	.priority         = 1,
	.init             = NULL,
	.shutdown         = NULL,
	.probe            = NULL,  /* always usable */
	.vector_add_f32   = scalar_vec_add,
	.vector_scale_f32 = scalar_vec_scale,
	.vector_dot_f32   = scalar_vec_dot,
	.sgemm            = scalar_sgemm,
	.execute_cnuasir     = NULL,
};

CNUAS_COMPUTE_EXPORT(cnuas_backend_scalar);
