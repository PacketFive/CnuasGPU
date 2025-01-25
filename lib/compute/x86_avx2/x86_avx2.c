/*
 * Cnuas compute backend: x86-64 AVX2 + FMA.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Implements the v1 linear-algebra primitives (vector_add, vector_scale,
 * vector_dot, sgemm) using AVX2 256-bit registers + FMA. Identical
 * algorithms to the previously-inline implementations in
 * lib/libcnuasrt/cnuasrt.c (Phase 5b); this is the extraction into the
 * Phase 6.1 compute-backend ABI.
 *
 * Build-time gating: this file expects to be compiled with -mavx2 -mfma.
 * The dispatcher checks __builtin_cpu_supports("avx2") and
 * __builtin_cpu_supports("fma") at runtime via probe() before loading
 * the backend.
 *
 * SGEMM: GotoBLAS 5-loop layout with MC=96, KC=256, NC=256, 8x8 inner
 * tile. Microkernel accumulates in 8 ymm registers, applies alpha/beta
 * at write-back. Edge tiles (m, n, k not divisible by 8) take a scalar
 * fallback. OpenMP parallelises the outer MC loop.
 */
#include "../common/cnuas_compute_ops.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__x86_64__) || !defined(__AVX2__) || !defined(__FMA__)
#  error "x86_avx2 backend must be built with -mavx2 -mfma on x86_64"
#endif

#include <immintrin.h>

#ifdef _OPENMP
#  include <omp.h>
#endif

/* ---- Tile parameters ---------------------------------------------------- */

#define MR  8
#define NR  8
#define MC  96
#define KC  256
#define NC  256

/* ---- Vector primitives -------------------------------------------------- */

static inline int aligned64(const void *p)
{
	return (((uintptr_t)p) & 63u) == 0;
}

static cnuasError_t avx2_vec_add(float *c, const float *a,
                                const float *b, size_t n)
{
	if (!a || !b || !c)
		return cnuasErrorInvalidValue;

	size_t i = 0;
	if (aligned64(a) && aligned64(b) && aligned64(c)) {
		for (; i + 8 <= n; i += 8) {
			__m256 va = _mm256_load_ps(a + i);
			__m256 vb = _mm256_load_ps(b + i);
			_mm256_store_ps(c + i, _mm256_add_ps(va, vb));
		}
	} else {
		for (; i + 8 <= n; i += 8) {
			__m256 va = _mm256_loadu_ps(a + i);
			__m256 vb = _mm256_loadu_ps(b + i);
			_mm256_storeu_ps(c + i, _mm256_add_ps(va, vb));
		}
	}
	for (; i < n; i++)
		c[i] = a[i] + b[i];
	return cnuasSuccess;
}

static cnuasError_t avx2_vec_scale(float *y, const float *x,
                                  float alpha, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;

	__m256 va = _mm256_set1_ps(alpha);
	size_t i = 0;
	if (aligned64(x) && aligned64(y)) {
		for (; i + 8 <= n; i += 8) {
			__m256 vx = _mm256_load_ps(x + i);
			_mm256_store_ps(y + i, _mm256_mul_ps(va, vx));
		}
	} else {
		for (; i + 8 <= n; i += 8) {
			__m256 vx = _mm256_loadu_ps(x + i);
			_mm256_storeu_ps(y + i, _mm256_mul_ps(va, vx));
		}
	}
	for (; i < n; i++)
		y[i] = alpha * x[i];
	return cnuasSuccess;
}

static cnuasError_t avx2_vec_dot(const float *a, const float *b,
                                size_t n, float *out)
{
	if (!a || !b || !out)
		return cnuasErrorInvalidValue;

	__m256 vacc = _mm256_setzero_ps();
	size_t i = 0;
	for (; i + 8 <= n; i += 8) {
		__m256 va = _mm256_loadu_ps(a + i);
		__m256 vb = _mm256_loadu_ps(b + i);
		vacc = _mm256_fmadd_ps(va, vb, vacc);
	}
	float tmp[8] __attribute__((aligned(32)));
	_mm256_store_ps(tmp, vacc);
	double acc = 0.0;
	for (int k = 0; k < 8; k++)
		acc += tmp[k];
	for (; i < n; i++)
		acc += (double)a[i] * (double)b[i];
	*out = (float)acc;
	return cnuasSuccess;
}

/* ---- SGEMM microkernel -------------------------------------------------- */

static inline void microkernel_8x8(int kc,
                                   const float *restrict Ap,
                                   const float *restrict Bp,
                                   float *restrict C, int ldc,
                                   float alpha, float beta_first)
{
	__m256 c0 = _mm256_setzero_ps();
	__m256 c1 = _mm256_setzero_ps();
	__m256 c2 = _mm256_setzero_ps();
	__m256 c3 = _mm256_setzero_ps();
	__m256 c4 = _mm256_setzero_ps();
	__m256 c5 = _mm256_setzero_ps();
	__m256 c6 = _mm256_setzero_ps();
	__m256 c7 = _mm256_setzero_ps();

	for (int k = 0; k < kc; k++) {
		__m256 b = _mm256_loadu_ps(Bp + k * NR);
		const float *a = Ap + k * MR;
		c0 = _mm256_fmadd_ps(_mm256_set1_ps(a[0]), b, c0);
		c1 = _mm256_fmadd_ps(_mm256_set1_ps(a[1]), b, c1);
		c2 = _mm256_fmadd_ps(_mm256_set1_ps(a[2]), b, c2);
		c3 = _mm256_fmadd_ps(_mm256_set1_ps(a[3]), b, c3);
		c4 = _mm256_fmadd_ps(_mm256_set1_ps(a[4]), b, c4);
		c5 = _mm256_fmadd_ps(_mm256_set1_ps(a[5]), b, c5);
		c6 = _mm256_fmadd_ps(_mm256_set1_ps(a[6]), b, c6);
		c7 = _mm256_fmadd_ps(_mm256_set1_ps(a[7]), b, c7);
	}

	__m256 va = _mm256_set1_ps(alpha);
	if (beta_first == 0.0f) {
		_mm256_storeu_ps(C + 0 * ldc, _mm256_mul_ps(va, c0));
		_mm256_storeu_ps(C + 1 * ldc, _mm256_mul_ps(va, c1));
		_mm256_storeu_ps(C + 2 * ldc, _mm256_mul_ps(va, c2));
		_mm256_storeu_ps(C + 3 * ldc, _mm256_mul_ps(va, c3));
		_mm256_storeu_ps(C + 4 * ldc, _mm256_mul_ps(va, c4));
		_mm256_storeu_ps(C + 5 * ldc, _mm256_mul_ps(va, c5));
		_mm256_storeu_ps(C + 6 * ldc, _mm256_mul_ps(va, c6));
		_mm256_storeu_ps(C + 7 * ldc, _mm256_mul_ps(va, c7));
	} else {
		__m256 vb = _mm256_set1_ps(beta_first);
		#define STORE_ROW(r) \
			_mm256_storeu_ps(C + (r) * ldc, \
			    _mm256_fmadd_ps(va, c##r, \
			        _mm256_mul_ps(vb, \
			            _mm256_loadu_ps(C + (r) * ldc))))
		STORE_ROW(0); STORE_ROW(1); STORE_ROW(2); STORE_ROW(3);
		STORE_ROW(4); STORE_ROW(5); STORE_ROW(6); STORE_ROW(7);
		#undef STORE_ROW
	}
}

static void pack_A(const float *A, int lda, int mr_eff, int kc, float *Ap)
{
	for (int k = 0; k < kc; k++) {
		int i;
		for (i = 0; i < mr_eff; i++)
			Ap[k * MR + i] = A[i * lda + k];
		for (; i < MR; i++)
			Ap[k * MR + i] = 0.0f;
	}
}

static void pack_B(const float *B, int ldb, int kc, int nr_eff, float *Bp)
{
	for (int k = 0; k < kc; k++) {
		int j;
		for (j = 0; j < nr_eff; j++)
			Bp[k * NR + j] = B[k * ldb + j];
		for (; j < NR; j++)
			Bp[k * NR + j] = 0.0f;
	}
}

static void edge_tile(int mr_eff, int nr_eff, int kc,
                      const float *Ap, const float *Bp,
                      float *C, int ldc,
                      float alpha, float beta_first)
{
	float acc[MR][NR] = {{0}};
	for (int k = 0; k < kc; k++)
		for (int i = 0; i < mr_eff; i++)
			for (int j = 0; j < nr_eff; j++)
				acc[i][j] += Ap[k * MR + i] * Bp[k * NR + j];
	for (int i = 0; i < mr_eff; i++)
		for (int j = 0; j < nr_eff; j++)
			C[i * ldc + j] = alpha * acc[i][j] +
			                 beta_first * C[i * ldc + j];
}

static cnuasError_t avx2_sgemm(int M, int N, int K,
                              float alpha,
                              const float *A, int lda,
                              const float *B, int ldb,
                              float beta,
                              float *C, int ldc)
{
	if (!A || !B || !C)
		return cnuasErrorInvalidValue;
	if (M <= 0 || N <= 0 || K <= 0)
		return cnuasErrorInvalidValue;
	if (lda < K || ldb < N || ldc < N)
		return cnuasErrorInvalidValue;

	size_t Ap_bytes = (size_t)MC * KC * sizeof(float);
	size_t Bp_bytes = (size_t)KC * NC * sizeof(float);
	float *Bp = aligned_alloc(64, Bp_bytes);
	if (!Bp)
		return cnuasErrorMemoryAllocation;

	for (int jc = 0; jc < N; jc += NC) {
		int nc = (jc + NC <= N) ? NC : (N - jc);
		for (int pc = 0; pc < K; pc += KC) {
			int kc = (pc + KC <= K) ? KC : (K - pc);

			for (int j = 0; j < nc; j += NR) {
				int nr = (j + NR <= nc) ? NR : (nc - j);
				pack_B(&B[pc * ldb + jc + j], ldb, kc, nr,
				       &Bp[j * KC]);
			}

			float beta_first = (pc == 0) ? beta : 1.0f;

#ifdef _OPENMP
#pragma omp parallel
#endif
			{
				float *Ap = aligned_alloc(64, Ap_bytes);
				if (Ap) {
					int tid = 0, nt = 1;
#ifdef _OPENMP
					tid = omp_get_thread_num();
					nt = omp_get_num_threads();
#endif
					int mc_blocks = (M + MC - 1) / MC;
					for (int blk = tid; blk < mc_blocks;
					     blk += nt) {
						int ic = blk * MC;
						int mc = (ic + MC <= M) ? MC :
						                          (M - ic);
						for (int i = 0; i < mc; i += MR) {
							int mr = (i + MR <= mc) ?
							    MR : (mc - i);
							pack_A(&A[(ic + i) * lda + pc],
							    lda, mr, kc,
							    &Ap[i * KC]);
						}
						for (int j = 0; j < nc; j += NR) {
							int nr = (j + NR <= nc) ?
							    NR : (nc - j);
							for (int i = 0; i < mc;
							     i += MR) {
								int mr = (i + MR <= mc) ?
								    MR : (mc - i);
								if (mr == MR && nr == NR) {
									microkernel_8x8(
									    kc,
									    &Ap[i * KC],
									    &Bp[j * KC],
									    &C[(ic + i) * ldc + jc + j],
									    ldc, alpha, beta_first);
								} else {
									edge_tile(
									    mr, nr, kc,
									    &Ap[i * KC],
									    &Bp[j * KC],
									    &C[(ic + i) * ldc + jc + j],
									    ldc, alpha, beta_first);
								}
							}
						}
					}
					free(Ap);
				}
			}
		}
	}
	free(Bp);
	return cnuasSuccess;
}

/* ---- Probe -------------------------------------------------------------- */

static int avx2_probe(void)
{
	__builtin_cpu_init();
	return __builtin_cpu_supports("avx2") &&
	       __builtin_cpu_supports("fma");
}

/* ---- Backend object ----------------------------------------------------- */

struct cnuas_compute_ops cnuas_backend_x86_avx2 = {
	.name             = "x86_avx2",
	.version          = "0.2.0",
	.abi_major        = CNUAS_COMPUTE_ABI_MAJOR,
	.abi_minor        = CNUAS_COMPUTE_ABI_MINOR,
	.caps             = CNUAS_CCAP_VEC_F32 | CNUAS_CCAP_GEMM_F32 |
	                    CNUAS_CCAP_REDUCE | CNUAS_CCAP_X86_AVX2,
	.priority         = 50,
	.init             = NULL,
	.shutdown         = NULL,
	.probe            = avx2_probe,
	.vector_add_f32   = avx2_vec_add,
	.vector_scale_f32 = avx2_vec_scale,
	.vector_dot_f32   = avx2_vec_dot,
	.sgemm            = avx2_sgemm,
	.execute_cnuasir     = NULL,
};

CNUAS_COMPUTE_EXPORT(cnuas_backend_x86_avx2);
