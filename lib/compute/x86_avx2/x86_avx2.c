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
#include "../common/cnuas_activations_ref.h"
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

/*
 * The same packed panel, filled from a B that is stored N by K rather
 * than K by N. Only the source indexing differs, which is the whole
 * reason sgemm_nt costs nothing to add: the packed layout the micro
 * kernel consumes is identical, so the blocking, the micro kernel and
 * the edge handling below are shared verbatim between the two.
 */
static void pack_B_t(const float *B, int ldb, int kc, int nr_eff, float *Bp)
{
	for (int k = 0; k < kc; k++) {
		int j;
		for (j = 0; j < nr_eff; j++)
			Bp[k * NR + j] = B[j * ldb + k];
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

static cnuasError_t avx2_sgemm_impl(int M, int N, int K,
                              float alpha,
                              const float *A, int lda,
                              const float *B, int ldb,
                              float beta,
                              float *C, int ldc,
                              int b_transposed)
{
	if (!A || !B || !C)
		return cnuasErrorInvalidValue;
	if (M <= 0 || N <= 0 || K <= 0)
		return cnuasErrorInvalidValue;
	if (lda < K || ldc < N)
		return cnuasErrorInvalidValue;
	if (b_transposed ? (ldb < K) : (ldb < N))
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
				if (b_transposed)
					pack_B_t(&B[(jc + j) * ldb + pc], ldb,
					         kc, nr, &Bp[j * KC]);
				else
					pack_B(&B[pc * ldb + jc + j], ldb,
					       kc, nr, &Bp[j * KC]);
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

static cnuasError_t avx2_sgemm(int M, int N, int K,
                              float alpha,
                              const float *A, int lda,
                              const float *B, int ldb,
                              float beta,
                              float *C, int ldc)
{
	return avx2_sgemm_impl(M, N, K, alpha, A, lda, B, ldb,
	                       beta, C, ldc, 0);
}

static cnuasError_t avx2_sgemm_nt(int M, int N, int K,
                                 float alpha,
                                 const float *A, int lda,
                                 const float *B, int ldb,
                                 float beta,
                                 float *C, int ldc)
{
	return avx2_sgemm_impl(M, N, K, alpha, A, lda, B, ldb,
	                       beta, C, ldc, 1);
}

/* ---- Probe -------------------------------------------------------------- */

static int avx2_probe(void)
{
	__builtin_cpu_init();
	return __builtin_cpu_supports("avx2") &&
	       __builtin_cpu_supports("fma");
}


/* ---- Activations -------------------------------------------------------- */

/*
 * ReLU vectorises exactly: max(x, 0) involves no approximation, so this is
 * bit identical to the reference for every ordinary input.
 *
 * The operand order matters and is not arbitrary. vmaxps returns its
 * second operand when the comparison is unordered, so _mm256_max_ps(x,
 * zero) yields 0.0f for a NaN input, which is what the reference
 * expression x > 0 ? x : 0 also yields, since the comparison is false.
 * Writing _mm256_max_ps(zero, x) instead would propagate the NaN and
 * silently disagree with the scalar backend on exactly the inputs a
 * conformance test is least likely to cover. Verified by execution, not
 * by reading the manual.
 */
static cnuasError_t avx2_act_relu(float *y, const float *x, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;

	const __m256 zero = _mm256_setzero_ps();
	size_t i = 0;
	if (aligned64(x) && aligned64(y)) {
		for (; i + 8 <= n; i += 8)
			_mm256_store_ps(y + i,
			    _mm256_max_ps(_mm256_load_ps(x + i), zero));
	} else {
		for (; i + 8 <= n; i += 8)
			_mm256_storeu_ps(y + i,
			    _mm256_max_ps(_mm256_loadu_ps(x + i), zero));
	}
	for (; i < n; i++)
		y[i] = x[i] > 0.0f ? x[i] : 0.0f;
	return cnuasSuccess;
}

/* ---- Vectorised activations --------------------------------------------- */

/*
 * The algorithm lives in cnuas_activations_simd.h and is shared with the
 * AVX-512 backend; only the macro bindings below are per instruction set.
 * Accuracy is measured exhaustively over all 2^32 float inputs by
 * lib/test/activation_exhaustive.c.
 */
#define CNUAS_V            __m256
#define CNUAS_VI           __m256i
#define CNUAS_VW           8
#define CNUAS_SFX(n)       n##_avx2
#define VSET1(f)           _mm256_set1_ps(f)
#define VISET1(i)          _mm256_set1_epi32(i)
#define VLOAD(p)           _mm256_loadu_ps(p)
#define VSTORE(p, v)       _mm256_storeu_ps((p), (v))
#define VADD(a, b)         _mm256_add_ps((a), (b))
#define VSUB(a, b)         _mm256_sub_ps((a), (b))
#define VMUL(a, b)         _mm256_mul_ps((a), (b))
#define VDIV(a, b)         _mm256_div_ps((a), (b))
#define VMIN(a, b)         _mm256_min_ps((a), (b))
#define VMAX(a, b)         _mm256_max_ps((a), (b))
#define VFMA(a, b, c)      _mm256_fmadd_ps((a), (b), (c))
#define VAND(a, b)         _mm256_and_ps((a), (b))
#define VANDNOT(a, b)      _mm256_andnot_ps((a), (b))
#define VOR(a, b)          _mm256_or_ps((a), (b))
#define VXOR(a, b)         _mm256_xor_ps((a), (b))
#define VCMP_LT(a, b)      _mm256_cmp_ps((a), (b), _CMP_LT_OQ)
#define VCMP_GT(a, b)      _mm256_cmp_ps((a), (b), _CMP_GT_OQ)
#define VCMP_UNORD(a, b)   _mm256_cmp_ps((a), (b), _CMP_UNORD_Q)
#define VSEL(m, a, b)      _mm256_blendv_ps((b), (a), (m))
#define VROUND(f)          _mm256_round_ps((f), _MM_FROUND_TO_NEAREST_INT | \
                                                _MM_FROUND_NO_EXC)
#define VCVT_F2I(f)        _mm256_cvttps_epi32(f)
#define VI_ADD(a, b)       _mm256_add_epi32((a), (b))
#define VI_SUB(a, b)       _mm256_sub_epi32((a), (b))
#define VI_SLLI(a, n)      _mm256_slli_epi32((a), (n))
#define VI_SRAI(a, n)      _mm256_srai_epi32((a), (n))
#define VCAST_I2F(i)       _mm256_castsi256_ps(i)

#include "../common/cnuas_activations_simd.h"

CNUAS_DEFINE_ACT(avx2_act_gelu,    cnuas_vgelu_avx2,    cnuas_ref_gelu)
CNUAS_DEFINE_ACT(avx2_act_silu,    cnuas_vsilu_avx2,    cnuas_ref_silu)
CNUAS_DEFINE_ACT(avx2_act_sigmoid, cnuas_vsigmoid_avx2, cnuas_ref_sigmoid)
CNUAS_DEFINE_ACT(avx2_act_tanh,    cnuas_vtanh_avx2,    cnuas_ref_tanh)

/*
 * Row wise softmax. The row maximum is found and the exponentials are
 * accumulated with vector code, but the running sum is kept in double,
 * as the reference does, because a float accumulator loses the small
 * terms of a long row and the division then does not sum to one.
 */
static cnuasError_t avx2_act_softmax(float *y, const float *x, size_t rows,
                                     size_t cols)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;
	if (cols == 0)
		return cnuasSuccess;

	for (size_t r = 0; r < rows; r++) {
		const float *xr = x + r * cols;
		float       *yr = y + r * cols;
		size_t c = 0;

		float max = xr[0];
		if (cols >= 8) {
			__m256 vm = _mm256_loadu_ps(xr);
			for (c = 8; c + 8 <= cols; c += 8)
				vm = _mm256_max_ps(vm,
				                   _mm256_loadu_ps(xr + c));
			float tmp[8];
			_mm256_storeu_ps(tmp, vm);
			for (int j = 0; j < 8; j++)
				if (tmp[j] > max)
					max = tmp[j];
		}
		for (; c < cols; c++)
			if (xr[c] > max)
				max = xr[c];

		const __m256 vmax = _mm256_set1_ps(max);
		double sum = 0.0;
		for (c = 0; c + 8 <= cols; c += 8) {
			__m256 e = cnuas_vexp_avx2(
			    _mm256_sub_ps(_mm256_loadu_ps(xr + c), vmax));
			_mm256_storeu_ps(yr + c, e);
			float tmp[8];
			_mm256_storeu_ps(tmp, e);
			for (int j = 0; j < 8; j++)
				sum += (double)tmp[j];
		}
		for (; c < cols; c++) {
			float e = expf(xr[c] - max);
			yr[c] = e;
			sum += (double)e;
		}

		const __m256 vinv = _mm256_set1_ps((float)(1.0 / sum));
		for (c = 0; c + 8 <= cols; c += 8)
			_mm256_storeu_ps(yr + c,
			    _mm256_mul_ps(_mm256_loadu_ps(yr + c), vinv));
		for (; c < cols; c++)
			yr[c] = (float)((double)yr[c] / sum);
	}
	return cnuasSuccess;
}

/* ---- Backend object ----------------------------------------------------- */

struct cnuas_compute_ops cnuas_backend_x86_avx2 = {
	.name             = "x86_avx2",
	.version          = "0.2.0",
	.abi_major        = CNUAS_COMPUTE_ABI_MAJOR,
	.abi_minor        = CNUAS_COMPUTE_ABI_MINOR,
	.caps             = CNUAS_CCAP_VEC_F32 | CNUAS_CCAP_GEMM_F32 |
	                    CNUAS_CCAP_REDUCE | CNUAS_CCAP_ACTIVATION_F32 |
	                    CNUAS_CCAP_GEMM_NT_F32 |
	                    CNUAS_CCAP_X86_AVX2,
	.priority         = 50,
	.init             = NULL,
	.shutdown         = NULL,
	.probe            = avx2_probe,
	.vector_add_f32   = avx2_vec_add,
	.vector_scale_f32 = avx2_vec_scale,
	.vector_dot_f32   = avx2_vec_dot,
	.sgemm            = avx2_sgemm,
	.sgemm_nt         = avx2_sgemm_nt,
	.execute_cnuasir     = NULL,
	/* All activations are vectorised; accuracy is bounded by the
	 * exhaustive sweep in lib/test/activation_exhaustive.c.
	 * rather than a hand rolled exp that could be wrong in a tail. */
	.act_relu_f32     = avx2_act_relu,
	.act_gelu_f32     = avx2_act_gelu,
	.act_silu_f32     = avx2_act_silu,
	.act_sigmoid_f32  = avx2_act_sigmoid,
	.act_tanh_f32     = avx2_act_tanh,
	.act_softmax_f32  = avx2_act_softmax,
};

CNUAS_COMPUTE_EXPORT(cnuas_backend_x86_avx2);
