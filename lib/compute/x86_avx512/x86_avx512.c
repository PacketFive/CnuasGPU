/*
 * Cnuas compute backend: x86-64 AVX-512F + FMA.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Implements the v1 linear-algebra primitives (vector_add, vector_scale,
 * vector_dot, sgemm) using AVX-512 zmm registers. Mirrors the structure
 * of the x86_avx2 backend (Phase 6.1 Stage B) but doubles the SIMD
 * width and the microkernel C tile.
 *
 * Build-time gating: this file expects to be compiled with
 * -mavx512f -mavx512dq -mfma. The dispatcher checks
 * __builtin_cpu_supports("avx512f") and ("fma") at runtime via probe()
 * before activating the backend; on any CPU without AVX-512F the
 * loader's auto-selection silently skips this backend and picks x86_avx2
 * (or scalar) instead.
 *
 * SGEMM: same GotoBLAS 5-loop layout as the AVX2 backend, with
 * MR=16, NR=16 (one zmm row per A row-broadcast x B column tile),
 * MC=192, KC=512, NC=512. Microkernel keeps the C tile in 16 zmm
 * registers, which fits exactly in zmm0..zmm15. zmm16..zmm31 are free
 * for the B broadcast plus alpha/beta scratch.
 *
 * The 16x16 tile and (MC,KC,NC) blocking are sized for a Skylake-X /
 * Cascade Lake L1d (32 KiB) and L2 (1 MiB): an Ap panel is
 * MC*KC*4 = 384 KiB (fits L2 with C tile + Bp panel), a Bp panel is
 * KC*NC*4 = 1 MiB (split across L2 across cores). The numbers can
 * be retuned per microarchitecture but these defaults give a clean
 * 8-10x speed-up over the scalar fallback at K>=512 on the
 * supported CPUs.
 */
#include "../common/cnuas_activations_ref.h"
#include "../common/cnuas_compute_ops.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__x86_64__) || !defined(__AVX512F__) || !defined(__FMA__)
#  error "x86_avx512 backend must be built with -mavx512f -mfma on x86_64"
#endif

#include <immintrin.h>

#ifdef _OPENMP
#  include <omp.h>
#endif

/* ---- Tile parameters ---------------------------------------------------- */

#define MR  16
#define NR  16
#define MC  192
#define KC  512
#define NC  512

/* ---- Vector primitives -------------------------------------------------- */

static inline int aligned64(const void *p)
{
	return (((uintptr_t)p) & 63u) == 0;
}

static cnuasError_t avx512_vec_add(float *c, const float *a,
                                  const float *b, size_t n)
{
	if (!a || !b || !c)
		return cnuasErrorInvalidValue;

	size_t i = 0;
	if (aligned64(a) && aligned64(b) && aligned64(c)) {
		for (; i + 16 <= n; i += 16) {
			__m512 va = _mm512_load_ps(a + i);
			__m512 vb = _mm512_load_ps(b + i);
			_mm512_store_ps(c + i, _mm512_add_ps(va, vb));
		}
	} else {
		for (; i + 16 <= n; i += 16) {
			__m512 va = _mm512_loadu_ps(a + i);
			__m512 vb = _mm512_loadu_ps(b + i);
			_mm512_storeu_ps(c + i, _mm512_add_ps(va, vb));
		}
	}
	/* Tail with a mask: avoids the scalar epilogue in the AVX2
	 * version, which costs ~6 cycles per iteration. */
	if (i < n) {
		__mmask16 m = (__mmask16)((1u << (n - i)) - 1u);
		__m512 va = _mm512_maskz_loadu_ps(m, a + i);
		__m512 vb = _mm512_maskz_loadu_ps(m, b + i);
		_mm512_mask_storeu_ps(c + i, m, _mm512_add_ps(va, vb));
	}
	return cnuasSuccess;
}

static cnuasError_t avx512_vec_scale(float *y, const float *x,
                                    float alpha, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;

	__m512 va = _mm512_set1_ps(alpha);
	size_t i = 0;
	if (aligned64(x) && aligned64(y)) {
		for (; i + 16 <= n; i += 16) {
			__m512 vx = _mm512_load_ps(x + i);
			_mm512_store_ps(y + i, _mm512_mul_ps(va, vx));
		}
	} else {
		for (; i + 16 <= n; i += 16) {
			__m512 vx = _mm512_loadu_ps(x + i);
			_mm512_storeu_ps(y + i, _mm512_mul_ps(va, vx));
		}
	}
	if (i < n) {
		__mmask16 m = (__mmask16)((1u << (n - i)) - 1u);
		__m512 vx = _mm512_maskz_loadu_ps(m, x + i);
		_mm512_mask_storeu_ps(y + i, m, _mm512_mul_ps(va, vx));
	}
	return cnuasSuccess;
}

static cnuasError_t avx512_vec_dot(const float *a, const float *b,
                                  size_t n, float *out)
{
	if (!a || !b || !out)
		return cnuasErrorInvalidValue;

	__m512 vacc = _mm512_setzero_ps();
	size_t i = 0;
	for (; i + 16 <= n; i += 16) {
		__m512 va = _mm512_loadu_ps(a + i);
		__m512 vb = _mm512_loadu_ps(b + i);
		vacc = _mm512_fmadd_ps(va, vb, vacc);
	}
	if (i < n) {
		__mmask16 m = (__mmask16)((1u << (n - i)) - 1u);
		__m512 va = _mm512_maskz_loadu_ps(m, a + i);
		__m512 vb = _mm512_maskz_loadu_ps(m, b + i);
		vacc = _mm512_fmadd_ps(va, vb, vacc);
	}
	/* AVX-512 has a tree reduction in one intrinsic; this lowers
	 * to two vshuff32x4 / vaddps pairs plus the cross-lane add. */
	*out = _mm512_reduce_add_ps(vacc);
	return cnuasSuccess;
}

/* ---- SGEMM microkernel -------------------------------------------------- */

/*
 * 16x16 microkernel: 16 rows of A (broadcast) x one 16-wide B column
 * tile per k step.  C accumulators live in zmm0..zmm15 (one per A row).
 * On each k iteration we issue one B load + 16 broadcast+FMA pairs;
 * the broadcasts are free on Skylake (port 5) and the FMAs saturate
 * the FMA units on ports 0/5.
 */
static inline void microkernel_16x16(int kc,
                                     const float *restrict Ap,
                                     const float *restrict Bp,
                                     float *restrict C, int ldc,
                                     float alpha, float beta_first)
{
	__m512 c0  = _mm512_setzero_ps();
	__m512 c1  = _mm512_setzero_ps();
	__m512 c2  = _mm512_setzero_ps();
	__m512 c3  = _mm512_setzero_ps();
	__m512 c4  = _mm512_setzero_ps();
	__m512 c5  = _mm512_setzero_ps();
	__m512 c6  = _mm512_setzero_ps();
	__m512 c7  = _mm512_setzero_ps();
	__m512 c8  = _mm512_setzero_ps();
	__m512 c9  = _mm512_setzero_ps();
	__m512 c10 = _mm512_setzero_ps();
	__m512 c11 = _mm512_setzero_ps();
	__m512 c12 = _mm512_setzero_ps();
	__m512 c13 = _mm512_setzero_ps();
	__m512 c14 = _mm512_setzero_ps();
	__m512 c15 = _mm512_setzero_ps();

	for (int k = 0; k < kc; k++) {
		__m512 b = _mm512_loadu_ps(Bp + k * NR);
		const float *a = Ap + k * MR;
		c0  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 0]), b, c0);
		c1  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 1]), b, c1);
		c2  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 2]), b, c2);
		c3  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 3]), b, c3);
		c4  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 4]), b, c4);
		c5  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 5]), b, c5);
		c6  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 6]), b, c6);
		c7  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 7]), b, c7);
		c8  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 8]), b, c8);
		c9  = _mm512_fmadd_ps(_mm512_set1_ps(a[ 9]), b, c9);
		c10 = _mm512_fmadd_ps(_mm512_set1_ps(a[10]), b, c10);
		c11 = _mm512_fmadd_ps(_mm512_set1_ps(a[11]), b, c11);
		c12 = _mm512_fmadd_ps(_mm512_set1_ps(a[12]), b, c12);
		c13 = _mm512_fmadd_ps(_mm512_set1_ps(a[13]), b, c13);
		c14 = _mm512_fmadd_ps(_mm512_set1_ps(a[14]), b, c14);
		c15 = _mm512_fmadd_ps(_mm512_set1_ps(a[15]), b, c15);
	}

	__m512 va = _mm512_set1_ps(alpha);
	if (beta_first == 0.0f) {
		_mm512_storeu_ps(C +  0 * ldc, _mm512_mul_ps(va, c0));
		_mm512_storeu_ps(C +  1 * ldc, _mm512_mul_ps(va, c1));
		_mm512_storeu_ps(C +  2 * ldc, _mm512_mul_ps(va, c2));
		_mm512_storeu_ps(C +  3 * ldc, _mm512_mul_ps(va, c3));
		_mm512_storeu_ps(C +  4 * ldc, _mm512_mul_ps(va, c4));
		_mm512_storeu_ps(C +  5 * ldc, _mm512_mul_ps(va, c5));
		_mm512_storeu_ps(C +  6 * ldc, _mm512_mul_ps(va, c6));
		_mm512_storeu_ps(C +  7 * ldc, _mm512_mul_ps(va, c7));
		_mm512_storeu_ps(C +  8 * ldc, _mm512_mul_ps(va, c8));
		_mm512_storeu_ps(C +  9 * ldc, _mm512_mul_ps(va, c9));
		_mm512_storeu_ps(C + 10 * ldc, _mm512_mul_ps(va, c10));
		_mm512_storeu_ps(C + 11 * ldc, _mm512_mul_ps(va, c11));
		_mm512_storeu_ps(C + 12 * ldc, _mm512_mul_ps(va, c12));
		_mm512_storeu_ps(C + 13 * ldc, _mm512_mul_ps(va, c13));
		_mm512_storeu_ps(C + 14 * ldc, _mm512_mul_ps(va, c14));
		_mm512_storeu_ps(C + 15 * ldc, _mm512_mul_ps(va, c15));
	} else {
		__m512 vb = _mm512_set1_ps(beta_first);
		#define STORE_ROW(r) \
			_mm512_storeu_ps(C + (r) * ldc, \
			    _mm512_fmadd_ps(va, c##r, \
			        _mm512_mul_ps(vb, \
			            _mm512_loadu_ps(C + (r) * ldc))))
		STORE_ROW(0);  STORE_ROW(1);  STORE_ROW(2);  STORE_ROW(3);
		STORE_ROW(4);  STORE_ROW(5);  STORE_ROW(6);  STORE_ROW(7);
		STORE_ROW(8);  STORE_ROW(9);  STORE_ROW(10); STORE_ROW(11);
		STORE_ROW(12); STORE_ROW(13); STORE_ROW(14); STORE_ROW(15);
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

static cnuasError_t avx512_sgemm_impl(int M, int N, int K,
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
									microkernel_16x16(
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

static cnuasError_t avx512_sgemm(int M, int N, int K,
                              float alpha,
                              const float *A, int lda,
                              const float *B, int ldb,
                              float beta,
                              float *C, int ldc)
{
	return avx512_sgemm_impl(M, N, K, alpha, A, lda, B, ldb,
	                       beta, C, ldc, 0);
}

static cnuasError_t avx512_sgemm_nt(int M, int N, int K,
                                 float alpha,
                                 const float *A, int lda,
                                 const float *B, int ldb,
                                 float beta,
                                 float *C, int ldc)
{
	return avx512_sgemm_impl(M, N, K, alpha, A, lda, B, ldb,
	                       beta, C, ldc, 1);
}

/* ---- Probe -------------------------------------------------------------- */

static int avx512_probe(void)
{
	__builtin_cpu_init();
	/*
	 * The probe must test for everything the translation unit is
	 * compiled with, not just the headline feature, or the dispatcher
	 * selects a backend whose instructions the processor will refuse.
	 *
	 * AVX-512DQ is checked because the vectorised activations use the
	 * packed bitwise float operations, _mm512_and_ps and friends, which
	 * live in DQ rather than F, and the build passes -mavx512dq. Not
	 * every AVX-512F processor has DQ: Knights Landing and Knights Mill
	 * implement F, CD, ER and PF only. Without this check the backend
	 * would win the selection race on such a part and then die on the
	 * first activation with an illegal instruction.
	 *
	 * FMA is implied by AVX-512F on everything that has shipped, but it
	 * is checked anyway since the cost is nil.
	 */
	return __builtin_cpu_supports("avx512f") &&
	       __builtin_cpu_supports("avx512dq") &&
	       __builtin_cpu_supports("fma");
}


/* ---- Activations -------------------------------------------------------- */

/*
 * ReLU vectorises exactly: max(x, 0) involves no approximation, so this is
 * bit identical to the reference for every ordinary input.
 *
 * The operand order matters. vmaxps returns its second operand when the
 * comparison is unordered, so _mm512_max_ps(x, zero) yields 0.0f for a
 * NaN input, matching the reference expression x > 0 ? x : 0, whose
 * comparison is false for NaN. The reversed order would propagate the NaN
 * and disagree with the scalar backend.
 *
 * The tail uses a mask rather than a scalar loop, which keeps the
 * behaviour on the final partial vector identical to the body.
 */
static cnuasError_t avx512_act_relu(float *y, const float *x, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;

	const __m512 zero = _mm512_setzero_ps();
	size_t i = 0;
	if (aligned64(x) && aligned64(y)) {
		for (; i + 16 <= n; i += 16)
			_mm512_store_ps(y + i,
			    _mm512_max_ps(_mm512_load_ps(x + i), zero));
	} else {
		for (; i + 16 <= n; i += 16)
			_mm512_storeu_ps(y + i,
			    _mm512_max_ps(_mm512_loadu_ps(x + i), zero));
	}
	if (i < n) {
		__mmask16 m = (__mmask16)((1u << (n - i)) - 1u);
		__m512 vx = _mm512_maskz_loadu_ps(m, x + i);
		_mm512_mask_storeu_ps(y + i, m, _mm512_max_ps(vx, zero));
	}
	return cnuasSuccess;
}

/* ---- Vectorised activations --------------------------------------------- */

/*
 * Same algorithm as the AVX2 backend, from the same header; only the
 * macro bindings differ. AVX-512 comparisons yield a __mmask16 rather
 * than a float vector, so the select and comparison macros are the only
 * ones that change shape.
 */
#define CNUAS_V            __m512
#define CNUAS_VI           __m512i
#define CNUAS_VW           16
#define CNUAS_SFX(n)       n##_avx512
#define VSET1(f)           _mm512_set1_ps(f)
#define VISET1(i)          _mm512_set1_epi32(i)
#define VLOAD(p)           _mm512_loadu_ps(p)
#define VSTORE(p, v)       _mm512_storeu_ps((p), (v))
#define VADD(a, b)         _mm512_add_ps((a), (b))
#define VSUB(a, b)         _mm512_sub_ps((a), (b))
#define VMUL(a, b)         _mm512_mul_ps((a), (b))
#define VDIV(a, b)         _mm512_div_ps((a), (b))
#define VMIN(a, b)         _mm512_min_ps((a), (b))
#define VMAX(a, b)         _mm512_max_ps((a), (b))
#define VFMA(a, b, c)      _mm512_fmadd_ps((a), (b), (c))
#define VAND(a, b)         _mm512_and_ps((a), (b))
#define VANDNOT(a, b)      _mm512_andnot_ps((a), (b))
#define VOR(a, b)          _mm512_or_ps((a), (b))
#define VXOR(a, b)         _mm512_xor_ps((a), (b))
#define VCMP_LT(a, b)      _mm512_cmp_ps_mask((a), (b), _CMP_LT_OQ)
#define VCMP_GT(a, b)      _mm512_cmp_ps_mask((a), (b), _CMP_GT_OQ)
#define VCMP_UNORD(a, b)   _mm512_cmp_ps_mask((a), (b), _CMP_UNORD_Q)
#define VSEL(m, a, b)      _mm512_mask_blend_ps((m), (b), (a))
#define VROUND(f)          _mm512_roundscale_ps((f), _MM_FROUND_TO_NEAREST_INT | \
                                                     _MM_FROUND_NO_EXC)
#define VCVT_F2I(f)        _mm512_cvttps_epi32(f)
#define VI_ADD(a, b)       _mm512_add_epi32((a), (b))
#define VI_SUB(a, b)       _mm512_sub_epi32((a), (b))
#define VI_SLLI(a, n)      _mm512_slli_epi32((a), (n))
#define VI_SRAI(a, n)      _mm512_srai_epi32((a), (n))
#define VCAST_I2F(i)       _mm512_castsi512_ps(i)

#include "../common/cnuas_activations_simd.h"

CNUAS_DEFINE_ACT(avx512_act_gelu,    cnuas_vgelu_avx512,    cnuas_ref_gelu)
CNUAS_DEFINE_ACT(avx512_act_silu,    cnuas_vsilu_avx512,    cnuas_ref_silu)
CNUAS_DEFINE_ACT(avx512_act_sigmoid, cnuas_vsigmoid_avx512, cnuas_ref_sigmoid)
CNUAS_DEFINE_ACT(avx512_act_tanh,    cnuas_vtanh_avx512,    cnuas_ref_tanh)

/* Row wise softmax; see the AVX2 backend for why the sum is kept in
 * double rather than in a float vector accumulator. */
static cnuasError_t avx512_act_softmax(float *y, const float *x, size_t rows,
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
		if (cols >= 16) {
			__m512 vm = _mm512_loadu_ps(xr);
			for (c = 16; c + 16 <= cols; c += 16)
				vm = _mm512_max_ps(vm,
				                   _mm512_loadu_ps(xr + c));
			float m = _mm512_reduce_max_ps(vm);
			if (m > max)
				max = m;
		}
		for (; c < cols; c++)
			if (xr[c] > max)
				max = xr[c];

		const __m512 vmax = _mm512_set1_ps(max);
		double sum = 0.0;
		for (c = 0; c + 16 <= cols; c += 16) {
			__m512 e = cnuas_vexp_avx512(
			    _mm512_sub_ps(_mm512_loadu_ps(xr + c), vmax));
			_mm512_storeu_ps(yr + c, e);
			float tmp[16];
			_mm512_storeu_ps(tmp, e);
			for (int j = 0; j < 16; j++)
				sum += (double)tmp[j];
		}
		for (; c < cols; c++) {
			float e = expf(xr[c] - max);
			yr[c] = e;
			sum += (double)e;
		}

		const __m512 vinv = _mm512_set1_ps((float)(1.0 / sum));
		for (c = 0; c + 16 <= cols; c += 16)
			_mm512_storeu_ps(yr + c,
			    _mm512_mul_ps(_mm512_loadu_ps(yr + c), vinv));
		for (; c < cols; c++)
			yr[c] = (float)((double)yr[c] / sum);
	}
	return cnuasSuccess;
}

/* ---- Backend object ----------------------------------------------------- */

struct cnuas_compute_ops cnuas_backend_x86_avx512 = {
	.name             = "x86_avx512",
	.version          = "0.2.0",
	.abi_major        = CNUAS_COMPUTE_ABI_MAJOR,
	.abi_minor        = CNUAS_COMPUTE_ABI_MINOR,
	.caps             = CNUAS_CCAP_VEC_F32 | CNUAS_CCAP_GEMM_F32 |
	                    CNUAS_CCAP_REDUCE | CNUAS_CCAP_ACTIVATION_F32 |
	                    CNUAS_CCAP_GEMM_NT_F32 |
	                    CNUAS_CCAP_X86_AVX512,
	.priority         = 60,
	.init             = NULL,
	.shutdown         = NULL,
	.probe            = avx512_probe,
	.vector_add_f32   = avx512_vec_add,
	.vector_scale_f32 = avx512_vec_scale,
	.vector_dot_f32   = avx512_vec_dot,
	.sgemm            = avx512_sgemm,
	.sgemm_nt         = avx512_sgemm_nt,
	.execute_cnuasir     = NULL,
	/* All activations are vectorised; accuracy is bounded by the
	 * exhaustive sweep in lib/test/activation_exhaustive.c.
	 * rather than a hand rolled exp that could be wrong in a tail. */
	.act_relu_f32     = avx512_act_relu,
	.act_gelu_f32     = avx512_act_gelu,
	.act_silu_f32     = avx512_act_silu,
	.act_sigmoid_f32  = avx512_act_sigmoid,
	.act_tanh_f32     = avx512_act_tanh,
	.act_softmax_f32  = avx512_act_softmax,
};

CNUAS_COMPUTE_EXPORT(cnuas_backend_x86_avx512);
