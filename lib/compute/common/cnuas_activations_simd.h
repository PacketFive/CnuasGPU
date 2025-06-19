/*
 * Cnuas compute: vectorised activation kernels.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * This file is included once per instruction set, by a backend that has
 * first defined the macros listed below. There is therefore one algorithm
 * and several instantiations, for the same reason cnuas_activations_ref.h
 * is shared rather than copied: two hand written copies of a range
 * reduction drift, and the drift shows up as a model producing plausible
 * nonsense rather than as a crash.
 *
 * The including file must define, before including this header:
 *
 *   CNUAS_V         vector type of floats
 *   CNUAS_VI        vector type of 32 bit ints, same width
 *   CNUAS_VW        number of floats in a vector
 *   CNUAS_SFX(name) symbol decoration, e.g. name##_avx2
 *   VSET1(f)        broadcast a float
 *   VISET1(i)       broadcast an int32
 *   VLOAD/VSTORE    unaligned load and store
 *   VADD VSUB VMUL VDIV
 *   VMIN VMAX       IEEE min/max, second operand returned when unordered
 *   VFMA(a,b,c)     a*b + c
 *   VAND VANDNOT VOR VXOR   bitwise on float vectors
 *   VCMP_LT(a,b) VCMP_GT(a,b) VCMP_UNORD(a,b)  comparisons yielding a mask
 *   VSEL(m,a,b)     select a where mask set, else b
 *   VROUND(f)       round to nearest even, result still float
 *   VCVT_F2I(f)     truncate float vector to int vector
 *   VI_ADD VI_SLLI  int32 add and shift left
 *   VCAST_I2F       reinterpret int vector as float vector
 *
 * Accuracy is not asserted here. It is measured by
 * lib/test/activation_exhaustive.c, which sweeps every one of the 2^32
 * float bit patterns through each unary function and compares against the
 * double precision reference in cnuas_activations_ref.h. That test is the
 * reason these kernels are allowed to exist at all: an activation that is
 * merely slow is a performance problem, whereas one that is wrong in a
 * tail is a correctness problem that is nearly invisible.
 */

/*
 * exp(x), vectorised.
 *
 * Standard range reduction: x = k*ln2 + r, so exp(x) = 2^k * exp(r) with
 * r small. ln2 is split into a head that is exact in binary32 and a tail,
 * so that k*ln2 is subtracted without losing the low bits of x; using a
 * single rounded ln2 here costs several ulp for large |x|.
 *
 * The 2^k scaling is applied in two halves. Building 2^k in one step
 * overflows the exponent field for k near the top of the range, and, more
 * importantly, flushes results that should be denormal straight to zero.
 * Two halves let gradual underflow do its job, which is what keeps
 * silu(-100) from returning zero instead of a small negative number.
 */
static inline CNUAS_V CNUAS_SFX(cnuas_vexp)(CNUAS_V x)
{
	const CNUAS_V log2e   = VSET1(1.44269504088896341f);
	const CNUAS_V ln2_hi  = VSET1(0.693359375f);
	/* ln2_hi is exact in binary32 and ln2_lo is the remainder, and it is
	 * negative: ln2_hi + ln2_lo = ln2, with ln2_hi slightly the larger.
	 * Both are subtracted. Flipping this sign costs about 4e-4 relative
	 * error uniformly, which is small enough to survive a spot check and
	 * is exactly what the exhaustive sweep is here to catch. */
	const CNUAS_V ln2_lo  = VSET1(-2.12194440e-4f);
	/* Beyond these the binary32 result is +inf or 0, so clamping here
	 * keeps k in a range the exponent arithmetic can represent. The
	 * true overflow and underflow answers are restored below. */
	const CNUAS_V hi      = VSET1(88.72283935546875f);
	const CNUAS_V lo      = VSET1(-103.972084045410f);

	CNUAS_V xc = VMIN(VMAX(x, lo), hi);

	CNUAS_V k = VROUND(VMUL(xc, log2e));
	CNUAS_V r = VSUB(xc, VMUL(k, ln2_hi));
	r = VSUB(r, VMUL(k, ln2_lo));

	/* Minimax polynomial for exp(r) on |r| <= ln2/2, Cephes expf. */
	CNUAS_V p = VSET1(1.9875691500E-4f);
	p = VFMA(p, r, VSET1(1.3981999507E-3f));
	p = VFMA(p, r, VSET1(8.3334519073E-3f));
	p = VFMA(p, r, VSET1(4.1665795894E-2f));
	p = VFMA(p, r, VSET1(1.6666665459E-1f));
	p = VFMA(p, r, VSET1(5.0000001201E-1f));
	p = VFMA(VMUL(p, r), r, VADD(r, VSET1(1.0f)));

	/* 2^k in two halves, so that k at either extreme stays inside the
	 * exponent field and underflow stays gradual. */
	CNUAS_VI ki = VCVT_F2I(k);
	CNUAS_VI ka = VI_SRAI(ki, 1);
	CNUAS_VI kb = VI_SUB(ki, ka);
	CNUAS_V  sa = VCAST_I2F(VI_SLLI(VI_ADD(ka, VISET1(127)), 23));
	CNUAS_V  sb = VCAST_I2F(VI_SLLI(VI_ADD(kb, VISET1(127)), 23));

	CNUAS_V y = VMUL(VMUL(p, sa), sb);

	/* Restore the ends that clamping removed, and let a NaN through with
	 * its payload rather than turning it into a large finite number. */
	y = VSEL(VCMP_GT(x, hi), VSET1(__builtin_inff()), y);
	y = VSEL(VCMP_UNORD(x, x), x, y);
	return y;
}

/*
 * Logistic sigmoid.
 *
 * Both branches are computed from the same e = exp(-|x|), which is always
 * in (0, 1] and so cannot overflow. The obvious alternative, computing
 * sigmoid(|x|) and returning 1 - it for negative inputs, is wrong: for
 * x = -20 the true value is about 2e-9, while 1 - sigmoid(20) rounds to
 * exactly 0 in binary32 because sigmoid(20) is within half an ulp of 1.
 */
static inline CNUAS_V CNUAS_SFX(cnuas_vsigmoid)(CNUAS_V x)
{
	const CNUAS_V signmask = VCAST_I2F(VISET1((int)0x80000000));
	CNUAS_V ax  = VANDNOT(signmask, x);          /* |x| */
	CNUAS_V e   = CNUAS_SFX(cnuas_vexp)(VXOR(ax, signmask)); /* exp(-|x|) */
	CNUAS_V den = VADD(e, VSET1(1.0f));
	/* x < 0 gives e/(1+e); otherwise 1/(1+e). */
	CNUAS_V num = VSEL(VCMP_LT(x, VSET1(0.0f)), e, VSET1(1.0f));
	CNUAS_V y   = VDIV(num, den);
	return VSEL(VCMP_UNORD(x, x), x, y);
}

/* SiLU / swish. */
static inline CNUAS_V CNUAS_SFX(cnuas_vsilu)(CNUAS_V x)
{
	return VMUL(x, CNUAS_SFX(cnuas_vsigmoid)(x));
}

/*
 * tanh.
 *
 * Two regimes. For small |x| the exponential form suffers cancellation,
 * since tanh(x) tends to x while 1 - 2/(exp(2x)+1) is a difference of two
 * nearly equal numbers, so a polynomial is used there. Both are evaluated
 * and selected between, which is cheaper than branching and keeps the
 * kernel uniform.
 */
static inline CNUAS_V CNUAS_SFX(cnuas_vtanh)(CNUAS_V x)
{
	const CNUAS_V signmask = VCAST_I2F(VISET1((int)0x80000000));
	CNUAS_V ax   = VANDNOT(signmask, x);
	CNUAS_V sign = VAND(signmask, x);

	/* |x| < 0.625: Cephes tanhf polynomial in z = x^2. */
	CNUAS_V z = VMUL(ax, ax);
	CNUAS_V p = VSET1(-5.70498872745E-3f);
	p = VFMA(p, z, VSET1(2.06390887954E-2f));
	p = VFMA(p, z, VSET1(-5.37397155531E-2f));
	p = VFMA(p, z, VSET1(1.33314422036E-1f));
	p = VFMA(p, z, VSET1(-3.33332819422E-1f));
	CNUAS_V small = VFMA(VMUL(p, z), ax, ax);

	/* Otherwise 1 - 2/(exp(2|x|)+1). exp overflows to +inf for large
	 * |x|, which gives 2/inf = 0 and so exactly 1, which is correct. */
	CNUAS_V e     = CNUAS_SFX(cnuas_vexp)(VADD(ax, ax));
	CNUAS_V large = VSUB(VSET1(1.0f),
	                     VDIV(VSET1(2.0f), VADD(e, VSET1(1.0f))));

	CNUAS_V y = VSEL(VCMP_LT(ax, VSET1(0.625f)), small, large);
	y = VOR(y, sign);
	return VSEL(VCMP_UNORD(x, x), x, y);
}

/*
 * GELU, exact form 0.5x(1 + erf(x/sqrt2)).
 *
 * erf comes from Abramowitz and Stegun 7.1.26, whose error is bounded by
 * 1.5e-7 absolute. That bound is what makes this usable: the widespread
 * tanh approximation of GELU is out by around 3e-4 near |x| = 2.3, which
 * is outside the conformance tolerance, so it is not used here even
 * though it would be cheaper.
 */
static inline CNUAS_V CNUAS_SFX(cnuas_vgelu)(CNUAS_V x)
{
	const CNUAS_V signmask = VCAST_I2F(VISET1((int)0x80000000));
	const CNUAS_V invsqrt2 = VSET1(0.70710678118654752f);

	CNUAS_V v    = VMUL(x, invsqrt2);
	CNUAS_V av   = VANDNOT(signmask, v);
	CNUAS_V sign = VAND(signmask, v);

	CNUAS_V t = VDIV(VSET1(1.0f),
	                 VFMA(VSET1(0.3275911f), av, VSET1(1.0f)));
	CNUAS_V poly = VSET1(1.061405429f);
	poly = VFMA(poly, t, VSET1(-1.453152027f));
	poly = VFMA(poly, t, VSET1(1.421413741f));
	poly = VFMA(poly, t, VSET1(-0.284496736f));
	poly = VFMA(poly, t, VSET1(0.254829592f));
	poly = VMUL(poly, t);

	CNUAS_V ex   = CNUAS_SFX(cnuas_vexp)(VXOR(VMUL(av, av), signmask));
	CNUAS_V erfa = VSUB(VSET1(1.0f), VMUL(poly, ex));
	CNUAS_V erf  = VOR(erfa, sign);   /* erf is odd */

	CNUAS_V y = VMUL(VMUL(VSET1(0.5f), x), VADD(VSET1(1.0f), erf));
	return VSEL(VCMP_UNORD(x, x), x, y);
}

/*
 * Wrappers matching the cnuas_compute_ops unary activation signature.
 * The tail is handled by the scalar reference rather than by a masked
 * store, so that the two paths cannot disagree on the last few elements.
 */
#define CNUAS_DEFINE_ACT(name, vfn, reffn)                                 \
static cnuasError_t name(float *y, const float *x, size_t n)               \
{                                                                          \
	if (!x || !y)                                                      \
		return cnuasErrorInvalidValue;                             \
	size_t i = 0;                                                      \
	for (; i + CNUAS_VW <= n; i += CNUAS_VW)                           \
		VSTORE(y + i, vfn(VLOAD(x + i)));                          \
	if (i < n)                                                         \
		return reffn(y + i, x + i, n - i);                         \
	return cnuasSuccess;                                               \
}
