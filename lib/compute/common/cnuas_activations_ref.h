/*
 * Cnuas compute: reference activation implementations.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * These are the definitions every backend is measured against. They are
 * written for clarity and numerical stability rather than speed, and they
 * are shared rather than copied so that the scalar backend and the SIMD
 * backends cannot drift apart.
 *
 * A backend is free to replace any of them with a vectorised version, but
 * it must still agree with the function here to the tolerance the
 * conformance test sets. Where a backend has not done that work yet it
 * uses these directly: an activation that is merely slow is a performance
 * problem, whereas an activation with a hand rolled exp that is subtly
 * wrong in a tail is a correctness problem that shows up as a model
 * producing plausible nonsense.
 *
 * Every function permits y == x, because activation in place is the
 * normal case in an inference graph. Each reads element i before writing
 * it, which is what makes that safe.
 */
#ifndef CNUAS_ACTIVATIONS_REF_H
#define CNUAS_ACTIVATIONS_REF_H

#include "cnuas_compute_ops.h"

#include <math.h>
#include <stddef.h>

static inline cnuasError_t cnuas_ref_relu(float *y, const float *x, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;
	for (size_t i = 0; i < n; i++)
		y[i] = x[i] > 0.0f ? x[i] : 0.0f;
	return cnuasSuccess;
}

/*
 * Exact GELU, erf form: 0.5x(1 + erf(x/sqrt(2))).
 *
 * The tanh approximation is the more common one in inference code, but
 * this is the reference, so it computes the definition. A backend that
 * prefers the approximation must still land inside the conformance
 * tolerance, which is set wide enough to admit it.
 */
static inline cnuasError_t cnuas_ref_gelu(float *y, const float *x, size_t n)
{
	static const double kInvSqrt2 = 0.70710678118654752440;

	if (!x || !y)
		return cnuasErrorInvalidValue;
	for (size_t i = 0; i < n; i++) {
		double v = (double)x[i];
		y[i] = (float)(0.5 * v * (1.0 + erf(v * kInvSqrt2)));
	}
	return cnuasSuccess;
}

/*
 * Logistic sigmoid, written so neither tail overflows: for a large
 * negative input exp(v) underflows to zero, rather than exp(-v) growing
 * without bound and producing an infinity where the true value is a
 * denormal near zero.
 */
static inline double cnuas_ref_sigmoid_scalar(double v)
{
	if (v >= 0.0)
		return 1.0 / (1.0 + exp(-v));
	double e = exp(v);
	return e / (1.0 + e);
}

static inline cnuasError_t cnuas_ref_sigmoid(float *y, const float *x,
                                             size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;
	for (size_t i = 0; i < n; i++)
		y[i] = (float)cnuas_ref_sigmoid_scalar((double)x[i]);
	return cnuasSuccess;
}

/* SiLU, also called swish: x * sigmoid(x). */
static inline cnuasError_t cnuas_ref_silu(float *y, const float *x, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;
	for (size_t i = 0; i < n; i++) {
		double v = (double)x[i];
		y[i] = (float)(v * cnuas_ref_sigmoid_scalar(v));
	}
	return cnuasSuccess;
}

static inline cnuasError_t cnuas_ref_tanh(float *y, const float *x, size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;
	for (size_t i = 0; i < n; i++)
		y[i] = (float)tanh((double)x[i]);
	return cnuasSuccess;
}

/*
 * Row-wise softmax over a row-major (rows x cols) matrix.
 *
 * The row maximum is subtracted before exponentiating. That leaves the
 * result unchanged mathematically, because the factor cancels between
 * numerator and denominator, and it keeps exp() from overflowing on the
 * logits a real model produces. The sum is then at least one, since the
 * maximum element contributes exp(0), so the division cannot be by zero.
 *
 * A row of length zero is a no-op rather than an error, which keeps the
 * empty-batch case from needing a special path in the caller.
 */
static inline cnuasError_t cnuas_ref_softmax(float *y, const float *x,
                                             size_t rows, size_t cols)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;
	if (cols == 0)
		return cnuasSuccess;

	for (size_t r = 0; r < rows; r++) {
		const float *xr = x + r * cols;
		float       *yr = y + r * cols;

		float max = xr[0];
		for (size_t c = 1; c < cols; c++)
			if (xr[c] > max)
				max = xr[c];

		double sum = 0.0;
		for (size_t c = 0; c < cols; c++) {
			double e = exp((double)xr[c] - (double)max);
			yr[c] = (float)e;
			sum += e;
		}

		for (size_t c = 0; c < cols; c++)
			yr[c] = (float)((double)yr[c] / sum);
	}
	return cnuasSuccess;
}

#endif /* CNUAS_ACTIVATIONS_REF_H */
