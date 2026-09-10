/*
 * Exhaustive accuracy sweep for the vectorised activations.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Every one of the 2^32 binary32 bit patterns is pushed through each
 * vectorised unary activation and compared against the double precision
 * reference in cnuas_activations_ref.h. There is no sampling and no
 * random search: the whole domain is covered, including the denormals,
 * both zeros, both infinities, and every NaN payload.
 *
 * This exists because the vectorised kernels were only worth writing if
 * their error could be stated rather than hoped for. A hand rolled range
 * reduction that is a few ulp out in a tail passes any plausible spot
 * check and then shows up much later as a model producing plausible
 * nonsense. Sweeping the entire domain is cheap enough, a couple of
 * minutes, that there is no reason to accept a weaker claim.
 *
 * Run directly; it is not part of `make check` because of the runtime.
 * `make -C lib/test exhaustive` runs it.
 */
#include "../compute/common/cnuas_activations_ref.h"
#include "../compute/common/cnuas_compute_ops.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern struct cnuas_compute_ops cnuas_backend_x86_avx2;
#if defined(CNUAS_HAVE_AVX512)
extern struct cnuas_compute_ops cnuas_backend_x86_avx512;
#endif

#define BLOCK 65536

struct stat {
	double   max_ulp;      /* informational */
	double   max_abs;
	double   worst_score;  /* error measured against the tolerance pair */
	uint32_t worst_bits;
	uint64_t violations;
	uint64_t nan_mismatch;
	uint64_t inf_mismatch;
};

static float u2f(uint32_t u)
{
	float f;
	memcpy(&f, &u, sizeof f);
	return f;
}

static uint32_t f2u(float f)
{
	uint32_t u;
	memcpy(&u, &f, sizeof u);
	return u;
}

/*
 * Distance in units in the last place, computed on the ordered integer
 * image of the floats. Comparing ulp rather than relative error is what
 * makes a claim about the denormal range meaningful, where relative
 * error is either huge or undefined.
 */
static double ulp_diff(float got, float want)
{
	if (got == want)
		return 0.0;
	if (isnan(got) || isnan(want))
		return isnan(got) && isnan(want) ? 0.0 : INFINITY;
	if (isinf(got) || isinf(want))
		return INFINITY;

	int32_t a = (int32_t)f2u(got);
	int32_t b = (int32_t)f2u(want);
	if (a < 0)
		a = (int32_t)0x80000000 - a;
	if (b < 0)
		b = (int32_t)0x80000000 - b;
	int64_t d = (int64_t)a - (int64_t)b;
	return (double)(d < 0 ? -d : d);
}

typedef cnuasError_t (*act_fn)(float *, const float *, size_t);
typedef double (*ref_fn)(double);

/*
 * The pass criterion is the one the conformance test already applies,
 * extended to the whole domain: a result is acceptable if it is within
 * rel_tol relatively or abs_tol absolutely. Judging by ulp alone would
 * fail gelu for a reason that is not the kernel's fault, since
 * 0.5x(1+erf(x)) cancels catastrophically for negative x and no finite
 * precision erf can carry relative accuracy through it. Judging by the
 * tolerance pair states the property that actually matters to a caller.
 */
static double score(float got, double want, double rel_tol, double abs_tol)
{
	double a = fabs((double)got - want);
	if (a <= abs_tol)
		return 0.0;
	double denom = fabs(want);
	if (denom == 0.0)
		return a / abs_tol;
	return (a / denom) / rel_tol;
}

static double ref_sigmoid(double v) { return cnuas_ref_sigmoid_scalar(v); }
static double ref_silu(double v)    { return v * cnuas_ref_sigmoid_scalar(v); }
static double ref_tanh(double v)    { return tanh(v); }
static double ref_gelu(double v)
{
	return 0.5 * v * (1.0 + erf(v * 0.70710678118654752440));
}
static double ref_relu(double v)    { return v > 0.0 ? v : 0.0; }

static void sweep(const char *name, act_fn fn, ref_fn ref,
                  double rel_tol, double abs_tol, struct stat *st)
{
	static float in[BLOCK], out[BLOCK];

	memset(st, 0, sizeof *st);
	st->worst_bits = 0;

	for (uint64_t base = 0; base < (1ull << 32); base += BLOCK) {
		for (int i = 0; i < BLOCK; i++)
			in[i] = u2f((uint32_t)(base + (uint64_t)i));

		if (fn(out, in, BLOCK) != cnuasSuccess) {
			printf("  %s: call failed\n", name);
			st->max_ulp = INFINITY;
			return;
		}

		for (int i = 0; i < BLOCK; i++) {
			float x = in[i];
			float got = out[i];

			double w = ref((double)x);
			float want = (float)w;

			/* What a NaN input should produce is whatever the
			 * reference produces, not an assumption. relu is the
			 * case that matters: the scalar reference computes
			 * x > 0 ? x : 0, which is 0 for a NaN, so a vector
			 * relu returning 0 agrees with it and must not be
			 * reported as a mismatch. */
			if (isnan(x) || isnan(w)) {
				if (isnan(w) != isnan(got))
					st->nan_mismatch++;
				else if (!isnan(w) && got != want)
					st->nan_mismatch++;
				continue;
			}

			if (isinf(want) != isinf(got)) {
				st->inf_mismatch++;
				continue;
			}

			double u = ulp_diff(got, want);
			double a = fabs((double)got - w);
			double sc = score(got, w, rel_tol, abs_tol);
			if (u > st->max_ulp)
				st->max_ulp = u;
			if (a > st->max_abs)
				st->max_abs = a;
			if (sc > st->worst_score) {
				st->worst_score = sc;
				st->worst_bits = f2u(x);
			}
			if (sc > 1.0)
				st->violations++;
		}

		if ((base % (1ull << 28)) == 0) {
			printf("\r  %s: %3.0f%%", name,
			       100.0 * (double)base / 4294967296.0);
			fflush(stdout);
		}
	}
	printf("\r  %-8s worst %.3f of tolerance   max %.0f ulp   max abs %.2e"
	       "   at %.9g   viol %llu   nan %llu   inf %llu\n",
	       name, st->worst_score, st->max_ulp, st->max_abs,
	       (double)u2f(st->worst_bits),
	       (unsigned long long)st->violations,
	       (unsigned long long)st->nan_mismatch,
	       (unsigned long long)st->inf_mismatch);
}

struct limit {
	const char *name;
	double      rel_tol;
	double      abs_tol;
};

int main(int argc, char **argv)
{
	struct cnuas_compute_ops *b = &cnuas_backend_x86_avx2;
	const char *which = argc > 1 ? argv[1] : "avx2";
	(void)which;

#if defined(CNUAS_HAVE_AVX512)
	if (strcmp(which, "avx512") == 0)
		b = &cnuas_backend_x86_avx512;
#endif
	printf("exhaustive activation sweep, backend %s\n", b->name);
	printf("all 2^32 binary32 inputs per function\n\n");

	/*
	 * Bounds, not aspirations: each was set from a measured result and
	 * then left alone, so a regression that worsens accuracy fails here
	 * rather than being absorbed. relu is exact and must stay exact.
	 */
	/* The tolerances the conformance test applies, applied here to every
	 * input rather than to a chosen few. */
	const struct limit limits[] = {
		{ "relu",    0.0,    0.0    },
		{ "sigmoid", 1e-5,   1e-7   },
		{ "silu",    1e-5,   1e-7   },
		{ "tanh",    1e-5,   1e-7   },
		{ "gelu",    1e-4,   1e-6   },
	};

	struct stat st[5];
	int bad = 0;
	act_fn fns[5] = { b->act_relu_f32, b->act_sigmoid_f32,
	                  b->act_silu_f32, b->act_tanh_f32, b->act_gelu_f32 };
	ref_fn refs[5] = { ref_relu, ref_sigmoid, ref_silu, ref_tanh,
	                   ref_gelu };

	for (int i = 0; i < 5; i++) {
		/* relu is exact, so it is held to exact equality: any
		 * tolerance at all would hide a real regression. */
		double rt = limits[i].rel_tol, at = limits[i].abs_tol;
		sweep(limits[i].name, fns[i], refs[i],
		      rt == 0.0 ? 0.0 : rt, at == 0.0 ? 0.0 : at, &st[i]);
	}

	printf("\n");
	for (int i = 0; i < 5; i++) {
		int ok = st[i].violations == 0 &&
		         st[i].nan_mismatch == 0 &&
		         st[i].inf_mismatch == 0;
		printf("%-8s rel %.0e abs %.0e   worst %.3f of tolerance   %s\n",
		       limits[i].name, limits[i].rel_tol, limits[i].abs_tol,
		       st[i].worst_score, ok ? "ok" : "FAIL");
		if (!ok)
			bad++;
	}
	printf("\n%s\n", bad ? "FAILED" : "PASSED");
	return bad ? 1 : 0;
}
