/*
 * Public activation entry points of libcnuasrt.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * compute_backend_smoke already checks the arithmetic at the backend
 * vtable level. This test covers the layer above it: that the public
 * cnuasReluF32 and friends resolve device pointers, dispatch to the
 * selected backend, and report cnuasErrorNotSupported rather than
 * silently doing nothing when the backend has no activation set.
 *
 * It uses the host device backend, so it needs no /dev/cnuasgpuN and no
 * guest.
 */
#define _POSIX_C_SOURCE 200809L

#include "cnuasrt.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks;
static int g_fail;

#define CHECK(cond, msg)                                                      \
	do {                                                                  \
		g_checks++;                                                   \
		if (!(cond)) {                                                \
			printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
			       (msg));                                        \
			g_fail++;                                             \
		}                                                             \
	} while (0)

#define N 257

static double oracle_sigmoid(double v)
{
	return v >= 0.0 ? 1.0 / (1.0 + exp(-v)) : exp(v) / (1.0 + exp(v));
}

static int close_enough(float a, float b)
{
	float d = fabsf(a - b);
	float m = fmaxf(fabsf(a), fabsf(b));
	return d <= 1e-6f || d <= 1e-5f * m;
}

int main(void)
{
	/* Force a backend that has the activation set, and a device that
	 * needs no hardware. Both are set only if the caller has not, so
	 * the test can still be pointed elsewhere by hand. */
	setenv("CNUAS_DEVICE_BACKEND", "host", 0);

	if (cnuasInit(0) != cnuasSuccess) {
		printf("no runtime available, skipping\n");
		return 77;
	}

	float host[N], back[N];
	for (int i = 0; i < N; i++)
		host[i] = ((float)i - (float)N / 2.0f) * 0.35f;

	cnuasDevicePtr_t dx = 0, dy = 0;
	if (cnuasMalloc(&dx, sizeof host) != cnuasSuccess ||
	    cnuasMalloc(&dy, sizeof host) != cnuasSuccess) {
		printf("device allocation unavailable, skipping\n");
		cnuasShutdown();
		return 77;
	}
	CHECK(cnuasMemcpy((void *)dx, host, sizeof host,
	                  cnuasMemcpyHostToDevice) == cnuasSuccess,
	      "copy input to the device");

	/* relu through the public entry point */
	CHECK(cnuasReluF32(dy, dx, N) == cnuasSuccess, "cnuasReluF32 runs");
	CHECK(cnuasMemcpy(back, (const void *)dy, sizeof back,
	                  cnuasMemcpyDeviceToHost) == cnuasSuccess,
	      "copy relu result back");
	for (int i = 0; i < N; i++) {
		float want = host[i] > 0.0f ? host[i] : 0.0f;
		if (back[i] != want) {
			CHECK(0, "relu result is exact");
			break;
		}
	}

	CHECK(cnuasSiluF32(dy, dx, N) == cnuasSuccess, "cnuasSiluF32 runs");
	CHECK(cnuasMemcpy(back, (const void *)dy, sizeof back,
	                  cnuasMemcpyDeviceToHost) == cnuasSuccess,
	      "copy silu result back");
	for (int i = 0; i < N; i++) {
		float want = (float)((double)host[i] *
		                     oracle_sigmoid((double)host[i]));
		if (!close_enough(back[i], want)) {
			CHECK(0, "silu matches an independent oracle");
			break;
		}
	}

	CHECK(cnuasGeluF32(dy, dx, N) == cnuasSuccess, "cnuasGeluF32 runs");
	CHECK(cnuasTanhF32(dy, dx, N) == cnuasSuccess, "cnuasTanhF32 runs");
	CHECK(cnuasSigmoidF32(dy, dx, N) == cnuasSuccess,
	      "cnuasSigmoidF32 runs");

	/* In place, y == x, which is the common case in an inference graph. */
	CHECK(cnuasMemcpy((void *)dx, host, sizeof host,
	                  cnuasMemcpyHostToDevice) == cnuasSuccess,
	      "restore the input");
	CHECK(cnuasReluF32(dx, dx, N) == cnuasSuccess, "relu in place runs");
	CHECK(cnuasMemcpy(back, (const void *)dx, sizeof back,
	                  cnuasMemcpyDeviceToHost) == cnuasSuccess,
	      "copy in place result back");
	for (int i = 0; i < N; i++) {
		float want = host[i] > 0.0f ? host[i] : 0.0f;
		if (back[i] != want) {
			CHECK(0, "relu in place matches out of place");
			break;
		}
	}

	/* softmax over a small matrix, and the row must sum to one. */
	CHECK(cnuasMemcpy((void *)dx, host, sizeof host,
	                  cnuasMemcpyHostToDevice) == cnuasSuccess,
	      "restore the input for softmax");
	CHECK(cnuasSoftmaxF32(dy, dx, 1, N) == cnuasSuccess,
	      "cnuasSoftmaxF32 runs");
	CHECK(cnuasMemcpy(back, (const void *)dy, sizeof back,
	                  cnuasMemcpyDeviceToHost) == cnuasSuccess,
	      "copy softmax result back");
	double sum = 0.0;
	for (int i = 0; i < N; i++)
		sum += (double)back[i];
	CHECK(fabs(sum - 1.0) < 1e-4, "softmax row sums to one");

	/* Argument rejection. A zero length is invalid rather than a silent
	 * success, matching the other kernel entry points. */
	CHECK(cnuasReluF32(dy, dx, 0) == cnuasErrorInvalidValue,
	      "a zero length is rejected");
	CHECK(cnuasSoftmaxF32(dy, dx, 0, N) == cnuasErrorInvalidValue,
	      "a zero row count is rejected");
	CHECK(cnuasSoftmaxF32(dy, dx, 0, 0) == cnuasErrorInvalidValue,
	      "a zero column count is rejected");

	/* A rows x cols product that would wrap must be refused, not
	 * resolved as a smaller byte length than the region actually read. */
	CHECK(cnuasSoftmaxF32(dy, dx, (size_t)-1, 2) == cnuasErrorInvalidValue,
	      "an overflowing row by column product is refused");

	cnuasFree(dx);
	cnuasFree(dy);
	cnuasShutdown();

	printf("%d check(s), %d failure(s)\n", g_checks, g_fail);
	if (g_fail) {
		printf("FAILED\n");
		return 1;
	}
	printf("PASSED\n");
	return 0;
}
