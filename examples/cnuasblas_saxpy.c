/* CnuasBLAS SAXPY example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuasblas.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define RT(call) do { if ((call) != cnuasSuccess) return 1; } while (0)
#define BLAS(call) do {                                                      \
	cnuasblasStatus_t s_ = (call);                                        \
	if (s_ != CNUASBLAS_STATUS_SUCCESS) {                                 \
		fprintf(stderr, "%s: %s\n", #call,                            \
		        cnuasblasGetStatusString(s_));                         \
		return 1;                                                       \
	}                                                                      \
} while (0)

int main(void)
{
	const float x[] = { 1, 2, 3, 4 };
	const float y[] = { 10, 20, 30, 40 };
	const float expected[] = { 12, 24, 36, 48 };
	const float alpha = 2.0f;
	float result[4] = { 0 };
	cnuasDevicePtr_t dx = 0, dy = 0;
	cnuasblasHandle_t handle = NULL;

	RT(cnuasInit(0));
	RT(cnuasSetDevice(0));
	RT(cnuasMalloc(&dx, sizeof(x)));
	RT(cnuasMalloc(&dy, sizeof(y)));
	RT(cnuasMemcpy((void *)(uintptr_t)dx, x, sizeof(x),
	               cnuasMemcpyHostToDevice));
	RT(cnuasMemcpy((void *)(uintptr_t)dy, y, sizeof(y),
	               cnuasMemcpyHostToDevice));
	BLAS(cnuasblasCreate(&handle));
	BLAS(cnuasblasSaxpy(handle, 4, &alpha, dx, 1, dy, 1));
	RT(cnuasMemcpy(result, (void *)(uintptr_t)dy, sizeof(result),
	               cnuasMemcpyDeviceToHost));

	for (size_t i = 0; i < 4; i++)
		if (fabsf(result[i] - expected[i]) > 1e-6f)
			return 1;

	printf("cnuasblasSaxpy: [%.0f %.0f %.0f %.0f] PASS\n",
	       result[0], result[1], result[2], result[3]);
	BLAS(cnuasblasDestroy(handle));
	RT(cnuasFree(dy));
	RT(cnuasFree(dx));
	RT(cnuasShutdown());
	return 0;
}
