/* libcnuasrt vector-add example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuasrt.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define RT(call) do {                                                       \
	cnuasError_t e_ = (call);                                            \
	if (e_ != cnuasSuccess) {                                            \
		fprintf(stderr, "%s: %s\n", #call, cnuasGetErrorString(e_));  \
		return 1;                                                     \
	}                                                                     \
} while (0)

int main(void)
{
	const float a[] = { 1, 2, 3, 4 };
	const float b[] = { 10, 20, 30, 40 };
	const float expected[] = { 11, 22, 33, 44 };
	float result[4] = { 0 };
	cnuasDevicePtr_t da = 0, db = 0, dc = 0;

	RT(cnuasInit(0));
	RT(cnuasSetDevice(0));
	RT(cnuasMalloc(&da, sizeof(a)));
	RT(cnuasMalloc(&db, sizeof(b)));
	RT(cnuasMalloc(&dc, sizeof(result)));
	RT(cnuasMemcpy((void *)(uintptr_t)da, a, sizeof(a),
	               cnuasMemcpyHostToDevice));
	RT(cnuasMemcpy((void *)(uintptr_t)db, b, sizeof(b),
	               cnuasMemcpyHostToDevice));
	RT(cnuasVectorAddF32(dc, da, db, 4));
	RT(cnuasMemcpy(result, (void *)(uintptr_t)dc, sizeof(result),
	               cnuasMemcpyDeviceToHost));

	for (size_t i = 0; i < 4; i++)
		if (fabsf(result[i] - expected[i]) > 1e-6f)
			return 1;

	printf("cnuasVectorAddF32: [%.0f %.0f %.0f %.0f] PASS\n",
	       result[0], result[1], result[2], result[3]);
	RT(cnuasFree(dc));
	RT(cnuasFree(db));
	RT(cnuasFree(da));
	RT(cnuasShutdown());
	return 0;
}
