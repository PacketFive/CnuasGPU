/* Direct compute-backend ABI example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuas_compute_ops.h"

#include <math.h>
#include <stdio.h>

int main(void)
{
	const float a[] = { 1.0f, 2.0f, 3.0f, 4.0f };
	const float b[] = { 0.5f, 1.5f, 2.5f, 3.5f };
	const float expected[] = { 1.5f, 3.5f, 5.5f, 7.5f };
	float c[4] = { 0 };
	const struct cnuas_compute_ops *ops = cnuas_compute_get();

	if (ops == NULL || ops->vector_add_f32 == NULL ||
	    !(ops->caps & CNUAS_CCAP_VEC_F32)) {
		fprintf(stderr, "no vector-capable compute backend\n");
		return 1;
	}
	if (ops->vector_add_f32(c, a, b, 4) != cnuasSuccess)
		return 1;
	for (size_t i = 0; i < 4; i++)
		if (fabsf(c[i] - expected[i]) > 1e-6f)
			return 1;

	printf("backend=%s abi=%u.%u vector_add=PASS\n", ops->name,
	       ops->abi_major, ops->abi_minor);
	return 0;
}
