/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR kernels shipped with the interpreting backend.
 */
#ifndef CNUASIR_KERNELS_H
#define CNUASIR_KERNELS_H

#include "../../cnuasir/cnuasir.h"

#include <stddef.h>
#include <stdint.h>

/* Header plus the largest kernel, rounded up. The build refuses to
 * produce an object that does not fit rather than truncating one. */
#define CNUASIR_KERNEL_MAX_BYTES 640u

enum cnuasir_kernel_id {
	CNUASIR_KERNEL_VECTOR_ADD = 0,
	CNUASIR_KERNEL_VECTOR_SCALE,
	CNUASIR_KERNEL_VECTOR_DOT,
	CNUASIR_KERNEL_SGEMM,
	CNUASIR_KERNEL_COUNT
};

struct cnuasir_kernel {
	uint8_t obj[CNUASIR_KERNEL_MAX_BYTES];
	size_t  size;
};

/*
 * The kernel object for an id, or NULL if the id is unknown or the
 * programs could not be built. Building happens once, on the first call,
 * so a caller that never uses a kernel never pays for it.
 */
const struct cnuasir_kernel *cnuasir_kernel(enum cnuasir_kernel_id id);

#endif /* CNUASIR_KERNELS_H */
