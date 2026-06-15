/*
 * libcnuasblas - Cnuas dense linear algebra library, version 0.1.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Naming and calling convention mirror cuBLAS, with the "cnuasblas"
 * prefix. As in cuBLAS, matrices are COLUMN MAJOR and vectors carry an
 * element stride, because that is what Fortran BLAS callers and every
 * ported cuBLAS program expect.
 *
 * v0.1 is a layer over the compute primitives libcnuasrt already
 * implements. It adds no kernels of its own; it adapts the calling
 * convention, checks arguments, and composes existing calls. What it
 * cannot express with those primitives it refuses with
 * CNUASBLAS_STATUS_NOT_SUPPORTED rather than quietly computing
 * something else. The refusals are listed per routine below, and all of
 * them are lifted by the kernels that arrive with cnuascc. See
 * docs/datasheets/Cnuas_Math_Libraries_Datasheet.md.
 */
#ifndef CNUASBLAS_H
#define CNUASBLAS_H

#include <stddef.h>

#include "cnuasrt.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CNUASBLAS_VERSION_MAJOR 0
#define CNUASBLAS_VERSION_MINOR 1
#define CNUASBLAS_VERSION_PATCH 0

typedef enum {
	CNUASBLAS_STATUS_SUCCESS          = 0,
	CNUASBLAS_STATUS_NOT_INITIALIZED  = 1,
	CNUASBLAS_STATUS_ALLOC_FAILED     = 2,
	CNUASBLAS_STATUS_INVALID_VALUE    = 3,
	CNUASBLAS_STATUS_ARCH_MISMATCH    = 4,
	CNUASBLAS_STATUS_MAPPING_ERROR    = 5,
	CNUASBLAS_STATUS_EXECUTION_FAILED = 6,
	CNUASBLAS_STATUS_INTERNAL_ERROR   = 7,
	CNUASBLAS_STATUS_NOT_SUPPORTED    = 8,
} cnuasblasStatus_t;

typedef enum {
	CNUASBLAS_OP_N = 0,	/* use the matrix as given */
	CNUASBLAS_OP_T = 1,	/* transpose; supported for A in Sgemm */
	CNUASBLAS_OP_C = 2,	/* conjugate transpose, real so same as OP_T */
} cnuasblasOperation_t;

typedef struct cnuasblasContext *cnuasblasHandle_t;

/*
 * A handle records the device that was current when it was created and
 * refuses to run on any other, because the device pointers passed to
 * every routine below are resolved against the current device and a
 * mismatch would otherwise read another device's memory.
 *
 * cnuasblasCreate does not call cnuasInit. The caller owns runtime
 * lifetime, exactly as with cuBLAS.
 */
cnuasblasStatus_t cnuasblasCreate(cnuasblasHandle_t *handle);
cnuasblasStatus_t cnuasblasDestroy(cnuasblasHandle_t handle);

cnuasblasStatus_t cnuasblasGetVersion(cnuasblasHandle_t handle, int *version);

const char *cnuasblasGetStatusString(cnuasblasStatus_t status);

/*
 * Level 1. incx and incy must be 1 in v0.1: the element wise primitives
 * in libcnuasrt are unit stride, and emulating a stride by copying would
 * make a documented fast path silently slow.
 */

/* x = alpha * x */
cnuasblasStatus_t cnuasblasSscal(cnuasblasHandle_t handle, int n,
                                 const float *alpha,
                                 cnuasDevicePtr_t x, int incx);

/* y = alpha * x + y */
cnuasblasStatus_t cnuasblasSaxpy(cnuasblasHandle_t handle, int n,
                                 const float *alpha,
                                 cnuasDevicePtr_t x, int incx,
                                 cnuasDevicePtr_t y, int incy);

/* *result = x . y, written to host memory */
cnuasblasStatus_t cnuasblasSdot(cnuasblasHandle_t handle, int n,
                                cnuasDevicePtr_t x, int incx,
                                cnuasDevicePtr_t y, int incy,
                                float *result);

/* *result = sqrt(x . x), written to host memory */
cnuasblasStatus_t cnuasblasSnrm2(cnuasblasHandle_t handle, int n,
                                 cnuasDevicePtr_t x, int incx,
                                 float *result);

/*
 * Level 2. y = alpha * A * x + beta * y, with A column major, m by n,
 * leading dimension lda.
 *
 * trans must be CNUASBLAS_OP_N and lda must equal m in v0.1. There is no
 * transpose kernel, and the underlying general matrix multiply takes
 * packed operands rather than an arbitrary leading dimension.
 */
cnuasblasStatus_t cnuasblasSgemv(cnuasblasHandle_t handle,
                                 cnuasblasOperation_t trans,
                                 int m, int n,
                                 const float *alpha,
                                 cnuasDevicePtr_t A, int lda,
                                 cnuasDevicePtr_t x, int incx,
                                 const float *beta,
                                 cnuasDevicePtr_t y, int incy);

/*
 * Level 3. C = alpha * A * B + beta * C, all column major:
 *   A is m by k, lda >= m
 *   B is k by n, ldb >= k
 *   C is m by n, ldc >= m
 *
 * transa may be CNUASBLAS_OP_N or CNUASBLAS_OP_T; transb must be
 * CNUASBLAS_OP_N. With transa == CNUASBLAS_OP_T, A is supplied k by m
 * instead, so lda must be k rather than m, and the transpose costs
 * nothing: it is absorbed into how the kernel packs the operand, not
 * performed as a separate pass.
 *
 * The leading dimensions must still be exactly packed, for the reasons
 * given above: m, k and m with transa == CNUASBLAS_OP_N, and k, k and m
 * with transa == CNUASBLAS_OP_T. A padded leading dimension is refused
 * rather than reinterpreted, which matters most here because passing
 * the untransposed lda is the natural mistake when switching a call
 * from OP_N to OP_T.
 */
cnuasblasStatus_t cnuasblasSgemm(cnuasblasHandle_t handle,
                                 cnuasblasOperation_t transa,
                                 cnuasblasOperation_t transb,
                                 int m, int n, int k,
                                 const float *alpha,
                                 cnuasDevicePtr_t A, int lda,
                                 cnuasDevicePtr_t B, int ldb,
                                 const float *beta,
                                 cnuasDevicePtr_t C, int ldc);

#ifdef __cplusplus
}
#endif

#endif /* CNUASBLAS_H */
