/*
 * libcnuasblas v0.1 implementation.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Every routine here is an adapter. The arithmetic is done by the
 * primitives in libcnuasrt; what this file contributes is argument
 * validation and the column major to row major change of convention.
 *
 * That change is the only subtle part, so state it once. A column major
 * matrix X of p rows and q columns with leading dimension p occupies
 * exactly the bytes of a row major matrix of q rows and p columns with
 * leading dimension p, and that matrix is X transposed. No data moves.
 * So a column major
 *
 *     C = alpha * A * B + beta * C
 *
 * is the same bytes as the row major
 *
 *     C' = alpha * B' * A' + beta * C'
 *
 * where ' is transpose. cnuasSgemm is row major, so it is called with
 * the operands swapped and the shapes exchanged. This is why the
 * leading dimensions must be packed: cnuasSgemm derives its strides
 * from the shapes, so a leading dimension larger than the extent would
 * be silently ignored, and returning NOT_SUPPORTED is the only honest
 * answer available until a strided kernel exists.
 */
#include "cnuasblas.h"

#include <math.h>
#include <stdlib.h>

struct cnuasblasContext {
	int device;
};

static cnuasblasStatus_t from_rt(cnuasError_t e)
{
	switch (e) {
	case cnuasSuccess:                  return CNUASBLAS_STATUS_SUCCESS;
	case cnuasErrorInvalidValue:        return CNUASBLAS_STATUS_INVALID_VALUE;
	case cnuasErrorMemoryAllocation:    return CNUASBLAS_STATUS_ALLOC_FAILED;
	case cnuasErrorInitializationError: return CNUASBLAS_STATUS_NOT_INITIALIZED;
	case cnuasErrorNoDevice:            return CNUASBLAS_STATUS_NOT_INITIALIZED;
	case cnuasErrorInvalidDevice:       return CNUASBLAS_STATUS_ARCH_MISMATCH;
	case cnuasErrorIO:                  return CNUASBLAS_STATUS_MAPPING_ERROR;
	case cnuasErrorNotSupported:        return CNUASBLAS_STATUS_NOT_SUPPORTED;
	default:                            return CNUASBLAS_STATUS_INTERNAL_ERROR;
	}
}

/*
 * The device pointers handed to these routines are resolved against
 * whichever device is current, so a handle created against one device
 * and used while another is current would read the wrong memory. Catch
 * it rather than compute nonsense.
 */
static cnuasblasStatus_t check_handle(cnuasblasHandle_t h)
{
	int dev = -1;
	cnuasError_t e;

	if (!h)
		return CNUASBLAS_STATUS_NOT_INITIALIZED;
	if ((e = cnuasGetDevice(&dev)) != cnuasSuccess)
		return from_rt(e);
	if (dev != h->device)
		return CNUASBLAS_STATUS_ARCH_MISMATCH;
	return CNUASBLAS_STATUS_SUCCESS;
}

static int op_is_transpose(cnuasblasOperation_t op)
{
	return op == CNUASBLAS_OP_T || op == CNUASBLAS_OP_C;
}

static int op_is_valid(cnuasblasOperation_t op)
{
	return op == CNUASBLAS_OP_N || op == CNUASBLAS_OP_T ||
	       op == CNUASBLAS_OP_C;
}

cnuasblasStatus_t cnuasblasCreate(cnuasblasHandle_t *handle)
{
	struct cnuasblasContext *ctx;
	cnuasError_t e;
	int dev = -1;

	if (!handle)
		return CNUASBLAS_STATUS_INVALID_VALUE;
	*handle = NULL;

	/* Fails if the runtime was never initialised, which is the error
	 * the caller wants to see here rather than later. */
	if ((e = cnuasGetDevice(&dev)) != cnuasSuccess)
		return from_rt(e);

	ctx = calloc(1, sizeof(*ctx));
	if (!ctx)
		return CNUASBLAS_STATUS_ALLOC_FAILED;
	ctx->device = dev;
	*handle = ctx;
	return CNUASBLAS_STATUS_SUCCESS;
}

cnuasblasStatus_t cnuasblasDestroy(cnuasblasHandle_t handle)
{
	if (!handle)
		return CNUASBLAS_STATUS_NOT_INITIALIZED;
	free(handle);
	return CNUASBLAS_STATUS_SUCCESS;
}

cnuasblasStatus_t cnuasblasGetVersion(cnuasblasHandle_t handle, int *version)
{
	if (!handle)
		return CNUASBLAS_STATUS_NOT_INITIALIZED;
	if (!version)
		return CNUASBLAS_STATUS_INVALID_VALUE;
	*version = CNUASBLAS_VERSION_MAJOR * 10000 +
	           CNUASBLAS_VERSION_MINOR * 100 +
	           CNUASBLAS_VERSION_PATCH;
	return CNUASBLAS_STATUS_SUCCESS;
}

const char *cnuasblasGetStatusString(cnuasblasStatus_t status)
{
	switch (status) {
	case CNUASBLAS_STATUS_SUCCESS:          return "success";
	case CNUASBLAS_STATUS_NOT_INITIALIZED:  return "library not initialised";
	case CNUASBLAS_STATUS_ALLOC_FAILED:     return "allocation failed";
	case CNUASBLAS_STATUS_INVALID_VALUE:    return "invalid value";
	case CNUASBLAS_STATUS_ARCH_MISMATCH:    return "device mismatch";
	case CNUASBLAS_STATUS_MAPPING_ERROR:    return "device memory mapping error";
	case CNUASBLAS_STATUS_EXECUTION_FAILED: return "execution failed";
	case CNUASBLAS_STATUS_INTERNAL_ERROR:   return "internal error";
	case CNUASBLAS_STATUS_NOT_SUPPORTED:    return "not supported in this version";
	default:                                return "unknown status";
	}
}

cnuasblasStatus_t cnuasblasSscal(cnuasblasHandle_t handle, int n,
                                 const float *alpha,
                                 cnuasDevicePtr_t x, int incx)
{
	cnuasblasStatus_t s = check_handle(handle);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		return s;
	if (!alpha || n < 0)
		return CNUASBLAS_STATUS_INVALID_VALUE;
	if (n == 0)
		return CNUASBLAS_STATUS_SUCCESS;	/* BLAS quick return */
	if (incx != 1)
		return CNUASBLAS_STATUS_NOT_SUPPORTED;

	/* Scaling in place is safe: the element wise kernels read and
	 * write the same index, so exact aliasing is well defined. */
	return from_rt(cnuasVectorScaleF32(x, x, *alpha, (size_t)n));
}

cnuasblasStatus_t cnuasblasSaxpy(cnuasblasHandle_t handle, int n,
                                 const float *alpha,
                                 cnuasDevicePtr_t x, int incx,
                                 cnuasDevicePtr_t y, int incy)
{
	cnuasblasStatus_t s = check_handle(handle);
	cnuasDevicePtr_t tmp = 0;
	cnuasError_t e;

	if (s != CNUASBLAS_STATUS_SUCCESS)
		return s;
	if (!alpha || n < 0)
		return CNUASBLAS_STATUS_INVALID_VALUE;
	if (n == 0)
		return CNUASBLAS_STATUS_SUCCESS;
	if (incx != 1 || incy != 1)
		return CNUASBLAS_STATUS_NOT_SUPPORTED;

	if (*alpha == 1.0f)
		return from_rt(cnuasVectorAddF32(y, x, y, (size_t)n));

	/* There is no fused multiply add over two vectors, so scale into
	 * scratch and add. The allocation is per call and goes away with
	 * the first real axpy kernel. */
	e = cnuasMalloc(&tmp, (size_t)n * sizeof(float));
	if (e != cnuasSuccess)
		return from_rt(e);

	e = cnuasVectorScaleF32(tmp, x, *alpha, (size_t)n);
	if (e == cnuasSuccess)
		e = cnuasVectorAddF32(y, tmp, y, (size_t)n);

	cnuasFree(tmp);
	return from_rt(e);
}

cnuasblasStatus_t cnuasblasSdot(cnuasblasHandle_t handle, int n,
                                cnuasDevicePtr_t x, int incx,
                                cnuasDevicePtr_t y, int incy,
                                float *result)
{
	cnuasblasStatus_t s = check_handle(handle);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		return s;
	if (!result || n < 0)
		return CNUASBLAS_STATUS_INVALID_VALUE;
	if (n == 0) {
		*result = 0.0f;
		return CNUASBLAS_STATUS_SUCCESS;
	}
	if (incx != 1 || incy != 1)
		return CNUASBLAS_STATUS_NOT_SUPPORTED;

	return from_rt(cnuasVectorDotF32(x, y, (size_t)n, result));
}

cnuasblasStatus_t cnuasblasSnrm2(cnuasblasHandle_t handle, int n,
                                 cnuasDevicePtr_t x, int incx,
                                 float *result)
{
	cnuasblasStatus_t s;
	float dot = 0.0f;

	s = cnuasblasSdot(handle, n, x, incx, x, incx, &dot);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		return s;
	if (!result)
		return CNUASBLAS_STATUS_INVALID_VALUE;

	/* dot(x,x) cannot be negative in exact arithmetic and the
	 * accumulator is wider than the inputs, so no clamp is needed. */
	*result = sqrtf(dot);
	return CNUASBLAS_STATUS_SUCCESS;
}

cnuasblasStatus_t cnuasblasSgemv(cnuasblasHandle_t handle,
                                 cnuasblasOperation_t trans,
                                 int m, int n,
                                 const float *alpha,
                                 cnuasDevicePtr_t A, int lda,
                                 cnuasDevicePtr_t x, int incx,
                                 const float *beta,
                                 cnuasDevicePtr_t y, int incy)
{
	cnuasblasStatus_t s = check_handle(handle);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		return s;
	if (!alpha || !beta || m < 0 || n < 0)
		return CNUASBLAS_STATUS_INVALID_VALUE;
	if (!op_is_valid(trans))
		return CNUASBLAS_STATUS_INVALID_VALUE;
	if (m == 0 || n == 0)
		return CNUASBLAS_STATUS_SUCCESS;
	if (op_is_transpose(trans))
		return CNUASBLAS_STATUS_NOT_SUPPORTED;
	if (incx != 1 || incy != 1 || lda != m)
		return CNUASBLAS_STATUS_NOT_SUPPORTED;

	/* y is m by 1 column major, so y transposed is 1 by m row major:
	 *   y' = alpha * x' (1 by n) * A' (n by m) + beta * y'
	 */
	return from_rt(cnuasSgemm(y, x, A,
	                          1, (size_t)m, (size_t)n,
	                          *alpha, *beta));
}

cnuasblasStatus_t cnuasblasSgemm(cnuasblasHandle_t handle,
                                 cnuasblasOperation_t transa,
                                 cnuasblasOperation_t transb,
                                 int m, int n, int k,
                                 const float *alpha,
                                 cnuasDevicePtr_t A, int lda,
                                 cnuasDevicePtr_t B, int ldb,
                                 const float *beta,
                                 cnuasDevicePtr_t C, int ldc)
{
	cnuasblasStatus_t s = check_handle(handle);
	if (s != CNUASBLAS_STATUS_SUCCESS)
		return s;
	if (!alpha || !beta || m < 0 || n < 0 || k < 0)
		return CNUASBLAS_STATUS_INVALID_VALUE;
	if (!op_is_valid(transa) || !op_is_valid(transb))
		return CNUASBLAS_STATUS_INVALID_VALUE;
	if (m == 0 || n == 0 || k == 0)
		return CNUASBLAS_STATUS_SUCCESS;
	if (op_is_transpose(transb))
		return CNUASBLAS_STATUS_NOT_SUPPORTED;
	if (ldc != m)
		return CNUASBLAS_STATUS_NOT_SUPPORTED;

	if (op_is_transpose(transa)) {
		/*
		 * A is k by m here, so its leading dimension is k, and the
		 * row-major reading of the same bytes is an m by k matrix
		 * whose row i is column i of A. Call that A_r; likewise the
		 * row-major reading of B (k by n, ldb = k) is an n by k
		 * matrix B_r. Then
		 *
		 *   C[i + j*m] = sum_p A[p + i*k] * B[p + j*k]
		 *              = sum_p A_r[i][p] * B_r[j][p]
		 *
		 * and the row-major reading of C (m by n, ldc = m) is the
		 * n by m matrix C_r with C_r[j][i] = C[i + j*m], so
		 *
		 *   C_r = B_r * A_r'
		 *
		 * which is cnuasSgemmNT with the operands swapped, exactly
		 * as the non-transposed path swaps them for cnuasSgemm. No
		 * data is moved: the transpose is absorbed into how the
		 * kernel packs its operand.
		 */
		if (lda != k || ldb != k)
			return CNUASBLAS_STATUS_NOT_SUPPORTED;
		return from_rt(cnuasSgemmNT(C, B, A,
		                            (size_t)n, (size_t)m, (size_t)k,
		                            *alpha, *beta));
	}

	if (lda != m || ldb != k)
		return CNUASBLAS_STATUS_NOT_SUPPORTED;

	/* C' (n by m) = alpha * B' (n by k) * A' (k by m) + beta * C' */
	return from_rt(cnuasSgemm(C, B, A,
	                          (size_t)n, (size_t)m, (size_t)k,
	                          *alpha, *beta));
}
