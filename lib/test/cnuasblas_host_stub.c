/*
 * Host stub of the libcnuasrt surface that libcnuasblas calls.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * CnuasBLAS v0.1 contributes no kernels. All it does is validate
 * arguments and change the calling convention from column major to the
 * row major that cnuasSgemm expects. That logic is exactly what can be
 * wrong, and it is entirely independent of where the memory lives.
 *
 * The real cnuasblas_smoke needs /dev/cnuasgpuN and therefore only runs
 * inside a guest, which means the conversion would go unverified on
 * every ordinary build. This stub supplies the eight runtime entry
 * points CnuasBLAS uses, backed by host malloc and by the same compute
 * backend the real runtime dispatches to, so the identical test runs
 * anywhere.
 *
 * A device pointer is just the host address here. That is legitimate
 * for this purpose: CnuasBLAS never interprets the value, it only
 * passes it back down.
 *
 * This stub is for tests. It is not a device backend and nothing but
 * the test links it.
 */
#include "cnuasrt.h"
#include "cnuas_compute_ops.h"

#include <stdlib.h>
#include <string.h>

static int g_device = -1;

static const struct cnuas_compute_ops *backend(void)
{
	return cnuas_compute_get();
}

static float *host(cnuasDevicePtr_t p)
{
	return (float *)(uintptr_t)p;
}

cnuasError_t cnuasInit(unsigned int flags)
{
	(void)flags;
	if (!backend())
		return cnuasErrorNoDevice;
	g_device = 0;
	return cnuasSuccess;
}

cnuasError_t cnuasShutdown(void)
{
	g_device = -1;
	return cnuasSuccess;
}

cnuasError_t cnuasGetDeviceCount(int *count)
{
	if (!count)
		return cnuasErrorInvalidValue;
	*count = 1;
	return cnuasSuccess;
}

cnuasError_t cnuasSetDevice(int device)
{
	if (device != 0)
		return cnuasErrorInvalidDevice;
	g_device = 0;
	return cnuasSuccess;
}

cnuasError_t cnuasGetDevice(int *device)
{
	if (!device)
		return cnuasErrorInvalidValue;
	if (g_device < 0)
		return cnuasErrorInitializationError;
	*device = g_device;
	return cnuasSuccess;
}

cnuasError_t cnuasMalloc(cnuasDevicePtr_t *devPtr, size_t size)
{
	void *p;

	if (!devPtr || size == 0)
		return cnuasErrorInvalidValue;
	/* Match the alignment the real allocator gives, so the aligned
	 * paths in the AVX backends are the ones actually exercised. */
	if (posix_memalign(&p, 64, size) != 0)
		return cnuasErrorMemoryAllocation;
	*devPtr = (cnuasDevicePtr_t)(uintptr_t)p;
	return cnuasSuccess;
}

cnuasError_t cnuasFree(cnuasDevicePtr_t devPtr)
{
	free(host(devPtr));
	return cnuasSuccess;
}

cnuasError_t cnuasMemcpy(void *dst, const void *src, size_t count,
                         cnuasMemcpyKind kind)
{
	if (!dst || !src)
		return cnuasErrorInvalidValue;
	switch (kind) {
	case cnuasMemcpyHostToDevice:
	case cnuasMemcpyDeviceToHost:
	case cnuasMemcpyDeviceToDevice:
		memcpy(dst, src, count);
		return cnuasSuccess;
	default:
		return cnuasErrorNotSupported;
	}
}

cnuasError_t cnuasDeviceSynchronize(void)
{
	return cnuasSuccess;
}

cnuasError_t cnuasVectorAddF32(cnuasDevicePtr_t c, cnuasDevicePtr_t a,
                               cnuasDevicePtr_t b, size_t n)
{
	const struct cnuas_compute_ops *ops = backend();

	if (n == 0)
		return cnuasErrorInvalidValue;
	if (!ops || !ops->vector_add_f32)
		return cnuasErrorNotSupported;
	return ops->vector_add_f32(host(c), host(a), host(b), n);
}

cnuasError_t cnuasVectorScaleF32(cnuasDevicePtr_t y, cnuasDevicePtr_t x,
                                 float alpha, size_t n)
{
	const struct cnuas_compute_ops *ops = backend();

	if (n == 0)
		return cnuasErrorInvalidValue;
	if (!ops || !ops->vector_scale_f32)
		return cnuasErrorNotSupported;
	return ops->vector_scale_f32(host(y), host(x), alpha, n);
}

cnuasError_t cnuasVectorDotF32(cnuasDevicePtr_t a, cnuasDevicePtr_t b,
                               size_t n, float *out)
{
	const struct cnuas_compute_ops *ops = backend();

	if (n == 0 || !out)
		return cnuasErrorInvalidValue;
	if (!ops || !ops->vector_dot_f32)
		return cnuasErrorNotSupported;
	return ops->vector_dot_f32(host(a), host(b), n, out);
}

/*
 * Row major, packed, matching libcnuasrt: A is M by K, B is K by N and
 * C is M by N, so the leading dimensions are K, N and N. CnuasBLAS
 * relies on exactly that, which is why it refuses padded leading
 * dimensions, so the stub must not quietly be more permissive.
 */
cnuasError_t cnuasSgemm(cnuasDevicePtr_t c, cnuasDevicePtr_t a,
                        cnuasDevicePtr_t b,
                        size_t M, size_t N, size_t K,
                        float alpha, float beta)
{
	const struct cnuas_compute_ops *ops = backend();

	if (M == 0 || N == 0 || K == 0)
		return cnuasErrorInvalidValue;
	if (!ops || !ops->sgemm)
		return cnuasErrorNotSupported;
	return ops->sgemm((int)M, (int)N, (int)K, alpha,
	                  host(a), (int)K,
	                  host(b), (int)N,
	                  beta,
	                  host(c), (int)N);
}

cnuasError_t cnuasSgemmNT(cnuasDevicePtr_t c, cnuasDevicePtr_t a,
                          cnuasDevicePtr_t b,
                          size_t M, size_t N, size_t K,
                          float alpha, float beta)
{
	const struct cnuas_compute_ops *ops = backend();

	if (M == 0 || N == 0 || K == 0)
		return cnuasErrorInvalidValue;
	if (!ops || !ops->sgemm_nt ||
	    !(ops->caps & CNUAS_CCAP_GEMM_NT_F32))
		return cnuasErrorNotSupported;
	/* B is N by K, so its leading dimension is K, not N. */
	return ops->sgemm_nt((int)M, (int)N, (int)K, alpha,
	                     host(a), (int)K,
	                     host(b), (int)K,
	                     beta,
	                     host(c), (int)N);
}

const char *cnuasGetErrorString(cnuasError_t err)
{
	switch (err) {
	case cnuasSuccess:                    return "success";
	case cnuasErrorInvalidValue:          return "invalid value";
	case cnuasErrorMemoryAllocation:      return "memory allocation failed";
	case cnuasErrorInitializationError:   return "initialization error";
	case cnuasErrorNoDevice:              return "no compute backend available";
	case cnuasErrorInvalidDevice:         return "invalid device";
	case cnuasErrorIO:                    return "io error";
	case cnuasErrorNotSupported:          return "not supported";
	default:                              return "unknown error";
	}
}
