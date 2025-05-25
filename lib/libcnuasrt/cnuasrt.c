/*
 * libcnuasrt - Cnuas Compute Runtime API implementation.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Thin wrapper over libcnuasdev. State held in a per-process global table:
 * one cnuasdev_device_t per opened device, plus a thread-local current
 * device index (matches CUDA's "set device" semantics).
 *
 * v1 limitations:
 *   - Pointers in/out of cnuasMemcpy are uint64 device offsets when
 *     they refer to device memory. We rely on caller honoring the
 *     cnuasMemcpyKind to disambiguate. When kind == DeviceToDevice,
 *     both dst and src are reinterpreted as cnuasDevicePtr_t. When
 *     kind == HostToDevice, dst is cnuasDevicePtr_t and src is host.
 *     cnuasMemcpyDefault is rejected (UVM is v2).
 *   - cnuasDeviceSynchronize is a no-op today: every memcpy is already
 *     synchronous because the kernel ioctl path is blocking.
 */
#include "cnuasrt.h"
#include "../libcnuasdev/cnuasdev.h"
#include "../compute/common/cnuas_compute_ops.h"
#include "../cnuasir/cnuasir.h"

#include <limits.h>
#include <stdint.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CNUAS_MAX_DEVICES 8

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int             g_initialized;
static int             g_device_count;
static cnuasdev_device_t    *g_devices[CNUAS_MAX_DEVICES];
static void           *g_devmap[CNUAS_MAX_DEVICES];
static size_t          g_devmap_size[CNUAS_MAX_DEVICES];

static __thread int    t_current_device;

static cnuasError_t cnuasdev_to_cnuas(cnuasdev_status_t s)
{
	switch (s) {
	case CNUASDEV_OK:              return cnuasSuccess;
	case CNUASDEV_ERR_INVAL:       return cnuasErrorInvalidValue;
	case CNUASDEV_ERR_NODEV:       return cnuasErrorNoDevice;
	case CNUASDEV_ERR_IO:          return cnuasErrorIO;
	case CNUASDEV_ERR_NOMEM:       return cnuasErrorMemoryAllocation;
	case CNUASDEV_ERR_PERM:        return cnuasErrorIO;
	case CNUASDEV_ERR_UNSUPPORTED: return cnuasErrorNotSupported;
	default:                 return cnuasErrorUnknown;
	}
}

static cnuasError_t ensure_open_locked(int device)
{
	if (device < 0 || device >= g_device_count)
		return cnuasErrorInvalidDevice;
	if (g_devices[device])
		return cnuasSuccess;
	cnuasdev_status_t s = cnuasdev_open(device, &g_devices[device]);
	return cnuasdev_to_cnuas(s);
}

cnuasError_t cnuasInit(unsigned int flags)
{
	(void)flags;
	pthread_mutex_lock(&g_lock);
	if (!g_initialized) {
		g_device_count = cnuasdev_get_device_count();
		g_initialized = 1;
	}
	pthread_mutex_unlock(&g_lock);
	if (g_device_count == 0)
		return cnuasErrorNoDevice;
	return cnuasSuccess;
}

cnuasError_t cnuasShutdown(void)
{
	pthread_mutex_lock(&g_lock);
	for (int i = 0; i < CNUAS_MAX_DEVICES; i++) {
		if (g_devmap[i]) {
			cnuasdev_munmap(g_devmap[i], g_devmap_size[i]);
			g_devmap[i] = NULL;
			g_devmap_size[i] = 0;
		}
		if (g_devices[i]) {
			cnuasdev_close(g_devices[i]);
			g_devices[i] = NULL;
		}
	}
	g_device_count = 0;
	g_initialized = 0;
	pthread_mutex_unlock(&g_lock);
	return cnuasSuccess;
}

cnuasError_t cnuasGetDeviceCount(int *count)
{
	if (!count)
		return cnuasErrorInvalidValue;
	if (!g_initialized) {
		cnuasError_t e = cnuasInit(0);
		if (e != cnuasSuccess && e != cnuasErrorNoDevice)
			return e;
	}
	*count = g_device_count;
	return cnuasSuccess;
}

cnuasError_t cnuasSetDevice(int device)
{
	if (!g_initialized) {
		cnuasError_t e = cnuasInit(0);
		if (e != cnuasSuccess)
			return e;
	}
	if (device < 0 || device >= g_device_count)
		return cnuasErrorInvalidDevice;
	pthread_mutex_lock(&g_lock);
	cnuasError_t e = ensure_open_locked(device);
	pthread_mutex_unlock(&g_lock);
	if (e != cnuasSuccess)
		return e;
	t_current_device = device;
	return cnuasSuccess;
}

cnuasError_t cnuasGetDevice(int *device)
{
	if (!device)
		return cnuasErrorInvalidValue;
	*device = t_current_device;
	return cnuasSuccess;
}

cnuasError_t cnuasGetDeviceProperties(struct cnuasDeviceProp *prop, int device)
{
	if (!prop)
		return cnuasErrorInvalidValue;
	if (!g_initialized) {
		cnuasError_t e = cnuasInit(0);
		if (e != cnuasSuccess)
			return e;
	}
	pthread_mutex_lock(&g_lock);
	cnuasError_t e = ensure_open_locked(device);
	cnuasdev_device_t *d = (e == cnuasSuccess) ? g_devices[device] : NULL;
	pthread_mutex_unlock(&g_lock);
	if (e != cnuasSuccess)
		return e;

	struct cnuasdev_device_info info = {0};
	cnuasdev_status_t s = cnuasdev_query_info(d, &info);
	if (s != CNUASDEV_OK)
		return cnuasdev_to_cnuas(s);

	memset(prop, 0, sizeof(*prop));
	snprintf(prop->name, sizeof(prop->name), "CnuasGPU %u", info.gpu_id);
	prop->gpu_id         = (int)info.gpu_id;
	prop->sm_count       = (int)info.sm_count;
	prop->lanes_per_sm   = (int)info.lanes_per_sm;
	prop->tensor_size    = (int)info.tensor_size;
	prop->totalGlobalMem = info.devmem_size;
	prop->fw_version     = info.fw_version;
	prop->revision       = info.revision;
	return cnuasSuccess;
}

static cnuasdev_device_t *current_device_locked(void)
{
	if (!g_initialized)
		return NULL;
	int idx = t_current_device;
	if (idx < 0 || idx >= g_device_count)
		return NULL;
	if (!g_devices[idx]) {
		if (ensure_open_locked(idx) != cnuasSuccess)
			return NULL;
	}
	return g_devices[idx];
}

cnuasError_t cnuasMalloc(cnuasDevicePtr_t *devPtr, size_t size)
{
	if (!devPtr || size == 0)
		return cnuasErrorInvalidValue;
	if (!g_initialized) {
		cnuasError_t e = cnuasInit(0);
		if (e != cnuasSuccess)
			return e;
	}
	pthread_mutex_lock(&g_lock);
	cnuasdev_device_t *d = current_device_locked();
	pthread_mutex_unlock(&g_lock);
	if (!d)
		return cnuasErrorInvalidDevice;
	uint64_t off = 0;
	cnuasdev_status_t s = cnuasdev_alloc(d, size, &off);
	if (s != CNUASDEV_OK)
		return cnuasdev_to_cnuas(s);
	*devPtr = (cnuasDevicePtr_t)off;
	return cnuasSuccess;
}

cnuasError_t cnuasFree(cnuasDevicePtr_t devPtr)
{
	if (!g_initialized)
		return cnuasErrorInitializationError;
	pthread_mutex_lock(&g_lock);
	cnuasdev_device_t *d = current_device_locked();
	pthread_mutex_unlock(&g_lock);
	if (!d)
		return cnuasErrorInvalidDevice;
	return cnuasdev_to_cnuas(cnuasdev_free(d, (uint64_t)devPtr));
}

cnuasError_t cnuasMemcpy(void *dst, const void *src, size_t count, cnuasMemcpyKind kind)
{
	if (count == 0)
		return cnuasErrorInvalidValue;
	/*
	 * NB: device offsets can legitimately be 0 (the first byte of
	 * device memory), so we must NOT reject NULL here. Validate
	 * only the side that holds a host pointer for the given kind.
	 */
	switch (kind) {
	case cnuasMemcpyHostToDevice:
		if (!src) return cnuasErrorInvalidValue;
		break;
	case cnuasMemcpyDeviceToHost:
		if (!dst) return cnuasErrorInvalidValue;
		break;
	case cnuasMemcpyDeviceToDevice:
		break;
	default:
		return cnuasErrorNotSupported;
	}
	if (!g_initialized) {
		cnuasError_t e = cnuasInit(0);
		if (e != cnuasSuccess)
			return e;
	}
	pthread_mutex_lock(&g_lock);
	cnuasdev_device_t *d = current_device_locked();
	pthread_mutex_unlock(&g_lock);
	if (!d)
		return cnuasErrorInvalidDevice;

	cnuasdev_status_t s;
	switch (kind) {
	case cnuasMemcpyHostToDevice:
		s = cnuasdev_memcpy(d, (uint64_t)(uintptr_t)dst,
		              (void *)src, count, CNUASDEV_MEMCPY_H2D);
		return cnuasdev_to_cnuas(s);
	case cnuasMemcpyDeviceToHost:
		s = cnuasdev_memcpy(d, (uint64_t)(uintptr_t)src,
		              dst, count, CNUASDEV_MEMCPY_D2H);
		return cnuasdev_to_cnuas(s);
	case cnuasMemcpyDeviceToDevice: {
		uint8_t *bounce = malloc(count);
		if (!bounce)
			return cnuasErrorMemoryAllocation;
		s = cnuasdev_memcpy(d, (uint64_t)(uintptr_t)src,
		              bounce, count, CNUASDEV_MEMCPY_D2H);
		if (s == CNUASDEV_OK)
			s = cnuasdev_memcpy(d, (uint64_t)(uintptr_t)dst,
			              bounce, count, CNUASDEV_MEMCPY_H2D);
		free(bounce);
		return cnuasdev_to_cnuas(s);
	}
	case cnuasMemcpyDefault:
	default:
		return cnuasErrorNotSupported;
	}
}

cnuasError_t cnuasDeviceSynchronize(void)
{
	if (!g_initialized)
		return cnuasErrorInitializationError;
	return cnuasSuccess;
}

const char *cnuasGetErrorString(cnuasError_t err)
{
	switch (err) {
	case cnuasSuccess:                  return "success";
	case cnuasErrorInvalidValue:        return "invalid value";
	case cnuasErrorMemoryAllocation:    return "memory allocation failed";
	case cnuasErrorInitializationError: return "initialization error";
	case cnuasErrorNoDevice:            return "no CnuasGPU device found";
	case cnuasErrorInvalidDevice:       return "invalid device ordinal";
	case cnuasErrorIO:                  return "I/O error";
	case cnuasErrorNotSupported:        return "operation not supported";
	default:                           return "unknown error";
	}
}


/*
 * ============================================================================
 * Compute primitives (Phase 6.1 Stage B).
 * ============================================================================
 *
 * The compute primitives below are thin shims over the compute-backend
 * vtable (see lib/compute/common/cnuas_compute_ops.h). At first use, the
 * loader in lib/compute/loader/loader.c selects a backend based on:
 *
 *   - CNUAS_COMPUTE_BACKEND env var (exact-name override), then
 *   - highest-priority backend whose probe() returns nonzero, then
 *   - scalar (always usable).
 *
 * The wrappers in this file:
 *   - validate arguments,
 *   - resolve cnuasDevicePtr_t (a byte offset into BAR1) to a host-visible
 *     float* via the cached mmap() of BAR1 (cnuasInternalMapDevice + the
 *     local resolve_dev_ptr helper), and
 *   - dispatch to the active backend's function pointer.
 *
 * Address translation is libcnuasrt's responsibility (device-side). Compute
 * backends never see cnuasDevicePtr_t - keeping them free of any device
 * coupling and identical between the chardev and host device backends.
 *
 * Memory model:
 *   - cnuasDevicePtr_t is a byte offset into BAR1.
 *   - cnuasMalloc returns offsets aligned to PAGE_SIZE (the driver pads
 *     via ALIGN(size, PAGE_SIZE)).
 *   - 64-byte alignment of the buffer start is not currently enforced
 *     here - the AVX2 backend takes the unaligned path when alignment
 *     is unknown, which on modern CPUs costs essentially nothing.
 */

cnuasError_t cnuasInternalMapDevice(int device, void **base, size_t *size)
{
	if (!base || !size)
		return cnuasErrorInvalidValue;
	if (!g_initialized) {
		cnuasError_t e = cnuasInit(0);
		if (e != cnuasSuccess)
			return e;
	}
	if (device < 0 || device >= g_device_count)
		return cnuasErrorInvalidDevice;

	pthread_mutex_lock(&g_lock);
	cnuasError_t e = ensure_open_locked(device);
	if (e != cnuasSuccess) {
		pthread_mutex_unlock(&g_lock);
		return e;
	}

	if (!g_devmap[device]) {
		struct cnuasdev_device_info info = {0};
		cnuasdev_status_t s = cnuasdev_query_info(g_devices[device], &info);
		if (s != CNUASDEV_OK) {
			pthread_mutex_unlock(&g_lock);
			return cnuasdev_to_cnuas(s);
		}
		void *p = NULL;
		s = cnuasdev_mmap(g_devices[device], 0, info.devmem_size, &p);
		if (s != CNUASDEV_OK) {
			pthread_mutex_unlock(&g_lock);
			return cnuasdev_to_cnuas(s);
		}
		g_devmap[device] = p;
		g_devmap_size[device] = info.devmem_size;
	}
	*base = g_devmap[device];
	*size = g_devmap_size[device];
	pthread_mutex_unlock(&g_lock);
	return cnuasSuccess;
}

static cnuasError_t resolve_dev_ptr(int device, cnuasDevicePtr_t off,
                                   size_t bytes, void **out)
{
	void *base = NULL;
	size_t size = 0;
	cnuasError_t e = cnuasInternalMapDevice(device, &base, &size);
	if (e != cnuasSuccess)
		return e;
	if ((uint64_t)off + bytes > size)
		return cnuasErrorInvalidValue;
	*out = (uint8_t *)base + off;
	return cnuasSuccess;
}

static cnuasError_t no_backend(void)
{
	fprintf(stderr, "cnuasrt: no compute backend available\n");
	return cnuasErrorInitializationError;
}

cnuasError_t cnuasVectorAddF32(cnuasDevicePtr_t c, cnuasDevicePtr_t a,
                             cnuasDevicePtr_t b, size_t n)
{
	if (n == 0)
		return cnuasErrorInvalidValue;

	int dev = t_current_device;
	float *pa = NULL, *pb = NULL, *pc = NULL;
	cnuasError_t e;
	if ((e = resolve_dev_ptr(dev, a, n * sizeof(float), (void **)&pa)))
		return e;
	if ((e = resolve_dev_ptr(dev, b, n * sizeof(float), (void **)&pb)))
		return e;
	if ((e = resolve_dev_ptr(dev, c, n * sizeof(float), (void **)&pc)))
		return e;

	const struct cnuas_compute_ops *backend = cnuas_compute_get();
	if (!backend || !backend->vector_add_f32)
		return no_backend();
	return backend->vector_add_f32(pc, pa, pb, n);
}

/*
 * Activations.
 *
 * Each one resolves its device pointers, checks that the selected backend
 * advertises the activation set, and forwards. y == x is permitted and is
 * the common case, so the two resolutions are allowed to return the same
 * host pointer.
 *
 * The shared body is a macro rather than a helper taking a function
 * pointer because the member being called differs per entry point, and a
 * helper would have to take an offset into the vtable, which is harder to
 * read than the repetition it saves.
 */
#define CNUAS_ACT_UNARY(fn, member)                                          \
cnuasError_t fn(cnuasDevicePtr_t y, cnuasDevicePtr_t x, size_t n)            \
{                                                                            \
	if (n == 0)                                                          \
		return cnuasErrorInvalidValue;                               \
                                                                             \
	int dev = t_current_device;                                          \
	float *px = NULL, *py = NULL;                                        \
	cnuasError_t e;                                                      \
	if ((e = resolve_dev_ptr(dev, x, n * sizeof(float), (void **)&px)))  \
		return e;                                                    \
	if ((e = resolve_dev_ptr(dev, y, n * sizeof(float), (void **)&py)))  \
		return e;                                                    \
                                                                             \
	const struct cnuas_compute_ops *backend = cnuas_compute_get();       \
	if (!backend)                                                        \
		return no_backend();                                         \
	if (!backend->member)                                                \
		return cnuasErrorNotSupported;                               \
	return backend->member(py, px, n);                                   \
}

CNUAS_ACT_UNARY(cnuasReluF32,    act_relu_f32)
CNUAS_ACT_UNARY(cnuasGeluF32,    act_gelu_f32)
CNUAS_ACT_UNARY(cnuasSiluF32,    act_silu_f32)
CNUAS_ACT_UNARY(cnuasSigmoidF32, act_sigmoid_f32)
CNUAS_ACT_UNARY(cnuasTanhF32,    act_tanh_f32)

#undef CNUAS_ACT_UNARY

cnuasError_t cnuasSoftmaxF32(cnuasDevicePtr_t y, cnuasDevicePtr_t x,
                             size_t rows, size_t cols)
{
	if (rows == 0 || cols == 0)
		return cnuasErrorInvalidValue;
	/* Reject a row count times column count that would wrap, rather than
	 * resolving a byte length smaller than the region actually read. */
	if (rows > SIZE_MAX / cols)
		return cnuasErrorInvalidValue;

	size_t n = rows * cols;
	if (n > SIZE_MAX / sizeof(float))
		return cnuasErrorInvalidValue;

	int dev = t_current_device;
	float *px = NULL, *py = NULL;
	cnuasError_t e;
	if ((e = resolve_dev_ptr(dev, x, n * sizeof(float), (void **)&px)))
		return e;
	if ((e = resolve_dev_ptr(dev, y, n * sizeof(float), (void **)&py)))
		return e;

	const struct cnuas_compute_ops *backend = cnuas_compute_get();
	if (!backend)
		return no_backend();
	if (!backend->act_softmax_f32)
		return cnuasErrorNotSupported;
	return backend->act_softmax_f32(py, px, rows, cols);
}

cnuasError_t cnuasVectorScaleF32(cnuasDevicePtr_t y, cnuasDevicePtr_t x,
                               float alpha, size_t n)
{
	if (n == 0)
		return cnuasErrorInvalidValue;

	int dev = t_current_device;
	float *px = NULL, *py = NULL;
	cnuasError_t e;
	if ((e = resolve_dev_ptr(dev, x, n * sizeof(float), (void **)&px)))
		return e;
	if ((e = resolve_dev_ptr(dev, y, n * sizeof(float), (void **)&py)))
		return e;

	const struct cnuas_compute_ops *backend = cnuas_compute_get();
	if (!backend || !backend->vector_scale_f32)
		return no_backend();
	return backend->vector_scale_f32(py, px, alpha, n);
}

cnuasError_t cnuasVectorDotF32(cnuasDevicePtr_t a, cnuasDevicePtr_t b, size_t n,
                             float *out)
{
	if (n == 0 || !out)
		return cnuasErrorInvalidValue;

	int dev = t_current_device;
	float *pa = NULL, *pb = NULL;
	cnuasError_t e;
	if ((e = resolve_dev_ptr(dev, a, n * sizeof(float), (void **)&pa)))
		return e;
	if ((e = resolve_dev_ptr(dev, b, n * sizeof(float), (void **)&pb)))
		return e;

	const struct cnuas_compute_ops *backend = cnuas_compute_get();
	if (!backend || !backend->vector_dot_f32)
		return no_backend();
	return backend->vector_dot_f32(pa, pb, n, out);
}

cnuasError_t cnuasSgemm(cnuasDevicePtr_t cptr, cnuasDevicePtr_t aptr,
                      cnuasDevicePtr_t bptr, size_t M, size_t N, size_t K,
                      float alpha, float beta)
{
	if (M == 0 || N == 0 || K == 0)
		return cnuasErrorInvalidValue;
	if (M > (size_t)INT_MAX || N > (size_t)INT_MAX || K > (size_t)INT_MAX)
		return cnuasErrorInvalidValue;

	int dev = t_current_device;
	float *A = NULL, *B = NULL, *C = NULL;
	cnuasError_t e;
	if ((e = resolve_dev_ptr(dev, aptr, M * K * sizeof(float),
	                         (void **)&A)))
		return e;
	if ((e = resolve_dev_ptr(dev, bptr, K * N * sizeof(float),
	                         (void **)&B)))
		return e;
	if ((e = resolve_dev_ptr(dev, cptr, M * N * sizeof(float),
	                         (void **)&C)))
		return e;

	const struct cnuas_compute_ops *backend = cnuas_compute_get();
	if (!backend || !backend->sgemm)
		return no_backend();

	int mi = (int)M, ni = (int)N, ki = (int)K;
	return backend->sgemm(mi, ni, ki, alpha, A, ki, B, ni, beta, C, ni);
}

cnuasError_t cnuasSgemmNT(cnuasDevicePtr_t cptr, cnuasDevicePtr_t aptr,
                        cnuasDevicePtr_t bptr, size_t M, size_t N, size_t K,
                        float alpha, float beta)
{
	if (M == 0 || N == 0 || K == 0)
		return cnuasErrorInvalidValue;
	if (M > (size_t)INT_MAX || N > (size_t)INT_MAX || K > (size_t)INT_MAX)
		return cnuasErrorInvalidValue;

	int dev = t_current_device;
	float *A = NULL, *B = NULL, *C = NULL;
	cnuasError_t e;
	if ((e = resolve_dev_ptr(dev, aptr, M * K * sizeof(float),
	                         (void **)&A)))
		return e;
	/* B is N x K here, not K x N; same element count, but the bound
	 * is written this way round so it still reads as rows times ld. */
	if ((e = resolve_dev_ptr(dev, bptr, N * K * sizeof(float),
	                         (void **)&B)))
		return e;
	if ((e = resolve_dev_ptr(dev, cptr, M * N * sizeof(float),
	                         (void **)&C)))
		return e;

	const struct cnuas_compute_ops *backend = cnuas_compute_get();
	if (!backend)
		return no_backend();
	/* A backend built against ABI 0.2 zero-fills this slot, so the
	 * pointer test is the load-bearing one; the capability bit is
	 * checked too so that a backend cannot advertise the operation
	 * without providing it. */
	if (!backend->sgemm_nt ||
	    !(backend->caps & CNUAS_CCAP_GEMM_NT_F32))
		return cnuasErrorNotSupported;

	int mi = (int)M, ni = (int)N, ki = (int)K;
	return backend->sgemm_nt(mi, ni, ki, alpha, A, ki, B, ki, beta, C, ni);
}


/* ------------------------------------------------------------------------
 * Kernel modules (Phase 6.4c)
 * ------------------------------------------------------------------------ */

/*
 * A module owns a private copy of the object. The caller's buffer is not
 * retained: a kernel that outlives the memory it was loaded from is a
 * use after free that only shows up under load, and copying a few
 * hundred bytes once is not a cost worth arguing about.
 */
struct cnuasModule {
	uint8_t              *image;
	size_t                bytes;
	struct cnuasir_header hdr;
};

cnuasError_t cnuasModuleLoad(cnuasModule_t *module, const void *image,
                             size_t bytes)
{
	if (!module || !image || bytes == 0)
		return cnuasErrorInvalidValue;
	*module = NULL;

	struct cnuasir_header hdr;
	if (cnuasir_parse(image, bytes, &hdr) != CNUASIR_OK)
		return cnuasErrorInvalidValue;

	struct cnuasModule *m = calloc(1, sizeof(*m));
	if (!m)
		return cnuasErrorMemoryAllocation;

	m->image = malloc(bytes);
	if (!m->image) {
		free(m);
		return cnuasErrorMemoryAllocation;
	}
	memcpy(m->image, image, bytes);
	m->bytes = bytes;
	m->hdr = hdr;

	*module = m;
	return cnuasSuccess;
}

cnuasError_t cnuasModuleUnload(cnuasModule_t module)
{
	if (!module)
		return cnuasErrorInvalidValue;
	free(module->image);
	free(module);
	return cnuasSuccess;
}

cnuasError_t cnuasLaunchKernel(cnuasModule_t module,
                               const struct cnuasKernelArg *args,
                               size_t n_args)
{
	if (!module)
		return cnuasErrorInvalidValue;
	if (n_args && !args)
		return cnuasErrorInvalidValue;
	if (n_args > CNUASIR_MAX_ARGS)
		return cnuasErrorInvalidValue;
	if (module->hdr.arg_count != n_args)
		return cnuasErrorInvalidValue;

	const struct cnuas_compute_ops *backend = cnuas_compute_get();
	if (!backend)
		return no_backend();
	if (!backend->execute_cnuasir)
		return cnuasErrorNotSupported;

	int dev = t_current_device;
	void *slots[CNUASIR_MAX_ARGS];

	for (size_t i = 0; i < n_args; i++) {
		switch (args[i].kind) {
		case cnuasArgDevicePtr: {
			void *host = NULL;
			cnuasError_t e = resolve_dev_ptr(dev,
			                                 args[i].u.device.ptr,
			                                 args[i].u.device.bytes,
			                                 &host);
			/* The extent is checked here and nowhere else. The
			 * interpreter deliberately does not bounds check the
			 * addresses a kernel computes, so this translation is
			 * the only thing standing between a wrong length and
			 * a write outside the device mapping. */
			if (e != cnuasSuccess)
				return e;
			slots[i] = host;
			break;
		}
		case cnuasArgScalar:
			slots[i] = (void *)(uintptr_t)args[i].u.scalar;
			break;
		default:
			return cnuasErrorInvalidValue;
		}
	}

	return backend->execute_cnuasir(module->image, module->bytes,
	                                slots, n_args);
}
