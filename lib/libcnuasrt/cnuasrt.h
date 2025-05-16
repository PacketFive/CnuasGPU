/*
 * libcnuasrt - Cnuas Compute Runtime API.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Naming mirrors the CUDA Runtime API (cudart) but with the "cnuas"
 * prefix and Cnuas semantics. Pointers are opaque uint64 device
 * offsets in v1; future versions may switch to typed handles when UVM
 * is added.
 *
 * Surface in v1:
 *   cnuasInit / cnuasShutdown
 *   cnuasGetDeviceCount / cnuasSetDevice / cnuasGetDevice
 *   cnuasGetDeviceProperties
 *   cnuasMalloc / cnuasFree
 *   cnuasMemcpy
 *   cnuasDeviceSynchronize
 *   cnuasGetErrorString
 */
#ifndef CNUASRT_H
#define CNUASRT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CNUASRT_VERSION_MAJOR 0
#define CNUASRT_VERSION_MINOR 1
#define CNUASRT_VERSION_PATCH 0

typedef enum {
	cnuasSuccess                =  0,
	cnuasErrorInvalidValue      =  1,
	cnuasErrorMemoryAllocation  =  2,
	cnuasErrorInitializationError = 3,
	cnuasErrorNoDevice          =  4,
	cnuasErrorInvalidDevice     =  5,
	cnuasErrorIO                =  6,
	cnuasErrorNotSupported      =  7,
	cnuasErrorUnknown           =  99,
} cnuasError_t;

typedef enum {
	cnuasMemcpyHostToDevice    = 0,
	cnuasMemcpyDeviceToHost    = 1,
	cnuasMemcpyDeviceToDevice  = 2,
	cnuasMemcpyDefault         = 3,
} cnuasMemcpyKind;

typedef uint64_t cnuasDevicePtr_t;

struct cnuasDeviceProp {
	char     name[64];
	int      gpu_id;
	int      sm_count;
	int      lanes_per_sm;
	int      tensor_size;
	uint64_t totalGlobalMem;
	uint32_t fw_version;
	uint32_t revision;
};

cnuasError_t  cnuasInit(unsigned int flags);
cnuasError_t  cnuasShutdown(void);

/*
 * Internal helpers - not part of the public ABI. Used by compute
 * primitives that need raw access to mapped device memory.
 */
cnuasError_t  cnuasInternalMapDevice(int device, void **base, size_t *size);

cnuasError_t  cnuasGetDeviceCount(int *count);
cnuasError_t  cnuasSetDevice(int device);
cnuasError_t  cnuasGetDevice(int *device);
cnuasError_t  cnuasGetDeviceProperties(struct cnuasDeviceProp *prop, int device);

cnuasError_t  cnuasMalloc(cnuasDevicePtr_t *devPtr, size_t size);
cnuasError_t  cnuasFree(cnuasDevicePtr_t devPtr);

cnuasError_t  cnuasMemcpy(void *dst,
                        const void *src,
                        size_t count,
                        cnuasMemcpyKind kind);

cnuasError_t  cnuasDeviceSynchronize(void);

/*
 * Compute primitives (v1). All operate on device-resident buffers
 * addressed by cnuasDevicePtr_t. The implementation maps device
 * memory via mmap() of BAR1 and runs SIMD on the host CPU - this
 * is the SIMD emulation back-end described in the CnuasGPU design
 * doc §6 and will be replaced by CnuasIR JIT in a later phase.
 */

cnuasError_t  cnuasVectorAddF32(cnuasDevicePtr_t c,
                              cnuasDevicePtr_t a,
                              cnuasDevicePtr_t b,
                              size_t n);

cnuasError_t  cnuasVectorScaleF32(cnuasDevicePtr_t y,
                                cnuasDevicePtr_t x,
                                float alpha,
                                size_t n);

cnuasError_t  cnuasVectorDotF32(cnuasDevicePtr_t a,
                              cnuasDevicePtr_t b,
                              size_t n,
                              float *out);

/*
 * Single-precision GEMM: C = alpha * A * B + beta * C.
 *
 * All matrices are row-major (i.e. element (i,j) at offset i*ld + j).
 * Buffers live in device memory. Shapes:
 *   A: M x K  (lda = K)
 *   B: K x N  (ldb = N)
 *   C: M x N  (ldc = N)
 *
 * Single-batched, no transpose flags in v1. Backend: cache-blocked
 * tiles with AVX2 + FMA microkernel, OpenMP-parallel over the M-block
 * loop.
 */
cnuasError_t  cnuasSgemm(cnuasDevicePtr_t c,
                       cnuasDevicePtr_t a,
                       cnuasDevicePtr_t b,
                       size_t M, size_t N, size_t K,
                       float alpha, float beta);

/*
 * Kernel modules (Phase 6.4c).
 *
 * A module is a CnuasIR object, validated once at load and then launched
 * as often as the caller likes. Loading and launching are separate for
 * the same reason they are separate in every other accelerator runtime:
 * validation and any future translation are expensive, launching is not,
 * and a caller in a loop should pay the first cost once.
 *
 * The image is copied at load, so the caller may free or reuse its
 * buffer immediately.
 */
typedef struct cnuasModule *cnuasModule_t;

/*
 * How one argument reaches the kernel. Every argument occupies one
 * 64-bit register, but a device pointer has to be translated from the
 * device address space into the host mapping first, and its extent must
 * be known for that translation to be checked.
 *
 * There is no floating point argument kind. The CnuasIR v0.1 subset has
 * no move between the integer and floating point register files, so a
 * kernel cannot get a float out of an argument register; it has to load
 * one from memory. Passing a float means putting it in a device buffer
 * and passing that buffer, which is what the shipped kernels do with
 * alpha and beta.
 */
typedef enum {
	cnuasArgDevicePtr = 0,  /* translated and bounds checked */
	cnuasArgScalar    = 1,  /* passed through unchanged */
} cnuasKernelArgKind;

struct cnuasKernelArg {
	cnuasKernelArgKind kind;
	union {
		struct {
			cnuasDevicePtr_t ptr;
			size_t           bytes;  /* extent the kernel may touch */
		} device;
		uint64_t scalar;
	} u;
};

cnuasError_t  cnuasModuleLoad(cnuasModule_t *module,
                              const void *image,
                              size_t bytes);

cnuasError_t  cnuasModuleUnload(cnuasModule_t module);

/*
 * Run a loaded module on the current device's compute backend.
 *
 * n_args must equal the argument count the module's header declares; a
 * mismatch is refused rather than padded, because the two sides
 * disagreeing about a signature is how a kernel ends up writing outside
 * the buffer it was given.
 *
 * Fails with cnuasErrorNotSupported when the active compute backend
 * cannot execute CnuasIR. Only the interpreting backend can today, and
 * it is selected with CNUAS_COMPUTE_BACKEND=cnuasir.
 */
cnuasError_t  cnuasLaunchKernel(cnuasModule_t module,
                                const struct cnuasKernelArg *args,
                                size_t n_args);

const char  *cnuasGetErrorString(cnuasError_t err);

#ifdef __cplusplus
}
#endif

#endif
