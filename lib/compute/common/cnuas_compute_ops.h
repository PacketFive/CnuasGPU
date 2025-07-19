/*
 * Cnuas compute-backend ABI.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * See docs/CnuasGPU_Compute_Backends.md (Phase 6.0a) for the design.
 *
 * A "compute backend" implements the Cnuas linear-algebra primitives on
 * one specific machine: scalar fallback, x86 AVX2, x86 AVX-512, ARM Neon,
 * ARM SVE, RISC-V Vector, FPGA offload, or the CnuasIR interpreter.
 *
 * The split is orthogonal to the device backend (see CnuasGPU_Device_Backends.md).
 * Compute backends operate purely on host virtual addresses: by the time
 * dispatch reaches them, the device backend has already mmap()'d device
 * memory into the caller's address space.
 *
 * Phase 6.1c: each backend is a standalone libcnuasrt-${name}.so that
 * exports its vtable as `cnuas_compute_backend`, and the loader dlopen()s
 * whichever ones are present at first use. Backends built into a caller
 * that linked libcnuas_compute.a are still honoured, but only as a
 * fallback when no shared object can be found.
 */
#ifndef CNUAS_COMPUTE_OPS_H
#define CNUAS_COMPUTE_OPS_H

#include "../../libcnuasrt/cnuasrt.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ----- ABI version ------------------------------------------------------- */

#define CNUAS_COMPUTE_ABI_MAJOR  0
#define CNUAS_COMPUTE_ABI_MINOR  3

/* ----- Capability bitmap ------------------------------------------------- */

typedef uint64_t cnuas_compute_caps_t;

/* Functional capabilities. */
#define CNUAS_CCAP_VEC_F32         (1ull <<  0)
#define CNUAS_CCAP_GEMM_F32        (1ull <<  1)
#define CNUAS_CCAP_GEMM_F16        (1ull <<  2)
#define CNUAS_CCAP_GEMM_BF16       (1ull <<  3)
#define CNUAS_CCAP_CONV2D_F32      (1ull <<  4)
#define CNUAS_CCAP_FFT_C32         (1ull <<  5)
#define CNUAS_CCAP_TENSOR_CORE     (1ull <<  6)
#define CNUAS_CCAP_CNUASIR_EXEC       (1ull <<  7)
#define CNUAS_CCAP_REDUCE          (1ull <<  8)
#define CNUAS_CCAP_ACTIVATION_F32  (1ull <<  9)
#define CNUAS_CCAP_GEMM_NT_F32     (1ull << 10)
/*
 * Reserved for the training acceleration formats. No backend advertises these
 * yet. TF32 is an FP32 operand carrying an FP16 mantissa through the tile
 * unit, so a caller keeps FP32 buffers; BF16 is a narrower operand and a
 * distinct entry point. SPARSE_2_4 covers a structured operand in which two
 * of every four weights are zero, paired with the index metadata that names
 * the surviving lanes.
 */
#define CNUAS_CCAP_GEMM_TF32       (1ull << 11)
#define CNUAS_CCAP_SPARSE_2_4      (1ull << 12)

/* Informational ISA hints. */
#define CNUAS_CCAP_X86_AVX2        (1ull << 16)
#define CNUAS_CCAP_X86_AVX512      (1ull << 17)
#define CNUAS_CCAP_ARM_NEON        (1ull << 18)
#define CNUAS_CCAP_ARM_SVE         (1ull << 19)
#define CNUAS_CCAP_RISCV_RVV       (1ull << 20)
#define CNUAS_CCAP_FPGA            (1ull << 21)

/* ----- Vtable ------------------------------------------------------------ */

struct cnuas_compute_ops {
	/* Identity */
	const char           *name;     /* "scalar", "x86_avx2", ... */
	const char           *version;  /* "0.2.0" */
	uint16_t              abi_major;
	uint16_t              abi_minor;
	cnuas_compute_caps_t   caps;

	/*
	 * Selection priority - higher wins when multiple backends satisfy the
	 * runtime CPU. Suggested values:
	 *   scalar     1
	 *   x86_avx2   50
	 *   x86_avx512 60
	 *   arm_neon   50
	 *   arm_sve    55
	 *   riscv_rvv  50
	 *   fpga       70 (only when FPGA device is present and selected)
	 *   cnuasir       10 (slow; explicit opt-in via env var)
	 */
	int                   priority;

	/* Lifecycle. Both may be NULL. */
	cnuasError_t (*init)(void);
	void        (*shutdown)(void);

	/* Runtime gate: returns nonzero iff this backend can run on this CPU.
	 * Called by the loader before init(). NULL means "always usable".  */
	int         (*probe)(void);

	/* ---- Linear algebra v1 (must all be non-NULL if CAP_VEC_F32 or
	 *      CAP_GEMM_F32 is advertised). All pointers are host virtual.  */

	cnuasError_t (*vector_add_f32)(float *c,
	                              const float *a,
	                              const float *b,
	                              size_t n);

	cnuasError_t (*vector_scale_f32)(float *y,
	                                const float *x,
	                                float alpha,
	                                size_t n);

	cnuasError_t (*vector_dot_f32)(const float *a,
	                              const float *b,
	                              size_t n,
	                              float *out);

	cnuasError_t (*sgemm)(int M, int N, int K,
	                     float alpha,
	                     const float *A, int lda,
	                     const float *B, int ldb,
	                     float beta,
	                     float       *C, int ldc);

	/* Optional: CnuasIR interpreter (Phase 6.4). NULL if not supported. */
	cnuasError_t (*execute_cnuasir)(const void *program, size_t bytes,
	                            void **args, size_t n_args);

	/*
	 * Elementwise activations, ABI 0.2. Present iff CCAP_ACTIVATION_F32
	 * is advertised, in which case all of them are non-NULL. They are
	 * separate entry points rather than one call with a selector because
	 * a backend that maps them onto a device unit needs a distinct
	 * dispatch per function, and a selector would have to be decoded on
	 * every call.
	 *
	 * All operate on n contiguous floats and permit y == x, because
	 * activation in place is the normal case in an inference graph.
	 *
	 * These occupy the front of the old reserved area, so the struct
	 * size and every earlier offset are unchanged; a backend built
	 * against ABI 0.1 zero-fills them and is still loadable.
	 */
	cnuasError_t (*act_relu_f32)(float *y, const float *x, size_t n);
	cnuasError_t (*act_gelu_f32)(float *y, const float *x, size_t n);
	cnuasError_t (*act_silu_f32)(float *y, const float *x, size_t n);
	cnuasError_t (*act_sigmoid_f32)(float *y, const float *x, size_t n);
	cnuasError_t (*act_tanh_f32)(float *y, const float *x, size_t n);

	/* Row-wise softmax over an (rows x cols) row-major matrix, computed
	 * with the max subtracted so that a large input cannot overflow.  */
	cnuasError_t (*act_softmax_f32)(float *y, const float *x,
	                                size_t rows, size_t cols);

	/*
	 * Row-major C = alpha * A * B' + beta * C, ABI 0.3. Present iff
	 * CCAP_GEMM_NT_F32 is advertised.
	 *
	 * A is M by K with leading dimension lda, B is N by K with leading
	 * dimension ldb, and C is M by N with leading dimension ldc. Note
	 * that B is indexed by (column of C, position along K), which is
	 * the transpose of what `sgemm` above takes.
	 *
	 * This exists as its own entry point rather than as a flag on
	 * `sgemm` for two reasons. A flag would have to be tested in the
	 * inner loop or dispatched around, and more importantly the two
	 * have different memory behaviour that the kernel wants to know at
	 * compile time: here both operands advance contiguously along K, so
	 * the reduction is two unit-stride streams, whereas in `sgemm` the
	 * second operand is strided by ldb.
	 *
	 * It is the shape every neural network actually asks for, because a
	 * weight matrix stored row-per-output-neuron multiplied by a batch
	 * of activations is exactly A times B transposed. Expressing it by
	 * physically transposing an operand first, which is what a caller
	 * must otherwise do, costs a full pass over the data and a scratch
	 * buffer to hold it.
	 *
	 * This occupies the front of the old reserved area, so the struct
	 * size and every earlier offset are unchanged; a backend built
	 * against ABI 0.2 zero-fills it and is still loadable. Callers must
	 * test the capability bit, or the pointer, before calling.
	 */
	cnuasError_t (*sgemm_nt)(int M, int N, int K,
	                        float alpha,
	                        const float *A, int lda,
	                        const float *B, int ldb,
	                        float beta,
	                        float       *C, int ldc);

	/* Reserved for future expansion (conv, fft, batched gemm). */
	void       *reserved[9];
};

/* ----- Process-wide selection -------------------------------------------
 *
 * Backends are discovered at first use by dlopen()ing libcnuasrt-${name}.so
 * from the search path in CnuasGPU_Compute_Backends.md 4.1. The first
 * directory that yields any backend wins; directories are not merged.
 *
 * The active backend is then selected as:
 *
 *   1. If CNUAS_COMPUTE_BACKEND is set, try that name. Both the artefact
 *      name ("avx2") and the backend's own name ("x86_avx2") are accepted.
 *   2. Otherwise, the highest-priority backend whose probe() returns true.
 *   3. Falls back to "scalar", which always probes true.
 *
 * Once opened, a backend is never dlclose()d; see section 4.5.
 */

/* Returned pointer is stable for the process lifetime. NULL on failure. */
const struct cnuas_compute_ops *cnuas_compute_get(void);

/* ----- Shared-object export (Phase 6.1 Stage B) -------------------------
 *
 * Each backend is compiled twice: once into libcnuas_compute.a, where the
 * loader picks it up by its own name through static registration, and once
 * with CNUAS_COMPUTE_SHARED defined into a standalone libcnuasrt-${name}.so.
 *
 * The shared form exports the vtable under the fixed name
 * `cnuas_compute_backend`, which is the symbol the Phase 6.1c dlopen()
 * loader resolves; without a fixed name the loader would have to know each
 * backend's internal symbol, which defeats the point of loading it at
 * runtime. GCC requires an alias to sit in the same translation unit as
 * the symbol it aliases, so the macro is invoked from the backend rather
 * than generated by the build.
 */
#ifdef CNUAS_COMPUTE_SHARED
#define CNUAS_COMPUTE_EXPORT(sym)                                      \
	extern struct cnuas_compute_ops cnuas_compute_backend           \
		__attribute__((alias(#sym), visibility("default")))
#else
/* Static build: the loader already knows the symbol. Declaring an unused
 * extern keeps the macro's trailing semicolon legal at file scope. */
#define CNUAS_COMPUTE_EXPORT(sym) extern int cnuas_compute_export_##sym
#endif
/* Force re-selection (mainly for tests). */
void cnuas_compute_reset(void);

/* Diagnostic: name of the currently active backend, or NULL. */
const char *cnuas_compute_active_name(void);

#ifdef __cplusplus
}
#endif

#endif /* CNUAS_COMPUTE_OPS_H */
