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
#define CNUAS_COMPUTE_ABI_MINOR  1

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

	/* Reserved for future expansion (conv, fft, batched gemm). */
	void       *reserved[16];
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
