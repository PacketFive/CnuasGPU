/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Cnuas compute backend: CnuasIR interpreter.
 *
 * The one backend that does not implement its primitives in host code.
 * Each of vector_add_f32, vector_scale_f32, vector_dot_f32 and sgemm is
 * a CnuasIR program executed instruction by instruction, so running the
 * ordinary conformance test against this backend is a conformance test
 * of the instruction set itself. It also provides execute_cnuasir, which
 * is what a caller uses to run its own kernels.
 *
 * Selection. probe() returns false unless the caller has explicitly
 * asked for this backend, either by naming it in CNUAS_COMPUTE_BACKEND
 * or by setting CNUAS_CNUASIR_ENABLE. An interpreter is two to three
 * orders of magnitude slower than the SIMD backends, so it must never
 * win the priority race by accident on a machine where AVX-512 is
 * present but happens to be listed later. The priority below is what it
 * would be worth if it were selected on merit, and probe() is what
 * decides that it is not selected on merit.
 */
#include "../common/cnuas_compute_ops.h"
#include "../../cnuasir/cnuasir.h"

#include "interp.h"
#include "kernels.h"

#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Program execution                                                   */
/* ------------------------------------------------------------------ */

/*
 * Map an interpreter status onto the runtime's error space. Only two
 * outcomes are distinguished: the program asked for something this build
 * cannot do, or the program is wrong. Both are the caller's problem, and
 * neither is a device failure, so neither maps onto a device error.
 */
static cnuasError_t exec_status_to_error(enum cnuasir_exec_status st)
{
	switch (st) {
	case CNUASIR_EXEC_OK:
		return cnuasSuccess;
	case CNUASIR_EXEC_ERR_VTYPE:
		return cnuasErrorNotSupported;
	case CNUASIR_EXEC_ERR_ILLEGAL:
	case CNUASIR_EXEC_ERR_PC:
	case CNUASIR_EXEC_ERR_STEP_LIMIT:
		break;
	}
	return cnuasErrorInvalidValue;
}

static cnuasError_t run_object(const void *object, size_t bytes,
			       const uint64_t *args, size_t n_args)
{
	struct cnuasir_header hdr;
	enum cnuasir_status ps = cnuasir_parse(object, bytes, &hdr);

	if (ps != CNUASIR_OK)
		return cnuasErrorInvalidValue;

	/* A program declares the narrowest VLEN it can run on. Refusing a
	 * wider requirement is the whole reason the field exists: running
	 * it anyway would give an answer that is wrong only for the tail
	 * of each vector, which is the hardest kind of wrong to notice. */
	if (hdr.vlen_min > CNUASIR_VLEN_BITS)
		return cnuasErrorNotSupported;

	/* The argument count is part of the program's contract. A mismatch
	 * means the caller and the kernel disagree about the signature, and
	 * guessing which is right would corrupt memory. */
	if (hdr.arg_count != n_args)
		return cnuasErrorInvalidValue;
	if (n_args > CNUASIR_MAX_ARGS)
		return cnuasErrorInvalidValue;
	/* x10 through x17 are the natural argument registers, but the
	 * kernels here use up to x21, and x0 through x9 are reserved for
	 * the return address and temporaries. 22 is what fits. */
	if (n_args > 22)
		return cnuasErrorNotSupported;

	const void *text = cnuasir_text(object, bytes);
	if (!text)
		return cnuasErrorInvalidValue;

	struct cnuasir_cpu cpu;
	cnuasir_cpu_init(&cpu, text, hdr.text_size, 0);
	for (size_t i = 0; i < n_args; i++)
		cpu.x[10 + i] = args[i];

	return exec_status_to_error(cnuasir_run(&cpu));
}

static cnuasError_t cnuasir_execute(const void *program, size_t bytes,
				    void **args, size_t n_args)
{
	if (!program)
		return cnuasErrorInvalidValue;
	if (n_args && !args)
		return cnuasErrorInvalidValue;
	if (n_args > CNUASIR_MAX_ARGS)
		return cnuasErrorInvalidValue;

	uint64_t slots[CNUASIR_MAX_ARGS];
	for (size_t i = 0; i < n_args; i++)
		slots[i] = (uint64_t)(uintptr_t)args[i];

	return run_object(program, bytes, slots, n_args);
}

/* Run one of the shipped kernels. Separated from cnuasir_execute so the
 * primitives below do not have to launder their arguments through void *
 * and back, which would lose the compiler's type checking on the one
 * path where the signatures are known at compile time. */
static cnuasError_t run_kernel(enum cnuasir_kernel_id id,
			       const uint64_t *args, size_t n_args)
{
	const struct cnuasir_kernel *k = cnuasir_kernel(id);

	if (!k)
		return cnuasErrorUnknown;
	return run_object(k->obj, k->size, args, n_args);
}

/* ------------------------------------------------------------------ */
/* Primitives                                                          */
/* ------------------------------------------------------------------ */

static cnuasError_t ir_vec_add(float *c, const float *a, const float *b,
			       size_t n)
{
	if (!a || !b || !c)
		return cnuasErrorInvalidValue;

	const uint64_t args[4] = {
		(uint64_t)(uintptr_t)c, (uint64_t)(uintptr_t)a,
		(uint64_t)(uintptr_t)b, (uint64_t)n,
	};
	return run_kernel(CNUASIR_KERNEL_VECTOR_ADD, args, 4);
}

static cnuasError_t ir_vec_scale(float *y, const float *x, float alpha,
				 size_t n)
{
	if (!x || !y)
		return cnuasErrorInvalidValue;

	/* alpha travels by address, not in a register slot: the kernel
	 * needs it in a float register and the subset has no move between
	 * the integer and float files. */
	float a = alpha;
	const uint64_t args[4] = {
		(uint64_t)(uintptr_t)y, (uint64_t)(uintptr_t)x,
		(uint64_t)(uintptr_t)&a, (uint64_t)n,
	};
	return run_kernel(CNUASIR_KERNEL_VECTOR_SCALE, args, 4);
}

static cnuasError_t ir_vec_dot(const float *a, const float *b, size_t n,
			       float *out)
{
	if (!a || !b || !out)
		return cnuasErrorInvalidValue;

	const uint64_t args[4] = {
		(uint64_t)(uintptr_t)a, (uint64_t)(uintptr_t)b,
		(uint64_t)n, (uint64_t)(uintptr_t)out,
	};
	return run_kernel(CNUASIR_KERNEL_VECTOR_DOT, args, 4);
}

static cnuasError_t ir_sgemm(int M, int N, int K, float alpha,
			     const float *A, int lda,
			     const float *B, int ldb,
			     float beta, float *C, int ldc)
{
	if (!A || !B || !C)
		return cnuasErrorInvalidValue;
	if (M < 0 || N < 0 || K < 0)
		return cnuasErrorInvalidValue;
	if (lda < K || ldb < N || ldc < N)
		return cnuasErrorInvalidValue;

	float a = alpha, bt = beta;
	/*
	 * beta == 0 means "overwrite C", not "scale C by zero". The
	 * distinction matters because a caller is entitled to pass a C
	 * holding uninitialised memory, and 0 * NaN is NaN. The test is
	 * made here rather than in the kernel because the subset has no
	 * scalar floating point compare.
	 */
	const uint64_t args[12] = {
		(uint64_t)(int64_t)M, (uint64_t)(int64_t)N,
		(uint64_t)(int64_t)K,
		(uint64_t)(uintptr_t)&a,
		(uint64_t)(uintptr_t)A, (uint64_t)(int64_t)lda,
		(uint64_t)(uintptr_t)B, (uint64_t)(int64_t)ldb,
		(uint64_t)(uintptr_t)&bt,
		(uint64_t)(uintptr_t)C, (uint64_t)(int64_t)ldc,
		(uint64_t)(beta == 0.0f ? 1 : 0),
	};
	return run_kernel(CNUASIR_KERNEL_SGEMM, args, 12);
}

/* ------------------------------------------------------------------ */
/* Vtable                                                              */
/* ------------------------------------------------------------------ */

static int env_set(const char *name)
{
	const char *v = getenv(name);

	if (!v || !*v)
		return 0;
	return strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0 &&
	       strcasecmp(v, "no") != 0;
}

static int ir_probe(void)
{
	const char *want = getenv("CNUAS_COMPUTE_BACKEND");

	if (want && strcmp(want, "cnuasir") == 0)
		return 1;
	return env_set("CNUAS_CNUASIR_ENABLE");
}

static cnuasError_t ir_init(void)
{
	/* Build the kernels now rather than on first use, so a build
	 * failure is reported when the backend is selected instead of
	 * halfway through a caller's computation. */
	for (int i = 0; i < CNUASIR_KERNEL_COUNT; i++)
		if (!cnuasir_kernel((enum cnuasir_kernel_id)i))
			return cnuasErrorUnknown;
	return cnuasSuccess;
}

struct cnuas_compute_ops cnuas_backend_cnuasir = {
	.name             = "cnuasir",
	.version          = "0.1.0",
	.abi_major        = CNUAS_COMPUTE_ABI_MAJOR,
	.abi_minor        = CNUAS_COMPUTE_ABI_MINOR,
	.caps             = CNUAS_CCAP_VEC_F32 | CNUAS_CCAP_GEMM_F32 |
			    CNUAS_CCAP_REDUCE | CNUAS_CCAP_CNUASIR_EXEC,
	.priority         = 10,
	.init             = ir_init,
	.shutdown         = NULL,
	.probe            = ir_probe,
	.vector_add_f32   = ir_vec_add,
	.vector_scale_f32 = ir_vec_scale,
	.vector_dot_f32   = ir_vec_dot,
	.sgemm            = ir_sgemm,
	.execute_cnuasir  = cnuasir_execute,
};

CNUAS_COMPUTE_EXPORT(cnuas_backend_cnuasir);
