/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR kernels shipped with the interpreting backend.
 *
 * Each of the four compute primitives is expressed as a CnuasIR program
 * and executed by the interpreter, rather than implemented in C. That is
 * the point of the backend: it makes the primitives a real exercise of
 * the instruction set instead of a second scalar implementation wearing
 * the interpreter's name. If a kernel and the scalar backend disagree,
 * one of the interpreter, the encoder or the kernel is wrong, and the
 * conformance test says which.
 *
 * The programs are built at run time by the encoder in encode.h. See the
 * comment there for why they are not assembled from .S at build time.
 */
#include "kernels.h"

#include "encode.h"

#include <pthread.h>
#include <string.h>

/* Register assignment used by every kernel below. The RISC-V ABI names
 * are avoided on purpose: these programs have no stack, no frame pointer
 * and no callee saved set, so borrowing names that imply those
 * conventions would mislead. */
#define R_RA 1u
#define R_T0 5u
#define R_T1 6u
#define R_T2 7u
#define R_A0 10u

#define F_ZERO 0u

/* ------------------------------------------------------------------ */
/* A very small assembler                                              */
/* ------------------------------------------------------------------ */
/*
 * Words are emitted with a placeholder displacement and patched once the
 * target is known. Doing it this way rather than writing the
 * displacements by hand means adding an instruction in the middle of a
 * loop cannot silently change where a branch lands, which is the single
 * most likely mistake in code of this shape.
 */
#define KMAX 128

struct asm_buf {
	uint32_t w[KMAX];
	unsigned n;
};

static void emit(struct asm_buf *b, uint32_t insn)
{
	if (b->n < KMAX)
		b->w[b->n] = insn;
	b->n++;   /* keep counting past the end so overflow is detectable */
}

static unsigned here(const struct asm_buf *b) { return b->n; }

/* Byte displacement from instruction `from` to instruction `to`. */
static int32_t disp(unsigned from, unsigned to)
{
	return (int32_t)((int64_t)to - (int64_t)from) * 4;
}

/* ------------------------------------------------------------------ */
/* Object assembly                                                     */
/* ------------------------------------------------------------------ */

static void put32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)v;
	p[1] = (uint8_t)(v >> 8);
	p[2] = (uint8_t)(v >> 16);
	p[3] = (uint8_t)(v >> 24);
}

static void put16(uint8_t *p, uint16_t v)
{
	p[0] = (uint8_t)v;
	p[1] = (uint8_t)(v >> 8);
}

/* Wrap an instruction buffer in a CnuasIR header. Returns 0 on success,
 * or -1 if the program overflowed the assembler buffer, which is a
 * programming error here rather than a run time condition. */
static int finish(struct cnuasir_kernel *k, const struct asm_buf *b,
		  uint32_t arg_count)
{
	if (b->n == 0 || b->n > KMAX)
		return -1;

	uint32_t text_size = b->n * 4u;
	if (CNUASIR_HEADER_SIZE + text_size > sizeof(k->obj))
		return -1;

	uint8_t *h = k->obj;
	put32(h + 0, CNUASIR_MAGIC);
	put16(h + 4, CNUASIR_VERSION_V01);
	put16(h + 6, (uint16_t)(CNUASIR_FLAG_EXT_F | CNUASIR_FLAG_EXT_M |
				CNUASIR_FLAG_EXT_V));
	/*
	 * vlen_min is 32, the narrowest VLEN that can hold one 32-bit
	 * element. The kernels loop on the vl that vsetvli returns and so
	 * are correct at any width; declaring the real minimum rather than
	 * the interpreter's 512 keeps them runnable on a narrower device.
	 */
	put32(h + 8, 32u);
	put32(h + 12, text_size);
	put32(h + 16, arg_count);
	put32(h + 20, 0u);

	for (unsigned i = 0; i < b->n; i++)
		put32(h + CNUASIR_HEADER_SIZE + i * 4u, b->w[i]);

	k->size = CNUASIR_HEADER_SIZE + text_size;
	return 0;
}

/* ------------------------------------------------------------------ */
/* c[i] = a[i] + b[i]                                                  */
/* ------------------------------------------------------------------ */
/* x10 = c, x11 = a, x12 = b, x13 = n */
static int build_vector_add(struct cnuasir_kernel *k)
{
	struct asm_buf b = { .n = 0 };
	const unsigned VT = CNIR_VTYPE_E32M1_TA_MA;
	unsigned loop = here(&b);

	emit(&b, cnir_vsetvli(R_T0, 13, VT));
	emit(&b, cnir_vle32(1, 11, CNIR_UNMASKED));
	emit(&b, cnir_vle32(2, 12, CNIR_UNMASKED));
	emit(&b, cnir_vfadd_vv(3, 1, 2));
	emit(&b, cnir_vse32(3, 10, CNIR_UNMASKED));
	emit(&b, cnir_slli(R_T1, R_T0, 2));      /* bytes consumed */
	emit(&b, cnir_add(10, 10, R_T1));
	emit(&b, cnir_add(11, 11, R_T1));
	emit(&b, cnir_add(12, 12, R_T1));
	emit(&b, cnir_sub(13, 13, R_T0));
	unsigned br = here(&b);
	emit(&b, cnir_bne(13, CNIR_X0, disp(br, loop)));
	emit(&b, cnir_ret());

	/* n = 0 needs no special case: vsetvli returns vl = 0, the loads
	 * and stores touch nothing, and the branch is not taken. */
	return finish(k, &b, 4);
}

/* ------------------------------------------------------------------ */
/* y[i] = alpha * x[i]                                                 */
/* ------------------------------------------------------------------ */
/* x10 = y, x11 = x, x12 = &alpha, x13 = n */
static int build_vector_scale(struct cnuasir_kernel *k)
{
	struct asm_buf b = { .n = 0 };
	const unsigned VT = CNIR_VTYPE_E32M1_TA_MA;

	emit(&b, cnir_flw(1, 0, 12));            /* f1 = alpha */
	emit(&b, cnir_fcvt_s_w(F_ZERO, CNIR_X0));/* f0 = +0.0 */

	unsigned loop = here(&b);
	emit(&b, cnir_vsetvli(R_T0, 13, VT));
	emit(&b, cnir_vle32(2, 11, CNIR_UNMASKED));
	/* There is no vfmul.vf in the subset, so the product is formed as
	 * an FMA onto a zeroed accumulator. Same value, one instruction
	 * more. */
	emit(&b, cnir_vfmv_v_f(1, F_ZERO));
	emit(&b, cnir_vfmacc_vf(1, 1, 2));
	emit(&b, cnir_vse32(1, 10, CNIR_UNMASKED));
	emit(&b, cnir_slli(R_T1, R_T0, 2));
	emit(&b, cnir_add(10, 10, R_T1));
	emit(&b, cnir_add(11, 11, R_T1));
	emit(&b, cnir_sub(13, 13, R_T0));
	unsigned br = here(&b);
	emit(&b, cnir_bne(13, CNIR_X0, disp(br, loop)));
	emit(&b, cnir_ret());

	return finish(k, &b, 4);
}

/* ------------------------------------------------------------------ */
/* out = sum(a[i] * b[i])                                              */
/* ------------------------------------------------------------------ */
/* x10 = a, x11 = b, x12 = n, x13 = out */
static int build_vector_dot(struct cnuasir_kernel *k)
{
	struct asm_buf b = { .n = 0 };
	const unsigned VT = CNIR_VTYPE_E32M1_TA_MA;

	emit(&b, cnir_fcvt_s_w(F_ZERO, CNIR_X0));
	/* Zero the whole accumulator, not just the first vl lanes: the
	 * final iteration may be short, and its inactive lanes still carry
	 * partial sums that the reduction will add. */
	emit(&b, cnir_vsetvli(R_T0, CNIR_X0, VT));
	emit(&b, cnir_vfmv_v_f(3, F_ZERO));

	unsigned loop = here(&b);
	emit(&b, cnir_vsetvli(R_T0, 12, VT));
	emit(&b, cnir_vle32(1, 10, CNIR_UNMASKED));
	emit(&b, cnir_vle32(2, 11, CNIR_UNMASKED));
	emit(&b, cnir_vfmacc_vv(3, 1, 2));
	emit(&b, cnir_slli(R_T1, R_T0, 2));
	emit(&b, cnir_add(10, 10, R_T1));
	emit(&b, cnir_add(11, 11, R_T1));
	emit(&b, cnir_sub(12, 12, R_T0));
	unsigned br = here(&b);
	emit(&b, cnir_bne(12, CNIR_X0, disp(br, loop)));

	emit(&b, cnir_vsetvli(R_T0, CNIR_X0, VT));
	emit(&b, cnir_vfmv_v_f(4, F_ZERO));      /* reduction seed */
	emit(&b, cnir_vfredusum_vs(5, 3, 4));
	emit(&b, cnir_vfmv_f_s(2, 5));
	emit(&b, cnir_fsw(2, 0, 13));
	emit(&b, cnir_ret());

	return finish(k, &b, 4);
}

/* ------------------------------------------------------------------ */
/* C = alpha * A * B + beta * C                                        */
/* ------------------------------------------------------------------ */
/*
 * x10 = M, x11 = N, x12 = K, x13 = &alpha, x14 = A, x15 = lda,
 * x16 = B, x17 = ldb, x18 = &beta, x19 = C, x20 = ldc,
 * x21 = 1 when beta is exactly zero.
 *
 * The beta flag is passed rather than compared in the kernel because the
 * subset has no scalar float compare, and because beta == 0 has to mean
 * "ignore C" rather than "multiply C by zero": the caller is entitled to
 * pass an uninitialised C, and multiplying uninitialised memory by zero
 * turns a NaN into a NaN rather than into zero.
 *
 * The inner loop is over the columns of one output row, so the B and C
 * accesses are contiguous and the vector loads are unit stride.
 */
static int build_sgemm(struct cnuasir_kernel *k)
{
	struct asm_buf b = { .n = 0 };
	const unsigned VT = CNIR_VTYPE_E32M1_TA_MA;

	emit(&b, cnir_flw(1, 0, 13));            /* f1 = alpha */
	emit(&b, cnir_flw(2, 0, 18));            /* f2 = beta  */
	emit(&b, cnir_fcvt_s_w(F_ZERO, CNIR_X0));
	emit(&b, cnir_addi(R_T0, CNIR_X0, 0));   /* i = 0 */

	unsigned i_loop = here(&b);
	unsigned i_exit = here(&b);
	emit(&b, cnir_bge(R_T0, 10, 0));         /* patched: i >= M */

	emit(&b, cnir_mul(R_T1, R_T0, 15));
	emit(&b, cnir_slli(R_T1, R_T1, 2));
	emit(&b, cnir_add(R_T1, 14, R_T1));      /* t1 = &A[i][0] */
	emit(&b, cnir_mul(R_T2, R_T0, 20));
	emit(&b, cnir_slli(R_T2, R_T2, 2));
	emit(&b, cnir_add(R_T2, 19, R_T2));      /* t2 = &C[i][0] */
	emit(&b, cnir_addi(22, CNIR_X0, 0));     /* j = 0 */

	unsigned j_loop = here(&b);
	emit(&b, cnir_sub(23, 11, 22));          /* remaining = N - j */
	unsigned j_exit = here(&b);
	emit(&b, cnir_beq(23, CNIR_X0, 0));      /* patched */

	emit(&b, cnir_vsetvli(24, 23, VT));
	emit(&b, cnir_vfmv_v_f(3, F_ZERO));      /* acc = 0 */
	emit(&b, cnir_slli(30, 22, 2));          /* j * 4 */
	emit(&b, cnir_add(26, 16, 30));          /* Bptr = &B[0][j] */
	emit(&b, cnir_addi(27, R_T1, 0));        /* Aptr = &A[i][0] */
	emit(&b, cnir_addi(25, CNIR_X0, 0));     /* k = 0 */
	emit(&b, cnir_slli(28, 17, 2));          /* ldb * 4, loop invariant */

	unsigned k_loop = here(&b);
	unsigned k_exit = here(&b);
	emit(&b, cnir_bge(25, 12, 0));           /* patched: k >= K */
	emit(&b, cnir_flw(3, 0, 27));            /* f3 = A[i][k] */
	emit(&b, cnir_vle32(1, 26, CNIR_UNMASKED));
	emit(&b, cnir_vfmacc_vf(3, 3, 1));       /* acc += A[i][k] * B[k][j..] */
	emit(&b, cnir_addi(27, 27, 4));
	emit(&b, cnir_add(26, 26, 28));
	emit(&b, cnir_addi(25, 25, 1));
	unsigned k_back = here(&b);
	emit(&b, cnir_jal(CNIR_X0, disp(k_back, k_loop)));

	unsigned k_done = here(&b);
	emit(&b, cnir_add(29, R_T2, 30));        /* Cptr = &C[i][j] */
	emit(&b, cnir_vfmv_v_f(4, F_ZERO));
	emit(&b, cnir_vfmacc_vf(4, 1, 3));       /* out = alpha * acc */
	unsigned beta_skip = here(&b);
	emit(&b, cnir_bne(21, CNIR_X0, 0));      /* patched: beta is zero */
	emit(&b, cnir_vle32(5, 29, CNIR_UNMASKED));
	emit(&b, cnir_vfmacc_vf(4, 2, 5));       /* out += beta * C */

	unsigned store = here(&b);
	emit(&b, cnir_vse32(4, 29, CNIR_UNMASKED));
	emit(&b, cnir_add(22, 22, 24));          /* j += vl */
	unsigned j_back = here(&b);
	emit(&b, cnir_jal(CNIR_X0, disp(j_back, j_loop)));

	unsigned j_done = here(&b);
	emit(&b, cnir_addi(R_T0, R_T0, 1));
	unsigned i_back = here(&b);
	emit(&b, cnir_jal(CNIR_X0, disp(i_back, i_loop)));

	unsigned i_done = here(&b);
	emit(&b, cnir_ret());

	if (b.n > KMAX)
		return -1;

	b.w[i_exit]    = cnir_bge(R_T0, 10, disp(i_exit, i_done));
	b.w[j_exit]    = cnir_beq(23, CNIR_X0, disp(j_exit, j_done));
	b.w[k_exit]    = cnir_bge(25, 12, disp(k_exit, k_done));
	b.w[beta_skip] = cnir_bne(21, CNIR_X0, disp(beta_skip, store));

	return finish(k, &b, 12);
}

/* ------------------------------------------------------------------ */
/* One time construction                                               */
/* ------------------------------------------------------------------ */

static struct cnuasir_kernel g_kernels[CNUASIR_KERNEL_COUNT];
static int                   g_build_failed;
static pthread_once_t        g_once = PTHREAD_ONCE_INIT;

static void build_all(void)
{
	int rc = 0;
	rc |= build_vector_add(&g_kernels[CNUASIR_KERNEL_VECTOR_ADD]);
	rc |= build_vector_scale(&g_kernels[CNUASIR_KERNEL_VECTOR_SCALE]);
	rc |= build_vector_dot(&g_kernels[CNUASIR_KERNEL_VECTOR_DOT]);
	rc |= build_sgemm(&g_kernels[CNUASIR_KERNEL_SGEMM]);
	g_build_failed = (rc != 0);
}

const struct cnuasir_kernel *cnuasir_kernel(enum cnuasir_kernel_id id)
{
	pthread_once(&g_once, build_all);
	if (g_build_failed || (unsigned)id >= CNUASIR_KERNEL_COUNT)
		return NULL;
	return &g_kernels[id];
}
