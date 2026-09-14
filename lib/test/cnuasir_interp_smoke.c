/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR interpreter and kernel conformance test.
 *
 * Four things are checked, in increasing order of how much they depend
 * on each other, so that a failure in the first group explains the
 * failures in the rest instead of being hidden by them.
 *
 *   1. The encoder agrees with the RISC-V assembler. Skipped, not
 *      passed, when no toolchain is installed.
 *   2. Individual instructions do what the specification says, driven
 *      one at a time through cnuasir_step so a failure names the
 *      instruction rather than the kernel that used it.
 *   3. The shipped kernels agree with a plain C reference across the
 *      sizes where a vector loop usually goes wrong: zero, shorter than
 *      one vector, exactly one vector, and a length whose tail is
 *      partial.
 *   4. Bad programs are refused rather than run.
 *
 * Exits 0 on success, 1 on failure. Group 1 alone cannot cause a
 * failure to be reported as a skip: the process exit code is only 77
 * when nothing at all was executed.
 */
#include "../compute/cnuasir/encode.h"
#include "../compute/cnuasir/interp.h"
#include "../compute/cnuasir/kernels.h"
#include "../cnuasir/cnuasir.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks;
static int g_fail;

#define CHECK(cond, msg)                                                      \
	do {                                                                  \
		g_checks++;                                                   \
		if (!(cond)) {                                                \
			printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
			       (msg));                                        \
			g_fail++;                                             \
		}                                                             \
	} while (0)

static int close_enough(float a, float b, float abs_eps, float rel)
{
	float diff = fabsf(a - b);
	float m = fmaxf(fabsf(a), fabsf(b));

	return diff <= abs_eps || diff <= rel * m;
}

/* ------------------------------------------------------------------ */
/* Group 1: encoder against the assembler                              */
/* ------------------------------------------------------------------ */

struct enc_case {
	uint32_t    word;
	const char *asm_text;
};

/*
 * Every instruction in the v0.1 subset, once. The point is not coverage
 * of operand combinations, which the field masking makes uniform, but
 * that each mnemonic's funct fields and operand order are right. Operand
 * order is the part worth testing: the FMAs and the extract forms
 * reverse it relative to everything else, and getting that wrong
 * produces a program that assembles, runs and computes the wrong thing.
 */
static const struct enc_case g_enc_cases[] = {
	{ 0, "addi x5, x6, -17" },
	{ 0, "slli x5, x6, 3" },
	{ 0, "srli x5, x6, 31" },
	{ 0, "add x7, x8, x9" },
	{ 0, "sub x7, x8, x9" },
	{ 0, "mul x7, x8, x9" },
	{ 0, "mulh x7, x8, x9" },
	{ 0, "div x7, x8, x9" },
	{ 0, "lui x10, 0xABCDE" },
	{ 0, "lw x11, -8(x12)" },
	{ 0, "sw x11, 12(x12)" },
	{ 0, "jalr x0, 0(x1)" },
	{ 0, "flw f1, 4(x13)" },
	{ 0, "fsw f2, -4(x13)" },
	{ 0, "fadd.s f3, f4, f5" },
	{ 0, "fmul.s f3, f4, f5" },
	{ 0, "fcvt.s.w f6, x14" },
	{ 0, "fcvt.w.s x15, f7, rtz" },
	{ 0, "vsetvli x16, x17, e32, m1, ta, ma" },
	{ 0, "vsetivli x16, 7, e32, m1, ta, ma" },
	{ 0, "vle32.v v1, (x18)" },
	{ 0, "vse32.v v2, (x18)" },
	{ 0, "vlse32.v v3, (x18), x19" },
	{ 0, "vsse32.v v4, (x18), x19" },
	{ 0, "vadd.vv v5, v6, v7" },
	{ 0, "vsub.vv v5, v6, v7" },
	{ 0, "vmul.vv v5, v6, v7" },
	{ 0, "vadd.vx v5, v6, x20" },
	{ 0, "vmul.vx v5, v6, x20" },
	{ 0, "vfadd.vv v8, v9, v10" },
	{ 0, "vfsub.vv v8, v9, v10" },
	{ 0, "vfmul.vv v8, v9, v10" },
	{ 0, "vfmacc.vv v11, v12, v13" },
	{ 0, "vfmsac.vv v11, v12, v13" },
	{ 0, "vfmacc.vf v11, f8, v13" },
	{ 0, "vfredusum.vs v14, v15, v16" },
	{ 0, "vmflt.vv v17, v18, v19" },
	{ 0, "vmfeq.vv v17, v18, v19" },
	{ 0, "vmandn.mm v17, v18, v19" },
	{ 0, "vmv.v.x v20, x21" },
	{ 0, "vfmv.v.f v20, f9" },
	{ 0, "vmerge.vvm v20, v21, v22, v0" },
	{ 0, "vmv.x.s x22, v23" },
	{ 0, "vfmv.f.s f10, v23" },

	/* The scalar completion, roadmap 8.3a. These are the forms a
	 * compiler needs and the hand written kernels never used, so
	 * they are the ones most likely to be encoded wrongly and never
	 * noticed. */
	{ 0, "slti x5, x6, -3" },
	{ 0, "sltiu x5, x6, 3" },
	{ 0, "xori x5, x6, -1" },
	{ 0, "ori x5, x6, 42" },
	{ 0, "andi x5, x6, 255" },
	{ 0, "srai x5, x6, 17" },
	{ 0, "sll x7, x8, x9" },
	{ 0, "slt x7, x8, x9" },
	{ 0, "sltu x7, x8, x9" },
	{ 0, "xor x7, x8, x9" },
	{ 0, "srl x7, x8, x9" },
	{ 0, "or x7, x8, x9" },
	{ 0, "and x7, x8, x9" },
	{ 0, "sra x7, x8, x9" },
	{ 0, "divu x7, x8, x9" },
	{ 0, "rem x7, x8, x9" },
	{ 0, "remu x7, x8, x9" },
	{ 0, "bltu x5, x6, . + 16" },
	{ 0, "bgeu x5, x6, . + 16" },
	{ 0, "fsub.s f1, f2, f3" },
	{ 0, "fdiv.s f1, f2, f3" },
	{ 0, "fsqrt.s f1, f2" },
	{ 0, "fsgnj.s f1, f2, f3" },
	{ 0, "fsgnjn.s f1, f2, f3" },
	{ 0, "fsgnjx.s f1, f2, f3" },
	{ 0, "fmin.s f1, f2, f3" },
	{ 0, "fmax.s f1, f2, f3" },
	{ 0, "fle.s x5, f2, f3" },
	{ 0, "flt.s x5, f2, f3" },
	{ 0, "feq.s x5, f2, f3" },
};

#define ENC_N ((int)(sizeof(g_enc_cases) / sizeof(g_enc_cases[0])))

static void fill_encoder_words(uint32_t *w)
{
	const unsigned VT = CNIR_VTYPE_E32M1_TA_MA;
	int i = 0;

	w[i++] = cnir_addi(5, 6, -17);
	w[i++] = cnir_slli(5, 6, 3);
	w[i++] = cnir_srli(5, 6, 31);
	w[i++] = cnir_add(7, 8, 9);
	w[i++] = cnir_sub(7, 8, 9);
	w[i++] = cnir_mul(7, 8, 9);
	w[i++] = cnir_mulh(7, 8, 9);
	w[i++] = cnir_div(7, 8, 9);
	w[i++] = cnir_lui(10, 0xABCDE);
	w[i++] = cnir_lw(11, -8, 12);
	w[i++] = cnir_sw(11, 12, 12);
	w[i++] = cnir_ret();
	w[i++] = cnir_flw(1, 4, 13);
	w[i++] = cnir_fsw(2, -4, 13);
	w[i++] = cnir_fadd_s(3, 4, 5);
	w[i++] = cnir_fmul_s(3, 4, 5);
	w[i++] = cnir_fcvt_s_w(6, 14);
	w[i++] = cnir_fcvt_w_s(15, 7, CNIR_RM_RTZ);
	w[i++] = cnir_vsetvli(16, 17, VT);
	w[i++] = cnir_vsetivli(16, 7, VT);
	w[i++] = cnir_vle32(1, 18, CNIR_UNMASKED);
	w[i++] = cnir_vse32(2, 18, CNIR_UNMASKED);
	w[i++] = cnir_vlse32(3, 18, 19, CNIR_UNMASKED);
	w[i++] = cnir_vsse32(4, 18, 19, CNIR_UNMASKED);
	w[i++] = cnir_vadd_vv(5, 6, 7);
	w[i++] = cnir_vsub_vv(5, 6, 7);
	w[i++] = cnir_vmul_vv(5, 6, 7);
	w[i++] = cnir_vadd_vx(5, 6, 20);
	w[i++] = cnir_vmul_vx(5, 6, 20);
	w[i++] = cnir_vfadd_vv(8, 9, 10);
	w[i++] = cnir_vfsub_vv(8, 9, 10);
	w[i++] = cnir_vfmul_vv(8, 9, 10);
	w[i++] = cnir_vfmacc_vv(11, 12, 13);
	w[i++] = cnir_vfmsac_vv(11, 12, 13);
	w[i++] = cnir_vfmacc_vf(11, 8, 13);
	w[i++] = cnir_vfredusum_vs(14, 15, 16);
	w[i++] = cnir_vmflt_vv(17, 18, 19);
	w[i++] = cnir_vmfeq_vv(17, 18, 19);
	w[i++] = cnir_vmandn_mm(17, 18, 19);
	w[i++] = cnir_vmv_v_x(20, 21);
	w[i++] = cnir_vfmv_v_f(20, 9);
	w[i++] = cnir_vmerge_vvm(20, 21, 22);
	w[i++] = cnir_vmv_x_s(22, 23);
	w[i++] = cnir_vfmv_f_s(10, 23);

	w[i++] = cnir_slti(5, 6, -3);
	w[i++] = cnir_sltiu(5, 6, 3);
	w[i++] = cnir_xori(5, 6, -1);
	w[i++] = cnir_ori(5, 6, 42);
	w[i++] = cnir_andi(5, 6, 255);
	w[i++] = cnir_srai(5, 6, 17);
	w[i++] = cnir_sll(7, 8, 9);
	w[i++] = cnir_slt(7, 8, 9);
	w[i++] = cnir_sltu(7, 8, 9);
	w[i++] = cnir_xor(7, 8, 9);
	w[i++] = cnir_srl(7, 8, 9);
	w[i++] = cnir_or(7, 8, 9);
	w[i++] = cnir_and(7, 8, 9);
	w[i++] = cnir_sra(7, 8, 9);
	w[i++] = cnir_divu(7, 8, 9);
	w[i++] = cnir_rem(7, 8, 9);
	w[i++] = cnir_remu(7, 8, 9);
	w[i++] = cnir_bltu(5, 6, 16);
	w[i++] = cnir_bgeu(5, 6, 16);
	w[i++] = cnir_fsub_s(1, 2, 3);
	w[i++] = cnir_fdiv_s(1, 2, 3);
	w[i++] = cnir_fsqrt_s(1, 2);
	w[i++] = cnir_fsgnj_s(1, 2, 3);
	w[i++] = cnir_fsgnjn_s(1, 2, 3);
	w[i++] = cnir_fsgnjx_s(1, 2, 3);
	w[i++] = cnir_fmin_s(1, 2, 3);
	w[i++] = cnir_fmax_s(1, 2, 3);
	w[i++] = cnir_fle_s(5, 2, 3);
	w[i++] = cnir_flt_s(5, 2, 3);
	w[i++] = cnir_feq_s(5, 2, 3);
}

static int have_toolchain(void)
{
	return system("riscv64-unknown-elf-as --version "
		      ">/dev/null 2>&1") == 0 &&
	       system("riscv64-unknown-elf-objdump --version "
		      ">/dev/null 2>&1") == 0;
}

/* Returns 1 if the check ran, 0 if it was skipped. */
static int check_encoder_against_assembler(void)
{
	if (!have_toolchain()) {
		printf("  encoder vs assembler: skipped, "
		       "no riscv64-unknown-elf toolchain\n");
		return 0;
	}

	char dir[] = "/tmp/cnuasir_encXXXXXX";
	if (!mkdtemp(dir)) {
		CHECK(0, "mkdtemp failed");
		return 1;
	}

	char src[128], obj[128], txt[128], cmd[1024];
	snprintf(src, sizeof(src), "%s/k.S", dir);
	snprintf(obj, sizeof(obj), "%s/k.o", dir);
	snprintf(txt, sizeof(txt), "%s/k.words", dir);

	FILE *f = fopen(src, "w");
	if (!f) {
		CHECK(0, "could not write assembler input");
		return 1;
	}
	fprintf(f, "\t.option arch, rv64gv\n\t.text\n");
	for (int i = 0; i < ENC_N; i++)
		fprintf(f, "\t%s\n", g_enc_cases[i].asm_text);
	fclose(f);

	snprintf(cmd, sizeof(cmd),
		 "riscv64-unknown-elf-as -march=rv64gv -o '%s' '%s' && "
		 "riscv64-unknown-elf-objdump -d '%s' "
		 "| awk '/^ /{print $2}' > '%s'",
		 obj, src, obj, txt);
	if (system(cmd) != 0) {
		CHECK(0, "assembling the reference failed");
		return 1;
	}

	uint32_t mine[ENC_N];
	fill_encoder_words(mine);

	f = fopen(txt, "r");
	if (!f) {
		CHECK(0, "could not read objdump output");
		return 1;
	}
	int i = 0;
	unsigned long got;
	while (i < ENC_N && fscanf(f, "%lx", &got) == 1) {
		if ((uint32_t)got != mine[i]) {
			char msg[256];
			snprintf(msg, sizeof(msg),
				 "encoder disagrees on '%s': %08lx vs %08x",
				 g_enc_cases[i].asm_text, got, mine[i]);
			CHECK(0, msg);
		} else {
			g_checks++;
		}
		i++;
	}
	fclose(f);
	CHECK(i == ENC_N, "assembler produced a different instruction count");

	snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
	if (system(cmd) != 0)
		printf("  note: could not remove %s\n", dir);
	return 1;
}

/* ------------------------------------------------------------------ */
/* Group 2: one instruction at a time                                  */
/* ------------------------------------------------------------------ */

/*
 * Lay out a word list followed by a ret, and prepare the machine to run
 * it. The trailing ret is added here so the cases below read as just the
 * instructions under test, and the caller gets the initialised state so
 * it can place arguments before running.
 */
static void load_text(struct cnuasir_cpu *c, uint8_t *text, size_t cap,
		      const uint32_t *w, unsigned n)
{
	uint32_t r = cnir_ret();

	if ((n + 1) * 4u > cap) {
		printf("  FAIL test program does not fit\n");
		g_fail++;
		n = 0;
	}
	for (unsigned i = 0; i <= n; i++) {
		uint32_t v = (i == n) ? r : w[i];

		text[i * 4 + 0] = (uint8_t)v;
		text[i * 4 + 1] = (uint8_t)(v >> 8);
		text[i * 4 + 2] = (uint8_t)(v >> 16);
		text[i * 4 + 3] = (uint8_t)(v >> 24);
	}
	cnuasir_cpu_init(c, text, (n + 1) * 4u, 0);
}

#define LOAD(cpu, words) \
	load_text(&(cpu), text, sizeof(text), (words), \
		  (unsigned)(sizeof(words) / sizeof((words)[0])))

/* Lay out and run, for cases that need no arguments. */
#define RUN(cpu, words) (LOAD(cpu, words), cnuasir_run(&(cpu)))

static void check_scalar_integer(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;

	{
		const uint32_t w[] = {
			cnir_addi(5, 0, 100),
			cnir_addi(6, 0, -7),
			cnir_add(7, 5, 6),
			cnir_sub(8, 5, 6),
			cnir_mul(9, 5, 6),
			cnir_div(11, 5, 6),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "integer block failed");
		CHECK(c.x[7] == 93, "add wrong");
		CHECK(c.x[8] == 107, "sub wrong");
		CHECK((int64_t)c.x[9] == -700, "mul wrong");
		CHECK((int64_t)c.x[11] == -14, "div truncates toward zero");
	}

	{
		/* x0 discards writes and reads as zero. Worth its own case:
		 * an interpreter that stores to x[0] passes every other test
		 * here and then breaks the first kernel that uses x0 as a
		 * source of zero. */
		const uint32_t w[] = {
			cnir_addi(0, 0, 42),
			cnir_addi(5, 0, 1),
			cnir_add(6, 0, 5),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "x0 block failed");
		CHECK(c.x[0] == 0, "x0 accepted a write");
		CHECK(c.x[6] == 1, "x0 did not read as zero");
	}

	{
		/* Division corner cases RISC-V defines and C does not. */
		const uint32_t w[] = {
			cnir_addi(5, 0, 7),
			cnir_div(6, 5, 0),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "div by zero block failed");
		CHECK(c.x[6] == UINT64_MAX, "div by zero must give all ones");
	}

	{
		const uint32_t w[] = {
			cnir_lui(5, 0x00010),
			cnir_slli(6, 5, 4),
			cnir_srli(7, 5, 16),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "shift block failed");
		CHECK(c.x[5] == 0x10000u, "lui wrong");
		CHECK(c.x[6] == 0x100000u, "slli wrong");
		CHECK(c.x[7] == 1, "srli wrong");
	}

	{
		/* lui sign extends from bit 31 on RV64. */
		const uint32_t w[] = { cnir_lui(5, 0x80000) };
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "lui sign block failed");
		CHECK((int64_t)c.x[5] == INT64_C(-2147483648),
		      "lui did not sign extend");
	}
}

/*
 * The scalar completion added for roadmap 8.3a. Encoding agreement with
 * the assembler, checked above, says nothing about whether the
 * interpreter computes the right answer, so every new instruction is
 * executed here as well. The cases lean on the edges that C leaves
 * undefined or implementation defined, since those are where a plausible
 * looking implementation is wrong.
 */
static void check_scalar_completion(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;

	{	/* Logical and shift, register forms. */
		const uint32_t w[] = {
			cnir_addi(5, 0, 0x5A),
			cnir_addi(6, 0, 0x3C),
			cnir_and(7, 5, 6),
			cnir_or(8, 5, 6),
			cnir_xor(9, 5, 6),
			cnir_addi(10, 0, 4),
			cnir_sll(11, 5, 10),
			cnir_srl(12, 5, 10),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "logical block failed");
		CHECK(c.x[7] == (0x5A & 0x3C), "and wrong");
		CHECK(c.x[8] == (0x5A | 0x3C), "or wrong");
		CHECK(c.x[9] == (0x5A ^ 0x3C), "xor wrong");
		CHECK(c.x[11] == 0x5A0, "sll wrong");
		CHECK(c.x[12] == 0x5, "srl wrong");
	}

	{	/* Immediate forms. The immediate is sign extended, so
		 * andi with -1 must preserve all 64 bits and xori with -1
		 * must be a full width complement. */
		const uint32_t w[] = {
			cnir_addi(5, 0, -1),
			cnir_andi(6, 5, -1),
			cnir_xori(7, 5, -1),
			cnir_ori(8, 0, 42),
			cnir_andi(9, 5, 255),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "immediate block failed");
		CHECK(c.x[6] == UINT64_MAX, "andi sign extension wrong");
		CHECK(c.x[7] == 0, "xori with -1 is not a complement");
		CHECK(c.x[8] == 42, "ori wrong");
		CHECK(c.x[9] == 255, "andi masking wrong");
	}

	{	/* Arithmetic shift right must fill with the sign bit.
		 * Shifting a negative value right is implementation
		 * defined in C, so this is the case an interpreter gets
		 * wrong by writing the obvious expression. */
		const uint32_t w[] = {
			cnir_addi(5, 0, -256),
			cnir_srai(6, 5, 4),
			cnir_srli(7, 5, 4),
			cnir_addi(8, 0, 4),
			cnir_sra(9, 5, 8),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "shift block failed");
		CHECK((int64_t)c.x[6] == -16, "srai does not fill with sign");
		CHECK(c.x[7] == 0x0FFFFFFFFFFFFFF0ULL,
		      "srli must be logical, not arithmetic");
		CHECK((int64_t)c.x[9] == -16, "sra does not fill with sign");
	}

	{	/* Set less than, signed against unsigned. -1 is less than 1
		 * signed and greater unsigned, which is the whole point of
		 * having both. */
		const uint32_t w[] = {
			cnir_addi(5, 0, -1),
			cnir_addi(6, 0, 1),
			cnir_slt(7, 5, 6),
			cnir_sltu(8, 5, 6),
			cnir_slti(9, 5, 1),
			cnir_sltiu(10, 5, 1),
			cnir_sltiu(11, 0, 1),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "slt block failed");
		CHECK(c.x[7] == 1, "slt wrong");
		CHECK(c.x[8] == 0, "sltu treated the operand as signed");
		CHECK(c.x[9] == 1, "slti wrong");
		CHECK(c.x[10] == 0, "sltiu treated the operand as signed");
		CHECK(c.x[11] == 1, "sltiu of zero against one is seqz");
	}

	{	/* Division and remainder, including the three cases RISC-V
		 * defines and C leaves undefined. */
		const uint32_t w[] = {
			cnir_addi(5, 0, -7),
			cnir_addi(6, 0, 2),
			cnir_rem(7, 5, 6),
			cnir_divu(8, 5, 6),
			cnir_remu(9, 5, 6),
			cnir_rem(10, 5, 0),
			cnir_divu(11, 5, 0),
			cnir_remu(12, 5, 0),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "division block failed");
		CHECK((int64_t)c.x[7] == -1,
		      "rem must take the sign of the dividend");
		CHECK(c.x[8] == (UINT64_MAX - 6) / 2,
		      "divu treated the dividend as signed");
		CHECK(c.x[9] == (UINT64_MAX - 6) % 2, "remu wrong");
		CHECK((int64_t)c.x[10] == -7,
		      "rem by zero must give the dividend");
		CHECK(c.x[11] == UINT64_MAX, "divu by zero must give all ones");
		CHECK(c.x[12] == (uint64_t)-7,
		      "remu by zero must give the dividend");
	}

	{	/* Signed overflow: INT64_MIN / -1 and its remainder. Both
		 * trap on x86 if handed to the host, so a passing result
		 * here also proves the interpreter does not simply divide. */
		const uint32_t w[] = {
			cnir_addi(5, 0, 1),
			cnir_slli(5, 5, 63),
			cnir_addi(6, 0, -1),
			cnir_div(7, 5, 6),
			cnir_rem(8, 5, 6),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "overflow block failed");
		CHECK(c.x[7] == (uint64_t)INT64_MIN, "div overflow must wrap");
		CHECK(c.x[8] == 0, "rem on overflow must be zero");
	}

	{	/* Unsigned branches. -1 is above 1 unsigned, so bltu must
		 * not take a branch that bltu's signed twin would. */
		const uint32_t w[] = {
			cnir_addi(5, 0, -1),
			cnir_addi(6, 0, 1),
			cnir_addi(7, 0, 0),
			cnir_bltu(5, 6, 8),
			cnir_addi(7, 0, 1),
			cnir_addi(8, 0, 0),
			cnir_bgeu(5, 6, 8),
			cnir_addi(8, 0, 1),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "unsigned branch failed");
		CHECK(c.x[7] == 1, "bltu treated the operands as signed");
		CHECK(c.x[8] == 0, "bgeu treated the operands as signed");
	}
}

/*
 * The floating point completion. Sign injection and the comparisons are
 * the interesting ones: both have NaN behaviour that a naive
 * implementation gets wrong, and sign injection must not be written as
 * arithmetic.
 */
static void check_float_completion(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;
	float in[4];

	{	/* fsub, fdiv and fsqrt against known values. */
		in[0] = 7.5f; in[1] = 2.5f;
		const uint32_t w[] = {
			cnir_flw(1, 0, 10),
			cnir_flw(2, 4, 10),
			cnir_fsub_s(3, 1, 2),
			cnir_fdiv_s(4, 1, 2),
			cnir_fsqrt_s(5, 2),
			cnir_fmin_s(6, 1, 2),
			cnir_fmax_s(7, 1, 2),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)in;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "float block failed");
		CHECK(c.f[3].f == 5.0f, "fsub wrong");
		CHECK(c.f[4].f == 3.0f, "fdiv wrong");
		CHECK(fabsf(c.f[5].f - sqrtf(2.5f)) < 1e-6f, "fsqrt wrong");
		CHECK(c.f[6].f == 2.5f, "fmin wrong");
		CHECK(c.f[7].f == 7.5f, "fmax wrong");
	}

	{	/* Sign injection, including a NaN source. fneg on a NaN
		 * must flip the sign and leave the payload alone, which a
		 * multiply by minus one does not guarantee. */
		uint32_t nan_bits = 0x7FC00042u;   /* quiet NaN, payload 0x42 */
		memcpy(&in[0], &nan_bits, 4);
		in[1] = -3.0f;
		in[2] = 5.0f;
		const uint32_t w[] = {
			cnir_flw(1, 0, 10),
			cnir_flw(2, 4, 10),
			cnir_flw(3, 8, 10),
			cnir_fneg_s(4, 1),
			cnir_fabs_s(5, 2),
			cnir_fmv_s(6, 2),
			cnir_fsgnj_s(7, 3, 2),
			cnir_fsgnjx_s(8, 2, 2),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)in;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "sign block failed");
		CHECK(c.f[4].u == (nan_bits | 0x80000000u),
		      "fneg must flip the sign of a NaN and keep the payload");
		CHECK(c.f[5].f == 3.0f, "fabs wrong");
		CHECK(c.f[6].f == -3.0f, "fmv wrong");
		CHECK(c.f[7].f == -5.0f, "fsgnj must take the sign of rs2");
		CHECK(c.f[8].f == 3.0f, "fsgnjx of a value with itself is fabs");
	}

	{	/* Comparisons write an integer register, and every one of
		 * them is false when an operand is NaN, feq included. */
		uint32_t nan_bits = 0x7FC00000u;
		in[0] = 1.0f;
		in[1] = 2.0f;
		memcpy(&in[2], &nan_bits, 4);
		const uint32_t w[] = {
			cnir_flw(1, 0, 10),
			cnir_flw(2, 4, 10),
			cnir_flw(3, 8, 10),
			cnir_flt_s(5, 1, 2),
			cnir_fle_s(6, 1, 1),
			cnir_feq_s(7, 1, 1),
			cnir_flt_s(8, 3, 1),
			cnir_fle_s(9, 3, 1),
			cnir_feq_s(11, 3, 3),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)in;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "compare failed");
		CHECK(c.x[5] == 1, "flt wrong");
		CHECK(c.x[6] == 1, "fle wrong");
		CHECK(c.x[7] == 1, "feq wrong");
		CHECK(c.x[8] == 0, "flt against NaN must be false");
		CHECK(c.x[9] == 0, "fle against NaN must be false");
		CHECK(c.x[11] == 0, "feq of NaN with itself must be false");
	}

	{	/* fmin and fmax follow IEEE minNum: a quiet NaN operand is
		 * ignored rather than propagated. */
		uint32_t nan_bits = 0x7FC00000u;
		memcpy(&in[0], &nan_bits, 4);
		in[1] = 4.0f;
		const uint32_t w[] = {
			cnir_flw(1, 0, 10),
			cnir_flw(2, 4, 10),
			cnir_fmin_s(3, 1, 2),
			cnir_fmax_s(4, 1, 2),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)in;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "minmax failed");
		CHECK(c.f[3].f == 4.0f, "fmin must ignore a quiet NaN");
		CHECK(c.f[4].f == 4.0f, "fmax must ignore a quiet NaN");
	}
}

static void check_branches(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;

	/* A counted loop: x5 = 5, decrement to zero, count iterations in
	 * x6. Exercises bne and a negative displacement together, which is
	 * the combination the kernels depend on. */
	const uint32_t w[] = {
		cnir_addi(5, 0, 5),
		cnir_addi(6, 0, 0),
		/* loop: */
		cnir_addi(5, 5, -1),
		cnir_addi(6, 6, 1),
		cnir_bne(5, 0, -8),
	};
	CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "loop failed");
	CHECK(c.x[6] == 5, "loop ran the wrong number of times");

	const uint32_t w2[] = {
		cnir_addi(5, 0, -1),
		cnir_addi(6, 0, 1),
		cnir_addi(7, 0, 0),
		cnir_blt(5, 6, 8),      /* taken, skips the next word */
		cnir_addi(7, 0, 99),
		cnir_addi(8, 0, 0),
		cnir_bge(5, 6, 8),      /* not taken: -1 >= 1 is false */
		cnir_addi(8, 0, 7),
	};
	CHECK(RUN(c, w2) == CNUASIR_EXEC_OK, "signed branch block failed");
	CHECK(c.x[7] == 0, "blt compared unsigned");
	CHECK(c.x[8] == 7, "bge compared unsigned");
}

static void check_memory(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;
	int32_t buf[4] = { -1, 2, 3, 4 };
	float fbuf[2] = { 1.5f, 0.0f };

	{
		const uint32_t w[] = {
			cnir_lw(6, 0, 10),      /* buf[0], negative */
			cnir_lw(7, 8, 10),      /* buf[2] */
			cnir_addi(8, 0, 55),
			cnir_sw(8, 12, 10),     /* buf[3] = 55 */
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)buf;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "lw/sw block failed");
		CHECK((int64_t)c.x[6] == -1, "lw did not sign extend");
		CHECK(c.x[7] == 3, "lw offset wrong");
		CHECK(buf[3] == 55, "sw wrong");
	}

	{
		const uint32_t w[] = {
			cnir_flw(1, 0, 10),
			cnir_fadd_s(2, 1, 1),
			cnir_fsw(2, 4, 10),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)fbuf;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "flw/fsw failed");
		CHECK(fbuf[1] == 3.0f, "fadd.s or fsw wrong");
	}
}

static void check_float_convert(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;

	const uint32_t w[] = {
		cnir_addi(5, 0, -3),
		cnir_fcvt_s_w(1, 5),
		cnir_fmul_s(2, 1, 1),
		cnir_fcvt_w_s(6, 2, CNIR_RM_RTZ),
	};
	CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "convert block failed");
	CHECK(c.f[1].f == -3.0f, "fcvt.s.w wrong");
	CHECK(c.f[2].f == 9.0f, "fmul.s wrong");
	CHECK((int64_t)c.x[6] == 9, "fcvt.w.s wrong");

	/* fcvt.w.s saturates rather than wrapping. Casting the same value
	 * to int32_t in C would be undefined, which is exactly why the
	 * interpreter must not do that. */
	const uint32_t w2[] = {
		cnir_lui(5, 0x4F000),           /* 0x4F000000 = 2.147484e9f */
		cnir_addi(7, 0, 0),
		cnir_sw(5, 0, 10),
		cnir_flw(1, 0, 10),
		cnir_fcvt_w_s(6, 1, CNIR_RM_RTZ),
	};
	uint32_t scratch = 0;
	LOAD(c, w2);
	c.x[10] = (uint64_t)(uintptr_t)&scratch;
	CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "saturation block failed");
	CHECK((int64_t)c.x[6] == INT32_MAX, "fcvt.w.s did not saturate");
}

static void check_vector(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;
	const unsigned VT = CNIR_VTYPE_E32M1_TA_MA;

	{
		/* vsetvli clamps the requested length to VLMAX and returns
		 * what it granted. A kernel that assumed it got what it
		 * asked for would run off the end of its buffer. */
		const uint32_t w[] = {
			cnir_addi(5, 0, 1000),
			cnir_vsetvli(6, 5, VT),
			cnir_addi(7, 0, 3),
			cnir_vsetvli(8, 7, VT),
			cnir_vsetvli(9, 0, VT),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_OK, "vsetvli block failed");
		CHECK(c.x[6] == CNUASIR_VLMAX, "vsetvli did not clamp to VLMAX");
		CHECK(c.x[8] == 3, "vsetvli did not honour a short request");
		CHECK(c.x[9] == CNUASIR_VLMAX, "vsetvli x0 did not give VLMAX");
	}

	{
		/* SEW=64 is a legal RVV encoding outside the subset. It has
		 * to be refused, not silently treated as SEW=32. */
		const uint32_t w[] = { cnir_vsetvli(5, 0, 0xD8u) };
		CHECK(RUN(c, w) == CNUASIR_EXEC_ERR_VTYPE,
		      "SEW=64 was accepted");
	}

	{
		/* LMUL=2 likewise: it would make each operand two registers
		 * wide and silently halve the work done. */
		const uint32_t w[] = { cnir_vsetvli(5, 0, 0xD1u) };
		CHECK(RUN(c, w) == CNUASIR_EXEC_ERR_VTYPE,
		      "LMUL=2 was accepted");
	}

	{
		/* Tail undisturbed and mask undisturbed are outside the
		 * subset. They are worth refusing rather than ignoring: a
		 * program written for tu expects the interpreter to preserve
		 * the tail of a destination it only partly writes, and an
		 * interpreter that quietly ran it as ta would be wrong only
		 * in the last few elements. */
		const uint32_t w[] = { cnir_vsetvli(5, 0, 0x90u) };
		CHECK(RUN(c, w) == CNUASIR_EXEC_ERR_VTYPE,
		      "tail undisturbed was accepted");
		const uint32_t w2[] = { cnir_vsetvli(5, 0, 0x50u) };
		CHECK(RUN(c, w2) == CNUASIR_EXEC_ERR_VTYPE,
		      "mask undisturbed was accepted");
	}

	{
		float a[CNUASIR_VLMAX], b[CNUASIR_VLMAX], out[CNUASIR_VLMAX];
		/* Chosen so that no lane has a[i] + b[i] equal to
		 * a[i] * b[i]. With the obvious a[i] = i, b[i] = i/2 the
		 * two coincide at i = 3, and a multiply implemented as an
		 * add passes. */
		for (unsigned i = 0; i < CNUASIR_VLMAX; i++) {
			a[i] = (float)i + 1.0f;
			b[i] = 0.25f * ((float)i + 3.0f);
			out[i] = -1.0f;
		}
		const uint32_t w[] = {
			cnir_vsetvli(5, 0, VT),
			cnir_vle32(1, 10, CNIR_UNMASKED),
			cnir_vle32(2, 11, CNIR_UNMASKED),
			cnir_vfadd_vv(3, 1, 2),
			cnir_vfmul_vv(4, 1, 2),
			cnir_vfmacc_vv(3, 1, 2),
			cnir_vse32(3, 12, CNIR_UNMASKED),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)a;
		c.x[11] = (uint64_t)(uintptr_t)b;
		c.x[12] = (uint64_t)(uintptr_t)out;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "vector block failed");

		int ok = 1;
		for (unsigned i = 0; i < CNUASIR_VLMAX; i++) {
			float want = (a[i] + b[i]) + a[i] * b[i];
			if (out[i] != want)
				ok = 0;
		}
		CHECK(ok, "vfadd.vv or vfmacc.vv wrong");

		ok = 1;
		for (unsigned i = 0; i < CNUASIR_VLMAX; i++)
			if (c.v[4][i].f != a[i] * b[i])
				ok = 0;
		CHECK(ok, "vfmul.vv wrong");
	}

	{
		/* Strided access with a negative stride, which is what a
		 * reversed traversal needs and where a stride handled as
		 * unsigned goes wrong. */
		float src[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
		float dst[4] = { 0, 0, 0, 0 };
		const uint32_t w[] = {
			cnir_addi(5, 0, 4),
			cnir_vsetvli(6, 5, VT),
			cnir_addi(7, 0, -4),
			cnir_vlse32(1, 10, 7, CNIR_UNMASKED),
			cnir_vse32(1, 11, CNIR_UNMASKED),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)&src[3];
		c.x[11] = (uint64_t)(uintptr_t)dst;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "strided block failed");
		CHECK(dst[0] == 4.0f && dst[1] == 3.0f && dst[2] == 2.0f &&
		      dst[3] == 1.0f, "vlse32.v with a negative stride wrong");
	}

	{
		/* Masks: compare, then merge under the mask it produced. */
		float a[4] = { 1.0f, 5.0f, 2.0f, 9.0f };
		float b[4] = { 3.0f, 3.0f, 3.0f, 3.0f };
		float dst[4] = { 0, 0, 0, 0 };
		const uint32_t w[] = {
			cnir_addi(5, 0, 4),
			cnir_vsetvli(6, 5, VT),
			cnir_vle32(1, 10, CNIR_UNMASKED),
			cnir_vle32(2, 11, CNIR_UNMASKED),
			cnir_vmflt_vv(0, 1, 2),          /* v0 = a < b */
			cnir_vmerge_vvm(3, 2, 1),        /* pick a where set */
			cnir_vse32(3, 12, CNIR_UNMASKED),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)a;
		c.x[11] = (uint64_t)(uintptr_t)b;
		c.x[12] = (uint64_t)(uintptr_t)dst;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "mask block failed");
		CHECK(dst[0] == 1.0f && dst[1] == 3.0f && dst[2] == 2.0f &&
		      dst[3] == 3.0f, "vmflt.vv or vmerge.vvm wrong");
	}

	{
		/* Reduction, including its scalar seed. */
		float a[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
		float out = -1.0f;
		const uint32_t w[] = {
			cnir_addi(5, 0, 4),
			cnir_vsetvli(6, 5, VT),
			cnir_vle32(1, 10, CNIR_UNMASKED),
			cnir_addi(7, 0, 100),
			cnir_fcvt_s_w(1, 7),
			cnir_vfmv_v_f(2, 1),             /* seed = 100 */
			cnir_vfredusum_vs(3, 1, 2),
			cnir_vfmv_f_s(4, 3),
			cnir_fsw(4, 0, 11),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)a;
		c.x[11] = (uint64_t)(uintptr_t)&out;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "reduce block failed");
		CHECK(out == 110.0f, "vfredusum.vs ignored its scalar seed");
	}

	{
		/* Integer vector arithmetic and the splat forms. */
		int32_t a[4] = { 1, 2, 3, 4 };
		int32_t dst[4] = { 0, 0, 0, 0 };
		const uint32_t w[] = {
			cnir_addi(5, 0, 4),
			cnir_vsetvli(6, 5, VT),
			cnir_vle32(1, 10, CNIR_UNMASKED),
			cnir_addi(7, 0, 10),
			cnir_vmv_v_x(2, 7),
			cnir_vadd_vv(3, 1, 2),
			cnir_vmul_vx(4, 3, 7),
			cnir_vse32(4, 11, CNIR_UNMASKED),
			cnir_vmv_x_s(8, 4),
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)a;
		c.x[11] = (uint64_t)(uintptr_t)dst;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "int vector failed");
		CHECK(dst[0] == 110 && dst[3] == 140, "vadd.vv or vmul.vx wrong");
		CHECK((int64_t)c.x[8] == 110, "vmv.x.s wrong");
	}

	{
		/* Elements beyond vl must not be written. A kernel relies on
		 * this when its last iteration is short. */
		float a[CNUASIR_VLMAX];
		for (unsigned i = 0; i < CNUASIR_VLMAX; i++)
			a[i] = 7.0f;
		const uint32_t w[] = {
			cnir_vsetvli(5, 0, VT),
			cnir_addi(6, 0, 100),
			cnir_fcvt_s_w(1, 6),
			cnir_vfmv_v_f(2, 1),             /* all lanes = 100 */
			cnir_addi(7, 0, 2),
			cnir_vsetvli(8, 7, VT),          /* vl = 2 */
			cnir_vle32(3, 10, CNIR_UNMASKED),
			cnir_vfadd_vv(2, 3, 3),          /* writes 2 lanes */
		};
		LOAD(c, w);
		c.x[10] = (uint64_t)(uintptr_t)a;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_OK, "tail block failed");
		CHECK(c.v[2][0].f == 14.0f && c.v[2][1].f == 14.0f,
		      "active lanes not written");
		CHECK(c.v[2][2].f == 100.0f,
		      "an element past vl was overwritten");
	}
}

/* ------------------------------------------------------------------ */
/* Group 3: the shipped kernels against a C reference                  */
/* ------------------------------------------------------------------ */

static uint64_t p(const void *x) { return (uint64_t)(uintptr_t)x; }

/*
 * The kernels are executed through the interpreter directly rather than
 * through the backend's shared object, so that a failure here is a
 * failure of the kernel or the interpreter and not of backend selection,
 * which compute_so_smoke already covers.
 */
static enum cnuasir_exec_status run_kernel_direct(enum cnuasir_kernel_id id,
						  const uint64_t *args,
						  size_t n_args)
{
	const struct cnuasir_kernel *k = cnuasir_kernel(id);
	struct cnuasir_header hdr;
	struct cnuasir_cpu cpu;

	if (!k)
		return CNUASIR_EXEC_ERR_ILLEGAL;
	if (cnuasir_parse(k->obj, k->size, &hdr) != CNUASIR_OK)
		return CNUASIR_EXEC_ERR_ILLEGAL;

	cnuasir_cpu_init(&cpu, cnuasir_text(k->obj, k->size), hdr.text_size, 0);

	/*
	 * Poison every register the calling convention does not define.
	 * cnuasir_cpu_init zeroes the whole machine, which is convenient
	 * and also hides a class of kernel bug: a kernel that forgets to
	 * initialise its accumulator works perfectly on a zeroed machine
	 * and fails on a real device, or on the second call in a process
	 * that reuses state. Poisoning makes that bug fail here instead.
	 */
	for (unsigned r = 5; r < CNUASIR_NREG; r++)
		cpu.x[r] = UINT64_C(0xDEADBEEFDEADBEEF);
	for (unsigned r = 0; r < CNUASIR_NREG; r++) {
		cpu.f[r].u = 0x7FC00000u;                /* quiet NaN */
		for (unsigned e = 0; e < CNUASIR_VLMAX; e++)
			cpu.v[r][e].u = 0x7FC00000u;
	}

	for (size_t i = 0; i < n_args; i++)
		cpu.x[10 + i] = args[i];
	return cnuasir_run(&cpu);
}

static void check_kernels_valid(void)
{
	for (int i = 0; i < CNUASIR_KERNEL_COUNT; i++) {
		const struct cnuasir_kernel *k =
			cnuasir_kernel((enum cnuasir_kernel_id)i);
		char msg[128];

		snprintf(msg, sizeof(msg), "kernel %d not built", i);
		CHECK(k != NULL, msg);
		if (!k)
			continue;

		/* The shipped kernels must pass the same header validation
		 * that a caller's program does. Anything else would mean the
		 * backend trusts its own output more than its input. */
		snprintf(msg, sizeof(msg), "kernel %d fails cnuasir_parse", i);
		CHECK(cnuasir_parse(k->obj, k->size, NULL) == CNUASIR_OK, msg);
	}
}

static void check_vector_kernels(void)
{
	static const size_t sizes[] = { 0, 1, 5, CNUASIR_VLMAX,
					CNUASIR_VLMAX + 1, 1031 };

	for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
		size_t n = sizes[s];
		size_t alloc = n ? n : 1;
		float *a = malloc(alloc * sizeof(float));
		float *b = malloc(alloc * sizeof(float));
		float *out = malloc(alloc * sizeof(float));
		char msg[128];

		if (!a || !b || !out) {
			CHECK(0, "allocation failed");
			free(a); free(b); free(out);
			return;
		}

		for (size_t i = 0; i < n; i++) {
			a[i] = (float)((int)(i % 17) - 8) * 0.25f;
			b[i] = (float)((int)(i % 11) - 5) * 0.5f;
			out[i] = -12345.0f;
		}

		const uint64_t add_args[4] = { p(out), p(a), p(b), n };
		snprintf(msg, sizeof(msg), "vector_add failed at n=%zu", n);
		CHECK(run_kernel_direct(CNUASIR_KERNEL_VECTOR_ADD,
					add_args, 4) == CNUASIR_EXEC_OK, msg);
		int ok = 1;
		for (size_t i = 0; i < n; i++)
			if (out[i] != a[i] + b[i])
				ok = 0;
		snprintf(msg, sizeof(msg), "vector_add wrong at n=%zu", n);
		CHECK(ok, msg);

		float alpha = 2.5f;
		for (size_t i = 0; i < n; i++)
			out[i] = -12345.0f;
		const uint64_t sc_args[4] = { p(out), p(a), p(&alpha), n };
		snprintf(msg, sizeof(msg), "vector_scale failed at n=%zu", n);
		CHECK(run_kernel_direct(CNUASIR_KERNEL_VECTOR_SCALE,
					sc_args, 4) == CNUASIR_EXEC_OK, msg);
		ok = 1;
		for (size_t i = 0; i < n; i++)
			if (out[i] != alpha * a[i])
				ok = 0;
		snprintf(msg, sizeof(msg), "vector_scale wrong at n=%zu", n);
		CHECK(ok, msg);

		float dot = -12345.0f;
		const uint64_t dot_args[4] = { p(a), p(b), n, p(&dot) };
		snprintf(msg, sizeof(msg), "vector_dot failed at n=%zu", n);
		CHECK(run_kernel_direct(CNUASIR_KERNEL_VECTOR_DOT,
					dot_args, 4) == CNUASIR_EXEC_OK, msg);
		double ref = 0.0;
		for (size_t i = 0; i < n; i++)
			ref += (double)a[i] * (double)b[i];
		snprintf(msg, sizeof(msg), "vector_dot wrong at n=%zu", n);
		CHECK(close_enough(dot, (float)ref, 1e-4f, 1e-5f), msg);

		free(a); free(b); free(out);
	}
}

static void check_sgemm_kernel(void)
{
	/* Deliberately not square, and with leading dimensions larger than
	 * the extents, so a kernel that confuses a stride with a count
	 * fails here rather than silently on the caller's data. */
	const int M = 5, N = 19, K = 7;
	const int lda = K + 3, ldb = N + 2, ldc = N + 4;

	float *A = malloc((size_t)M * lda * sizeof(float));
	float *B = malloc((size_t)K * ldb * sizeof(float));
	float *C = malloc((size_t)M * ldc * sizeof(float));
	float *ref = malloc((size_t)M * ldc * sizeof(float));

	if (!A || !B || !C || !ref) {
		CHECK(0, "allocation failed");
		goto out;
	}

	for (int i = 0; i < M * lda; i++)
		A[i] = (float)((i % 13) - 6) * 0.5f;
	for (int i = 0; i < K * ldb; i++)
		B[i] = (float)((i % 9) - 4) * 0.25f;
	for (int i = 0; i < M * ldc; i++)
		C[i] = ref[i] = (float)((i % 7) - 3);

	const float alpha = 1.5f, beta = -0.75f;

	for (int i = 0; i < M; i++)
		for (int j = 0; j < N; j++) {
			double acc = 0.0;
			for (int k = 0; k < K; k++)
				acc += (double)A[i * lda + k] *
				       (double)B[k * ldb + j];
			ref[i * ldc + j] = alpha * (float)acc +
					   beta * ref[i * ldc + j];
		}

	float a = alpha, bt = beta;
	const uint64_t args[12] = {
		(uint64_t)M, (uint64_t)N, (uint64_t)K, p(&a),
		p(A), (uint64_t)lda, p(B), (uint64_t)ldb,
		p(&bt), p(C), (uint64_t)ldc, 0,
	};
	CHECK(run_kernel_direct(CNUASIR_KERNEL_SGEMM, args, 12) ==
	      CNUASIR_EXEC_OK, "sgemm kernel failed");

	int ok = 1, padded = 1;
	for (int i = 0; i < M; i++) {
		for (int j = 0; j < N; j++)
			if (!close_enough(C[i * ldc + j], ref[i * ldc + j],
					  1e-4f, 1e-5f))
				ok = 0;
		/* The columns between N and ldc belong to the caller and
		 * must be untouched. */
		for (int j = N; j < ldc; j++)
			if (C[i * ldc + j] != ref[i * ldc + j])
				padded = 0;
	}
	CHECK(ok, "sgemm kernel wrong");
	CHECK(padded, "sgemm wrote past column N into the row padding");

	/* beta == 0 must ignore C entirely rather than multiply it, so a C
	 * holding a NaN still gives a finite answer. */
	for (int i = 0; i < M * ldc; i++)
		C[i] = NAN;
	float zero = 0.0f;
	const uint64_t args0[12] = {
		(uint64_t)M, (uint64_t)N, (uint64_t)K, p(&a),
		p(A), (uint64_t)lda, p(B), (uint64_t)ldb,
		p(&zero), p(C), (uint64_t)ldc, 1,
	};
	CHECK(run_kernel_direct(CNUASIR_KERNEL_SGEMM, args0, 12) ==
	      CNUASIR_EXEC_OK, "sgemm with beta zero failed");
	int finite = 1;
	for (int i = 0; i < M; i++)
		for (int j = 0; j < N; j++)
			if (isnan(C[i * ldc + j]))
				finite = 0;
	CHECK(finite, "beta zero multiplied C instead of ignoring it");

	/* A zero extent must do nothing at all, not loop forever. */
	const uint64_t args_empty[12] = {
		0, (uint64_t)N, (uint64_t)K, p(&a),
		p(A), (uint64_t)lda, p(B), (uint64_t)ldb,
		p(&bt), p(C), (uint64_t)ldc, 1,
	};
	CHECK(run_kernel_direct(CNUASIR_KERNEL_SGEMM, args_empty, 12) ==
	      CNUASIR_EXEC_OK, "sgemm with M zero failed");

out:
	free(A); free(B); free(C); free(ref);
}

/* ------------------------------------------------------------------ */
/* Group 4: bad programs                                               */
/* ------------------------------------------------------------------ */

static void check_refusals(void)
{
	uint8_t text[512];
	struct cnuasir_cpu c;

	{
		/* An unconditional branch to itself. Without a budget this
		 * would hang the caller's thread, which is the failure mode
		 * a compute backend must never have. */
		const uint32_t w[] = { cnir_jal(CNIR_X0, 0) };
		LOAD(c, w);
		c.step_limit = 10000;
		CHECK(cnuasir_run(&c) == CNUASIR_EXEC_ERR_STEP_LIMIT,
		      "an endless loop was not stopped");
	}

	{
		/* ecall: a real RV64 instruction, deliberately outside the
		 * subset. Refusing it is what keeps the interpreter from
		 * acquiring a system call interface by accident. */
		const uint32_t w[] = { 0x00000073u };
		CHECK(RUN(c, w) == CNUASIR_EXEC_ERR_ILLEGAL,
		      "ecall was not refused");
	}

	{
		/* A compressed instruction. The C extension is out of scope
		 * and its 16-bit width would desynchronise the decoder. */
		const uint32_t w[] = { 0x00000001u };
		CHECK(RUN(c, w) == CNUASIR_EXEC_ERR_ILLEGAL,
		      "a compressed instruction was not refused");
	}

	{
		/* A branch that leaves the text. */
		const uint32_t w[] = { cnir_bne(0, 0, 0), cnir_jal(CNIR_X0, 400) };
		CHECK(RUN(c, w) == CNUASIR_EXEC_ERR_PC,
		      "a jump outside the text was not caught");
	}

	{
		/* Indexed loads are gather, explicitly out of the subset. */
		const uint32_t w[] = {
			cnir_i(0x07, 1, 6, 10, 0) | (UINT32_C(1) << 25) |
				(UINT32_C(3) << 26),
		};
		CHECK(RUN(c, w) == CNUASIR_EXEC_ERR_ILLEGAL,
		      "an indexed load was not refused");
	}
}

/* ------------------------------------------------------------------ */

int main(void)
{
	printf("CnuasIR interpreter smoke test\n");

	int ran_toolchain = check_encoder_against_assembler();
	check_scalar_integer();
	check_scalar_completion();
	check_float_completion();
	check_branches();
	check_memory();
	check_float_convert();
	check_vector();
	check_kernels_valid();
	check_vector_kernels();
	check_sgemm_kernel();
	check_refusals();

	printf("\n%d checks, %d failures%s\n", g_checks, g_fail,
	       ran_toolchain ? "" : " (encoder cross-check skipped)");
	return g_fail ? 1 : 0;
}
