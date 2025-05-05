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

