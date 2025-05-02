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
