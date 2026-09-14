/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR instruction encoder.
 *
 * Builds the words of the v0.1 subset. Used by the kernels the backend
 * ships and by the interpreter's tests.
 *
 * Why encode rather than assemble. The kernels could be written as .S
 * files and assembled at build time, but that would make the backend's
 * capabilities depend on whether a RISC-V toolchain happens to be
 * installed, so the same source would produce different artefacts on
 * different machines. Encoding in C removes the build dependency
 * entirely. The cost is that the encoder itself could be wrong, which is
 * why the test suite assembles the equivalent .S and compares, whenever
 * a toolchain is present, and skips rather than passes when it is not.
 *
 * Every field is masked on the way in. An out of range register or
 * immediate then corrupts only its own field instead of silently
 * changing the opcode of the instruction next to it, which is the kind
 * of bug that costs an afternoon.
 */
#ifndef CNUASIR_ENCODE_H
#define CNUASIR_ENCODE_H

#include <stdint.h>

#define CNIR_M(v, bits) ((uint32_t)(v) & ((UINT32_C(1) << (bits)) - 1u))

/* ---- Base formats ------------------------------------------------- */

static inline uint32_t cnir_r(unsigned op, unsigned rd, unsigned f3,
			      unsigned rs1, unsigned rs2, unsigned f7)
{
	return CNIR_M(op, 7) | (CNIR_M(rd, 5) << 7) | (CNIR_M(f3, 3) << 12) |
	       (CNIR_M(rs1, 5) << 15) | (CNIR_M(rs2, 5) << 20) |
	       (CNIR_M(f7, 7) << 25);
}

static inline uint32_t cnir_i(unsigned op, unsigned rd, unsigned f3,
			      unsigned rs1, int32_t imm)
{
	return CNIR_M(op, 7) | (CNIR_M(rd, 5) << 7) | (CNIR_M(f3, 3) << 12) |
	       (CNIR_M(rs1, 5) << 15) | (CNIR_M(imm, 12) << 20);
}

static inline uint32_t cnir_s(unsigned op, unsigned f3, unsigned rs1,
			      unsigned rs2, int32_t imm)
{
	uint32_t u = CNIR_M(imm, 12);
	return CNIR_M(op, 7) | ((u & 0x1Fu) << 7) | (CNIR_M(f3, 3) << 12) |
	       (CNIR_M(rs1, 5) << 15) | (CNIR_M(rs2, 5) << 20) |
	       ((u >> 5) << 25);
}

static inline uint32_t cnir_b(unsigned op, unsigned f3, unsigned rs1,
			      unsigned rs2, int32_t imm)
{
	uint32_t u = CNIR_M(imm, 13);
	return CNIR_M(op, 7) |
	       (((u >> 11) & 1u) << 7) | (((u >> 1) & 0xFu) << 8) |
	       (CNIR_M(f3, 3) << 12) | (CNIR_M(rs1, 5) << 15) |
	       (CNIR_M(rs2, 5) << 20) |
	       (((u >> 5) & 0x3Fu) << 25) | (((u >> 12) & 1u) << 31);
}

/* ---- Scalar ------------------------------------------------------- */

#define CNIR_X0 0u

static inline uint32_t cnir_addi(unsigned rd, unsigned rs1, int32_t imm)
{ return cnir_i(0x13, rd, 0, rs1, imm); }
static inline uint32_t cnir_slli(unsigned rd, unsigned rs1, unsigned sh)
{ return cnir_i(0x13, rd, 1, rs1, (int32_t)CNIR_M(sh, 6)); }
static inline uint32_t cnir_srli(unsigned rd, unsigned rs1, unsigned sh)
{ return cnir_i(0x13, rd, 5, rs1, (int32_t)CNIR_M(sh, 6)); }
static inline uint32_t cnir_add(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 0, rs1, rs2, 0x00); }
static inline uint32_t cnir_sub(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 0, rs1, rs2, 0x20); }
static inline uint32_t cnir_mul(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 0, rs1, rs2, 0x01); }
static inline uint32_t cnir_mulh(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 1, rs1, rs2, 0x01); }
static inline uint32_t cnir_div(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 4, rs1, rs2, 0x01); }
static inline uint32_t cnir_slti(unsigned rd, unsigned rs1, int32_t imm)
{ return cnir_i(0x13, rd, 2, rs1, imm); }
static inline uint32_t cnir_sltiu(unsigned rd, unsigned rs1, int32_t imm)
{ return cnir_i(0x13, rd, 3, rs1, imm); }
static inline uint32_t cnir_xori(unsigned rd, unsigned rs1, int32_t imm)
{ return cnir_i(0x13, rd, 4, rs1, imm); }
static inline uint32_t cnir_ori(unsigned rd, unsigned rs1, int32_t imm)
{ return cnir_i(0x13, rd, 6, rs1, imm); }
static inline uint32_t cnir_andi(unsigned rd, unsigned rs1, int32_t imm)
{ return cnir_i(0x13, rd, 7, rs1, imm); }
/* srai sets bit 10 of the immediate field, which is funct6 0b010000. */
static inline uint32_t cnir_srai(unsigned rd, unsigned rs1, unsigned sh)
{ return cnir_i(0x13, rd, 5, rs1, (int32_t)(CNIR_M(sh, 6) | (0x10u << 6))); }
static inline uint32_t cnir_sll(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 1, rs1, rs2, 0x00); }
static inline uint32_t cnir_slt(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 2, rs1, rs2, 0x00); }
static inline uint32_t cnir_sltu(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 3, rs1, rs2, 0x00); }
static inline uint32_t cnir_xor(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 4, rs1, rs2, 0x00); }
static inline uint32_t cnir_srl(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 5, rs1, rs2, 0x00); }
static inline uint32_t cnir_or(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 6, rs1, rs2, 0x00); }
static inline uint32_t cnir_and(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 7, rs1, rs2, 0x00); }
static inline uint32_t cnir_sra(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 5, rs1, rs2, 0x20); }
static inline uint32_t cnir_divu(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 5, rs1, rs2, 0x01); }
static inline uint32_t cnir_rem(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 6, rs1, rs2, 0x01); }
static inline uint32_t cnir_remu(unsigned rd, unsigned rs1, unsigned rs2)
{ return cnir_r(0x33, rd, 7, rs1, rs2, 0x01); }
static inline uint32_t cnir_lui(unsigned rd, uint32_t imm20)
{ return 0x37u | (CNIR_M(rd, 5) << 7) | (CNIR_M(imm20, 20) << 12); }
static inline uint32_t cnir_lw(unsigned rd, int32_t imm, unsigned rs1)
{ return cnir_i(0x03, rd, 2, rs1, imm); }
static inline uint32_t cnir_sw(unsigned rs2, int32_t imm, unsigned rs1)
{ return cnir_s(0x23, 2, rs1, rs2, imm); }
static inline uint32_t cnir_beq(unsigned rs1, unsigned rs2, int32_t off)
{ return cnir_b(0x63, 0, rs1, rs2, off); }
static inline uint32_t cnir_bne(unsigned rs1, unsigned rs2, int32_t off)
{ return cnir_b(0x63, 1, rs1, rs2, off); }
static inline uint32_t cnir_blt(unsigned rs1, unsigned rs2, int32_t off)
{ return cnir_b(0x63, 4, rs1, rs2, off); }
static inline uint32_t cnir_bltu(unsigned rs1, unsigned rs2, int32_t off)
{ return cnir_b(0x63, 6, rs1, rs2, off); }
static inline uint32_t cnir_bgeu(unsigned rs1, unsigned rs2, int32_t off)
{ return cnir_b(0x63, 7, rs1, rs2, off); }
static inline uint32_t cnir_bge(unsigned rs1, unsigned rs2, int32_t off)
{ return cnir_b(0x63, 5, rs1, rs2, off); }

static inline uint32_t cnir_jal(unsigned rd, int32_t off)
{
	uint32_t u = CNIR_M(off, 21);
	return 0x6Fu | (CNIR_M(rd, 5) << 7) |
	       (((u >> 12) & 0xFFu) << 12) | (((u >> 11) & 1u) << 20) |
	       (((u >> 1) & 0x3FFu) << 21) | (((u >> 20) & 1u) << 31);
}
static inline uint32_t cnir_jalr(unsigned rd, unsigned rs1, int32_t imm)
{ return cnir_i(0x67, rd, 0, rs1, imm); }

/* The whole of a kernel's exit sequence. x1 is preloaded with the size of
 * the text, so returning to it is what stops the interpreter. */
static inline uint32_t cnir_ret(void) { return cnir_jalr(CNIR_X0, 1, 0); }

/* ---- Scalar floating point ---------------------------------------- */

#define CNIR_RM_RNE 0u
#define CNIR_RM_RTZ 1u
#define CNIR_RM_DYN 7u

static inline uint32_t cnir_flw(unsigned fd, int32_t imm, unsigned rs1)
{ return cnir_i(0x07, fd, 2, rs1, imm); }
static inline uint32_t cnir_fsw(unsigned fs2, int32_t imm, unsigned rs1)
{ return cnir_s(0x27, 2, rs1, fs2, imm); }
/* Arithmetic uses the dynamic rounding mode, which is what an assembler
 * emits when no mode is written and therefore what a compiled kernel
 * carries. Only fcvt.w.s takes an explicit mode here, because rounding
 * toward zero is the C cast semantics a kernel actually wants. */
static inline uint32_t cnir_fadd_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, CNIR_RM_DYN, fs1, fs2, 0x00); }
static inline uint32_t cnir_fmul_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, CNIR_RM_DYN, fs1, fs2, 0x08); }
static inline uint32_t cnir_fsub_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, CNIR_RM_DYN, fs1, fs2, 0x04); }
static inline uint32_t cnir_fdiv_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, CNIR_RM_DYN, fs1, fs2, 0x0C); }
static inline uint32_t cnir_fsqrt_s(unsigned fd, unsigned fs1)
{ return cnir_r(0x53, fd, CNIR_RM_DYN, fs1, 0, 0x2C); }
/* The sign injection group. funct3 selects the mode and is not a
 * rounding mode, so CNIR_RM_DYN must not appear in any of these. */
static inline uint32_t cnir_fsgnj_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, 0, fs1, fs2, 0x10); }
static inline uint32_t cnir_fsgnjn_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, 1, fs1, fs2, 0x10); }
static inline uint32_t cnir_fsgnjx_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, 2, fs1, fs2, 0x10); }
/* fmv.s, fneg.s and fabs.s are the assembler's names for a sign
 * injection with both sources equal. */
static inline uint32_t cnir_fmv_s(unsigned fd, unsigned fs1)
{ return cnir_fsgnj_s(fd, fs1, fs1); }
static inline uint32_t cnir_fneg_s(unsigned fd, unsigned fs1)
{ return cnir_fsgnjn_s(fd, fs1, fs1); }
static inline uint32_t cnir_fabs_s(unsigned fd, unsigned fs1)
{ return cnir_fsgnjx_s(fd, fs1, fs1); }
static inline uint32_t cnir_fmin_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, 0, fs1, fs2, 0x14); }
static inline uint32_t cnir_fmax_s(unsigned fd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, fd, 1, fs1, fs2, 0x14); }
/* The comparisons write an integer register, so rd names an x register
 * rather than an f register. */
static inline uint32_t cnir_fle_s(unsigned rd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, rd, 0, fs1, fs2, 0x50); }
static inline uint32_t cnir_flt_s(unsigned rd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, rd, 1, fs1, fs2, 0x50); }
static inline uint32_t cnir_feq_s(unsigned rd, unsigned fs1, unsigned fs2)
{ return cnir_r(0x53, rd, 2, fs1, fs2, 0x50); }
static inline uint32_t cnir_fcvt_s_w(unsigned fd, unsigned rs1)
{ return cnir_r(0x53, fd, CNIR_RM_DYN, rs1, 0, 0x68); }
static inline uint32_t cnir_fcvt_w_s(unsigned rd, unsigned fs1, unsigned rm)
{ return cnir_r(0x53, rd, rm, fs1, 0, 0x60); }

/* ---- Vector ------------------------------------------------------- */

#define CNIR_OPIVV 0u
#define CNIR_OPFVV 1u
#define CNIR_OPMVV 2u
#define CNIR_OPIVX 4u
#define CNIR_OPFVF 5u
#define CNIR_OPMVX 6u
#define CNIR_OPCFG 7u

/* vtype for the one configuration in the subset: SEW=32, LMUL=1, tail
 * agnostic, mask agnostic. */
#define CNIR_VTYPE_E32M1_TA_MA 0xD0u

/* vm=1 means unmasked. The bit is inverted with respect to the mnemonic,
 * which writes the masked form as the one carrying ",v0.t". */
#define CNIR_UNMASKED 1u
#define CNIR_MASKED   0u

static inline uint32_t cnir_v(unsigned f6, unsigned vm, unsigned vs2,
			      unsigned vs1, unsigned f3, unsigned vd)
{
	return 0x57u | (CNIR_M(vd, 5) << 7) | (CNIR_M(f3, 3) << 12) |
	       (CNIR_M(vs1, 5) << 15) | (CNIR_M(vs2, 5) << 20) |
	       (CNIR_M(vm, 1) << 25) | (CNIR_M(f6, 6) << 26);
}

/* vsetvli rd, rs1, vtype. rs1 = x0 with rd != x0 requests VLMAX. */
static inline uint32_t cnir_vsetvli(unsigned rd, unsigned rs1, unsigned vtype)
{
	return 0x57u | (CNIR_M(rd, 5) << 7) | (CNIR_OPCFG << 12) |
	       (CNIR_M(rs1, 5) << 15) | (CNIR_M(vtype, 11) << 20);
}

static inline uint32_t cnir_vsetivli(unsigned rd, unsigned uimm,
				     unsigned vtype)
{
	return 0x57u | (CNIR_M(rd, 5) << 7) | (CNIR_OPCFG << 12) |
	       (CNIR_M(uimm, 5) << 15) | (CNIR_M(vtype, 10) << 20) |
	       (UINT32_C(3) << 30);
}

static inline uint32_t cnir_vle32(unsigned vd, unsigned rs1, unsigned vm)
{ return cnir_i(0x07, vd, 6, rs1, 0) | (CNIR_M(vm, 1) << 25); }
static inline uint32_t cnir_vse32(unsigned vs3, unsigned rs1, unsigned vm)
{ return cnir_i(0x27, vs3, 6, rs1, 0) | (CNIR_M(vm, 1) << 25); }

static inline uint32_t cnir_vlse32(unsigned vd, unsigned rs1, unsigned rs2,
				   unsigned vm)
{
	return cnir_i(0x07, vd, 6, rs1, 0) | (CNIR_M(rs2, 5) << 20) |
	       (CNIR_M(vm, 1) << 25) | (UINT32_C(2) << 26);
}
static inline uint32_t cnir_vsse32(unsigned vs3, unsigned rs1, unsigned rs2,
				   unsigned vm)
{
	return cnir_i(0x27, vs3, 6, rs1, 0) | (CNIR_M(rs2, 5) << 20) |
	       (CNIR_M(vm, 1) << 25) | (UINT32_C(2) << 26);
}

/* Integer and float arithmetic. The operand order below matches the
 * assembler's: vd, vs2, vs1. */
static inline uint32_t cnir_vadd_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x00, CNIR_UNMASKED, vs2, vs1, CNIR_OPIVV, vd); }
static inline uint32_t cnir_vsub_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x02, CNIR_UNMASKED, vs2, vs1, CNIR_OPIVV, vd); }
static inline uint32_t cnir_vmul_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x25, CNIR_UNMASKED, vs2, vs1, CNIR_OPMVV, vd); }
static inline uint32_t cnir_vadd_vx(unsigned vd, unsigned vs2, unsigned rs1)
{ return cnir_v(0x00, CNIR_UNMASKED, vs2, rs1, CNIR_OPIVX, vd); }
static inline uint32_t cnir_vmul_vx(unsigned vd, unsigned vs2, unsigned rs1)
{ return cnir_v(0x25, CNIR_UNMASKED, vs2, rs1, CNIR_OPMVX, vd); }

static inline uint32_t cnir_vfadd_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x00, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }
static inline uint32_t cnir_vfsub_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x02, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }
static inline uint32_t cnir_vfmul_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x24, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }

/* The FMAs name their multiplicands in the other order, vd, vs1, vs2,
 * because vd is also the accumulator. Keeping the C argument names in
 * the assembler's order avoids a silent transposition. */
static inline uint32_t cnir_vfmacc_vv(unsigned vd, unsigned vs1, unsigned vs2)
{ return cnir_v(0x2C, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }
static inline uint32_t cnir_vfmsac_vv(unsigned vd, unsigned vs1, unsigned vs2)
{ return cnir_v(0x2E, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }
static inline uint32_t cnir_vfmacc_vf(unsigned vd, unsigned fs1, unsigned vs2)
{ return cnir_v(0x2C, CNIR_UNMASKED, vs2, fs1, CNIR_OPFVF, vd); }

static inline uint32_t cnir_vfredusum_vs(unsigned vd, unsigned vs2,
					 unsigned vs1)
{ return cnir_v(0x01, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }

static inline uint32_t cnir_vmflt_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x1B, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }
static inline uint32_t cnir_vmfeq_vv(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x18, CNIR_UNMASKED, vs2, vs1, CNIR_OPFVV, vd); }
static inline uint32_t cnir_vmandn_mm(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x18, CNIR_UNMASKED, vs2, vs1, CNIR_OPMVV, vd); }

static inline uint32_t cnir_vmv_v_x(unsigned vd, unsigned rs1)
{ return cnir_v(0x17, CNIR_UNMASKED, 0, rs1, CNIR_OPIVX, vd); }
static inline uint32_t cnir_vfmv_v_f(unsigned vd, unsigned fs1)
{ return cnir_v(0x17, CNIR_UNMASKED, 0, fs1, CNIR_OPFVF, vd); }
static inline uint32_t cnir_vmerge_vvm(unsigned vd, unsigned vs2, unsigned vs1)
{ return cnir_v(0x17, CNIR_MASKED, vs2, vs1, CNIR_OPIVV, vd); }

static inline uint32_t cnir_vmv_x_s(unsigned rd, unsigned vs2)
{ return cnir_v(0x10, CNIR_UNMASKED, vs2, 0, CNIR_OPMVV, rd); }
static inline uint32_t cnir_vfmv_f_s(unsigned fd, unsigned vs2)
{ return cnir_v(0x10, CNIR_UNMASKED, vs2, 0, CNIR_OPFVV, fd); }

#endif /* CNUASIR_ENCODE_H */
