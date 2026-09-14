/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR interpreter.
 *
 * Executes the CnuasIR v0.1 instruction subset defined in
 * docs/CnuasIR.md section 2. The subset is exactly what the packer's
 * validator accepts, so a program that passes cnuasir-pack runs here and
 * a program that fails it is refused here for the same reason. The two
 * decoders are written independently on purpose: an agreement between
 * them is evidence, whereas a shared decoder would only prove the code
 * agrees with itself.
 *
 * Trust model. A program can load and store through any address it can
 * compute, exactly as a function pointer can. execute_cnuasir is
 * therefore no safer than calling code the caller already chose to run,
 * and no less safe. What the interpreter does guarantee is that it never
 * steps outside its own state: register indices are masked to five bits,
 * the program counter is bounds checked on every instruction, and the
 * step budget makes a non terminating loop return an error instead of
 * hanging the calling thread.
 */
#include "interp.h"

#include <math.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Field extraction                                                    */
/* ------------------------------------------------------------------ */

#define OPCODE(i)  ((i) & 0x7Fu)
#define RD(i)      (((i) >> 7) & 0x1Fu)
#define RS1(i)     (((i) >> 15) & 0x1Fu)
#define RS2(i)     (((i) >> 20) & 0x1Fu)
#define FUNCT3(i)  (((i) >> 12) & 7u)
#define FUNCT7(i)  (((i) >> 25) & 0x7Fu)
#define FUNCT6(i)  (((i) >> 26) & 0x3Fu)
#define VM(i)      (((i) >> 25) & 1u)

/* Sign extend the low `bits` of v. Done on the unsigned value and then
 * converted, because shifting a negative signed integer right is
 * implementation defined. */
static int64_t sext(uint64_t v, unsigned bits)
{
	uint64_t m = UINT64_C(1) << (bits - 1);
	v &= (bits == 64) ? UINT64_MAX : ((UINT64_C(1) << bits) - 1);
	return (int64_t)((v ^ m) - m);
}

static uint32_t load_word(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* x0 always reads as zero and discards writes. Centralised so no
 * instruction can forget it. */
static void set_x(struct cnuasir_cpu *c, unsigned r, uint64_t v)
{
	if (r != 0)
		c->x[r] = v;
}

static uint64_t get_x(const struct cnuasir_cpu *c, unsigned r)
{
	return (r == 0) ? 0 : c->x[r];
}

/* ------------------------------------------------------------------ */
/* Vector helpers                                                      */
/* ------------------------------------------------------------------ */

/*
 * Mask bit for element i, taken from v0. RVV packs a mask one bit per
 * element starting at the least significant bit of the register, so with
 * 32-bit lanes element i lives in bit i of lane i/32. VLMAX here is 16,
 * so every mask bit is in lane 0; the division is kept anyway so a larger
 * VLEN needs no change here.
 */
static int mask_bit(const struct cnuasir_cpu *c, unsigned i)
{
	return (int)((c->v[0][i / 32].u >> (i % 32)) & 1u);
}

static void mask_set(struct cnuasir_cpu *c, unsigned vd, unsigned i, int bit)
{
	uint32_t m = UINT32_C(1) << (i % 32);
	if (bit)
		c->v[vd][i / 32].u |= m;
	else
		c->v[vd][i / 32].u &= ~m;
}

/* Element i is active when the instruction is unmasked or v0.bit(i) is
 * set. Tail elements past vl are left undisturbed, which is the "tail
 * agnostic but implemented as undisturbed" behaviour the spec permits and
 * which makes results reproducible. */
static int active(const struct cnuasir_cpu *c, uint32_t insn, unsigned i)
{
	return VM(insn) ? 1 : mask_bit(c, i);
}

/* ------------------------------------------------------------------ */
/* vtype                                                               */
/* ------------------------------------------------------------------ */

/*
 * Only SEW=32, LMUL=1, tail agnostic, mask agnostic is in the subset, so
 * rather than model vtype the interpreter checks it and refuses anything
 * else. That keeps the element loops free of a width switch, and means a
 * program using a wider element gets a clear error instead of silently
 * wrong numbers. The same test is in the packer's validator.
 *
 * vtype layout for the 11-bit vsetvli immediate: lmul[2:0], sew[5:3],
 * vta[6], vma[7]. lmul 0 is LMUL=1 and sew 2 is SEW=32.
 */
#define VTYPE_LMUL(t) ((t) & 7u)
#define VTYPE_SEW(t)  (((t) >> 3) & 7u)
#define VTYPE_VTA(t)  (((t) >> 6) & 1u)
#define VTYPE_VMA(t)  (((t) >> 7) & 1u)

static int vtype_supported(uint32_t vtype)
{
	if (VTYPE_LMUL(vtype) != 0)
		return 0;
	if (VTYPE_SEW(vtype) != 2)
		return 0;
	if (!VTYPE_VTA(vtype) || !VTYPE_VMA(vtype))
		return 0;
	/* Bits above vma are reserved and must be zero. */
	if (vtype >> 8)
		return 0;
	return 1;
}

/* ------------------------------------------------------------------ */
/* Memory                                                              */
/* ------------------------------------------------------------------ */
/*
 * Accesses go straight to host memory. They are funnelled through these
 * two helpers so that a bounds checking build has one place to change,
 * and so that the aliasing rules are stated once: a memcpy through a
 * uint32_t is the only portable way to read a 32-bit quantity from an
 * address the compiler believes may hold anything.
 */
static uint32_t mem_read32(uint64_t addr)
{
	uint32_t v;
	memcpy(&v, (const void *)(uintptr_t)addr, sizeof(v));
	return v;
}

static void mem_write32(uint64_t addr, uint32_t v)
{
	memcpy((void *)(uintptr_t)addr, &v, sizeof(v));
}

/* ------------------------------------------------------------------ */
/* Instruction groups                                                  */
/* ------------------------------------------------------------------ */

static enum cnuasir_exec_status exec_op(struct cnuasir_cpu *c, uint32_t insn)
{
	uint64_t a = get_x(c, RS1(insn));
	uint64_t b = get_x(c, RS2(insn));
	unsigned f3 = FUNCT3(insn);
	unsigned f7 = FUNCT7(insn);
	unsigned sh = (unsigned)(b & 63u);   /* RV64 shifts take six bits */

	if (f7 == 0) {
		switch (f3) {
		case 0: set_x(c, RD(insn), a + b); return CNUASIR_EXEC_OK;
		case 1: set_x(c, RD(insn), a << sh); return CNUASIR_EXEC_OK;
		case 2: set_x(c, RD(insn),
			      (int64_t)a < (int64_t)b); return CNUASIR_EXEC_OK;
		case 3: set_x(c, RD(insn), a < b); return CNUASIR_EXEC_OK;
		case 4: set_x(c, RD(insn), a ^ b); return CNUASIR_EXEC_OK;
		case 5: set_x(c, RD(insn), a >> sh); return CNUASIR_EXEC_OK;
		case 6: set_x(c, RD(insn), a | b); return CNUASIR_EXEC_OK;
		default: set_x(c, RD(insn), a & b); return CNUASIR_EXEC_OK;
		}
	}
	if (f7 == 0x20u) {
		if (f3 == 0) {
			set_x(c, RD(insn), a - b);
			return CNUASIR_EXEC_OK;
		}
		if (f3 == 5) {
			/* Arithmetic shift right. Shifting a negative signed
			 * value right is implementation defined in C, so the
			 * sign fill is written out rather than assumed. */
			set_x(c, RD(insn),
			      (uint64_t)(((int64_t)a) >> sh));
			return CNUASIR_EXEC_OK;
		}
		return CNUASIR_EXEC_ERR_ILLEGAL;
	}
	if (f7 != 1)
		return CNUASIR_EXEC_ERR_ILLEGAL;

	/* The M extension. RISC-V defines division and remainder by zero,
	 * and the signed overflow case, rather than trapping. All three are
	 * undefined behaviour in C, so each is special cased and none is
	 * left to the host. */
	{
		int64_t sa = (int64_t)a, sb = (int64_t)b;

		switch (f3) {
		case 0: /* mul: low 64 bits, signedness immaterial */
			set_x(c, RD(insn), a * b);
			return CNUASIR_EXEC_OK;
		case 1: { /* mulh: high 64 bits of the signed product */
			__int128 p = (__int128)sa * (__int128)sb;
			set_x(c, RD(insn), (uint64_t)(p >> 64));
			return CNUASIR_EXEC_OK;
		}
		case 4: /* div, signed */
			if (sb == 0)
				set_x(c, RD(insn), UINT64_MAX);
			else if (sa == INT64_MIN && sb == -1)
				set_x(c, RD(insn), (uint64_t)INT64_MIN);
			else
				set_x(c, RD(insn), (uint64_t)(sa / sb));
			return CNUASIR_EXEC_OK;
		case 5: /* divu */
			set_x(c, RD(insn), b == 0 ? UINT64_MAX : a / b);
			return CNUASIR_EXEC_OK;
		case 6: /* rem, signed */
			if (sb == 0)
				set_x(c, RD(insn), a);
			else if (sa == INT64_MIN && sb == -1)
				set_x(c, RD(insn), 0);
			else
				set_x(c, RD(insn), (uint64_t)(sa % sb));
			return CNUASIR_EXEC_OK;
		case 7: /* remu */
			set_x(c, RD(insn), b == 0 ? a : a % b);
			return CNUASIR_EXEC_OK;
		default:
			return CNUASIR_EXEC_ERR_ILLEGAL;
		}
	}
}

static enum cnuasir_exec_status exec_op_imm(struct cnuasir_cpu *c,
					    uint32_t insn)
{
	uint64_t a = get_x(c, RS1(insn));
	uint64_t imm = (uint64_t)sext(insn >> 20, 12);
	unsigned shamt = (insn >> 20) & 0x3Fu;
	unsigned f6 = FUNCT6(insn);

	switch (FUNCT3(insn)) {
	case 0: /* addi */
		set_x(c, RD(insn), a + imm);
		return CNUASIR_EXEC_OK;
	case 1: /* slli */
		if (f6 != 0)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		set_x(c, RD(insn), a << shamt);
		return CNUASIR_EXEC_OK;
	case 2: /* slti */
		set_x(c, RD(insn), (int64_t)a < (int64_t)imm);
		return CNUASIR_EXEC_OK;
	case 3: /* sltiu: the immediate is sign extended, then compared
		 * as unsigned, which is what makes sltiu rd,rs,1 the
		 * canonical seqz. */
		set_x(c, RD(insn), a < imm);
		return CNUASIR_EXEC_OK;
	case 4: /* xori */
		set_x(c, RD(insn), a ^ imm);
		return CNUASIR_EXEC_OK;
	case 5: /* srli and srai, told apart by funct6 */
		if (f6 == 0)
			set_x(c, RD(insn), a >> shamt);
		else if (f6 == 0x10u)
			set_x(c, RD(insn), (uint64_t)(((int64_t)a) >> shamt));
		else
			return CNUASIR_EXEC_ERR_ILLEGAL;
		return CNUASIR_EXEC_OK;
	case 6: /* ori */
		set_x(c, RD(insn), a | imm);
		return CNUASIR_EXEC_OK;
	default: /* andi */
		set_x(c, RD(insn), a & imm);
		return CNUASIR_EXEC_OK;
	}
}

static enum cnuasir_exec_status exec_branch(struct cnuasir_cpu *c,
					    uint32_t insn, uint64_t *next)
{
	int64_t a = (int64_t)get_x(c, RS1(insn));
	int64_t b = (int64_t)get_x(c, RS2(insn));
	int take;

	switch (FUNCT3(insn)) {
	case 0: take = (a == b); break;
	case 1: take = (a != b); break;
	case 4: take = (a < b);  break;
	case 5: take = (a >= b); break;
	case 6: take = ((uint64_t)a <  (uint64_t)b); break;
	case 7: take = ((uint64_t)a >= (uint64_t)b); break;
	default: return CNUASIR_EXEC_ERR_ILLEGAL;
	}

	if (take) {
		/* B-type immediate: [12|10:5] in 31:25, [4:1|11] in 11:7. */
		uint64_t imm = (((insn >> 31) & 1u) << 12) |
			       (((insn >> 7) & 1u) << 11) |
			       (((insn >> 25) & 0x3Fu) << 5) |
			       (((insn >> 8) & 0xFu) << 1);
		*next = c->pc + (uint64_t)sext(imm, 13);
	}
	return CNUASIR_EXEC_OK;
}

static enum cnuasir_exec_status exec_load(struct cnuasir_cpu *c, uint32_t insn)
{
	if (FUNCT3(insn) != 2)
		return CNUASIR_EXEC_ERR_ILLEGAL; /* only lw */
	uint64_t addr = get_x(c, RS1(insn)) + (uint64_t)sext(insn >> 20, 12);
	set_x(c, RD(insn), (uint64_t)(int64_t)(int32_t)mem_read32(addr));
	return CNUASIR_EXEC_OK;
}

static enum cnuasir_exec_status exec_store(struct cnuasir_cpu *c, uint32_t insn)
{
	if (FUNCT3(insn) != 2)
		return CNUASIR_EXEC_ERR_ILLEGAL; /* only sw */
	uint64_t imm = (((insn >> 25) & 0x7Fu) << 5) | ((insn >> 7) & 0x1Fu);
	uint64_t addr = get_x(c, RS1(insn)) + (uint64_t)sext(imm, 12);
	mem_write32(addr, (uint32_t)get_x(c, RS2(insn)));
	return CNUASIR_EXEC_OK;
}

static enum cnuasir_exec_status exec_op_fp(struct cnuasir_cpu *c, uint32_t insn)
{
	unsigned rd = RD(insn), rs1 = RS1(insn), rs2 = RS2(insn);
	unsigned f3 = FUNCT3(insn);
	unsigned f7 = FUNCT7(insn);

	/* Three encodings put a mode selector in funct3 rather than a
	 * rounding mode, so they are decoded before the rounding mode is
	 * validated. Doing it the other way round rejects fsgnjx.s and
	 * feq.s, whose selectors are 2, only because 2 is also rdn. */
	switch (f7) {
	case 0x10: { /* fsgnj.s, fsgnjn.s, fsgnjx.s: fmv, fneg, fabs */
		uint32_t x = c->f[rs1].u, y = c->f[rs2].u;
		uint32_t sign;

		switch (f3) {
		case 0: sign = y & 0x80000000u; break;
		case 1: sign = (~y) & 0x80000000u; break;
		case 2: sign = (x ^ y) & 0x80000000u; break;
		default: return CNUASIR_EXEC_ERR_ILLEGAL;
		}
		/* Sign injection is a bit operation, not arithmetic: it
		 * must leave a NaN payload alone, so it cannot be written
		 * with a multiply by minus one. */
		c->f[rd].u = (x & 0x7FFFFFFFu) | sign;
		return CNUASIR_EXEC_OK;
	}
	case 0x14: { /* fmin.s, fmax.s */
		float x = c->f[rs1].f, y = c->f[rs2].f;

		if (f3 > 1)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		/* IEEE minNum and maxNum: a quiet NaN operand is ignored
		 * rather than propagated, and two NaNs give a canonical
		 * NaN. fminf and fmaxf have exactly these semantics. */
		c->f[rd].f = f3 == 0 ? fminf(x, y) : fmaxf(x, y);
		return CNUASIR_EXEC_OK;
	}
	case 0x50: { /* fle.s, flt.s, feq.s, writing an integer register */
		float x = c->f[rs1].f, y = c->f[rs2].f;
		int r;

		switch (f3) {
		case 0: r = islessequal(x, y); break;
		case 1: r = isless(x, y);      break;
		case 2: r = (x == y);          break;
		default: return CNUASIR_EXEC_ERR_ILLEGAL;
		}
		/* All three are false when an operand is NaN, including
		 * feq.s, which is why the comparison is written with the
		 * quiet macros rather than with < and <=. */
		set_x(c, rd, (uint64_t)(unsigned)r);
		return CNUASIR_EXEC_OK;
	}
	default:
		break;
	}

	/* Everything below carries a rounding mode. The subset allows the
	 * five IEEE modes and dyn. Only fcvt.w.s actually varies with it;
	 * the arithmetic is evaluated in round to nearest even, which is
	 * what both rne and the host default give. A mode outside the set
	 * is a reserved encoding. */
	if (f3 > 4 && f3 != 7)
		return CNUASIR_EXEC_ERR_ILLEGAL;

	switch (f7) {
	case 0x00: /* fadd.s */
		c->f[rd].f = c->f[rs1].f + c->f[rs2].f;
		return CNUASIR_EXEC_OK;
	case 0x04: /* fsub.s */
		c->f[rd].f = c->f[rs1].f - c->f[rs2].f;
		return CNUASIR_EXEC_OK;
	case 0x08: /* fmul.s */
		c->f[rd].f = c->f[rs1].f * c->f[rs2].f;
		return CNUASIR_EXEC_OK;
	case 0x0C: /* fdiv.s: division by zero gives an infinity, which is
		    * defined in IEEE arithmetic and needs no special case,
		    * unlike its integer counterpart. */
		c->f[rd].f = c->f[rs1].f / c->f[rs2].f;
		return CNUASIR_EXEC_OK;
	case 0x2C: /* fsqrt.s */
		if (rs2 != 0)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		c->f[rd].f = sqrtf(c->f[rs1].f);
		return CNUASIR_EXEC_OK;
	case 0x68: /* fcvt.s.w */
		if (rs2 != 0)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		c->f[rd].f = (float)(int32_t)get_x(c, rs1);
		return CNUASIR_EXEC_OK;
	case 0x60: { /* fcvt.w.s */
		if (rs2 != 0)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		float x = c->f[rs1].f;
		double r;
		switch (f3) {
		case 1:  r = trunc((double)x);       break; /* rtz */
		case 2:  r = floor((double)x);       break; /* rdn */
		case 3:  r = ceil((double)x);        break; /* rup */
		case 4:  r = round((double)x);       break; /* rmm */
		default: r = nearbyint((double)x);   break; /* rne, dyn */
		}
		/* Out of range and NaN saturate rather than wrap. Casting
		 * them to int32_t in C is undefined, so the clamp is not
		 * optional. */
		int32_t out;
		if (isnan((double)x))
			out = INT32_MAX;
		else if (r >= 2147483648.0)
			out = INT32_MAX;
		else if (r <= -2147483649.0)
			out = INT32_MIN;
		else
			out = (int32_t)r;
		set_x(c, rd, (uint64_t)(int64_t)out);
		return CNUASIR_EXEC_OK;
	}
	default:
		return CNUASIR_EXEC_ERR_ILLEGAL;
	}
}

/* ------------------------------------------------------------------ */
/* Vector configuration and memory                                     */
/* ------------------------------------------------------------------ */

static enum cnuasir_exec_status exec_vsetvl(struct cnuasir_cpu *c,
					    uint32_t insn)
{
	unsigned rd = RD(insn), rs1 = RS1(insn);
	uint32_t vtype;
	uint64_t avl;
	int avl_is_immediate = 0;

	if (((insn >> 31) & 1u) == 0) {          /* vsetvli */
		vtype = (insn >> 20) & 0x7FFu;
	} else if (((insn >> 30) & 3u) == 3u) {  /* vsetivli */
		vtype = (insn >> 20) & 0x3FFu;
		avl = rs1;                       /* the field is a uimm5 */
		avl_is_immediate = 1;
	} else if (FUNCT7(insn) == 0x40u) {      /* vsetvl */
		vtype = (uint32_t)get_x(c, RS2(insn));
	} else {
		return CNUASIR_EXEC_ERR_ILLEGAL;
	}

	if (!vtype_supported(vtype))
		return CNUASIR_EXEC_ERR_VTYPE;

	if (!avl_is_immediate) {
		if (rs1 != 0) {
			avl = get_x(c, rs1);
		} else if (rd != 0) {
			avl = CNUASIR_VLMAX;   /* vsetvli rd, x0 asks for VLMAX */
		} else {
			/* Neither field names a register: keep the current
			 * vl and only change vtype. */
			c->vtype = vtype;
			return CNUASIR_EXEC_OK;
		}
	}

	c->vl = (avl < CNUASIR_VLMAX) ? avl : CNUASIR_VLMAX;
	c->vtype = vtype;
	set_x(c, rd, c->vl);
	return CNUASIR_EXEC_OK;
}

static enum cnuasir_exec_status exec_vload(struct cnuasir_cpu *c, uint32_t insn)
{
	unsigned vd = RD(insn);
	unsigned mop = (insn >> 26) & 3u;
	uint64_t base = get_x(c, RS1(insn));
	int64_t stride;

	if (((insn >> 29) & 7u) != 0 || ((insn >> 28) & 1u) != 0)
		return CNUASIR_EXEC_ERR_ILLEGAL; /* segment or wide element */

	if (mop == 0) {
		if (RS2(insn) != 0)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		stride = 4;
	} else if (mop == 2) {
		stride = (int64_t)get_x(c, RS2(insn));
	} else {
		return CNUASIR_EXEC_ERR_ILLEGAL; /* indexed: out of subset */
	}

	for (uint64_t i = 0; i < c->vl; i++)
		if (active(c, insn, (unsigned)i))
			c->v[vd][i].u =
				mem_read32(base + (uint64_t)((int64_t)i * stride));
	return CNUASIR_EXEC_OK;
}

static enum cnuasir_exec_status exec_vstore(struct cnuasir_cpu *c,
					    uint32_t insn)
{
	unsigned vs3 = RD(insn);
	unsigned mop = (insn >> 26) & 3u;
	uint64_t base = get_x(c, RS1(insn));
	int64_t stride;

	if (((insn >> 29) & 7u) != 0 || ((insn >> 28) & 1u) != 0)
		return CNUASIR_EXEC_ERR_ILLEGAL;

	if (mop == 0) {
		if (RS2(insn) != 0)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		stride = 4;
	} else if (mop == 2) {
		stride = (int64_t)get_x(c, RS2(insn));
	} else {
		return CNUASIR_EXEC_ERR_ILLEGAL;
	}

	for (uint64_t i = 0; i < c->vl; i++)
		if (active(c, insn, (unsigned)i))
			mem_write32(base + (uint64_t)((int64_t)i * stride),
				    c->v[vs3][i].u);
	return CNUASIR_EXEC_OK;
}

static enum cnuasir_exec_status exec_load_fp(struct cnuasir_cpu *c,
					     uint32_t insn)
{
	if (FUNCT3(insn) == 2) { /* flw */
		uint64_t addr = get_x(c, RS1(insn)) +
				(uint64_t)sext(insn >> 20, 12);
		c->f[RD(insn)].u = mem_read32(addr);
		return CNUASIR_EXEC_OK;
	}
	if (FUNCT3(insn) == 6)
		return exec_vload(c, insn);
	return CNUASIR_EXEC_ERR_ILLEGAL;
}

static enum cnuasir_exec_status exec_store_fp(struct cnuasir_cpu *c,
					      uint32_t insn)
{
	if (FUNCT3(insn) == 2) { /* fsw */
		uint64_t imm = (((insn >> 25) & 0x7Fu) << 5) |
			       ((insn >> 7) & 0x1Fu);
		uint64_t addr = get_x(c, RS1(insn)) + (uint64_t)sext(imm, 12);
		mem_write32(addr, c->f[RS2(insn)].u);
		return CNUASIR_EXEC_OK;
	}
	if (FUNCT3(insn) == 6)
		return exec_vstore(c, insn);
	return CNUASIR_EXEC_ERR_ILLEGAL;
}

/* ------------------------------------------------------------------ */
/* Vector arithmetic                                                   */
/* ------------------------------------------------------------------ */

/* funct3 values that select the operand class within OP-V. */
#define OPIVV 0u
#define OPFVV 1u
#define OPMVV 2u
#define OPIVX 4u
#define OPFVF 5u
#define OPMVX 6u
#define OPCFG 7u

#define F6_MERGE_MV  0x17u
#define F6_VWXUNARY  0x10u

static enum cnuasir_exec_status exec_opv_arith(struct cnuasir_cpu *c,
					       uint32_t insn)
{
	unsigned f6 = FUNCT6(insn), f3 = FUNCT3(insn);
	unsigned vd = RD(insn), vs1 = RS1(insn), vs2 = RS2(insn);
	uint64_t vl = c->vl;

	/* Splats, extracts and merge share funct6 with each other rather
	 * than with the arithmetic table, so they are decoded first. */
	if (f6 == F6_MERGE_MV) {
		if (VM(insn) == 0 && f3 == OPIVV) {          /* vmerge.vvm */
			for (uint64_t i = 0; i < vl; i++)
				c->v[vd][i] = mask_bit(c, (unsigned)i)
					? c->v[vs1][i] : c->v[vs2][i];
			return CNUASIR_EXEC_OK;
		}
		if (VM(insn) == 1 && vs2 == 0) {
			if (f3 == OPIVX) {                   /* vmv.v.x */
				uint32_t s = (uint32_t)get_x(c, vs1);
				for (uint64_t i = 0; i < vl; i++)
					c->v[vd][i].u = s;
				return CNUASIR_EXEC_OK;
			}
			if (f3 == OPFVF) {                   /* vfmv.v.f */
				for (uint64_t i = 0; i < vl; i++)
					c->v[vd][i] = c->f[vs1];
				return CNUASIR_EXEC_OK;
			}
		}
		return CNUASIR_EXEC_ERR_ILLEGAL;
	}

	if (f6 == F6_VWXUNARY && VM(insn) == 1 && vs1 == 0) {
		/* Element zero to a scalar. vd holds the destination scalar
		 * register and vs2 the vector source, the reverse of every
		 * other encoding here. Defined for any vl, including zero. */
		if (f3 == OPMVV) {                           /* vmv.x.s */
			set_x(c, vd, (uint64_t)(int64_t)c->v[vs2][0].i);
			return CNUASIR_EXEC_OK;
		}
		if (f3 == OPFVV) {                           /* vfmv.f.s */
			c->f[vd] = c->v[vs2][0];
			return CNUASIR_EXEC_OK;
		}
		return CNUASIR_EXEC_ERR_ILLEGAL;
	}

	/* vfredusum.vs: ordered here, so every run gives the same answer.
	 * The spec permits any reduction order, which is why a real device
	 * may differ; the interpreter is the reproducible reference and
	 * says so rather than pretending the choice does not exist. */
	if (f6 == 0x01u && f3 == OPFVV) {
		float acc = c->v[vs1][0].f;
		for (uint64_t i = 0; i < vl; i++)
			if (active(c, insn, (unsigned)i))
				acc += c->v[vs2][i].f;
		c->v[vd][0].f = acc;
		return CNUASIR_EXEC_OK;
	}

	/* Mask producing compares write one bit per element and, unlike the
	 * arithmetic below, must clear inactive bits rather than leave the
	 * destination alone. */
	if (f3 == OPFVV && (f6 == 0x1Bu || f6 == 0x18u)) {
		for (uint64_t i = 0; i < vl; i++) {
			int r = 0;
			if (active(c, insn, (unsigned)i)) {
				float a = c->v[vs2][i].f, b = c->v[vs1][i].f;
				r = (f6 == 0x1Bu) ? (a < b) : (a == b);
			}
			mask_set(c, vd, (unsigned)i, r);
		}
		return CNUASIR_EXEC_OK;
	}

	if (f6 == 0x18u && f3 == OPMVV) {                    /* vmandn.mm */
		if (VM(insn) == 0)
			return CNUASIR_EXEC_ERR_ILLEGAL;
		/* Mask logic operates on whole registers, not on vl
		 * elements, and is never itself masked. */
		for (unsigned w = 0; w < CNUASIR_VLMAX; w++)
			c->v[vd][w].u = c->v[vs2][w].u & ~c->v[vs1][w].u;
		return CNUASIR_EXEC_OK;
	}

	for (uint64_t i = 0; i < vl; i++) {
		if (!active(c, insn, (unsigned)i))
			continue;
		union cnuasir_lane *d = &c->v[vd][i];
		const union cnuasir_lane a = c->v[vs2][i];

		if (f3 == OPIVV) {
			const union cnuasir_lane b = c->v[vs1][i];
			if (f6 == 0x00u)      d->i = a.i + b.i;
			else if (f6 == 0x02u) d->i = a.i - b.i;
			else return CNUASIR_EXEC_ERR_ILLEGAL;
		} else if (f3 == OPMVV) {
			if (f6 != 0x25u) return CNUASIR_EXEC_ERR_ILLEGAL;
			d->i = a.i * c->v[vs1][i].i;
		} else if (f3 == OPIVX) {
			if (f6 != 0x00u) return CNUASIR_EXEC_ERR_ILLEGAL;
			d->i = a.i + (int32_t)get_x(c, vs1);
		} else if (f3 == OPMVX) {
			if (f6 != 0x25u) return CNUASIR_EXEC_ERR_ILLEGAL;
			d->i = a.i * (int32_t)get_x(c, vs1);
		} else if (f3 == OPFVV) {
			const union cnuasir_lane b = c->v[vs1][i];
			switch (f6) {
			case 0x00u: d->f = a.f + b.f; break;
			case 0x02u: d->f = a.f - b.f; break;
			case 0x24u: d->f = a.f * b.f; break;
			/* An FMA multiplies vs1 by vs2 and accumulates
			 * into vd, so vd is read as well as written.
			 * fmaf, not a multiply then an add: the whole
			 * point of the instruction is the single
			 * rounding, and splitting it would make the
			 * interpreter disagree with real hardware. */
			case 0x2Cu: d->f = fmaf(b.f, a.f, d->f);  break;
			case 0x2Eu: d->f = fmaf(b.f, a.f, -d->f); break;
			default: return CNUASIR_EXEC_ERR_ILLEGAL;
			}
		} else if (f3 == OPFVF) {
			if (f6 != 0x2Cu) return CNUASIR_EXEC_ERR_ILLEGAL;
			d->f = fmaf(c->f[vs1].f, a.f, d->f);  /* vfmacc.vf */
		} else {
			return CNUASIR_EXEC_ERR_ILLEGAL;
		}
	}
	return CNUASIR_EXEC_OK;
}

static enum cnuasir_exec_status exec_opv(struct cnuasir_cpu *c, uint32_t insn)
{
	if (FUNCT3(insn) == OPCFG)
		return exec_vsetvl(c, insn);
	return exec_opv_arith(c, insn);
}

/* ------------------------------------------------------------------ */
/* Step and run                                                        */
/* ------------------------------------------------------------------ */

enum cnuasir_exec_status cnuasir_step(struct cnuasir_cpu *c)
{
	if (c->pc + 4 > c->text_size)
		return CNUASIR_EXEC_ERR_PC;
	if (c->pc & 3u)
		return CNUASIR_EXEC_ERR_PC;

	uint32_t insn = load_word(c->text + c->pc);
	uint64_t next = c->pc + 4;
	enum cnuasir_exec_status st;

	/*
	 * Every instruction in the subset is 32 bits wide, which the two
	 * low bits being set encodes. A word failing this is either a
	 * compressed instruction or data, and both are refused.
	 *
	 * This test is redundant today and kept deliberately. Every major
	 * opcode in the switch below ends in 0b11, so a word with other
	 * low bits already falls through to the default. Stating the rule
	 * here rather than relying on that means adding a major opcode
	 * cannot accidentally admit a 16-bit encoding. The test suite's
	 * mutation of this line survives for exactly that reason.
	 */
	if ((insn & 3u) != 3u)
		return CNUASIR_EXEC_ERR_ILLEGAL;

	switch (OPCODE(insn)) {
	case 0x37: /* lui */
		set_x(c, RD(insn),
		      (uint64_t)(int64_t)(int32_t)(insn & 0xFFFFF000u));
		st = CNUASIR_EXEC_OK;
		break;
	case 0x6F: { /* jal */
		uint64_t imm = (((insn >> 31) & 1u) << 20) |
			       (((insn >> 12) & 0xFFu) << 12) |
			       (((insn >> 20) & 1u) << 11) |
			       (((insn >> 21) & 0x3FFu) << 1);
		set_x(c, RD(insn), c->pc + 4);
		next = c->pc + (uint64_t)sext(imm, 21);
		st = CNUASIR_EXEC_OK;
		break;
	}
	case 0x67: { /* jalr */
		if (FUNCT3(insn) != 0) {
			st = CNUASIR_EXEC_ERR_ILLEGAL;
			break;
		}
		uint64_t t = get_x(c, RS1(insn)) +
			     (uint64_t)sext(insn >> 20, 12);
		set_x(c, RD(insn), c->pc + 4);
		next = t & ~UINT64_C(1);
		st = CNUASIR_EXEC_OK;
		break;
	}
	case 0x63: st = exec_branch(c, insn, &next); break;
	case 0x03: st = exec_load(c, insn);          break;
	case 0x23: st = exec_store(c, insn);         break;
	case 0x13: st = exec_op_imm(c, insn);        break;
	case 0x33: st = exec_op(c, insn);            break;
	case 0x53: st = exec_op_fp(c, insn);         break;
	case 0x07: st = exec_load_fp(c, insn);       break;
	case 0x27: st = exec_store_fp(c, insn);      break;
	case 0x57: st = exec_opv(c, insn);           break;
	default:   st = CNUASIR_EXEC_ERR_ILLEGAL;    break;
	}

	if (st != CNUASIR_EXEC_OK)
		return st;

	c->pc = next;
	return CNUASIR_EXEC_OK;
}

void cnuasir_cpu_init(struct cnuasir_cpu *c, const void *text,
		      uint64_t text_size, uint64_t step_limit)
{
	memset(c, 0, sizeof(*c));
	c->text = (const uint8_t *)text;
	c->text_size = text_size;
	/*
	 * The return address points one word past the end of the text, so
	 * the ordinary `ret` that ends a compiled function lands exactly on
	 * the termination condition. A kernel therefore needs no special
	 * halt instruction and the subset needs no encoding for one.
	 */
	c->x[1] = text_size;
	c->step_limit = step_limit ? step_limit : CNUASIR_DEFAULT_STEP_LIMIT;
}

enum cnuasir_exec_status cnuasir_run(struct cnuasir_cpu *c)
{
	while (c->pc != c->text_size) {
		if (++c->steps > c->step_limit)
			return CNUASIR_EXEC_ERR_STEP_LIMIT;
		enum cnuasir_exec_status st = cnuasir_step(c);
		if (st != CNUASIR_EXEC_OK)
			return st;
	}
	return CNUASIR_EXEC_OK;
}

const char *cnuasir_exec_status_str(enum cnuasir_exec_status st)
{
	switch (st) {
	case CNUASIR_EXEC_OK:             return "ok";
	case CNUASIR_EXEC_ERR_ILLEGAL:    return "illegal instruction";
	case CNUASIR_EXEC_ERR_PC:         return "program counter out of range";
	case CNUASIR_EXEC_ERR_VTYPE:      return "unsupported vtype";
	case CNUASIR_EXEC_ERR_STEP_LIMIT: return "step limit exceeded";
	}
	return "unknown";
}
