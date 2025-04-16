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

