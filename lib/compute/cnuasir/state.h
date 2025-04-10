/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR interpreter, machine state.
 *
 * Specified in docs/CnuasIR.md section 7. The register file is the
 * RISC-V one: 32 integer, 32 float, 32 vector.
 *
 * VLEN is fixed at 512 bits, so with SEW=32 and LMUL=1 a vector register
 * holds 16 elements. That is an implementation choice rather than a
 * property of the format: a program declares in its header the smallest
 * VLEN it can run on, and this interpreter accepts any program whose
 * vlen_min is no larger than the value below. Because the subset is
 * length agnostic, raising it later changes throughput and nothing else.
 */
#ifndef CNUASIR_STATE_H
#define CNUASIR_STATE_H

#include <stdint.h>

#define CNUASIR_VLEN_BITS 512u
#define CNUASIR_SEW_BITS  32u
#define CNUASIR_VLMAX     (CNUASIR_VLEN_BITS / CNUASIR_SEW_BITS)
#define CNUASIR_NREG      32u

/*
 * One 32-bit lane, read either as an integer or as a float. A union and
 * not a cast: casting a uint32_t * to float * and dereferencing it
 * breaks the strict aliasing rule, and compilers do act on that at -O2.
 */
union cnuasir_lane {
	uint32_t u;
	int32_t  i;
	float    f;
};

struct cnuasir_cpu {
	uint64_t x[CNUASIR_NREG];               /* x0 is hardwired to zero */
	union cnuasir_lane f[CNUASIR_NREG];     /* F extension, single only */
	union cnuasir_lane v[CNUASIR_NREG][CNUASIR_VLMAX];

	uint64_t vl;            /* active element count, 0 to CNUASIR_VLMAX */
	uint64_t vtype;         /* raw vtype, kept so vsetvl can be checked */

	const uint8_t *text;
	uint64_t       text_size;
	uint64_t       pc;

	uint64_t steps;
	uint64_t step_limit;
};

#endif /* CNUASIR_STATE_H */
