/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR interpreter, public interface within the compute backend.
 *
 * Three entry points, deliberately separate. cnuasir_step executes one
 * instruction and is what the unit tests drive, because a test that can
 * only run whole programs cannot say which instruction was wrong.
 * cnuasir_run is the loop over it. cnuasir_cpu_init sets up the state,
 * including the return address convention that ends a program.
 */
#ifndef CNUASIR_INTERP_H
#define CNUASIR_INTERP_H

#include "state.h"

/*
 * Instruction budget for one execution. Reached only by a program that
 * does not terminate, since the kernels shipped with the backend run in
 * a few thousand steps per element block. A caller that needs more can
 * pass its own limit; passing zero selects this default.
 */
#define CNUASIR_DEFAULT_STEP_LIMIT UINT64_C(100000000)

enum cnuasir_exec_status {
	CNUASIR_EXEC_OK = 0,
	CNUASIR_EXEC_ERR_ILLEGAL,    /* not in the v0.1 subset */
	CNUASIR_EXEC_ERR_PC,         /* pc outside the text, or misaligned */
	CNUASIR_EXEC_ERR_VTYPE,      /* vtype other than SEW=32, LMUL=1 */
	CNUASIR_EXEC_ERR_STEP_LIMIT, /* budget exhausted */
};

void cnuasir_cpu_init(struct cnuasir_cpu *c, const void *text,
		      uint64_t text_size, uint64_t step_limit);

enum cnuasir_exec_status cnuasir_step(struct cnuasir_cpu *c);
enum cnuasir_exec_status cnuasir_run(struct cnuasir_cpu *c);

const char *cnuasir_exec_status_str(enum cnuasir_exec_status st);

#endif /* CNUASIR_INTERP_H */
