/*
 * libcnuasccl - internal definitions.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Not installed. The communicator is opaque to callers so that the
 * membership table can change shape without breaking them.
 */
#ifndef CNUASCCL_PRIV_H
#define CNUASCCL_PRIV_H

#include <stdint.h>

#include "cnuasccl.h"

/*
 * A communicator here spans the accelerators of a rack or two, not a
 * cluster. The cap exists so that a nonsense n_ranks is refused at the
 * door rather than turning into a huge allocation.
 */
#define CNUASCCL_MAX_RANKS 4096

struct cnuasccl_member {
	int      rank;
	uint16_t gpu_id;
};

struct cnuasccl_comm {
	int                     n_ranks;
	int                     rank;
	struct cnuasccl_member *members;	/* n_ranks entries, rank ordered */

	/*
	 * The bootstrap channel is retained because v0.1 also moves
	 * collective payloads over it. The struct is copied rather than
	 * pointed at, since the caller's may be a local that has gone
	 * out of scope by the first collective; context stays the
	 * caller's to keep alive.
	 */
	struct cnuasccl_bootstrap boot;
};

/* Exposed to the test, which checks the wire layout byte by byte. Two
 * ranks may be separate processes built by separate compilers, so the
 * record is serialised rather than copied as a struct. */
void cnuasccl_record_encode(uint8_t *out, uint16_t gpu_id, uint32_t rank);
cnuasccl_status_t cnuasccl_record_decode(const uint8_t *in, uint16_t *out_gpu,
					 uint32_t *out_rank);

#endif
