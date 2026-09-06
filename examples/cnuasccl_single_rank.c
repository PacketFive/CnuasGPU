/* CnuasCCL single-rank bootstrap example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuasccl.h"

#include <stdio.h>
#include <string.h>

static cnuasccl_status_t one_rank_allgather(const void *send, void *recv,
					     size_t bytes, void *context)
{
	(void)context;
	memcpy(recv, send, bytes);
	return CNUASCCL_STATUS_SUCCESS;
}

int main(void)
{
	const float input[] = { 1.0f, 2.0f, 3.0f };
	float output[3] = { 0 };
	struct cnuasccl_bootstrap boot = {
		.allgather = one_rank_allgather,
		.context = NULL,
		.n_ranks = 1,
		.rank = 0,
	};
	cnuasccl_comm_t *comm = NULL;
	cnuasccl_status_t s;

	s = cnuasccl_comm_init_rank(&comm, &boot, 1);
	if (s != CNUASCCL_STATUS_SUCCESS) {
		fprintf(stderr, "comm init: %s\n", cnuasccl_status_str(s));
		return 1;
	}
	s = cnuasccl_all_reduce(input, output, 3, CNUASCCL_FLOAT32,
	                        CNUASCCL_SUM, comm);
	if (s != CNUASCCL_STATUS_SUCCESS ||
	    memcmp(input, output, sizeof(input)) != 0) {
		fprintf(stderr, "all reduce: %s\n", cnuasccl_status_str(s));
		return 1;
	}

	printf("rank=%d size=%d comm=0x%08x all_reduce=PASS\n",
	       cnuasccl_comm_rank(comm), cnuasccl_comm_size(comm),
	       cnuasccl_comm_id(comm));
	cnuasccl_comm_destroy(comm);
	return 0;
}
