/* libcnuasdev host-backend example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuasdev.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEV(call) do {                                                     \
	cnuasdev_status_t s_ = (call);                                      \
	if (s_ != CNUASDEV_OK) {                                            \
		fprintf(stderr, "%s: %s\n", #call, cnuasdev_status_str(s_)); \
		return 1;                                                    \
	}                                                                    \
} while (0)

int main(void)
{
	const uint32_t input[] = { 3, 1, 4, 1, 5 };
	uint32_t output[5] = { 0 };
	cnuasdev_device_t *dev = NULL;
	struct cnuasdev_device_info info;
	struct cnuasdev_caps caps;
	uint64_t offset = 0;
	void *mapped = NULL;

	setenv("CNUAS_DEVICE_BACKEND", "host", 0);
	setenv("CNUAS_HOST_ARENA_MB", "8", 0);

	if (cnuasdev_get_device_count() != 1) {
		fprintf(stderr, "host backend did not expose one device\n");
		return 1;
	}

	DEV(cnuasdev_open(0, &dev));
	DEV(cnuasdev_query_info(dev, &info));
	DEV(cnuasdev_query_caps(dev, &caps));
	DEV(cnuasdev_alloc(dev, sizeof(input), &offset));
	DEV(cnuasdev_memcpy(dev, offset, (void *)input, sizeof(input),
	                    CNUASDEV_MEMCPY_H2D));
	DEV(cnuasdev_mmap(dev, offset, sizeof(input), &mapped));

	((uint32_t *)mapped)[1] = 9;
	DEV(cnuasdev_munmap(mapped, sizeof(input)));
	DEV(cnuasdev_memcpy(dev, offset, output, sizeof(output),
	                    CNUASDEV_MEMCPY_D2H));

	if (memcmp(output, (uint32_t[]){ 3, 9, 4, 1, 5 }, sizeof(output)) != 0) {
		fprintf(stderr, "mapped and copied views disagree\n");
		return 1;
	}

	printf("backend=%s memory=%llu MiB caps=0x%x roundtrip=PASS\n",
	       cnuasdev_backend_name(cnuasdev_backend(dev)),
	       (unsigned long long)(info.devmem_size >> 20), caps.caps);

	DEV(cnuasdev_free(dev, offset));
	cnuasdev_close(dev);
	return 0;
}
