/*
 * Minimal smoke test for /dev/cnuasgpu0 ioctls.
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "cnuasgpu.h"

int main(void)
{
	int fd = open("/dev/cnuasgpu0", O_RDWR);
	if (fd < 0) {
		perror("open");
		return 1;
	}

	struct cnuasgpu_info info = {0};
	if (ioctl(fd, CNUASGPU_IOC_INFO, &info) < 0) {
		perror("CNUASGPU_IOC_INFO");
		return 1;
	}
	printf("INFO: gpu_id=%u sm=%u lanes=%u devmem=%llu used=%llu\n",
	       info.gpu_id, info.sm_count, info.lanes_per_sm,
	       (unsigned long long)info.devmem_size,
	       (unsigned long long)info.devmem_used);

	struct cnuasgpu_alloc alloc = { .size = 1024 * 1024 };
	if (ioctl(fd, CNUASGPU_IOC_ALLOC, &alloc) < 0) {
		perror("CNUASGPU_IOC_ALLOC");
		return 1;
	}
	printf("ALLOC: 1 MiB at dev_offset=0x%llx\n",
	       (unsigned long long)alloc.dev_offset);

	char *src = malloc(4096);
	char *dst = calloc(1, 4096);
	memset(src, 0xAB, 4096);

	struct cnuasgpu_memcpy h2d = {
		.dev_offset = alloc.dev_offset,
		.user_ptr = (unsigned long)src,
		.size = 4096,
		.direction = CNUASGPU_MEMCPY_H2D,
	};
	if (ioctl(fd, CNUASGPU_IOC_MEMCPY, &h2d) < 0) {
		perror("MEMCPY H2D");
		return 1;
	}

	struct cnuasgpu_memcpy d2h = h2d;
	d2h.user_ptr = (unsigned long)dst;
	d2h.direction = CNUASGPU_MEMCPY_D2H;
	if (ioctl(fd, CNUASGPU_IOC_MEMCPY, &d2h) < 0) {
		perror("MEMCPY D2H");
		return 1;
	}

	if (memcmp(src, dst, 4096) != 0) {
		fprintf(stderr, "MISMATCH after H2D/D2H roundtrip\n");
		return 1;
	}
	printf("MEMCPY: H2D + D2H roundtrip 4 KiB matches\n");

	if (ioctl(fd, CNUASGPU_IOC_FREE, &alloc.dev_offset) < 0) {
		perror("FREE");
		return 1;
	}
	printf("FREE: ok\n");

	if (ioctl(fd, CNUASGPU_IOC_INFO, &info) < 0) {
		perror("INFO 2");
		return 1;
	}
	printf("INFO: used=%llu (after free)\n",
	       (unsigned long long)info.devmem_used);

	close(fd);
	return 0;
}
