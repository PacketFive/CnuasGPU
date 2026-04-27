/*
 * peermem_lifetime_smoke - device-gated export lifetime and ownership.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Needs a real /dev/cnuasgpuN with the peer-memory ioctls; reports 77
 * (skip) otherwise. Covers the properties that only a live driver can
 * demonstrate:
 *
 *   1. An export outlives the /dev/cnuasgpuN descriptor that created
 *      it, and still reads back the right bytes afterwards.
 *   2. CNUASGPU_IOC_FREE refuses (-EBUSY) while an export is live.
 *   3. A range that is not covered by a single allocation this fd owns
 *      cannot be exported.
 *   4. Closing the last export of an orphaned allocation reclaims its
 *      device memory (visible in devmem_used).
 *   5. Sub-ranges of an allocation export independently.
 *
 * The end-to-end RDMA path (register, transfer, deregister) lives in
 * ../cnuas-peermem-smoke; this file deliberately stops at the dma-buf
 * so a failure here is unambiguously a CnuasGPU-side lifetime bug.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../cnuas_peermem.h"
#include "../../driver/cnuasgpu.h"

#define SKIP 77

static int failures;

#define CHECK(cond, fmt, ...)                                            \
	do {                                                             \
		if (!(cond)) {                                           \
			fprintf(stderr, "FAIL %s:%d: " fmt "\n",         \
				__FILE__, __LINE__, ##__VA_ARGS__);      \
			failures++;                                      \
		}                                                        \
	} while (0)

static const char *devnode(void)
{
	const char *env = getenv("CNUASGPU_DEVICE");

	return env ? env : "/dev/cnuasgpu0";
}

static int open_gpu(void)
{
	int fd = open(devnode(), O_RDWR | O_CLOEXEC);

	if (fd < 0) {
		fprintf(stderr, "SKIP: %s: %s\n", devnode(), strerror(errno));
		exit(SKIP);
	}
	return fd;
}

static uint64_t devmem_used(int fd)
{
	struct cnuasgpu_info info;

	memset(&info, 0, sizeof(info));
	if (ioctl(fd, CNUASGPU_IOC_INFO, &info) < 0)
		return UINT64_MAX;
	return info.devmem_used;
}

static uint64_t do_alloc(int fd, uint64_t size)
{
	struct cnuasgpu_alloc a;

	memset(&a, 0, sizeof(a));
	a.size = size;
	if (ioctl(fd, CNUASGPU_IOC_ALLOC, &a) < 0) {
		fprintf(stderr, "FAIL: ALLOC(%llu): %s\n",
			(unsigned long long)size, strerror(errno));
		exit(1);
	}
	return a.dev_offset;
}

static void seed(int fd, uint64_t off, size_t len, unsigned char base)
{
	struct cnuasgpu_memcpy cp;
	unsigned char *buf = malloc(len);
	size_t i;

	if (!buf) {
		fprintf(stderr, "FAIL: out of memory\n");
		exit(1);
	}
	for (i = 0; i < len; i++)
		buf[i] = (unsigned char)(base + i);

	memset(&cp, 0, sizeof(cp));
	cp.dev_offset = off;
	cp.user_ptr = (uint64_t)(uintptr_t)buf;
	cp.size = len;
	cp.direction = CNUASGPU_MEMCPY_H2D;
	if (ioctl(fd, CNUASGPU_IOC_MEMCPY, &cp) < 0) {
		fprintf(stderr, "FAIL: MEMCPY H2D: %s\n", strerror(errno));
		free(buf);
		exit(1);
	}
	free(buf);
}

int main(void)
{
	long page = sysconf(_SC_PAGESIZE);
	size_t len;
	struct cnuas_peermem_caps caps;
	cnuas_peermem_region *r = NULL, *r2 = NULL;
	uint64_t off, used_before, used_after;
	int gpu_fd;
	int rc;

	if (page <= 0)
		page = 4096;
	len = (size_t)page * 4;

	gpu_fd = open_gpu();

	rc = cnuas_peermem_query_caps(gpu_fd, &caps);
	if (rc) {
		close(gpu_fd);
		fprintf(stderr, "SKIP: capability ioctl unavailable (%s)\n",
			strerror(-rc));
		return SKIP;
	}
	if (!(caps.caps & CNUAS_PEERMEM_CAP_DMABUF)) {
		close(gpu_fd);
		fprintf(stderr, "SKIP: device reports no dma-buf peer memory\n");
		return SKIP;
	}

	/* ---- 3. ranges this fd does not own ------------------------ */
	rc = cnuas_peermem_export(gpu_fd, 0, len, 0, &r);
	CHECK(rc == -ENOENT || rc == -ERANGE,
	      "export before any allocation should fail, got %d", rc);
	CHECK(r == NULL, "failed export must not produce a region");

	off = do_alloc(gpu_fd, len);
	seed(gpu_fd, off, len, 0x40);

	/* One page past the end of the allocation. */
	rc = cnuas_peermem_export(gpu_fd, off, len + page, 0, &r);
	CHECK(rc < 0, "export past the end of an allocation should fail");
	CHECK(r == NULL, "failed export must not produce a region");

	/* ---- 5. independent sub-ranges ----------------------------- */
	rc = cnuas_peermem_export(gpu_fd, off, page, CNUAS_PEERMEM_F_CLOEXEC,
				  &r);
	CHECK(rc == 0, "first-page export failed: %d", rc);
	rc = cnuas_peermem_export(gpu_fd, off + page * 2, page * 2,
				  CNUAS_PEERMEM_F_CLOEXEC, &r2);
	CHECK(rc == 0, "tail export failed: %d", rc);
	if (r && r2)
		CHECK(cnuas_peermem_fd(r) != cnuas_peermem_fd(r2),
		      "two exports must have distinct descriptors");
	if (r2) {
		CHECK(cnuas_peermem_size(r2) == (uint64_t)page * 2,
		      "tail export size wrong");
		cnuas_peermem_close(r2);
		r2 = NULL;
	}

	/* ---- 2. FREE must refuse while exported -------------------- */
	{
		uint64_t arg = off;

		errno = 0;
		rc = ioctl(gpu_fd, CNUASGPU_IOC_FREE, &arg);
		CHECK(rc < 0 && errno == EBUSY,
		      "FREE of an exported range should be EBUSY, got rc=%d errno=%d",
		      rc, errno);
	}

	used_before = devmem_used(gpu_fd);

	/* ---- 1. the export outlives its creator -------------------- */
	if (r) {
		int dfd = cnuas_peermem_fd(r);
		unsigned char *map;

		close(gpu_fd);
		gpu_fd = -1;

		map = mmap(NULL, page, PROT_READ, MAP_SHARED, dfd, 0);
		if (map == MAP_FAILED) {
			CHECK(0, "mmap of dma-buf after closing the GPU fd: %s",
			      strerror(errno));
		} else {
			size_t i;
			int bad = 0;

			for (i = 0; i < (size_t)page && !bad; i++)
				if (map[i] != (unsigned char)(0x40 + i))
					bad = 1;
			CHECK(!bad,
			      "dma-buf contents wrong after closing the GPU fd");
			munmap(map, page);
		}
	}

	/* ---- 4. last export close reclaims the orphan -------------- */
	cnuas_peermem_close(r);
	r = NULL;

	gpu_fd = open(devnode(), O_RDWR | O_CLOEXEC);
	if (gpu_fd >= 0) {
		used_after = devmem_used(gpu_fd);
		if (used_before != UINT64_MAX && used_after != UINT64_MAX)
			CHECK(used_after + len <= used_before ||
			      used_after < used_before,
			      "orphaned allocation not reclaimed: used %llu -> %llu",
			      (unsigned long long)used_before,
			      (unsigned long long)used_after);
		close(gpu_fd);
	}

	if (failures) {
		fprintf(stderr, "peermem_lifetime_smoke: %d failure(s)\n",
			failures);
		return 1;
	}
	printf("peermem_lifetime_smoke: OK\n");
	return 0;
}
