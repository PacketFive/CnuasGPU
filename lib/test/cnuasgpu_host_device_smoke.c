/*
 * cnuasgpu_host_device_smoke - gated integration test for
 * cnuasgpu_host.ko.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Needs a loaded cnuasgpu_host.ko and a /dev/cnuasgpu_hostN it can
 * open; reports 77 (skip) otherwise. Everything here is a property only
 * the real module can demonstrate, which is why none of it is in the
 * fake-driver unit test:
 *
 *   1. The node exists with no PCI function, and what it reports
 *      through sysfs matches what it reports through the ioctls.
 *   2. A mapping and a copy address the same pages, in both directions.
 *   3. A pinned allocation is refused by the configured ceiling with a
 *      distinct error, and the accounting moves with it.
 *   4. A dma-buf export outlives the descriptor that made it, is
 *      refused for an unpinned allocation, blocks an explicit free, and
 *      carries writes between two processes.
 *   5. Asynchronous operations run in submission order, report their
 *      own errors, make the descriptor readable, and are cancelled
 *      rather than leaked when the descriptor closes with work queued.
 *   6. The calls the host node does not implement say so.
 *
 * CNUASGPU_HOST_DEVICE overrides the node path. The suite that runs
 * this is `make -C lib check-device`, and scripts/run-hostdev-vm.sh
 * runs it in a throwaway guest for machines where a module cannot be
 * loaded.
 */
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../../driver/cnuasgpu_host.h"

#define SKIP 77

static int checks;
static int failures;

#define CHECK(cond, what)                                                 \
	do {                                                              \
		checks++;                                                 \
		if (!(cond)) {                                            \
			printf("FAIL %s (%s:%d, errno=%d %s)\n", what,    \
			       __FILE__, __LINE__, errno,                 \
			       strerror(errno));                          \
			failures++;                                       \
		}                                                         \
	} while (0)

static const char *devnode(void)
{
	const char *env = getenv("CNUASGPU_HOST_DEVICE");

	return env ? env : "/dev/cnuasgpu_host0";
}

static int open_node(void)
{
	int fd = open(devnode(), O_RDWR | O_CLOEXEC);

	if (fd < 0) {
		fprintf(stderr, "SKIP: %s: %s\n", devnode(), strerror(errno));
		exit(SKIP);
	}
	return fd;
}

static int read_sysfs_u64(const char *attr, unsigned long long *out)
{
	char path[256];
	char buf[64];
	const char *name = strrchr(devnode(), '/');
	FILE *f;

	name = name ? name + 1 : devnode();
	snprintf(path, sizeof(path), "/sys/class/%s/%s/%s",
		 CNUASGPU_HOST_DRV_NAME, name, attr);
	f = fopen(path, "r");
	if (!f)
		return -1;
	if (!fgets(buf, sizeof(buf), f)) {
		fclose(f);
		return -1;
	}
	fclose(f);
	*out = strtoull(buf, NULL, 0);
	return 0;
}

/*
 * How much of the arena can still be handed out. Offsets come from a
 * bump allocator and are never reused, so this is the high-water mark of
 * that allocator rather than the live allocation total: an earlier case
 * that allocated and freed repeatedly has consumed arena that
 * devmem_used no longer counts.
 */
static uint64_t arena_remaining(int fd, uint64_t devmem_size)
{
	unsigned long long reserved = 0;

	if (read_sysfs_u64("devmem_reserved", &reserved) != 0) {
		struct cnuasgpu_info info;

		memset(&info, 0, sizeof(info));
		if (ioctl(fd, CNUASGPU_IOC_INFO, &info) != 0)
			return 0;
		reserved = info.devmem_used;
	}
	return reserved < devmem_size ? devmem_size - reserved : 0;
}

static int get_caps(int fd, struct cnuasgpu_host_caps *caps)
{
	memset(caps, 0, sizeof(*caps));
	caps->abi_version = CNUASGPU_HOST_CAPS_ABI_VERSION;
	return ioctl(fd, CNUASGPU_HOST_IOC_CAPS, caps);
}

static int alloc_flags(int fd, uint64_t size, uint32_t flags, uint64_t *off)
{
	struct cnuasgpu_host_alloc a;

	memset(&a, 0, sizeof(a));
	a.abi_version = CNUASGPU_HOST_ALLOC_ABI_VERSION;
	a.flags = flags;
	a.size = size;
	if (ioctl(fd, CNUASGPU_HOST_IOC_ALLOC, &a) < 0)
		return -1;
	*off = a.dev_offset;
	return 0;
}

static int do_memcpy(int fd, uint64_t off, void *host, uint64_t size,
		     uint32_t dir)
{
	struct cnuasgpu_memcpy m;

	memset(&m, 0, sizeof(m));
	m.dev_offset = off;
	m.user_ptr = (uint64_t)(uintptr_t)host;
	m.size = size;
	m.direction = dir;
	return ioctl(fd, CNUASGPU_IOC_MEMCPY, &m);
}

static int submit(int fd, const struct cnuasgpu_host_op *ops, uint32_t count,
		  uint32_t *accepted, uint64_t *first_seq)
{
	struct cnuasgpu_host_submit s;

	memset(&s, 0, sizeof(s));
	s.abi_version = CNUASGPU_HOST_ASYNC_ABI_VERSION;
	s.count = count;
	s.ops = (uint64_t)(uintptr_t)ops;
	if (ioctl(fd, CNUASGPU_HOST_IOC_SUBMIT, &s) < 0)
		return -1;
	if (accepted)
		*accepted = s.accepted;
	if (first_seq)
		*first_seq = s.first_seq;
	return 0;
}

static int reap(int fd, struct cnuasgpu_host_completion *out, uint32_t cap,
		uint32_t min_count, int timeout_ms, uint32_t *n)
{
	struct cnuasgpu_host_wait w;

	memset(&w, 0, sizeof(w));
	w.abi_version = CNUASGPU_HOST_ASYNC_ABI_VERSION;
	w.count = cap;
	w.min_count = min_count;
	w.entries = (uint64_t)(uintptr_t)out;
	w.timeout_ms = timeout_ms;
	if (ioctl(fd, CNUASGPU_HOST_IOC_WAIT, &w) < 0)
		return -1;
	*n = w.count;
	return 0;
}

/* ---- Tests ----------------------------------------------------------- */

static void test_node_and_caps(int fd, struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_info info;
	struct cnuasgpu_caps legacy;
	unsigned long long sysfs;

	CHECK(get_caps(fd, caps) == 0, "the host capability ioctl answers");
	CHECK(caps->abi_version == CNUASGPU_HOST_CAPS_ABI_VERSION,
	      "the driver answers with the abi version it was asked for");
	CHECK((caps->caps & ~(uint32_t)CNUASGPU_HOST_CAP_ALL) == 0,
	      "no capability bit outside the defined set is reported");
	CHECK(caps->devmem_size > 0, "the arena has a size");
	CHECK(caps->alloc_align >= 4096,
	      "allocations are at least page granular");

	if (read_sysfs_u64("caps", &sysfs) == 0)
		CHECK(sysfs == caps->caps,
		      "sysfs and the ioctl report the same capabilities");
	if (read_sysfs_u64("devmem_size", &sysfs) == 0)
		CHECK(sysfs == caps->devmem_size,
		      "sysfs and the ioctl report the same arena size");
	if (read_sysfs_u64("devmem_reserved", &sysfs) == 0)
		CHECK(sysfs <= caps->devmem_size,
		      "the bump high-water mark stays inside the arena");

	memset(&info, 0, sizeof(info));
	CHECK(ioctl(fd, CNUASGPU_IOC_INFO, &info) == 0,
	      "the shared info ioctl answers on a host node");
	CHECK(info.devmem_size == caps->devmem_size,
	      "info and caps agree on the arena size");
	CHECK(info.fw_version == 0 && info.tensor_size == 0,
	      "no firmware or tile unit is claimed where there is none");

	/*
	 * The shared capability ioctl reports what cnuasgpu.ko's bits
	 * mean, and neither of them is true here: there is no CnuasLink
	 * fabric and the dma-buf export is host RAM rather than a BAR
	 * window.
	 */
	memset(&legacy, 0, sizeof(legacy));
	legacy.abi_version = CNUASGPU_CAPS_ABI_VERSION;
	CHECK(ioctl(fd, CNUASGPU_IOC_CAPS, &legacy) == 0,
	      "the shared capability ioctl answers on a host node");
	CHECK(legacy.caps == 0,
	      "no PCI or link capability is claimed by a host node");
	CHECK(legacy.export_max == caps->devmem_size,
	      "the shared capability ioctl sizes exports from the arena");
}

static void test_unimplemented(int fd)
{
	struct cnuasgpu_link_status st;
	struct cnuasgpu_link_xfer x;

	memset(&st, 0, sizeof(st));
	memset(&x, 0, sizeof(x));

	/* Recognised and refused, not "unknown ioctl": a caller has to be
	 * able to tell an absent fabric from an old driver. */
	CHECK(ioctl(fd, CNUASGPU_IOC_LINK_STATUS, &st) < 0 &&
	      errno == EOPNOTSUPP,
	      "link status is refused with EOPNOTSUPP, not ENOTTY");
	CHECK(ioctl(fd, CNUASGPU_IOC_LINK_SEND, &x) < 0 && errno == EOPNOTSUPP,
	      "link send is refused with EOPNOTSUPP");
	CHECK(ioctl(fd, _IO(CNUASGPU_IOCTL_BASE, 99)) < 0 && errno == ENOTTY,
	      "a genuinely unknown command is ENOTTY");
}

static void test_alloc_and_zerocopy(int fd, struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_alloc a;
	uint64_t off = 0;
	uint64_t bad = 0;
	unsigned char src[512], back[512];
	unsigned char *map;
	size_t map_len = 64 * 1024;

	memset(&a, 0, sizeof(a));
	a.size = 4096;
	CHECK(ioctl(fd, CNUASGPU_IOC_ALLOC, &a) == 0,
	      "the shared allocation ioctl works unchanged");
	CHECK(a.dev_offset % caps->alloc_align == 0,
	      "the shared allocation ioctl returns an aligned offset");

	CHECK(alloc_flags(fd, map_len, 0, &off) == 0,
	      "a flagged allocation with no flags succeeds");
	CHECK(off % caps->alloc_align == 0,
	      "a flagged allocation returns an aligned offset");

	CHECK(alloc_flags(fd, 0, 0, &bad) < 0 && errno == EINVAL,
	      "a zero-sized allocation is refused");
	CHECK(alloc_flags(fd, caps->devmem_size + 1, 0, &bad) < 0 &&
	      errno == ENOMEM,
	      "an allocation larger than the arena is refused");
	CHECK(alloc_flags(fd, 4096, 0x40, &bad) < 0 && errno == EINVAL,
	      "an undefined allocation flag is refused");

	/*
	 * Page alignment is a wrapping add on a 64 bit size, so a size
	 * just below the top rounds to zero. Both allocation ioctls have
	 * to refuse it: one that accepted it would hand out an offset
	 * without advancing the bump allocator and could then issue the
	 * same offset twice.
	 */
	CHECK(alloc_flags(fd, UINT64_MAX, 0, &bad) < 0 && errno == EOVERFLOW,
	      "a size whose alignment wraps is refused by the flagged ioctl");
	memset(&a, 0, sizeof(a));
	a.size = UINT64_MAX;
	CHECK(ioctl(fd, CNUASGPU_IOC_ALLOC, &a) < 0 && errno == EOVERFLOW,
	      "a size whose alignment wraps is refused by the shared ioctl");
	/* The largest size that does not wrap is still larger than any
	 * arena, so it is refused for a different and correct reason. */
	memset(&a, 0, sizeof(a));
	a.size = UINT64_MAX - (4096 - 1);
	CHECK(ioctl(fd, CNUASGPU_IOC_ALLOC, &a) < 0 && errno == ENOMEM,
	      "the largest non-wrapping size is refused as out of memory");
	memset(&a, 0, sizeof(a));
	a.size = caps->devmem_size + 1;
	CHECK(ioctl(fd, CNUASGPU_IOC_ALLOC, &a) < 0 && errno == ENOMEM,
	      "the shared ioctl refuses an allocation larger than the arena");
	memset(&a, 0, sizeof(a));
	a.size = 0;
	CHECK(ioctl(fd, CNUASGPU_IOC_ALLOC, &a) < 0 && errno == EINVAL,
	      "the shared ioctl refuses a zero-sized allocation");

	for (size_t i = 0; i < sizeof(src); i++)
		src[i] = (unsigned char)(i * 3 + 11);
	CHECK(do_memcpy(fd, off, src, sizeof(src), CNUASGPU_MEMCPY_H2D) == 0,
	      "host to device copy succeeds");

	if (!(caps->caps & CNUASGPU_HOST_CAP_ZEROCOPY)) {
		void *p = mmap(NULL, map_len, PROT_READ | PROT_WRITE,
			       MAP_SHARED, fd, (off_t)off);

		CHECK(p == MAP_FAILED && errno == EOPNOTSUPP,
		      "mmap is refused when zero-copy is disabled");
		return;
	}

	map = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
		   (off_t)off);
	CHECK(map != MAP_FAILED, "the arena maps into the process");
	if (map == MAP_FAILED)
		return;

	/* The mapping and the copy have to be the same pages, in both
	 * directions: this is the whole of what zero-copy means here. */
	CHECK(memcmp(map, src, sizeof(src)) == 0,
	      "the mapping shows what the copy wrote");
	memset(map + 1024, 0x5a, 256);
	memset(back, 0, sizeof(back));
	CHECK(do_memcpy(fd, off + 1024, back, 256, CNUASGPU_MEMCPY_D2H) == 0,
	      "device to host copy succeeds");
	for (int i = 0; i < 256; i++)
		if (back[i] != 0x5a) {
			CHECK(0, "the copy sees what the mapping wrote");
			break;
		}
	checks++;

	CHECK(munmap(map, map_len) == 0, "the mapping unmaps");

	/* Bounds: a mapping that runs off the end of the arena is a
	 * request for memory that does not exist. */
	map = mmap(NULL, 2 * 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
		   (off_t)(caps->devmem_size - 4096));
	CHECK(map == MAP_FAILED && errno == EINVAL,
	      "a mapping past the end of the arena is refused");
	if (map != MAP_FAILED)
		munmap(map, 2 * 4096);
}

static void test_memcpy_bounds(int fd, struct cnuasgpu_host_caps *caps)
{
	unsigned char buf[64];
	struct cnuasgpu_memcpy m;

	CHECK(do_memcpy(fd, caps->devmem_size - 8, buf, sizeof(buf),
			CNUASGPU_MEMCPY_D2H) < 0 && errno == EINVAL,
	      "a copy running off the end of the arena is refused");
	CHECK(do_memcpy(fd, UINT64_MAX - 4, buf, sizeof(buf),
			CNUASGPU_MEMCPY_D2H) < 0 && errno == EINVAL,
	      "a copy whose range wraps is refused");
	CHECK(do_memcpy(fd, 0, buf, 0, CNUASGPU_MEMCPY_D2H) < 0 &&
	      errno == EINVAL, "a zero-sized copy is refused");

	/* Overlapping device-to-device is undefined against the emulated
	 * device, so the host node refuses it rather than letting code
	 * pass here and corrupt data there. */
	memset(&m, 0, sizeof(m));
	m.dev_offset = 0;
	m.user_ptr = 2048;
	m.size = 4096;
	m.direction = CNUASGPU_MEMCPY_D2D;
	CHECK(ioctl(fd, CNUASGPU_IOC_MEMCPY, &m) < 0 && errno == EINVAL,
	      "an overlapping device-to-device copy is refused");

	memset(&m, 0, sizeof(m));
	m.direction = CNUASGPU_MEMCPY_H2D;
	m.size = 16;
	m.reserved = 1;
	CHECK(ioctl(fd, CNUASGPU_IOC_MEMCPY, &m) < 0 && errno == EINVAL,
	      "a dirty reserved field is refused");
}

static void test_pinned(int fd, struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_host_caps after;
	uint64_t off = 0;
	uint64_t big = 0;

	if (!(caps->caps & CNUASGPU_HOST_CAP_PINNED)) {
		CHECK(alloc_flags(fd, 4096, CNUASGPU_HOST_ALLOC_F_PINNED,
				  &off) < 0 && errno == EOPNOTSUPP,
		      "pinned allocation is refused when the feature is off");
		return;
	}

	CHECK(caps->pinned_max > 0,
	      "a pinned-capable node reports a ceiling");
	CHECK(alloc_flags(fd, 4096, CNUASGPU_HOST_ALLOC_F_PINNED, &off) == 0,
	      "a pinned allocation inside the ceiling succeeds");

	CHECK(get_caps(fd, &after) == 0 &&
	      after.pinned_used >= caps->pinned_used + 4096,
	      "the pinned accounting moves with the allocation");

	/*
	 * The ceiling is a configured policy, so it reports something a
	 * caller can tell apart from a machine that is out of memory.
	 */
	CHECK(alloc_flags(fd, caps->pinned_max, CNUASGPU_HOST_ALLOC_F_PINNED,
			  &big) < 0 && errno == EDQUOT,
	      "exceeding the pinned ceiling reports EDQUOT, not ENOMEM");
	/* The ceiling is checked before the arena, so the answer does not
	 * depend on how full the arena happens to be. */
	CHECK(alloc_flags(fd, caps->devmem_size, CNUASGPU_HOST_ALLOC_F_PINNED,
			  &big) < 0 && errno == EDQUOT,
	      "a pinned request over both limits reports the ceiling first");
	CHECK(alloc_flags(fd, caps->devmem_size, 0, &big) < 0 &&
	      errno == ENOMEM,
	      "an unpinned request over the arena still reports ENOMEM");

	CHECK(ioctl(fd, CNUASGPU_IOC_FREE, &off) == 0,
	      "a pinned allocation frees");
	CHECK(get_caps(fd, &after) == 0 &&
	      after.pinned_used == caps->pinned_used,
	      "freeing releases the pinned commitment");
}

static void test_free_rules(int fd)
{
	uint64_t off = 0;
	uint64_t bogus = 0xdeadb000ull;

	CHECK(alloc_flags(fd, 4096, 0, &off) == 0, "allocation for free rules");
	CHECK(ioctl(fd, CNUASGPU_IOC_FREE, &off) == 0, "free succeeds once");
	CHECK(ioctl(fd, CNUASGPU_IOC_FREE, &off) < 0 && errno == EINVAL,
	      "freeing the same offset twice is refused");
	CHECK(ioctl(fd, CNUASGPU_IOC_FREE, &bogus) < 0 && errno == EINVAL,
	      "freeing an offset this descriptor never owned is refused");
}

static void test_dmabuf(struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_export_dmabuf e;
	unsigned char pattern[256];
	unsigned char back[256];
	uint64_t pinned = 0, unpinned = 0;
	int fd, dfd;
	unsigned char *map;
	pid_t child;
	int status = 0;

	fd = open_node();

	if (!(caps->caps & CNUASGPU_HOST_CAP_DMABUF)) {
		memset(&e, 0, sizeof(e));
		e.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
		e.size = 4096;
		CHECK(ioctl(fd, CNUASGPU_IOC_EXPORT_DMABUF, &e) < 0 &&
		      errno == EOPNOTSUPP,
		      "export is refused when the feature is off");
		close(fd);
		return;
	}

	CHECK(alloc_flags(fd, 8192, CNUASGPU_HOST_ALLOC_F_PINNED,
			  &pinned) == 0, "pinned allocation for export");
	CHECK(alloc_flags(fd, 8192, 0, &unpinned) == 0,
	      "unpinned allocation for the refusal case");

	for (size_t i = 0; i < sizeof(pattern); i++)
		pattern[i] = (unsigned char)(0xa0 + (i & 0x1f));
	CHECK(do_memcpy(fd, pinned, pattern, sizeof(pattern),
			CNUASGPU_MEMCPY_H2D) == 0, "seed the exported range");

	/* An exporter has to publish a page list that stays valid, and
	 * only a pinned allocation has one. */
	memset(&e, 0, sizeof(e));
	e.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
	e.dev_offset = unpinned;
	e.size = 4096;
	CHECK(ioctl(fd, CNUASGPU_IOC_EXPORT_DMABUF, &e) < 0 &&
	      errno == EOPNOTSUPP,
	      "exporting an unpinned allocation is refused");

	memset(&e, 0, sizeof(e));
	e.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
	e.dev_offset = pinned;
	e.size = 4096;
	e.fd = -1;
	CHECK(ioctl(fd, CNUASGPU_IOC_EXPORT_DMABUF, &e) == 0 && e.fd >= 0,
	      "a pinned window exports");
	dfd = e.fd;

	/* An explicit free of an exported range is a consumer bug, not an
	 * ordinary teardown, so it is reported rather than deferred. */
	CHECK(ioctl(fd, CNUASGPU_IOC_FREE, &pinned) < 0 && errno == EBUSY,
	      "freeing an exported allocation reports EBUSY");

	/*
	 * DMA_BUF_IOCTL_SYNC passes END straight through, so an unmatched
	 * END is something any holder of the descriptor can ask for. It
	 * has to be an error rather than a kernel warning, or userspace
	 * can taint the kernel at will.
	 */
	{
		struct dma_buf_sync sync;

		memset(&sync, 0, sizeof(sync));
		sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
		CHECK(ioctl(dfd, DMA_BUF_IOCTL_SYNC, &sync) < 0 &&
		      errno == EINVAL,
		      "an unmatched end of CPU access is refused, not warned");

		sync.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ;
		CHECK(ioctl(dfd, DMA_BUF_IOCTL_SYNC, &sync) == 0,
		      "a read-direction begin of CPU access is allowed");
		sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
		CHECK(ioctl(dfd, DMA_BUF_IOCTL_SYNC, &sync) == 0,
		      "the matching end of CPU access is allowed");
	}

	map = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, dfd, 0);
	CHECK(map != MAP_FAILED, "the exported descriptor maps");
	if (map != MAP_FAILED) {
		CHECK(memcmp(map, pattern, sizeof(pattern)) == 0,
		      "the export shows the bytes the device copy wrote");

		/* Cross-process sharing, which is the thing a mapping
		 * alone cannot do: the child writes through its own
		 * mapping of the inherited descriptor and the parent
		 * reads the result through the device. */
		child = fork();
		if (child == 0) {
			unsigned char *cmap = mmap(NULL, 4096,
						   PROT_READ | PROT_WRITE,
						   MAP_SHARED, dfd, 0);
			if (cmap == MAP_FAILED)
				_exit(2);
			memset(cmap, 0x77, 128);
			munmap(cmap, 4096);
			_exit(0);
		}
		CHECK(child > 0, "fork for the cross-process export test");
		if (child > 0) {
			waitpid(child, &status, 0);
			CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
			      "the child mapped the exported descriptor");
			memset(back, 0, sizeof(back));
			CHECK(do_memcpy(fd, pinned, back, 128,
					CNUASGPU_MEMCPY_D2H) == 0,
			      "read back what the child wrote");
			int same = 1;
			for (int i = 0; i < 128; i++)
				if (back[i] != 0x77)
					same = 0;
			checks++;
			if (!same) {
				printf("FAIL a write in another process is visible through the device (%s:%d)\n",
				       __FILE__, __LINE__);
				failures++;
			}
		}
		munmap(map, 4096);
	}

	/*
	 * The export is independent of the descriptor that made it:
	 * closing the node orphans the allocation rather than reclaiming
	 * it, and the exported memory stays readable.
	 */
	close(fd);
	map = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, dfd, 0);
	CHECK(map != MAP_FAILED,
	      "the export still maps after its node descriptor closed");
	if (map != MAP_FAILED) {
		CHECK(memcmp(map + 128, pattern + 128, 128) == 0,
		      "the orphaned export still holds its bytes");
		munmap(map, 4096);
	}
	close(dfd);

	/* A read-only export must not hand out a writable mapping, and
	 * the refusal has to survive a later mprotect. */
	fd = open_node();
	CHECK(alloc_flags(fd, 4096, CNUASGPU_HOST_ALLOC_F_PINNED,
			  &pinned) == 0, "pinned allocation for a read-only "
			  "export");
	memset(&e, 0, sizeof(e));
	e.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
	e.flags = CNUASGPU_EXPORT_F_RDONLY | CNUASGPU_EXPORT_F_CLOEXEC;
	e.dev_offset = pinned;
	e.size = 4096;
	e.fd = -1;
	CHECK(ioctl(fd, CNUASGPU_IOC_EXPORT_DMABUF, &e) == 0 && e.fd >= 0,
	      "a read-only window exports");
	dfd = e.fd;
	map = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, dfd, 0);
	CHECK(map == MAP_FAILED && errno == EPERM,
	      "a writable mapping of a read-only export is refused");
	if (map != MAP_FAILED)
		munmap(map, 4096);
	{
		struct dma_buf_sync sync;

		memset(&sync, 0, sizeof(sync));
		sync.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
		CHECK(ioctl(dfd, DMA_BUF_IOCTL_SYNC, &sync) < 0 &&
		      errno == EPERM,
		      "a writing begin of CPU access on a read-only export "
		      "is refused");
	}
	map = mmap(NULL, 4096, PROT_READ, MAP_SHARED, dfd, 0);
	CHECK(map != MAP_FAILED, "a read-only mapping of it is allowed");
	if (map != MAP_FAILED) {
		CHECK(mprotect(map, 4096, PROT_READ | PROT_WRITE) < 0,
		      "mprotect cannot re-acquire write on a read-only "
		      "export");
		munmap(map, 4096);
	}
	close(dfd);
	close(fd);
}


/*
 * The same work as the batched path, submitted one operation at a time,
 * for a node configured with a queue too small to hold a batch. It
 * proves the same thing the batched path does -- that operations run in
 * the order they were submitted and each reports its own completion --
 * without assuming room the node does not have.
 */
