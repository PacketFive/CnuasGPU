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
static void test_async_small(int fd, struct cnuasgpu_host_caps *caps,
			     uint64_t off, const unsigned char *src,
			     size_t src_len)
{
	struct cnuasgpu_host_op op;
	struct cnuasgpu_host_completion done[4];
	unsigned char back[512];
	uint64_t seq = 0;
	uint32_t accepted = 0, n = 0;
	uint32_t opcodes[3] = {
		CNUASGPU_HOST_OP_FILL,
		CNUASGPU_HOST_OP_COPY_H2D,
		CNUASGPU_HOST_OP_COPY_D2D,
	};

	(void)caps;
	for (int i = 0; i < 3; i++) {
		memset(&op, 0, sizeof(op));
		op.opcode = opcodes[i];
		op.user_data = 0xc0 + i;
		switch (opcodes[i]) {
		case CNUASGPU_HOST_OP_FILL:
			op.dev_offset = off;
			op.src = 0xee;
			op.size = 4096;
			break;
		case CNUASGPU_HOST_OP_COPY_H2D:
			op.dev_offset = off;
			op.src = (uint64_t)(uintptr_t)src;
			op.size = src_len;
			break;
		default:
			op.dev_offset = off + 8192;
			op.src = off;
			op.size = 4096;
			break;
		}
		CHECK(submit(fd, &op, 1, &accepted, &seq) == 0 && accepted == 1,
		      "a single operation submits on a small queue");
		CHECK(reap(fd, done, 4, 1, 2000, &n) == 0 && n == 1,
		      "its completion is reaped");
		if (n == 1) {
			CHECK(done[0].result == 0,
			      "the operation reports success");
			CHECK(done[0].user_data == (uint64_t)(0xc0 + i),
			      "the completion carries its own cookie");
		}
	}

	memset(back, 0, sizeof(back));
	CHECK(do_memcpy(fd, off + 8192, back, src_len,
			CNUASGPU_MEMCPY_D2H) == 0, "read back the result");
	CHECK(memcmp(back, src, src_len) == 0,
	      "the operations ran in the order they were submitted");
}

/*
 * A queue that is full has to refuse rather than grow. Filling it takes
 * the reported depth exactly, so this also checks that the depth the
 * node advertises is the depth it enforces.
 */
static void test_async_queue_full(int fd, struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_host_op ops[CNUASGPU_HOST_BATCH_MAX];
	struct cnuasgpu_host_completion done[64];
	uint32_t depth = caps->queue_depth;
	uint32_t batch = caps->batch_max;
	uint32_t queued = 0;
	uint32_t accepted = 0, n = 0;
	uint64_t seq = 0;

	if (depth > 64 || batch > CNUASGPU_HOST_BATCH_MAX)
		return;

	memset(ops, 0, sizeof(ops));
	for (uint32_t i = 0; i < batch; i++)
		ops[i].opcode = CNUASGPU_HOST_OP_NOP;

	while (queued < depth) {
		uint32_t want = depth - queued < batch ? depth - queued : batch;

		if (submit(fd, ops, want, &accepted, &seq) != 0)
			break;
		if (accepted == 0)
			break;
		queued += accepted;
	}
	CHECK(queued == depth,
	      "the queue accepts exactly the depth it advertises");

	/* Nothing has been reaped, so the ring is full and the next
	 * submission has nowhere to go. */
	CHECK(submit(fd, ops, 1, &accepted, &seq) < 0 && errno == EAGAIN,
	      "submitting to a full queue reports EAGAIN rather than growing");

	while (queued) {
		if (reap(fd, done, 64, 1, 2000, &n) != 0 || n == 0)
			break;
		queued -= n;
	}
	CHECK(queued == 0, "every queued operation produced a completion");
}

static void test_async(struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_host_op ops[8];
	struct cnuasgpu_host_completion done[16];
	struct cnuasgpu_host_submit s;
	struct pollfd pfd;
	unsigned char src[512], back[512];
	uint64_t off = 0, seq = 0;
	uint32_t accepted = 0, n = 0;
	void *noaccess;
	int fd;

	fd = open_node();

	if (!(caps->caps & CNUASGPU_HOST_CAP_ASYNC)) {
		memset(ops, 0, sizeof(ops));
		ops[0].opcode = CNUASGPU_HOST_OP_NOP;
		CHECK(submit(fd, ops, 1, &accepted, &seq) < 0 &&
		      errno == EOPNOTSUPP,
		      "submission is refused when async is disabled");
		CHECK(reap(fd, done, 4, 0, 0, &n) < 0 && errno == EOPNOTSUPP,
		      "reaping is refused when async is disabled");
		pfd.fd = fd;
		pfd.events = POLLIN;
		CHECK(poll(&pfd, 1, 0) == 1 && (pfd.revents & POLLERR),
		      "poll reports an error rather than sleeping forever");
		close(fd);
		return;
	}

	CHECK(caps->queue_depth >= CNUASGPU_HOST_QDEPTH_MIN,
	      "an async node reports a queue depth");
	CHECK(caps->batch_max >= CNUASGPU_HOST_BATCH_MIN,
	      "an async node reports a batch limit");

	CHECK(alloc_flags(fd, 64 * 1024, 0, &off) == 0,
	      "allocation for the async tests");
	for (size_t i = 0; i < sizeof(src); i++)
		src[i] = (unsigned char)(i ^ 0x3c);

	/*
	 * The queue depth and the batch limit are module parameters, and a
	 * configuration small enough to make a four-operation batch
	 * impossible is a configuration worth testing rather than one to
	 * assume away. The same three operations are submitted either as
	 * one batch or one at a time, and the ordering property is checked
	 * the same way afterwards: the fill must land before the copy that
	 * overwrites part of it, and the device copy must see the result of
	 * both.
	 */
	if (caps->batch_max < 4 || caps->queue_depth < 4) {
		test_async_small(fd, caps, off, src, sizeof(src));
		test_async_queue_full(fd, caps);
		close(fd);
		return;
	}

	memset(ops, 0, sizeof(ops));
	ops[0].opcode = CNUASGPU_HOST_OP_FILL;
	ops[0].dev_offset = off;
	ops[0].src = 0xee;
	ops[0].size = 4096;
	ops[0].user_data = 0xa1;
	ops[1].opcode = CNUASGPU_HOST_OP_COPY_H2D;
	ops[1].dev_offset = off;
	ops[1].src = (uint64_t)(uintptr_t)src;
	ops[1].size = sizeof(src);
	ops[1].user_data = 0xa2;
	ops[2].opcode = CNUASGPU_HOST_OP_COPY_D2D;
	ops[2].dev_offset = off + 8192;
	ops[2].src = off;
	ops[2].size = 4096;
	ops[2].user_data = 0xa3;
	ops[3].opcode = CNUASGPU_HOST_OP_BARRIER;
	ops[3].user_data = 0xa4;

	CHECK(submit(fd, ops, 4, &accepted, &seq) == 0,
	      "a four-operation batch submits");
	CHECK(accepted == 4, "all four operations are accepted");

	pfd.fd = fd;
	pfd.events = POLLIN;
	CHECK(poll(&pfd, 1, 2000) == 1 && (pfd.revents & POLLIN),
	      "the descriptor becomes readable when work completes");

	CHECK(reap(fd, done, 16, 4, 2000, &n) == 0 && n == 4,
	      "four completions are reaped");
	if (n == 4) {
		CHECK(done[0].seq == seq && done[1].seq == seq + 1 &&
		      done[2].seq == seq + 2 && done[3].seq == seq + 3,
		      "completions arrive in submission order");
		CHECK(done[0].user_data == 0xa1 && done[3].user_data == 0xa4,
		      "each completion carries its own cookie");
		CHECK(done[0].result == 0 && done[1].result == 0 &&
		      done[2].result == 0 && done[3].result == 0,
		      "every operation reports success");
		CHECK(done[3].opcode == CNUASGPU_HOST_OP_BARRIER,
		      "the completion carries the opcode it came from");
	}

	memset(back, 0, sizeof(back));
	CHECK(do_memcpy(fd, off + 8192, back, sizeof(back),
			CNUASGPU_MEMCPY_D2H) == 0, "read back the batch result");
	CHECK(memcmp(back, src, sizeof(src)) == 0,
	      "the operations ran in the order they were submitted");

	/* An operation that fails at execution reports its own error and
	 * does not take the batch or the queue with it. */
	noaccess = mmap(NULL, 4096, PROT_NONE,
			MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	CHECK(noaccess != MAP_FAILED, "a page the kernel cannot read");
	if (noaccess != MAP_FAILED) {
		memset(ops, 0, sizeof(ops));
		ops[0].opcode = CNUASGPU_HOST_OP_COPY_H2D;
		ops[0].dev_offset = off;
		ops[0].src = (uint64_t)(uintptr_t)noaccess;
		ops[0].size = 4096;
		ops[0].user_data = 0xb1;
		ops[1].opcode = CNUASGPU_HOST_OP_NOP;
		ops[1].user_data = 0xb2;

		CHECK(submit(fd, ops, 2, &accepted, &seq) == 0 &&
		      accepted == 2, "a batch with a faulting copy submits");
		CHECK(reap(fd, done, 16, 2, 2000, &n) == 0 && n == 2,
		      "both completions arrive");
		if (n == 2) {
			CHECK(done[0].result == -EFAULT,
			      "the faulting copy reports EFAULT");
			CHECK(done[1].result == 0,
			      "the operation behind it still runs");
		}
		munmap(noaccess, 4096);
	}

	/* Validation happens at submission and stops at the first entry
	 * that cannot be taken, so the caller learns what was queued. */
	memset(ops, 0, sizeof(ops));
	ops[0].opcode = CNUASGPU_HOST_OP_NOP;
	ops[1].opcode = CNUASGPU_HOST_OP_COPY_D2H;
	ops[1].dev_offset = caps->devmem_size - 8;
	ops[1].src = (uint64_t)(uintptr_t)back;
	ops[1].size = 512;
	ops[2].opcode = CNUASGPU_HOST_OP_NOP;
	CHECK(submit(fd, ops, 3, &accepted, &seq) == 0 && accepted == 1,
	      "submission stops at the first operation it cannot take");
	CHECK(reap(fd, done, 16, 1, 2000, &n) == 0 && n == 1,
	      "only the accepted prefix completes");

	memset(ops, 0, sizeof(ops));
	ops[0].opcode = 4242;
	CHECK(submit(fd, ops, 1, &accepted, &seq) < 0 && errno == EINVAL,
	      "a batch with nothing valid in it fails rather than reporting "
	      "zero accepted");

	memset(&s, 0, sizeof(s));
	s.abi_version = CNUASGPU_HOST_ASYNC_ABI_VERSION + 1;
	s.count = 1;
	s.ops = (uint64_t)(uintptr_t)ops;
	CHECK(ioctl(fd, CNUASGPU_HOST_IOC_SUBMIT, &s) < 0 && errno == EINVAL,
	      "an unknown async abi version is refused");

	memset(&s, 0, sizeof(s));
	s.abi_version = CNUASGPU_HOST_ASYNC_ABI_VERSION;
	s.count = caps->batch_max + 1;
	s.ops = (uint64_t)(uintptr_t)ops;
	CHECK(ioctl(fd, CNUASGPU_HOST_IOC_SUBMIT, &s) < 0 && errno == E2BIG,
	      "a batch longer than the reported limit is refused");

	/*
	 * Neither of these waits for work that was never submitted: the
	 * reap is over work already queued on this descriptor, so an
	 * unsatisfiable request is answered now rather than slept on.
	 */
	CHECK(reap(fd, done, 16, 1, 0, &n) < 0 && errno == EAGAIN,
	      "a non-blocking reap with nothing ready reports EAGAIN");
	CHECK(reap(fd, done, 16, 1, 20, &n) < 0 && errno == ETIMEDOUT,
	      "a bounded reap with nothing coming reports ETIMEDOUT");
	CHECK(reap(fd, done, 16, 1, -1, &n) < 0 && errno == EAGAIN,
	      "an unbounded reap with nothing coming reports EAGAIN rather "
	      "than sleeping for good");
	CHECK(reap(fd, done, 16, caps->queue_depth + 1, -1, &n) < 0 &&
	      errno == EINVAL,
	      "a reap for more completions than the queue can hold is refused");

	test_async_queue_full(fd, caps);

	close(fd);
}

/*
 * Closing a descriptor with work still queued must neither leak the
 * work nor wait for all of it: the queue is failed with -ECANCELED and
 * the close returns. What this test can show from userspace is that it
 * returns promptly and that the node is still healthy afterwards; a
 * use-after-free would show up as a crash or a lockdep splat in the
 * guest running it.
 */
static void test_close_with_inflight(struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_host_op ops[CNUASGPU_HOST_BATCH_MIN + 8];
	uint32_t batch = caps->batch_max < 8 ? caps->batch_max : 8;
	uint64_t off = 0, seq = 0;
	uint32_t accepted = 0;
	int fd;

	if (!(caps->caps & CNUASGPU_HOST_CAP_ASYNC))
		return;

	for (int round = 0; round < 8; round++) {
		fd = open_node();
		if (alloc_flags(fd, 1024 * 1024, 0, &off) != 0) {
			close(fd);
			break;
		}
		memset(ops, 0, sizeof(ops));
		for (uint32_t i = 0; i < batch; i++) {
			ops[i].opcode = CNUASGPU_HOST_OP_FILL;
			ops[i].dev_offset = off;
			ops[i].src = 0x11 + i;
			ops[i].size = 1024 * 1024;
			ops[i].user_data = i;
		}
		if (submit(fd, ops, batch, &accepted, &seq) != 0)
			accepted = 0;
		/* Close immediately, while the worker is still running. */
		close(fd);
	}

	fd = open_node();
	CHECK(fd >= 0, "the node still opens after repeated close-with-work");
	CHECK(alloc_flags(fd, 4096, 0, &off) == 0,
	      "the node still allocates after repeated close-with-work");
	close(fd);
}


/* ---- Concurrency ------------------------------------------------------
 *
 * Two descriptors are cheap to reason about; one descriptor shared by two
 * threads is where the interesting races live, because nothing serialises
 * ioctls on a file. Both cases below are ones a single-threaded test
 * cannot reach at all, and both are memory-safety or ordering properties
 * rather than functional ones, so this is written to be run under a
 * kernel with KASAN and lockdep, which is what scripts/run-hostdev-vm.sh
 * does.
 */

struct race_ctx {
	int fd;
	uint32_t flags;
	uint64_t size;
	int rounds;
	/* The last offset the allocator was handed. Offsets come from a
	 * bump allocator, so publishing it tells the freeing thread where
	 * the next allocation will land, which is what turns a race that
	 * needs luck into one that is hit on nearly every round. */
	volatile uint64_t published;
	volatile int allocating;
	volatile int stop;
	int alloc_ok;
	int export_ok;
};

static void *race_alloc(void *arg)
{
	struct race_ctx *c = arg;
	uint64_t off;

	for (int i = 0; i < c->rounds && !c->stop; i++) {
		c->allocating = 1;
		if (alloc_flags(c->fd, c->size, c->flags, &off) != 0)
			break;
		c->alloc_ok++;
		c->published = off;
		(void)ioctl(c->fd, CNUASGPU_IOC_FREE, &off);
	}
	c->stop = 1;
	return NULL;
}

/*
 * Free the offsets the allocator is about to be handed, so that the free
 * lands inside the other thread's allocation call rather than after it.
 * A pinned allocation populates its pages with the device lock dropped,
 * which is the window this is aiming at.
 */
static void *race_free(void *arg)
{
	struct race_ctx *c = arg;

	while (!c->stop) {
		uint64_t base = c->published;

		for (int k = 0; k <= 3; k++) {
			uint64_t off = base + (uint64_t)k * c->size;

			(void)ioctl(c->fd, CNUASGPU_IOC_FREE, &off);
		}
	}
	return NULL;
}

/*
 * Export the last page of the range the allocator is working on. A
 * pinned allocation is linked before its pages are populated, so this
 * lands on a range that is findable but not yet backed. The export must
 * refuse it cleanly; publishing a page list with a hole in it would warn
 * from the kernel, which the guest harness treats as a failure.
 */
static void *race_export(void *arg)
{
	struct race_ctx *c = arg;

	while (!c->stop) {
		uint64_t base = c->published;

		/*
		 * Offsets come from a bump allocator, so the allocation
		 * being populated right now starts one step past the last
		 * one that finished. Its final page is the last to be
		 * filled, which is the page most likely to still be
		 * missing.
		 */
		for (int k = 1; k <= 2; k++) {
			struct cnuasgpu_export_dmabuf e;

			memset(&e, 0, sizeof(e));
			e.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
			e.flags = CNUASGPU_EXPORT_F_CLOEXEC;
			e.dev_offset = base + (uint64_t)k * c->size - 4096;
			e.size = 4096;
			e.fd = -1;
			if (ioctl(c->fd, CNUASGPU_IOC_EXPORT_DMABUF, &e) == 0 &&
			    e.fd >= 0) {
				c->export_ok++;
				close(e.fd);
			}
		}
	}
	return NULL;
}

/*
 * The export racer on its own, with nothing freeing underneath it, so
 * that it competes only with the allocation it is trying to catch
 * mid-populate.
 */
static void test_concurrent_export(struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_host_caps now;
	struct race_ctx c = { .rounds = 64, .size = 4 * 1024 * 1024 };
	pthread_t a, x;
	uint64_t remaining;
	int fd;

	if (!(caps->caps & CNUASGPU_HOST_CAP_PINNED) ||
	    !(caps->caps & CNUASGPU_HOST_CAP_DMABUF))
		return;

	fd = open_node();
	c.fd = fd;
	c.flags = CNUASGPU_HOST_ALLOC_F_PINNED;

	if (get_caps(fd, &now) != 0) {
		close(fd);
		return;
	}
	remaining = arena_remaining(fd, now.devmem_size);
	if (c.size > remaining / 4)
		c.size = remaining / 4;
	if (c.size > now.pinned_max)
		c.size = now.pinned_max;
	c.size &= ~(uint64_t)4095;
	if (c.size < 256 * 1024) {
		close(fd);
		return;
	}
	/* Leave one allocation's worth of arena behind, so the sanity
	 * check after the race is not competing with the race for the
	 * last of it. */
	if ((uint64_t)c.rounds * c.size + c.size > remaining)
		c.rounds = (int)(remaining / c.size) - 1;
	if (c.rounds < 1) {
		close(fd);
		return;
	}

	/* Free each allocation so the pinned ceiling is not the limit. */
	CHECK(pthread_create(&a, NULL, race_alloc, &c) == 0,
	      "allocating thread starts for the export race");
	CHECK(pthread_create(&x, NULL, race_export, &c) == 0,
	      "exporting thread starts");
	pthread_join(a, NULL);
	c.stop = 1;
	pthread_join(x, NULL);

	CHECK(c.alloc_ok > 0, "the export race made progress");
	close(fd);
}

static void test_concurrent_alloc_free(struct cnuasgpu_host_caps *caps)
{
	struct cnuasgpu_host_caps now;
	struct race_ctx c = { .rounds = 400, .size = 1024 * 1024 };
	pthread_t a, b, d, x;
	int exporting = 0;
	uint64_t remaining;
	uint64_t off;
	int fd = open_node();

	c.fd = fd;
	c.flags = (caps->caps & CNUASGPU_HOST_CAP_PINNED) ?
		  CNUASGPU_HOST_ALLOC_F_PINNED : 0;

	/*
	 * The bump allocator never reuses an offset, so this can only run
	 * inside whatever arena the earlier cases left. A node too small
	 * for a meaningful number of rounds is skipped rather than failed:
	 * arena size is a module parameter and the point of this case is
	 * the race, not the size.
	 */
	if (get_caps(fd, &now) != 0) {
		close(fd);
		return;
	}
	remaining = arena_remaining(fd, now.devmem_size);
	if (c.size > remaining / 8)
		c.size = remaining / 8;
	if (c.flags && c.size > now.pinned_max)
		c.size = now.pinned_max;
	c.size &= ~(uint64_t)4095;
	if (c.size < 64 * 1024) {
		printf("skip: only %llu bytes of arena left for the race case\n",
		       (unsigned long long)remaining);
		close(fd);
		return;
	}
	/* Leave one allocation's worth of arena behind, so the sanity
	 * check after the race is not competing with the race for the
	 * last of it. */
	if ((uint64_t)c.rounds * c.size + c.size > remaining)
		c.rounds = (int)(remaining / c.size) - 1;
	if (c.rounds < 1) {
		close(fd);
		return;
	}

	CHECK(pthread_create(&a, NULL, race_alloc, &c) == 0,
	      "allocating thread starts");
	CHECK(pthread_create(&b, NULL, race_free, &c) == 0,
	      "first freeing thread starts");
	CHECK(pthread_create(&d, NULL, race_free, &c) == 0,
	      "second freeing thread starts");
	if (c.flags && (caps->caps & CNUASGPU_HOST_CAP_DMABUF))
		exporting = pthread_create(&x, NULL, race_export, &c) == 0;
	pthread_join(a, NULL);
	c.stop = 1;
	pthread_join(b, NULL);
	pthread_join(d, NULL);
	if (exporting)
		pthread_join(x, NULL);

	CHECK(c.alloc_ok > 0, "the race made progress");
	CHECK(alloc_flags(fd, 4096, 0, &off) == 0,
	      "the node still allocates after concurrent alloc and free");
	close(fd);
}

struct submit_ctx {
	int fd;
	int rounds;
	uint32_t batch;
	uint64_t dev_offset;
	int failures;
};

static void *race_submit(void *arg)
{
	struct submit_ctx *c = arg;
	struct cnuasgpu_host_op ops[CNUASGPU_HOST_BATCH_MAX];
	unsigned char buf[256];
	uint32_t accepted = 0;
	uint64_t seq = 0;

	/*
	 * Copies rather than nops, and a batch large enough that the queue
	 * often has room for only part of it. A copy carries a reference
	 * to the submitting address space, and releasing one for an
	 * operation the queue had no room for can sleep, so this is the
	 * shape that puts real work between reserving a sequence number
	 * and queueing the operation it belongs to.
	 */
	memset(buf, 0xa5, sizeof(buf));
	memset(ops, 0, sizeof(ops));
	for (uint32_t i = 0; i < c->batch; i++) {
		ops[i].opcode = CNUASGPU_HOST_OP_COPY_H2D;
		ops[i].dev_offset = c->dev_offset;
		ops[i].src = (uint64_t)(uintptr_t)buf;
		ops[i].size = sizeof(buf);
	}

	for (int i = 0; i < c->rounds; i++) {
		if (submit(c->fd, ops, c->batch, &accepted, &seq) < 0 &&
		    errno != EAGAIN)
			c->failures++;
	}
	return NULL;
}

/*
 * Two threads submitting on one descriptor. The sequence number a
 * submission is given and the moment its work is queued have to be the
 * same event, or a later submission can be executed first and the
 * ordering the ABI promises, which BARRIER and cnuasdev_synchronize are
 * built on, is not true. Reaped completions must therefore be strictly
 * ascending in seq.
 */
static void test_concurrent_submit(struct cnuasgpu_host_caps *caps)
{
	struct submit_ctx c = { .rounds = 200 };
	struct cnuasgpu_host_completion done[64];
	pthread_t a, b;
	uint64_t last = 0;
	int have_last = 0;
	int out_of_order = 0;
	uint32_t n = 0;
	uint32_t cap = caps->queue_depth < 64 ? caps->queue_depth : 64;
	int fd;

	if (!(caps->caps & CNUASGPU_HOST_CAP_ASYNC))
		return;
	if (caps->batch_max > CNUASGPU_HOST_BATCH_MAX)
		return;

	fd = open_node();
	c.fd = fd;
	c.batch = caps->batch_max;
	if (alloc_flags(fd, 64 * 1024, 0, &c.dev_offset) != 0) {
		close(fd);
		return;
	}

	CHECK(pthread_create(&a, NULL, race_submit, &c) == 0,
	      "first submitting thread starts");
	CHECK(pthread_create(&b, NULL, race_submit, &c) == 0,
	      "second submitting thread starts");

	/*
	 * Drain while they run, so completions are observed interleaved
	 * with submission rather than after it, and slowly enough that the
	 * queue is often nearly full and a submission is only partly
	 * accepted.
	 */
	for (int i = 0; i < 6000; i++) {
		if (reap(fd, done, cap, 0, 0, &n) != 0)
			break;
		for (uint32_t j = 0; j < n; j++) {
			if (have_last && done[j].seq <= last)
				out_of_order++;
			last = done[j].seq;
			have_last = 1;
		}
		usleep(50);
	}

	pthread_join(a, NULL);
	pthread_join(b, NULL);

	while (reap(fd, done, cap, 0, 0, &n) == 0 && n > 0) {
		for (uint32_t j = 0; j < n; j++) {
			if (have_last && done[j].seq <= last)
				out_of_order++;
			last = done[j].seq;
			have_last = 1;
		}
	}

	CHECK(c.failures == 0,
	      "concurrent submission fails only with EAGAIN");
	CHECK(have_last, "concurrent submission produced completions");
	CHECK(out_of_order == 0,
	      "completions from two submitting threads are strictly ordered");

	close(fd);
}

int main(void)
{
	struct cnuasgpu_host_caps caps;
	int fd;

	fd = open_node();
	printf("node: %s\n", devnode());

	test_node_and_caps(fd, &caps);
	printf("caps=0x%08x arena=%llu MiB pinned_max=%llu queue_depth=%u batch_max=%u\n",
	       caps.caps, (unsigned long long)(caps.devmem_size >> 20),
	       (unsigned long long)caps.pinned_max, caps.queue_depth,
	       caps.batch_max);

	test_unimplemented(fd);
	test_alloc_and_zerocopy(fd, &caps);
	test_memcpy_bounds(fd, &caps);
	test_pinned(fd, &caps);
	test_free_rules(fd);
	close(fd);

	test_dmabuf(&caps);
	test_async(&caps);
	test_close_with_inflight(&caps);
	test_concurrent_export(&caps);
	test_concurrent_alloc_free(&caps);
	test_concurrent_submit(&caps);

	printf("%d check(s), %d failure(s)\n%s\n", checks, failures,
	       failures ? "FAILED" : "PASSED");
	return failures ? 1 : 0;
}
