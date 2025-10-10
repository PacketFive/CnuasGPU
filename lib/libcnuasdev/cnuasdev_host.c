/*
 * libcnuasdev - host device backend.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Serves the device surface from ordinary process memory, so that the
 * runtime works with no /dev/cnuasgpuN, no kernel module and no guest.
 * Chosen automatically when no character device node of either kind is
 * present, forced with CNUAS_DEVICE_BACKEND=host, and sized with
 * CNUAS_HOST_ARENA_MB (default 512, maximum 1048576).
 *
 * This file also owns backend selection for all three backends, because
 * the decision has to be made in exactly one place: see
 * cnuasdev_selected_backend() below.
 *
 * This exists because the arithmetic was already free of the device: the
 * compute backends operate on plain float pointers and are tested without
 * hardware. What tied the runtime to a guest was allocation and pointer
 * resolution, not computation. Filling that in is what lets an external
 * consumer, such as an inference framework backend, allocate a buffer and
 * run a kernel in one process.
 *
 * Three deliberate decisions:
 *
 * 1. The allocator is a bump pointer, matching the kernel driver rather
 *    than improving on it. cnuasdev_free therefore reclaims only the most
 *    recent allocation, and everything is reclaimed when the handle
 *    closes. A better allocator here would let code work on the host and
 *    then fail against the real driver, which is the opposite of what a
 *    test backend is for.
 *
 * 2. The arena is mmap'd rather than malloc'd so it is page aligned and so
 *    the whole region can be handed to cnuasdev_mmap unchanged, which is
 *    what the runtime asks for: it maps offset 0 for the full device
 *    memory size, once, and caches the base.
 *
 * 3. Allocation is serialised. CnuasCCL runs its ranks as real threads,
 *    so two of them can allocate at once, and an unguarded bump pointer
 *    would hand the same offset to both. The lock covers only the bump,
 *    not the copies, which address disjoint regions.
 *
 * 4. cnuasdev_mmap hands back an interior pointer that the caller must not
 *    unmap, because the arena outlives any single mapping. The registry
 *    below exists so cnuasdev_munmap can recognise such a pointer and do
 *    nothing, instead of punching a hole in a live arena. The runtime
 *    unmaps before it closes, so without this the arena would be gone
 *    while the handle still referenced it.
 */
#include "cnuasdev.h"
#include "cnuasdev_priv.h"
#include "../../driver/cnuasgpu.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* Allocations are rounded up so that every returned offset is suitably
 * aligned for any type the compute backends load, including 64 byte
 * aligned vector loads on AVX-512. */
#define HOST_ALIGN 64

#define HOST_MAX_ARENAS 16

/* Set once the automatic fallback has announced itself, so that a caller
 * which opens repeatedly is not told repeatedly. */
static int g_auto_notice_done;
static int g_bad_value_notice_done;
static int g_arena_notice_done;

/* The arena is mapped, not committed, so the ceiling is a sanity bound
 * rather than a statement about installed memory. Pages are faulted in as
 * the model is loaded. */
#define HOST_ARENA_DEFAULT_MB 512L
#define HOST_ARENA_MAX_MB     (1024L * 1024L)
#define HOST_ARENA_MAX_MB_STR "1048576"

static void arena_size_notice(const char *value, const char *why)
{
	if (g_arena_notice_done)
		return;
	g_arena_notice_done = 1;
	fprintf(stderr,
	        "cnuasdev: ignoring CNUAS_HOST_ARENA_MB=\"%s\" (%s); "
	        "using %ld MiB\n",
	        value, why, HOST_ARENA_DEFAULT_MB);
}

static struct {
	const void *base;
	size_t      size;
} g_arenas[HOST_MAX_ARENAS];

/* Guards both the arena registry and every device's bump offset. One
 * lock rather than one per device: contention is irrelevant here, and a
 * single lock cannot be acquired in the wrong order. */
static pthread_mutex_t g_host_lock = PTHREAD_MUTEX_INITIALIZER;

static int arena_register(const void *base, size_t size)
{
	pthread_mutex_lock(&g_host_lock);
	for (int i = 0; i < HOST_MAX_ARENAS; i++) {
		if (!g_arenas[i].base) {
			g_arenas[i].base = base;
			g_arenas[i].size = size;
			pthread_mutex_unlock(&g_host_lock);
			return 0;
		}
	}
	/* Out of slots. Reported rather than ignored: an unregistered arena
	 * would not be recognised by cnuasdev_munmap, which would then
	 * unmap it while the handle was still using it. */
	pthread_mutex_unlock(&g_host_lock);
	return -1;
}

static void arena_unregister(const void *base)
{
	pthread_mutex_lock(&g_host_lock);
	for (int i = 0; i < HOST_MAX_ARENAS; i++) {
		if (g_arenas[i].base == base) {
			g_arenas[i].base = NULL;
			g_arenas[i].size = 0;
			break;
		}
	}
	pthread_mutex_unlock(&g_host_lock);
}

/* True when addr points into a live host arena, in which case it is not
 * an independent mapping and must not be unmapped by the caller. */
int cnuasdev_host_owns(const void *addr)
{
	const unsigned char *p = addr;
	int owned = 0;

	pthread_mutex_lock(&g_host_lock);
	for (int i = 0; i < HOST_MAX_ARENAS; i++) {
		if (!g_arenas[i].base)
			continue;
		const unsigned char *b = g_arenas[i].base;
		if (p >= b && p < b + g_arenas[i].size) {
			owned = 1;
			break;
		}
	}
	pthread_mutex_unlock(&g_host_lock);
	return owned;
}

/* True when at least one emulated-PCI character device node is present.
 * Presence is what the automatic selection below keys on, rather than a
 * successful open, so that a node which exists but cannot be opened
 * reports the permission error it should rather than being silently
 * bypassed. */
static int device_node_present(void)
{
	for (int i = 0; i < CNUASGPU_MAX_DEVICES; i++) {
		char path[64];

		snprintf(path, sizeof(path), "/dev/cnuasgpu%d", i);
		/* Through the syscall table so that the precedence rule
		 * below -- an emulated device is never passed over for a
		 * host node -- is testable without either node existing
		 * on the build machine. */
		if (cnuasdev_sys()->exists(path))
			return 1;
	}
	return 0;
}

/*
 * Backend selection.
 *
 *   host     always the in-process arena
 *   device   always the emulated-PCI character device, /dev/cnuasgpuN,
 *            and never fall back
 *   hostdev  always the host character device, /dev/cnuasgpu_hostN,
 *            and never fall back
 *   unset    automatic: /dev/cnuasgpuN if a node is present, else
 *            /dev/cnuasgpu_hostN if one is present, else the
 *            in-process arena
 *
 * The order of the automatic case is deliberate and is the reason it
 * can be left automatic at all: a host node is never chosen in
 * preference to an emulated device. A machine that has both is a
 * machine running a real CnuasGPU function with the host module also
 * loaded, and picking the software one there would silently take a
 * consumer off the device it asked for.
 *
 * The automatic case is not a convenience. An embedding application does
 * not necessarily forward the environment to the process that ends up
 * loading this library, so a Soft-GPU that could only be reached by
 * setting a variable could not be reached at all from such a caller.
 * Ollama is the case that forced this: it runs inference in a subprocess
 * and passes it a small fixed set of variables, which does not include
 * ours, so CNUAS_DEVICE_BACKEND=host set in the parent never arrived and
 * the library looked for a character device that cannot exist on a host
 * with no kernel module.
 *
 * Automatic selection cannot mask a missing module inside a guest,
 * because there the node exists and is therefore chosen. `device` and
 * `hostdev` are kept so that a caller which requires one specific
 * backend can refuse a substitution rather than silently receive
 * another.
 */
cnuasdev_backend_t cnuasdev_selected_backend(void)
{
	const char *v = getenv("CNUAS_DEVICE_BACKEND");

	if (v && *v) {
		if (strcmp(v, "host") == 0)
			return CNUASDEV_BACKEND_HOST_ARENA;
		if (strcmp(v, "device") == 0)
			return CNUASDEV_BACKEND_PCI_CDEV;
		if (strcmp(v, "hostdev") == 0)
			return CNUASDEV_BACKEND_HOST_CDEV;
		/* A value that is none of those is far more likely to be a
		 * typo than an intention, and silently treating it as
		 * "decide for me" would hide the typo behind behaviour
		 * that usually happens to be right. Say so, once. */
		if (!g_bad_value_notice_done) {
			g_bad_value_notice_done = 1;
			fprintf(stderr,
				"cnuasdev: ignoring CNUAS_DEVICE_BACKEND='%s', "
				"expected 'host', 'device' or 'hostdev'\n", v);
		}
	}

	if (device_node_present())
		return CNUASDEV_BACKEND_PCI_CDEV;

	if (cnuasdev_hostdev_node_present()) {
		if (!g_auto_notice_done) {
			g_auto_notice_done = 1;
			fprintf(stderr,
				"cnuasdev: no /dev/cnuasgpuN present, using the "
				"host character device (set "
				"CNUAS_DEVICE_BACKEND=device to require the "
				"emulated device)\n");
		}
		return CNUASDEV_BACKEND_HOST_CDEV;
	}

	/* Say so once. A caller that believed it was driving a real device
	 * should be able to find out from the log that it was not. */
	if (!g_auto_notice_done) {
		g_auto_notice_done = 1;
		fprintf(stderr,
			"cnuasdev: no /dev/cnuasgpuN or /dev/cnuasgpu_hostN "
			"present, using the host arena (set "
			"CNUAS_DEVICE_BACKEND=device to require the "
			"character device)\n");
	}
	return CNUASDEV_BACKEND_HOST_ARENA;
}

/* Retained for the tests and callers that only ask the yes/no
 * question. */
int cnuasdev_host_enabled(void)
{
	return cnuasdev_selected_backend() == CNUASDEV_BACKEND_HOST_ARENA;
}

static size_t host_arena_bytes(void)
{
	const char *v = getenv("CNUAS_HOST_ARENA_MB");
	long mb = HOST_ARENA_DEFAULT_MB;

	if (v && *v) {
		char *end = NULL;
		errno = 0;
		long parsed = strtol(v, &end, 10);
		/* Refuse a value we cannot honour instead of quietly sizing the
		 * arena from the default, which would surface much later as an
		 * allocation failure with no hint of the cause. */
		if (!end || *end != '\0' || errno == ERANGE || parsed <= 0) {
			arena_size_notice(v, "not a positive whole number of MiB");
		} else if (parsed > HOST_ARENA_MAX_MB) {
			arena_size_notice(v, "above the maximum of "
			                  HOST_ARENA_MAX_MB_STR " MiB");
		} else {
			mb = parsed;
		}
	}
	return (size_t)mb * 1024u * 1024u;
}

cnuasdev_status_t cnuasdev_host_open(int index, cnuasdev_device_t **out)
{
	if (!out || index != 0)
		return CNUASDEV_ERR_NODEV;

	cnuasdev_device_t *dev = calloc(1, sizeof(*dev));
	if (!dev)
		return CNUASDEV_ERR_NOMEM;

	size_t bytes = host_arena_bytes();
	/* MAP_NORESERVE because the arena is address space rather than
	 * committed memory: pages are faulted in as buffers are written, in
	 * the same way the emulated device's BAR is. Without it a heuristic
	 * overcommit policy refuses any arena larger than RAM plus swap, so a
	 * large declared device memory would fail at open even though the
	 * model being loaded into it is far smaller. */
	void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
	               MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (p == MAP_FAILED) {
		fprintf(stderr,
		        "cnuasdev: cannot map a %zu MiB host arena: %s\n",
		        bytes / (1024u * 1024u), strerror(errno));
		free(dev);
		return CNUASDEV_ERR_NOMEM;
	}

	dev->fd = -1;
	dev->index = index;
	dev->backend = CNUASDEV_BACKEND_HOST_ARENA;
	snprintf(dev->path, sizeof(dev->path), "host");
	dev->host_arena = p;
	dev->host_arena_size = bytes;
	dev->host_bump = 0;
	if (arena_register(p, bytes) != 0) {
		munmap(p, bytes);
		free(dev);
		return CNUASDEV_ERR_NOMEM;
	}

	*out = dev;
	return CNUASDEV_OK;
}

void cnuasdev_host_close(cnuasdev_device_t *dev)
{
	if (!dev || !dev->host_arena)
		return;
	arena_unregister(dev->host_arena);
	munmap(dev->host_arena, dev->host_arena_size);
	dev->host_arena = NULL;
	dev->host_arena_size = 0;
}

/*
 * Geometry of the host arena.
 *
 * The device layer sits below the compute backends and must not acquire a
 * link dependency on them, so these are weak references. When the runtime
 * is present in the process they resolve and the reported geometry is the
 * one the backend will actually execute with. When it is not, they are
 * null and the conservative single lane figure stands.
 */
struct cnuas_compute_ops;
extern const struct cnuas_compute_ops *cnuas_compute_get(void) __attribute__((weak));
extern const char *cnuas_compute_active_name(void) __attribute__((weak));

static uint32_t host_lanes_per_sm(void)
{
	const char *name;

	if (!cnuas_compute_active_name)
		return 1;
	/* Backend selection is deferred to first use, so ask for the
	 * backend before asking which one it is. */
	if (cnuas_compute_get)
		(void)cnuas_compute_get();
	name = cnuas_compute_active_name();
	if (!name)
		return 1;

	/* A lane is one single precision element of a vector register,
	 * which is the width the backend issues per instruction. */
	if (strcmp(name, "x86_avx512") == 0)
		return 16;
	if (strcmp(name, "x86_avx2") == 0)
		return 8;
	return 1;
}

static uint32_t host_sm_count(void)
{
	const char *env = getenv("OMP_NUM_THREADS");
	long count;

	/* An SM is the unit of independent scheduling. On the host arena
	 * that is an OpenMP worker, so report the number of workers the
	 * vectorised backends will run with. */
	if (env && *env) {
		count = strtol(env, NULL, 10);
		if (count > 0)
			return (uint32_t)count;
	}
	count = sysconf(_SC_NPROCESSORS_ONLN);
	return count > 0 ? (uint32_t)count : 1;
}

cnuasdev_status_t cnuasdev_host_query_info(cnuasdev_device_t *dev,
                                           struct cnuasdev_device_info *info)
{
	memset(info, 0, sizeof(*info));
	info->gpu_id       = 0;
	info->sm_count     = host_sm_count();
	info->lanes_per_sm = host_lanes_per_sm();
	/* No tile unit is emulated, so this stays zero, which is the value
	 * the field is documented to take when there is none. */
	info->tensor_size  = 0;
	info->devmem_size  = dev->host_arena_size;
	info->devmem_used  = dev->host_bump;
	info->fw_version   = 0;
	info->revision     = 0;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_host_alloc(cnuasdev_device_t *dev, size_t size,
                                      uint64_t *dev_offset)
{
	size_t need = (size + HOST_ALIGN - 1) & ~((size_t)HOST_ALIGN - 1);

	/* Reject a rounded size that wrapped, before it is compared against
	 * the space left and passes for a small request. */
	if (need < size)
		return CNUASDEV_ERR_NOMEM;

	pthread_mutex_lock(&g_host_lock);
	if (need > dev->host_arena_size - dev->host_bump) {
		pthread_mutex_unlock(&g_host_lock);
		return CNUASDEV_ERR_NOMEM;
	}
	*dev_offset = dev->host_bump;
	dev->host_bump += need;
	pthread_mutex_unlock(&g_host_lock);
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_host_free(cnuasdev_device_t *dev,
                                     uint64_t dev_offset)
{
	if (dev_offset > dev->host_arena_size)
		return CNUASDEV_ERR_INVAL;
	/* A bump allocator can only give back the most recent allocation.
	 * Anything else is accepted and ignored, which is what the kernel
	 * driver does, so that code written against one works against the
	 * other. */
	pthread_mutex_lock(&g_host_lock);
	if (dev_offset < dev->host_bump)
		dev->host_bump = dev_offset;
	pthread_mutex_unlock(&g_host_lock);
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_host_memcpy(cnuasdev_device_t *dev,
                                       uint64_t dev_offset,
                                       void *host_ptr,
                                       size_t size,
                                       cnuasdev_memcpy_kind_t kind)
{
	if (dev_offset > dev->host_arena_size ||
	    size > dev->host_arena_size - dev_offset)
		return CNUASDEV_ERR_INVAL;

	unsigned char *dmem = (unsigned char *)dev->host_arena + dev_offset;

	switch (kind) {
	case CNUASDEV_MEMCPY_H2D:
		memcpy(dmem, host_ptr, size);
		return CNUASDEV_OK;
	case CNUASDEV_MEMCPY_D2H:
		memcpy(host_ptr, dmem, size);
		return CNUASDEV_OK;
	case CNUASDEV_MEMCPY_D2D: {
		/* The source is an offset too, so it needs the same bounds
		 * check as the destination. Checking only the destination
		 * would leave a read off the end of the arena. */
		uint64_t src_off = (uint64_t)(uintptr_t)host_ptr;

		if (src_off > dev->host_arena_size ||
		    size > dev->host_arena_size - src_off)
			return CNUASDEV_ERR_INVAL;
		/* host_ptr carries the source device offset, not a host
		 * address. That is the kernel driver's convention, confirmed
		 * against its CNUASGPU_MEMCPY_D2D path, which computes
		 * bar1 + user_ptr.
		 *
		 * memmove, not memcpy, so an overlapping copy cannot corrupt
		 * the arena here. Do not read that as a guarantee: the driver
		 * uses memcpy_toio, so overlapping D2D is undefined against
		 * real hardware and must not be relied on. */
		memmove(dmem, (unsigned char *)dev->host_arena + src_off,
		        size);
		return CNUASDEV_OK;
	}
	default:
		return CNUASDEV_ERR_UNSUPPORTED;
	}
}

cnuasdev_status_t cnuasdev_host_mmap(cnuasdev_device_t *dev,
                                     uint64_t dev_offset,
                                     size_t size,
                                     void **out)
{
	if (dev_offset > dev->host_arena_size ||
	    size > dev->host_arena_size - dev_offset)
		return CNUASDEV_ERR_INVAL;

	/* An interior pointer, not a new mapping. cnuasdev_munmap recognises
	 * it through the arena registry and leaves it alone. */
	*out = (unsigned char *)dev->host_arena + dev_offset;
	return CNUASDEV_OK;
}
