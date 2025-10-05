/*
 * libcnuasdev - host character-device backend.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Serves the device surface from /dev/cnuasgpu_hostN, the nodes
 * cnuasgpu_host.ko creates from host pages with no PCI function. It is
 * the third of the three backends and does not replace either of the
 * others:
 *
 *   host     the in-process arena in cnuasdev_host.c. No node, no
 *            kernel module, no privileges. Unchanged.
 *   device   /dev/cnuasgpuN, the emulated PCI function.
 *   hostdev  this file.
 *
 * Why it exists alongside the in-process arena: the character-device
 * path is the only part of the stack that cannot be exercised without a
 * guest, and it is where zero-copy mapping, page-backed pinned
 * allocation, dma-buf sharing and asynchronous submission live. The
 * in-process arena cannot offer those, because a process cannot hand
 * another process a piece of its own heap, and it is not trying to: it
 * is the configuration with no kernel component at all.
 *
 * Everything here goes through the syscall table in cnuasdev_priv.h
 * rather than calling ioctl() and mmap() directly, so the request
 * encoding, the reply decoding, partial-batch handling and the error
 * mapping are all testable on a build machine against a fake that
 * implements the driver's documented semantics. Shipped builds use the
 * default table, which is the real syscalls.
 */
#include "cnuasdev.h"
#include "cnuasdev_priv.h"

#define CNUASGPU_HOST_UAPI_ONLY
#include "../../driver/cnuasgpu_host.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- Syscall table -------------------------------------------------- */

static int sys_open(const char *path, int flags)
{
	return open(path, flags);
}

static int sys_close(int fd)
{
	return close(fd);
}

static int sys_ioctl(int fd, unsigned long request, void *arg)
{
	return ioctl(fd, request, arg);
}

static void *sys_mmap(void *addr, size_t length, int prot, int flags, int fd,
                      off_t offset)
{
	return mmap(addr, length, prot, flags, fd, offset);
}

static int sys_munmap(void *addr, size_t length)
{
	return munmap(addr, length);
}

static int sys_exists(const char *path)
{
	struct stat st;

	return stat(path, &st) == 0;
}

static const struct cnuasdev_syscalls cnuasdev_real_syscalls = {
	.open   = sys_open,
	.close  = sys_close,
	.ioctl  = sys_ioctl,
	.mmap   = sys_mmap,
	.munmap = sys_munmap,
	.exists = sys_exists,
};

static const struct cnuasdev_syscalls *g_sys = &cnuasdev_real_syscalls;

const struct cnuasdev_syscalls *cnuasdev_sys(void)
{
	return g_sys;
}

void cnuasdev_set_syscalls(const struct cnuasdev_syscalls *ops)
{
	g_sys = ops ? ops : &cnuasdev_real_syscalls;
}

/* ---- Node discovery -------------------------------------------------- */

/*
 * The node basename is fixed by the module. CNUAS_HOSTDEV_PREFIX exists
 * so a test can point the backend at a node it created somewhere else;
 * it is not a supported deployment knob and is not documented as one.
 */
static const char *hostdev_prefix(void)
{
	const char *v = getenv("CNUAS_HOSTDEV_PREFIX");

	return (v && *v) ? v : "/dev/cnuasgpu_host";
}

static void hostdev_path(char *buf, size_t cap, int index)
{
	snprintf(buf, cap, "%s%d", hostdev_prefix(), index);
}

int cnuasdev_hostdev_node_present(void)
{
	char path[64];

	for (int i = 0; i < CNUASGPU_HOST_MAX_DEVICES; i++) {
		hostdev_path(path, sizeof(path), i);
		if (cnuasdev_sys()->exists(path))
			return 1;
	}
	return 0;
}

int cnuasdev_hostdev_count(void)
{
	char path[64];
	int count = 0;

	for (int i = 0; i < CNUASGPU_HOST_MAX_DEVICES; i++) {
		hostdev_path(path, sizeof(path), i);
		if (cnuasdev_sys()->exists(path))
			count++;
	}
	return count;
}

/* ---- Open and capabilities ------------------------------------------- */

static cnuasdev_status_t hostdev_read_caps(cnuasdev_device_t *dev)
{
	struct cnuasgpu_host_caps k;

	memset(&k, 0, sizeof(k));
	k.abi_version = CNUASGPU_HOST_CAPS_ABI_VERSION;
	if (cnuasdev_sys()->ioctl(dev->fd, CNUASGPU_HOST_IOC_CAPS, &k) < 0) {
		/* A node that does not answer the host capability ioctl is
		 * not a host node. Saying so is better than carrying on
		 * with every capability reported absent, which would look
		 * like a deliberately restricted configuration. */
		if (errno == ENOTTY)
			return CNUASDEV_ERR_UNSUPPORTED;
		return cnuasdev_errno_to_status(errno);
	}
	if (k.abi_version != CNUASGPU_HOST_CAPS_ABI_VERSION)
		return CNUASDEV_ERR_UNSUPPORTED;

	memset(&dev->caps, 0, sizeof(dev->caps));
	/* The two flag spaces are defined to have the same bit values;
	 * the ABI test checks that they still do. */
	dev->caps.caps        = k.caps;
	dev->caps.queue_depth = k.queue_depth;
	dev->caps.batch_max   = k.batch_max;
	dev->caps.devmem_size = k.devmem_size;
	dev->caps.pinned_max  = k.pinned_max;
	dev->caps.pinned_used = k.pinned_used;
	dev->caps.alloc_align = k.alloc_align;
	dev->caps_valid = 1;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_hostdev_open(int index, cnuasdev_device_t **out)
{
	cnuasdev_device_t *dev;
	cnuasdev_status_t s;

	if (!out || index < 0 || index >= CNUASGPU_HOST_MAX_DEVICES)
		return CNUASDEV_ERR_INVAL;

	dev = calloc(1, sizeof(*dev));
	if (!dev)
		return CNUASDEV_ERR_NOMEM;

	dev->backend = CNUASDEV_BACKEND_HOST_CDEV;
	dev->index = index;
	hostdev_path(dev->path, sizeof(dev->path), index);

	dev->fd = cnuasdev_sys()->open(dev->path, O_RDWR | O_CLOEXEC);
	if (dev->fd < 0) {
		s = cnuasdev_errno_to_status(errno);
		free(dev);
		return s;
	}

	s = hostdev_read_caps(dev);
	if (s != CNUASDEV_OK) {
		cnuasdev_sys()->close(dev->fd);
		free(dev);
		return s;
	}

	*out = dev;
	return CNUASDEV_OK;
}

void cnuasdev_hostdev_close(cnuasdev_device_t *dev)
{
	if (!dev || dev->fd < 0)
		return;
	cnuasdev_sys()->close(dev->fd);
	dev->fd = -1;
}

cnuasdev_status_t cnuasdev_hostdev_query_caps(cnuasdev_device_t *dev,
                                              struct cnuasdev_caps *out)
{
	if (!dev->caps_valid)
		return CNUASDEV_ERR_UNSUPPORTED;
	*out = dev->caps;
	return CNUASDEV_OK;
}

/* ---- Memory ---------------------------------------------------------- */

cnuasdev_status_t cnuasdev_hostdev_query_info(cnuasdev_device_t *dev,
                                              struct cnuasdev_device_info *info)
{
	struct cnuasgpu_info k;

	memset(&k, 0, sizeof(k));
	if (cnuasdev_sys()->ioctl(dev->fd, CNUASGPU_IOC_INFO, &k) < 0)
		return cnuasdev_errno_to_status(errno);

	info->gpu_id       = k.gpu_id;
	info->sm_count     = k.sm_count;
	info->lanes_per_sm = k.lanes_per_sm;
	info->tensor_size  = k.tensor_size;
	info->devmem_size  = k.devmem_size;
	info->devmem_used  = k.devmem_used;
	info->fw_version   = k.fw_version;
	info->revision     = k.revision;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_hostdev_alloc(cnuasdev_device_t *dev, size_t size,
                                         uint64_t *dev_offset)
{
	struct cnuasgpu_alloc a;

	memset(&a, 0, sizeof(a));
	a.size = size;
	if (cnuasdev_sys()->ioctl(dev->fd, CNUASGPU_IOC_ALLOC, &a) < 0)
		return cnuasdev_errno_to_status(errno);
	*dev_offset = a.dev_offset;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_hostdev_alloc_flags(cnuasdev_device_t *dev,
                                               size_t size, uint32_t flags,
                                               uint64_t *dev_offset)
{
	struct cnuasgpu_host_alloc a;

	if (flags & ~(uint32_t)CNUASDEV_ALLOC_F_PINNED)
		return CNUASDEV_ERR_INVAL;
	if ((flags & CNUASDEV_ALLOC_F_PINNED) &&
	    !(dev->caps.caps & CNUASDEV_CAP_PINNED))
		return CNUASDEV_ERR_UNSUPPORTED;

	memset(&a, 0, sizeof(a));
	a.abi_version = CNUASGPU_HOST_ALLOC_ABI_VERSION;
	a.flags = (flags & CNUASDEV_ALLOC_F_PINNED) ?
	          CNUASGPU_HOST_ALLOC_F_PINNED : 0;
	a.size = size;
	if (cnuasdev_sys()->ioctl(dev->fd, CNUASGPU_HOST_IOC_ALLOC, &a) < 0)
		return cnuasdev_errno_to_status(errno);
	*dev_offset = a.dev_offset;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_hostdev_free(cnuasdev_device_t *dev,
                                        uint64_t dev_offset)
{
	uint64_t off = dev_offset;

	if (cnuasdev_sys()->ioctl(dev->fd, CNUASGPU_IOC_FREE, &off) < 0)
		return cnuasdev_errno_to_status(errno);
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_hostdev_memcpy(cnuasdev_device_t *dev,
                                          uint64_t dev_offset, void *host_ptr,
                                          size_t size,
                                          cnuasdev_memcpy_kind_t kind)
{
	struct cnuasgpu_memcpy m;

	memset(&m, 0, sizeof(m));
	m.dev_offset = dev_offset;
	m.user_ptr   = (uint64_t)(uintptr_t)host_ptr;
	m.size       = size;
	m.direction  = (uint32_t)kind;
	if (cnuasdev_sys()->ioctl(dev->fd, CNUASGPU_IOC_MEMCPY, &m) < 0)
		return cnuasdev_errno_to_status(errno);
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_hostdev_mmap(cnuasdev_device_t *dev,
                                        uint64_t dev_offset, size_t size,
                                        void **out)
{
	void *p;

	if (!(dev->caps.caps & CNUASDEV_CAP_ZEROCOPY))
		return CNUASDEV_ERR_UNSUPPORTED;

	p = cnuasdev_sys()->mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
	                         dev->fd, (off_t)dev_offset);
	if (p == MAP_FAILED)
		return cnuasdev_errno_to_status(errno);
	*out = p;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_hostdev_export(cnuasdev_device_t *dev,
                                          uint64_t dev_offset, size_t size,
                                          uint32_t flags, int *out_fd)
{
	struct cnuasgpu_export_dmabuf e;

	if (!(dev->caps.caps & CNUASDEV_CAP_DMABUF))
		return CNUASDEV_ERR_UNSUPPORTED;
	if (flags & ~(uint32_t)(CNUASDEV_EXPORT_F_RDONLY |
	                        CNUASDEV_EXPORT_F_CLOEXEC))
		return CNUASDEV_ERR_INVAL;

	memset(&e, 0, sizeof(e));
	e.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
	if (flags & CNUASDEV_EXPORT_F_RDONLY)
		e.flags |= CNUASGPU_EXPORT_F_RDONLY;
	if (flags & CNUASDEV_EXPORT_F_CLOEXEC)
		e.flags |= CNUASGPU_EXPORT_F_CLOEXEC;
	e.dev_offset = dev_offset;
	e.size = size;
	e.fd = -1;

	if (cnuasdev_sys()->ioctl(dev->fd, CNUASGPU_IOC_EXPORT_DMABUF, &e) < 0)
		return cnuasdev_errno_to_status(errno);
	if (e.fd < 0)
		return CNUASDEV_ERR_IO;
	*out_fd = e.fd;
	return CNUASDEV_OK;
}

/* ---- Asynchronous submission ----------------------------------------- */

/*
 * The public struct cnuasdev_op and the kernel's struct
 * cnuasgpu_host_op have the same fields in the same order, but they are
 * translated field by field rather than cast. A cast would make the
 * library's ABI and the kernel's the same object, so neither could
 * change without breaking the other, and the ABI test would have
 * nothing left to check.
 */
