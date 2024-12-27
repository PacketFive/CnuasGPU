/*
 * libcnuasdev - low-level userspace shim over /dev/cnuasgpuN.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 */
#include "cnuasdev.h"
#include "cnuasdev_priv.h"
#include "../../driver/cnuasgpu.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

cnuasdev_status_t cnuasdev_errno_to_status(int e)
{
	switch (e) {
	case 0:        return CNUASDEV_OK;
	case EACCES:   return CNUASDEV_ERR_PERM;
	case ENOENT:   return CNUASDEV_ERR_NODEV;
	case ENODEV:   return CNUASDEV_ERR_NODEV;
	case ENOMEM:   return CNUASDEV_ERR_NOMEM;
	case EINVAL:   return CNUASDEV_ERR_INVAL;
	case ENOTSUP:  return CNUASDEV_ERR_UNSUPPORTED;
	default:       return CNUASDEV_ERR_IO;
	}
}

int cnuasdev_get_device_count(void)
{
	int count = 0;
	for (int i = 0; i < CNUASGPU_MAX_DEVICES; i++) {
		char path[64];
		struct stat st;
		snprintf(path, sizeof(path), "/dev/cnuasgpu%d", i);
		if (stat(path, &st) == 0)
			count++;
	}
	return count;
}

cnuasdev_status_t cnuasdev_open(int index, cnuasdev_device_t **out)
{
	if (!out || index < 0 || index >= CNUASGPU_MAX_DEVICES)
		return CNUASDEV_ERR_INVAL;

	cnuasdev_device_t *dev = calloc(1, sizeof(*dev));
	if (!dev)
		return CNUASDEV_ERR_NOMEM;

	dev->index = index;
	snprintf(dev->path, sizeof(dev->path), "/dev/cnuasgpu%d", index);
	dev->fd = open(dev->path, O_RDWR | O_CLOEXEC);
	if (dev->fd < 0) {
		cnuasdev_status_t s = cnuasdev_errno_to_status(errno);
		free(dev);
		return s;
	}

	*out = dev;
	return CNUASDEV_OK;
}

void cnuasdev_close(cnuasdev_device_t *dev)
{
	if (!dev)
		return;
	if (dev->fd >= 0)
		close(dev->fd);
	free(dev);
}

cnuasdev_status_t cnuasdev_query_info(cnuasdev_device_t *dev, struct cnuasdev_device_info *info)
{
	if (!dev || !info)
		return CNUASDEV_ERR_INVAL;

	struct cnuasgpu_info k = {0};
	if (ioctl(dev->fd, CNUASGPU_IOC_INFO, &k) < 0)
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

cnuasdev_status_t cnuasdev_alloc(cnuasdev_device_t *dev, size_t size, uint64_t *dev_offset)
{
	if (!dev || !dev_offset || size == 0)
		return CNUASDEV_ERR_INVAL;

	struct cnuasgpu_alloc a = { .size = size };
	if (ioctl(dev->fd, CNUASGPU_IOC_ALLOC, &a) < 0)
		return cnuasdev_errno_to_status(errno);
	*dev_offset = a.dev_offset;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_free(cnuasdev_device_t *dev, uint64_t dev_offset)
{
	if (!dev)
		return CNUASDEV_ERR_INVAL;
	__u64 off = dev_offset;
	if (ioctl(dev->fd, CNUASGPU_IOC_FREE, &off) < 0)
		return cnuasdev_errno_to_status(errno);
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_memcpy(cnuasdev_device_t *dev,
                      uint64_t dev_offset,
                      void *host_ptr,
                      size_t size,
                      cnuasdev_memcpy_kind_t kind)
{
	if (!dev || !host_ptr || size == 0)
		return CNUASDEV_ERR_INVAL;

	struct cnuasgpu_memcpy m = {
		.dev_offset = dev_offset,
		.user_ptr   = (uintptr_t)host_ptr,
		.size       = size,
		.direction  = (uint32_t)kind,
	};
	if (ioctl(dev->fd, CNUASGPU_IOC_MEMCPY, &m) < 0)
		return cnuasdev_errno_to_status(errno);
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_mmap(cnuasdev_device_t *dev,
                    uint64_t dev_offset,
                    size_t size,
                    void **out)
{
	if (!dev || !out || size == 0)
		return CNUASDEV_ERR_INVAL;

	void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
	               dev->fd, (off_t)dev_offset);
	if (p == MAP_FAILED)
		return cnuasdev_errno_to_status(errno);
	*out = p;
	return CNUASDEV_OK;
}

cnuasdev_status_t cnuasdev_munmap(void *addr, size_t size)
{
	if (!addr || size == 0)
		return CNUASDEV_ERR_INVAL;
	if (munmap(addr, size) < 0)
		return cnuasdev_errno_to_status(errno);
	return CNUASDEV_OK;
}

const char *cnuasdev_status_str(cnuasdev_status_t s)
{
	switch (s) {
	case CNUASDEV_OK:              return "ok";
	case CNUASDEV_ERR_INVAL:       return "invalid argument";
	case CNUASDEV_ERR_NODEV:       return "no such device";
	case CNUASDEV_ERR_IO:          return "I/O error";
	case CNUASDEV_ERR_NOMEM:       return "out of memory";
	case CNUASDEV_ERR_PERM:        return "permission denied";
	case CNUASDEV_ERR_UNSUPPORTED: return "unsupported";
	case CNUASDEV_ERR_AGAIN:       return "try again";
	case CNUASDEV_ERR_TIMEDOUT:    return "timed out";
	case CNUASDEV_ERR_MSGSIZE:     return "message too large";
	case CNUASDEV_ERR_NOTCONN:     return "link down";
	default:                 return "unknown";
	}
}
