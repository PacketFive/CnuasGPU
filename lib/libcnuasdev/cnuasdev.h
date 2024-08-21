/*
 * libcnuasdev - low-level userspace shim over /dev/cnuasgpuN.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * This is the thin ioctl wrapper layer. Upper layers (libcnuasrt and
 * friends) build on top of this. Mirrors the role of NVIDIA's
 * libnvidia-ml / kernel UAPI shim, not CUDA's runtime.
 */
#ifndef CNUASDEV_H
#define CNUASDEV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CNUASDEV_VERSION_MAJOR 0
#define CNUASDEV_VERSION_MINOR 1
#define CNUASDEV_VERSION_PATCH 0

typedef enum {
	CNUASDEV_OK              =  0,
	CNUASDEV_ERR_INVAL       = -1,
	CNUASDEV_ERR_NODEV       = -2,
	CNUASDEV_ERR_IO          = -3,
	CNUASDEV_ERR_NOMEM       = -4,
	CNUASDEV_ERR_PERM        = -5,
	CNUASDEV_ERR_UNSUPPORTED = -6,
} cnuasdev_status_t;

typedef enum {
	CNUASDEV_MEMCPY_H2D = 0,
	CNUASDEV_MEMCPY_D2H = 1,
	CNUASDEV_MEMCPY_D2D = 2,
} cnuasdev_memcpy_kind_t;

struct cnuasdev_device_info {
	uint32_t gpu_id;
	uint32_t sm_count;
	uint32_t lanes_per_sm;
	uint32_t tensor_size;
	uint64_t devmem_size;
	uint64_t devmem_used;
	uint32_t fw_version;
	uint32_t revision;
};

typedef struct cnuasdev_device cnuasdev_device_t;

int          cnuasdev_get_device_count(void);
cnuasdev_status_t  cnuasdev_open(int index, cnuasdev_device_t **out);
void         cnuasdev_close(cnuasdev_device_t *dev);

cnuasdev_status_t  cnuasdev_query_info(cnuasdev_device_t *dev, struct cnuasdev_device_info *info);

cnuasdev_status_t  cnuasdev_alloc(cnuasdev_device_t *dev, size_t size, uint64_t *dev_offset);
cnuasdev_status_t  cnuasdev_free(cnuasdev_device_t *dev, uint64_t dev_offset);

cnuasdev_status_t  cnuasdev_memcpy(cnuasdev_device_t *dev,
                       uint64_t dev_offset,
                       void *host_ptr,
                       size_t size,
                       cnuasdev_memcpy_kind_t kind);

cnuasdev_status_t  cnuasdev_mmap(cnuasdev_device_t *dev,
                     uint64_t dev_offset,
                     size_t size,
                     void **out);
cnuasdev_status_t  cnuasdev_munmap(void *addr, size_t size);

const char  *cnuasdev_status_str(cnuasdev_status_t s);

#ifdef __cplusplus
}
#endif

#endif
