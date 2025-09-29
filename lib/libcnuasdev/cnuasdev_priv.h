/*
 * libcnuasdev internal definitions, not installed.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Shared between cnuasdev.c, cnuasdev_host.c, cnuasdev_hostdev.c and
 * cnuasdev_link.c only. Nothing outside the library may include this,
 * which is why it is not in the install rule: the device handle stays
 * opaque to callers.
 */
#ifndef CNUASDEV_PRIV_H
#define CNUASDEV_PRIV_H

#include "cnuasdev.h"

#include <stddef.h>
#include <sys/types.h>

struct cnuasdev_device {
	int fd;              /* -1 for the host arena, which has no node */
	int index;
	char path[64];
	cnuasdev_backend_t backend;

	/*
	 * Host arena state. When host_arena is non-NULL this handle is
	 * served entirely from process memory and no ioctl is issued. See
	 * the header comment in cnuasdev_host.c.
	 */
	void   *host_arena;
	size_t  host_arena_size;
	size_t  host_bump;
	/* Cached on first use by the link layer. The gpu_id is fixed at
	 * device creation by the QEMU property, so it cannot change while
	 * the handle is open, and reading it per frame would put an ioctl
	 * on the send path for a value that never moves. */
	uint16_t gpu_id;
	int gpu_id_cached;

	/*
	 * Host character-device state. Capabilities are fixed for the
	 * lifetime of the node, because every module parameter behind
	 * them is read-only after load, so they are read once at open
	 * and answered from here afterwards.
	 */
	struct cnuasdev_caps caps;
	int caps_valid;
};

cnuasdev_status_t cnuasdev_errno_to_status(int e);

/* Backend selection, decided in exactly one place (cnuasdev_host.c) so
 * that no entry point can reach one backend while another was asked
 * for. */
cnuasdev_backend_t cnuasdev_selected_backend(void);
int cnuasdev_host_enabled(void);

/* ------------------------------------------------------------------ *
 * Syscall indirection
 *
 * Only the host character-device backend goes through this table. It
 * exists so that its request encoding, reply decoding, partial-batch
 * handling and error mapping can be tested on a build machine with no
 * kernel module, against a fake that implements the driver's documented
 * semantics. The default table is the real syscalls and is what every
 * shipped build uses; cnuasdev_set_syscalls is not installed and no
 * consumer can reach it.
 * ------------------------------------------------------------------ */

struct pollfd;

struct cnuasdev_syscalls {
	int   (*open)(const char *path, int flags);
	int   (*close)(int fd);
	int   (*ioctl)(int fd, unsigned long request, void *arg);
	void *(*mmap)(void *addr, size_t length, int prot, int flags, int fd,
	              off_t offset);
	int   (*munmap)(void *addr, size_t length);
	int   (*exists)(const char *path);
};

const struct cnuasdev_syscalls *cnuasdev_sys(void);
void cnuasdev_set_syscalls(const struct cnuasdev_syscalls *ops);

/* Host character-device backend, implemented in cnuasdev_hostdev.c. */
int cnuasdev_hostdev_node_present(void);
int cnuasdev_hostdev_count(void);
cnuasdev_status_t cnuasdev_hostdev_open(int index, cnuasdev_device_t **out);
void cnuasdev_hostdev_close(cnuasdev_device_t *dev);
cnuasdev_status_t cnuasdev_hostdev_query_caps(cnuasdev_device_t *dev,
                                              struct cnuasdev_caps *out);
cnuasdev_status_t cnuasdev_hostdev_query_info(cnuasdev_device_t *dev,
                                              struct cnuasdev_device_info *info);
cnuasdev_status_t cnuasdev_hostdev_alloc(cnuasdev_device_t *dev, size_t size,
                                         uint64_t *dev_offset);
cnuasdev_status_t cnuasdev_hostdev_alloc_flags(cnuasdev_device_t *dev,
                                               size_t size, uint32_t flags,
                                               uint64_t *dev_offset);
cnuasdev_status_t cnuasdev_hostdev_free(cnuasdev_device_t *dev,
                                        uint64_t dev_offset);
cnuasdev_status_t cnuasdev_hostdev_memcpy(cnuasdev_device_t *dev,
                                          uint64_t dev_offset, void *host_ptr,
                                          size_t size,
                                          cnuasdev_memcpy_kind_t kind);
cnuasdev_status_t cnuasdev_hostdev_mmap(cnuasdev_device_t *dev,
                                        uint64_t dev_offset, size_t size,
                                        void **out);
cnuasdev_status_t cnuasdev_hostdev_export(cnuasdev_device_t *dev,
                                          uint64_t dev_offset, size_t size,
                                          uint32_t flags, int *out_fd);
cnuasdev_status_t cnuasdev_hostdev_submit(cnuasdev_device_t *dev,
                                          const struct cnuasdev_op *ops,
                                          size_t count, size_t *accepted,
                                          uint64_t *first_seq);
cnuasdev_status_t cnuasdev_hostdev_poll(cnuasdev_device_t *dev,
                                        struct cnuasdev_completion *out,
                                        size_t cap, size_t *count);
cnuasdev_status_t cnuasdev_hostdev_wait(cnuasdev_device_t *dev,
                                        struct cnuasdev_completion *out,
                                        size_t cap, size_t min_count,
                                        int timeout_ms, size_t *count);
cnuasdev_status_t cnuasdev_hostdev_synchronize(cnuasdev_device_t *dev,
                                               int timeout_ms);
int cnuasdev_hostdev_async_fd(cnuasdev_device_t *dev);

#endif /* CNUASDEV_PRIV_H */
