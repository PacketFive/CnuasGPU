/*
 * libcnuasdev internal definitions, not installed.
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Shared between cnuasdev.c and cnuasdev_link.c only. Nothing outside
 * the library may include this, which is why it is not in the install
 * rule: the device handle stays opaque to callers.
 */
#ifndef CNUASDEV_PRIV_H
#define CNUASDEV_PRIV_H

#include "cnuasdev.h"

struct cnuasdev_device {
	int fd;              /* -1 for the host backend, which has no node */
	int index;
	char path[64];

	/*
	 * Host backend state. When host_arena is non-NULL this handle is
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
};

cnuasdev_status_t cnuasdev_errno_to_status(int e);

#endif /* CNUASDEV_PRIV_H */
