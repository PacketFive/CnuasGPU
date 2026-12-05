// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
/*
 * CnuasGPU vfio-user server
 *
 * Emulates the CnuasGPU virtual accelerator (1b36:0018) as a vfio-user
 * device. QEMU attaches it with "-device vfio-user-pci".
 *
 * Copyright (c) 2026 PacketFive
 */

#define _GNU_SOURCE
#include <err.h>
#include <errno.h>
#include <getopt.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <syslog.h>
#include <unistd.h>

#include "libvfio-user.h"

#define CNUASGPU_VENDOR_ID		0x1b36
#define CNUASGPU_DEVICE_ID		0x0018
#define CNUASGPU_SUBVENDOR_ID		0x1af4
#define CNUASGPU_SUBSYSTEM_ID		0x1100
#define CNUASGPU_REVISION		1

#define CNUASGPU_POLL_MS		1000

/* PCIe link: 32 GT/s (Gen5), x16 */
#define CNUASGPU_LINK_SPEED		5
#define CNUASGPU_LINK_SPEEDS		0x3e
#define CNUASGPU_LINK_WIDTH		16

struct cnuasgpu {
	vfu_ctx_t *vfu;
};

static volatile sig_atomic_t stop;

static void on_signal(int sig)
{
	(void)sig;
	stop = 1;
}

static void log_cb(vfu_ctx_t *vfu, int level, const char *msg)
{
	(void)vfu;
	fprintf(stderr, "cnuasgpu-vfu: %s%s\n",
		level <= LOG_ERR ? "error: " : "", msg);
}

static void setup_pci(struct cnuasgpu *g)
{
	vfu_pci_config_space_t *cfg;
	struct pxcap px = {
		.hdr.id = PCI_CAP_ID_EXP,
		.pxcaps.ver = 2,
	};
	uint32_t lnkcap = CNUASGPU_LINK_SPEED | CNUASGPU_LINK_WIDTH << 4;
	uint16_t lnksta = CNUASGPU_LINK_SPEED | CNUASGPU_LINK_WIDTH << 4;
	uint32_t lnkcap2 = CNUASGPU_LINK_SPEEDS;
	uint8_t *raw;
	ssize_t pos;

	if (vfu_pci_init(g->vfu, VFU_PCI_TYPE_EXPRESS, PCI_HEADER_TYPE_NORMAL,
			 0) < 0)
		err(EXIT_FAILURE, "vfu_pci_init");
	vfu_pci_set_id(g->vfu, CNUASGPU_VENDOR_ID, CNUASGPU_DEVICE_ID,
		       CNUASGPU_SUBVENDOR_ID, CNUASGPU_SUBSYSTEM_ID);
	/* Processor, co-processor */
	vfu_pci_set_class(g->vfu, 0x0b, 0x40, 0x00);

	cfg = vfu_pci_get_config_space(g->vfu);
	cfg->hdr.rid = CNUASGPU_REVISION;

	pos = vfu_pci_add_capability(g->vfu, 0, 0, &px);
	if (pos < 0)
		err(EXIT_FAILURE, "add PCIe capability");
	raw = (uint8_t *)cfg + pos;
	memcpy(raw + PCI_EXP_LNKCAP, &lnkcap, sizeof(lnkcap));
	memcpy(raw + PCI_EXP_LNKSTA, &lnksta, sizeof(lnksta));
	memcpy(raw + PCI_EXP_LNKCAP2, &lnkcap2, sizeof(lnkcap2));
}

static void usage(FILE *f, const char *prog)
{
	fprintf(f,
		"Usage: %s [options] SOCKET\n"
		"\n"
		"Serve a CnuasGPU device on the vfio-user socket SOCKET.\n"
		"\n"
		"  -v, --verbose            log debug messages\n"
		"  -h, --help               show this help\n",
		prog);
}

int main(int argc, char *argv[])
{
	static const struct option opts[] = {
		{ "verbose", no_argument, NULL, 'v' },
		{ "help", no_argument, NULL, 'h' },
		{ NULL, 0, NULL, 0 },
	};
	struct cnuasgpu g = { 0 };
	struct sigaction sa = { .sa_handler = on_signal };
	bool attached = false;
	int level = LOG_INFO;
	int opt;

	while ((opt = getopt_long(argc, argv, "vh", opts, NULL)) != -1) {
		switch (opt) {
		case 'v':
			level = LOG_DEBUG;
			break;
		case 'h':
			usage(stdout, argv[0]);
			return EXIT_SUCCESS;
		default:
			usage(stderr, argv[0]);
			return EXIT_FAILURE;
		}
	}
	if (optind != argc - 1) {
		usage(stderr, argv[0]);
		return EXIT_FAILURE;
	}

	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
	signal(SIGPIPE, SIG_IGN);

	g.vfu = vfu_create_ctx(VFU_TRANS_SOCK, argv[optind],
			       LIBVFIO_USER_FLAG_ATTACH_NB, &g,
			       VFU_DEV_TYPE_PCI);
	if (!g.vfu)
		err(EXIT_FAILURE, "vfu_create_ctx %s", argv[optind]);
	vfu_setup_log(g.vfu, log_cb, level);
	setup_pci(&g);
	if (vfu_realize_ctx(g.vfu) < 0)
		err(EXIT_FAILURE, "vfu_realize_ctx");

	vfu_log(g.vfu, LOG_INFO, "listening on %s", argv[optind]);

	while (!stop) {
		struct pollfd pfd;

		if (!attached) {
			if (vfu_attach_ctx(g.vfu) == 0) {
				attached = true;
				vfu_log(g.vfu, LOG_INFO, "client attached");
			} else if (errno != EAGAIN && errno != EWOULDBLOCK) {
				err(EXIT_FAILURE, "vfu_attach_ctx");
			}
		}

		pfd.fd = vfu_get_poll_fd(g.vfu);
		pfd.events = POLLIN;

		if (poll(&pfd, 1, CNUASGPU_POLL_MS) < 0) {
			if (errno == EINTR)
				continue;
			err(EXIT_FAILURE, "poll");
		}

		if (attached && pfd.revents) {
			if (vfu_run_ctx(g.vfu) < 0) {
				if (errno == ENOTCONN) {
					vfu_log(g.vfu, LOG_INFO,
						"client disconnected");
					attached = false;
				} else if (errno != EAGAIN && errno != EINTR) {
					err(EXIT_FAILURE, "vfu_run_ctx");
				}
			}
		}
	}

	vfu_destroy_ctx(g.vfu);
	return EXIT_SUCCESS;
}
