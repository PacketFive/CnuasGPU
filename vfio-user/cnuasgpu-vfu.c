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
#include <ctype.h>
#include <err.h>
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <syslog.h>
#include <unistd.h>

#include "libvfio-user.h"

#define CNUASGPU_VENDOR_ID		0x1b36
#define CNUASGPU_DEVICE_ID		0x0018
#define CNUASGPU_SUBVENDOR_ID		0x1af4
#define CNUASGPU_SUBSYSTEM_ID		0x1100
#define CNUASGPU_REVISION		1
#define CNUASGPU_FW_VERSION		0x00010000	/* 0.1.0 */

#define CNUASGPU_BAR0_SIZE		(64 * 1024)
#define CNUASGPU_DEVMEM_DEFAULT		(256ULL << 20)
#define CNUASGPU_DEVMEM_MIN		(16ULL << 20)
#define CNUASGPU_DEVMEM_MAX		(1ULL << 40)
#define CNUASGPU_LINK_MAX_FRAME		(64 * 1024)
#define CNUASGPU_POLL_MS		1000	/* also the link reconnect interval */

#define REG_VENDOR_ID			0x000
#define REG_DEVICE_ID			0x004
#define REG_REVISION			0x008
#define REG_FW_VERSION			0x00c
#define REG_GPU_ID			0x010
#define REG_SM_COUNT			0x014
#define REG_LANES_PER_SM		0x018
#define REG_TENSOR_SIZE			0x01c
#define REG_DEVMEM_SIZE_LO		0x020
#define REG_DEVMEM_SIZE_HI		0x024
#define REG_IRQ_STATUS			0x100
#define REG_IRQ_MASK			0x104
#define REG_LINK_STATUS			0x200
#define REG_LINK_TX_OFFSET_LO		0x204
#define REG_LINK_TX_OFFSET_HI		0x208
#define REG_LINK_TX_LEN			0x20c
#define REG_LINK_TX_DOORBELL		0x210
#define REG_LINK_RX_OFFSET_LO		0x214
#define REG_LINK_RX_OFFSET_HI		0x218
#define REG_LINK_RX_BUF_SIZE		0x21c
#define REG_LINK_RX_LEN			0x220
#define REG_LINK_RX_CONSUME		0x224

#define IRQ_LINK_TX_DONE		(1u << 0)
#define IRQ_LINK_RX_AVAIL		(1u << 1)

#define LINK_STATUS_UP			(1u << 0)
#define LINK_STATUS_RX_READY		(1u << 1)

/* PCIe link: 32 GT/s (Gen5), x16 */
#define CNUASGPU_LINK_SPEED		5
#define CNUASGPU_LINK_SPEEDS		0x3e
#define CNUASGPU_LINK_WIDTH		16

struct cnuasgpu {
	vfu_ctx_t *vfu;
	const char *link_path;
	int sock;

	uint32_t gpu_id;
	uint32_t sm_count;
	uint32_t lanes_per_sm;
	uint32_t tensor_size;

	int devmem_fd;
	uint8_t *devmem;
	uint64_t devmem_size;

	uint32_t irq_status;
	uint32_t irq_mask;

	uint32_t tx_off_lo;
	uint32_t tx_off_hi;
	uint32_t tx_len;
	uint32_t rx_off_lo;
	uint32_t rx_off_hi;
	uint32_t rx_buf_size;
	uint32_t rx_len;
	bool rx_ready;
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

static void gpu_update_irq(struct cnuasgpu *g)
{
	if (!(g->irq_status & g->irq_mask))
		return;
	/* ENOENT: the guest has not enabled INTx or MSI yet */
	if (vfu_irq_trigger(g->vfu, 0) < 0 && errno != ENOENT)
		vfu_log(g->vfu, LOG_ERR, "IRQ trigger failed: %m");
}

/*
 * vfio INTx is masked after each trigger and unmasked on guest EOI. Raise it
 * again on unmask while a source is still pending, as a level line would.
 */
static void irq_state_cb(vfu_ctx_t *vfu, uint32_t start, uint32_t count,
			 bool mask)
{
	(void)start;
	(void)count;
	if (!mask)
		gpu_update_irq(vfu_get_private(vfu));
}

/* Pointer into device memory, or NULL if [off, off + len) is outside it */
static uint8_t *devmem_ptr(struct cnuasgpu *g, uint64_t off, uint64_t len)
{
	if (off > g->devmem_size || len > g->devmem_size - off)
		return NULL;
	return g->devmem + off;
}

static void link_disconnect(struct cnuasgpu *g)
{
	if (g->sock >= 0) {
		close(g->sock);
		g->sock = -1;
	}
	g->rx_ready = false;
	g->rx_len = 0;
}

static void link_connect(struct cnuasgpu *g)
{
	struct sockaddr_un addr = { .sun_family = AF_UNIX };
	int fd;

	if (!g->link_path || g->sock >= 0)
		return;
	if (strlen(g->link_path) >= sizeof(addr.sun_path)) {
		vfu_log(g->vfu, LOG_ERR, "CnuasLink socket path is too long");
		g->link_path = NULL;
		return;
	}

	fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
	if (fd < 0) {
		vfu_log(g->vfu, LOG_ERR, "socket: %m");
		return;
	}
	strcpy(addr.sun_path, g->link_path);
	if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
		close(fd);
		return;
	}

	g->sock = fd;
	vfu_log(g->vfu, LOG_INFO, "connected to CnuasLink %s", g->link_path);
}

/* As in the QEMU model, a doorbell with the link down does nothing */
static void link_transmit(struct cnuasgpu *g)
{
	uint64_t off = (uint64_t)g->tx_off_hi << 32 | g->tx_off_lo;
	uint8_t *src;

	if (g->sock < 0)
		return;
	if (!g->tx_len || g->tx_len > CNUASGPU_LINK_MAX_FRAME) {
		vfu_log(g->vfu, LOG_ERR, "invalid TX length %u", g->tx_len);
		return;
	}
	src = devmem_ptr(g, off, g->tx_len);
	if (!src) {
		vfu_log(g->vfu, LOG_ERR,
			"TX offset 0x%" PRIx64 " + %u exceeds device memory",
			off, g->tx_len);
		return;
	}

	if (send(g->sock, src, g->tx_len, MSG_NOSIGNAL) < 0) {
		vfu_log(g->vfu, LOG_ERR, "TX failed: %m");
		link_disconnect(g);
		return;
	}

	g->irq_status |= IRQ_LINK_TX_DONE;
	gpu_update_irq(g);
}

static void link_receive(struct cnuasgpu *g)
{
	uint8_t frame[CNUASGPU_LINK_MAX_FRAME];
	uint64_t off;
	uint8_t *dst;
	ssize_t len;

	if (g->sock < 0 || g->rx_ready)
		return;

	/* MSG_TRUNC returns the real length so oversized frames are seen */
	len = recv(g->sock, frame, sizeof(frame), MSG_DONTWAIT | MSG_TRUNC);
	if (len == 0) {
		vfu_log(g->vfu, LOG_INFO, "CnuasLink peer closed the connection");
		link_disconnect(g);
		return;
	}
	if (len < 0) {
		if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
			vfu_log(g->vfu, LOG_ERR, "RX failed: %m");
			link_disconnect(g);
		}
		return;
	}
	if (!g->rx_buf_size || (size_t)len > g->rx_buf_size ||
	    (size_t)len > sizeof(frame)) {
		vfu_log(g->vfu, LOG_ERR,
			"dropped %zd-byte RX frame, guest buffer is %u bytes",
			len, g->rx_buf_size);
		return;
	}

	off = (uint64_t)g->rx_off_hi << 32 | g->rx_off_lo;
	dst = devmem_ptr(g, off, len);
	if (!dst) {
		vfu_log(g->vfu, LOG_ERR,
			"RX offset 0x%" PRIx64 " + %zd exceeds device memory",
			off, len);
		return;
	}
	memcpy(dst, frame, len);

	g->rx_len = len;
	g->rx_ready = true;
	g->irq_status |= IRQ_LINK_RX_AVAIL;
	gpu_update_irq(g);
}

static uint32_t bar0_read(struct cnuasgpu *g, loff_t offset)
{
	switch (offset) {
	case REG_VENDOR_ID:
		return CNUASGPU_VENDOR_ID;
	case REG_DEVICE_ID:
		return CNUASGPU_DEVICE_ID;
	case REG_REVISION:
		return CNUASGPU_REVISION;
	case REG_FW_VERSION:
		return CNUASGPU_FW_VERSION;
	case REG_GPU_ID:
		return g->gpu_id;
	case REG_SM_COUNT:
		return g->sm_count;
	case REG_LANES_PER_SM:
		return g->lanes_per_sm;
	case REG_TENSOR_SIZE:
		return g->tensor_size;
	case REG_DEVMEM_SIZE_LO:
		return (uint32_t)g->devmem_size;
	case REG_DEVMEM_SIZE_HI:
		return (uint32_t)(g->devmem_size >> 32);
	case REG_IRQ_STATUS:
		return g->irq_status;
	case REG_IRQ_MASK:
		return g->irq_mask;
	case REG_LINK_STATUS:
		return (g->sock >= 0 ? LINK_STATUS_UP : 0) |
		       (g->rx_ready ? LINK_STATUS_RX_READY : 0);
	case REG_LINK_TX_OFFSET_LO:
		return g->tx_off_lo;
	case REG_LINK_TX_OFFSET_HI:
		return g->tx_off_hi;
	case REG_LINK_TX_LEN:
		return g->tx_len;
	case REG_LINK_RX_OFFSET_LO:
		return g->rx_off_lo;
	case REG_LINK_RX_OFFSET_HI:
		return g->rx_off_hi;
	case REG_LINK_RX_BUF_SIZE:
		return g->rx_buf_size;
	case REG_LINK_RX_LEN:
		return g->rx_len;
	default:
		vfu_log(g->vfu, LOG_DEBUG, "read from unknown register 0x%llx",
			(unsigned long long)offset);
		return 0;
	}
}

static void bar0_write(struct cnuasgpu *g, loff_t offset, uint32_t value)
{
	switch (offset) {
	case REG_IRQ_STATUS:
		g->irq_status &= ~value;
		gpu_update_irq(g);
		break;
	case REG_IRQ_MASK:
		g->irq_mask = value;
		gpu_update_irq(g);
		break;
	case REG_LINK_TX_OFFSET_LO:
		g->tx_off_lo = value;
		break;
	case REG_LINK_TX_OFFSET_HI:
		g->tx_off_hi = value;
		break;
	case REG_LINK_TX_LEN:
		g->tx_len = value;
		break;
	case REG_LINK_TX_DOORBELL:
		if (value)
			link_transmit(g);
		break;
	case REG_LINK_RX_OFFSET_LO:
		g->rx_off_lo = value;
		break;
	case REG_LINK_RX_OFFSET_HI:
		g->rx_off_hi = value;
		break;
	case REG_LINK_RX_BUF_SIZE:
		g->rx_buf_size = value;
		break;
	case REG_LINK_RX_CONSUME:
		if (value) {
			g->rx_ready = false;
			g->rx_len = 0;
		}
		break;
	default:
		vfu_log(g->vfu, LOG_DEBUG, "write to unknown register 0x%llx",
			(unsigned long long)offset);
		break;
	}
}

static ssize_t bar0_access(vfu_ctx_t *vfu, char *buf, size_t count,
			   loff_t offset, bool is_write)
{
	struct cnuasgpu *g = vfu_get_private(vfu);
	uint32_t value;

	if (count != sizeof(value) || offset % sizeof(value)) {
		vfu_log(vfu, LOG_ERR, "unsupported %zu-byte access at 0x%llx",
			count, (unsigned long long)offset);
		errno = EINVAL;
		return -1;
	}

	if (is_write) {
		memcpy(&value, buf, sizeof(value));
		bar0_write(g, offset, value);
	} else {
		value = bar0_read(g, offset);
		memcpy(buf, &value, sizeof(value));
	}
	return count;
}

/*
 * The client normally maps device memory directly from the shared memfd.
 * This callback serves the accesses it does not map, for example from a
 * client without mmap support.
 */
static ssize_t devmem_access(vfu_ctx_t *vfu, char *buf, size_t count,
			     loff_t offset, bool is_write)
{
	struct cnuasgpu *g = vfu_get_private(vfu);
	uint8_t *p = devmem_ptr(g, offset, count);

	if (!p) {
		errno = EINVAL;
		return -1;
	}
	if (is_write)
		memcpy(p, buf, count);
	else
		memcpy(buf, p, count);
	return count;
}

static void gpu_reset_regs(struct cnuasgpu *g)
{
	g->irq_status = 0;
	g->irq_mask = 0;
	g->tx_off_lo = 0;
	g->tx_off_hi = 0;
	g->tx_len = 0;
	g->rx_off_lo = 0;
	g->rx_off_hi = 0;
	g->rx_buf_size = 0;
	g->rx_len = 0;
	g->rx_ready = false;
}

static int reset_cb(vfu_ctx_t *vfu, vfu_reset_type_t type)
{
	vfu_log(vfu, LOG_INFO, "reset (type %d)", type);
	gpu_reset_regs(vfu_get_private(vfu));
	return 0;
}

static void setup_devmem(struct cnuasgpu *g)
{
	g->devmem_fd = memfd_create("cnuasgpu-devmem", MFD_CLOEXEC);
	if (g->devmem_fd < 0)
		err(EXIT_FAILURE, "memfd_create");
	if (ftruncate(g->devmem_fd, g->devmem_size) < 0)
		err(EXIT_FAILURE, "size device memory");
	g->devmem = mmap(NULL, g->devmem_size, PROT_READ | PROT_WRITE,
			 MAP_SHARED, g->devmem_fd, 0);
	if (g->devmem == MAP_FAILED)
		err(EXIT_FAILURE, "map device memory");
}

static void setup_pci(struct cnuasgpu *g)
{
	vfu_pci_config_space_t *cfg;
	struct msicap msi = {
		.hdr.id = PCI_CAP_ID_MSI,
		.mc.c64 = 1,
	};
	struct pxcap px = {
		.hdr.id = PCI_CAP_ID_EXP,
		.pxcaps.ver = 2,
	};
	struct iovec devmem_mmap = {
		.iov_base = 0,
		.iov_len = g->devmem_size,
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
	cfg->hdr.intr.ipin = 1;

	if (vfu_pci_add_capability(g->vfu, 0, 0, &msi) < 0)
		err(EXIT_FAILURE, "add MSI capability");
	pos = vfu_pci_add_capability(g->vfu, 0, 0, &px);
	if (pos < 0)
		err(EXIT_FAILURE, "add PCIe capability");
	raw = (uint8_t *)cfg + pos;
	memcpy(raw + PCI_EXP_LNKCAP, &lnkcap, sizeof(lnkcap));
	memcpy(raw + PCI_EXP_LNKSTA, &lnksta, sizeof(lnksta));
	memcpy(raw + PCI_EXP_LNKCAP2, &lnkcap2, sizeof(lnkcap2));

	if (vfu_setup_region(g->vfu, VFU_PCI_DEV_BAR0_REGION_IDX,
			     CNUASGPU_BAR0_SIZE, bar0_access,
			     VFU_REGION_FLAG_RW | VFU_REGION_FLAG_MEM,
			     NULL, 0, -1, 0) < 0)
		err(EXIT_FAILURE, "set up BAR0");

	/*
	 * Device memory needs a 64-bit BAR: firmware cannot place large or
	 * multiple 32-bit BARs in the PCI hole below 4 GiB. The QEMU model
	 * uses a 64-bit BAR1, but libvfio-user only accepts 64-bit BARs at
	 * even indices, so this server exposes device memory at BAR2 (BAR2
	 * and BAR3). The driver uses BAR2 when BAR1 is not implemented.
	 */
	if (vfu_setup_region(g->vfu, VFU_PCI_DEV_BAR2_REGION_IDX,
			     g->devmem_size, devmem_access,
			     VFU_REGION_FLAG_RW | VFU_REGION_FLAG_MEM |
			     VFU_REGION_FLAG_64_BITS | VFU_REGION_FLAG_PREFETCH,
			     &devmem_mmap, 1, g->devmem_fd, 0) < 0)
		err(EXIT_FAILURE, "set up BAR2");

	if (vfu_setup_device_nr_irqs(g->vfu, VFU_DEV_INTX_IRQ, 1) < 0 ||
	    vfu_setup_device_nr_irqs(g->vfu, VFU_DEV_MSI_IRQ, 1) < 0)
		err(EXIT_FAILURE, "set up IRQs");
	if (vfu_setup_irq_state_callback(g->vfu, VFU_DEV_INTX_IRQ,
					 irq_state_cb) < 0)
		err(EXIT_FAILURE, "set up INTx state callback");

	if (vfu_setup_device_reset_cb(g->vfu, reset_cb) < 0)
		err(EXIT_FAILURE, "set up reset callback");
}

static uint32_t parse_u32(const char *opt, const char *s)
{
	unsigned long v;
	char *end;

	errno = 0;
	v = strtoul(s, &end, 0);
	if (errno || end == s || *end || v > UINT32_MAX)
		errx(EXIT_FAILURE, "invalid %s '%s'", opt, s);
	return v;
}

/* Size with an optional K, M, G or T suffix (binary units) */
static uint64_t parse_size(const char *s)
{
	unsigned long long v;
	unsigned int shift = 0;
	char *end;

	errno = 0;
	v = strtoull(s, &end, 0);
	if (errno || end == s)
		goto bad;
	switch (toupper((unsigned char)*end)) {
	case 'K':
		shift = 10;
		break;
	case 'M':
		shift = 20;
		break;
	case 'G':
		shift = 30;
		break;
	case 'T':
		shift = 40;
		break;
	case '\0':
		break;
	default:
		goto bad;
	}
	if (shift && (end[1] != '\0' || v > UINT64_MAX >> shift))
		goto bad;
	return (uint64_t)v << shift;
bad:
	errx(EXIT_FAILURE, "invalid size '%s'", s);
}

static void usage(FILE *f, const char *prog)
{
	fprintf(f,
		"Usage: %s [options] SOCKET\n"
		"\n"
		"Serve a CnuasGPU device on the vfio-user socket SOCKET.\n"
		"\n"
		"  -l, --link PATH          connect to the CnuasLink socket PATH\n"
		"  -d, --devmem-size SIZE   device memory (BAR2) size, a power of two\n"
		"                           from 16M to 1T (default: 256M)\n"
		"  -i, --gpu-id N           value of GPU_ID (default: 0)\n"
		"      --sm-count N         value of SM_COUNT (default: 16)\n"
		"      --lanes-per-sm N     value of LANES_PER_SM (default: 32)\n"
		"      --tensor-size N      value of TENSOR_SIZE (default: 16)\n"
		"  -v, --verbose            log debug messages\n"
		"  -h, --help               show this help\n",
		prog);
}

int main(int argc, char *argv[])
{
	enum { OPT_SM_COUNT = 256, OPT_LANES_PER_SM, OPT_TENSOR_SIZE };
	static const struct option opts[] = {
		{ "link", required_argument, NULL, 'l' },
		{ "devmem-size", required_argument, NULL, 'd' },
		{ "gpu-id", required_argument, NULL, 'i' },
		{ "sm-count", required_argument, NULL, OPT_SM_COUNT },
		{ "lanes-per-sm", required_argument, NULL, OPT_LANES_PER_SM },
		{ "tensor-size", required_argument, NULL, OPT_TENSOR_SIZE },
		{ "verbose", no_argument, NULL, 'v' },
		{ "help", no_argument, NULL, 'h' },
		{ NULL, 0, NULL, 0 },
	};
	struct cnuasgpu g = {
		.sock = -1,
		.devmem_fd = -1,
		.devmem_size = CNUASGPU_DEVMEM_DEFAULT,
		.sm_count = 16,
		.lanes_per_sm = 32,
		.tensor_size = 16,
	};
	struct sigaction sa = { .sa_handler = on_signal };
	bool attached = false;
	int level = LOG_INFO;
	int opt;

	while ((opt = getopt_long(argc, argv, "l:d:i:vh", opts, NULL)) != -1) {
		switch (opt) {
		case 'l':
			g.link_path = optarg;
			break;
		case 'd':
			g.devmem_size = parse_size(optarg);
			break;
		case 'i':
			g.gpu_id = parse_u32("GPU ID", optarg);
			break;
		case OPT_SM_COUNT:
			g.sm_count = parse_u32("SM count", optarg);
			break;
		case OPT_LANES_PER_SM:
			g.lanes_per_sm = parse_u32("lanes per SM", optarg);
			break;
		case OPT_TENSOR_SIZE:
			g.tensor_size = parse_u32("tensor size", optarg);
			break;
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
	if (g.devmem_size < CNUASGPU_DEVMEM_MIN ||
	    g.devmem_size > CNUASGPU_DEVMEM_MAX ||
	    (g.devmem_size & (g.devmem_size - 1)))
		errx(EXIT_FAILURE,
		     "device memory size must be a power of two from 16M to 1T");

	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
	signal(SIGPIPE, SIG_IGN);

	setup_devmem(&g);

	g.vfu = vfu_create_ctx(VFU_TRANS_SOCK, argv[optind],
			       LIBVFIO_USER_FLAG_ATTACH_NB, &g,
			       VFU_DEV_TYPE_PCI);
	if (!g.vfu)
		err(EXIT_FAILURE, "vfu_create_ctx %s", argv[optind]);
	vfu_setup_log(g.vfu, log_cb, level);
	setup_pci(&g);
	if (vfu_realize_ctx(g.vfu) < 0)
		err(EXIT_FAILURE, "vfu_realize_ctx");

	vfu_log(g.vfu, LOG_INFO, "listening on %s, GPU %u, %" PRIu64
		" MiB device memory", argv[optind], g.gpu_id,
		g.devmem_size >> 20);
	link_connect(&g);

	while (!stop) {
		struct pollfd pfd[2];
		int nfds = 1;

		if (!attached) {
			if (vfu_attach_ctx(g.vfu) == 0) {
				attached = true;
				vfu_log(g.vfu, LOG_INFO, "client attached");
			} else if (errno != EAGAIN && errno != EWOULDBLOCK) {
				err(EXIT_FAILURE, "vfu_attach_ctx");
			}
		}

		pfd[0].fd = vfu_get_poll_fd(g.vfu);
		pfd[0].events = POLLIN;
		/* One receive slot: leave frames queued until it is consumed */
		if (attached && g.sock >= 0 && !g.rx_ready) {
			pfd[1].fd = g.sock;
			pfd[1].events = POLLIN;
			nfds = 2;
		}

		if (poll(pfd, nfds, CNUASGPU_POLL_MS) < 0) {
			if (errno == EINTR)
				continue;
			err(EXIT_FAILURE, "poll");
		}

		if (attached && pfd[0].revents) {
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
		if (nfds == 2 && pfd[1].revents)
			link_receive(&g);
		link_connect(&g);
	}

	vfu_destroy_ctx(g.vfu);
	if (g.sock >= 0)
		close(g.sock);
	munmap(g.devmem, g.devmem_size);
	close(g.devmem_fd);
	return EXIT_SUCCESS;
}
