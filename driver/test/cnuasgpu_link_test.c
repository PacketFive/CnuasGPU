/*
 * CnuasGPU CnuasLink end-to-end test - sends a DISCOVERY and a DATA frame
 * from /dev/cnuasgpu0 over the CnuasLink switch.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "cnuasgpu.h"

#pragma pack(push, 1)
struct cnuaslink_hdr {
	uint16_t magic;
	uint8_t  version;
	uint8_t  type;
	uint16_t src_gpu;
	uint16_t dst_gpu;
	uint32_t length;
};
#pragma pack(pop)

#define CNUASLINK_MAGIC 0x484C
#define CNUASLINK_VER 1
#define CNUASLINK_TYPE_DATA 0x01
#define CNUASLINK_TYPE_DISCOVERY 0x06

static int build_frame(uint8_t *buf, size_t cap, uint8_t type,
                       uint16_t src, uint16_t dst,
                       const void *payload, size_t plen)
{
	if (sizeof(struct cnuaslink_hdr) + plen > cap)
		return -1;
	struct cnuaslink_hdr *h = (struct cnuaslink_hdr *)buf;
	h->magic = CNUASLINK_MAGIC;
	h->version = CNUASLINK_VER;
	h->type = type;
	h->src_gpu = src;
	h->dst_gpu = dst;
	h->length = (uint32_t)plen;
	if (plen)
		memcpy(buf + sizeof(*h), payload, plen);
	return (int)(sizeof(*h) + plen);
}

int main(int argc, char **argv)
{
	uint16_t my_gpu = (argc > 1) ? (uint16_t)strtoul(argv[1], NULL, 0)
	                             : 0x0101;

	int fd = open("/dev/cnuasgpu0", O_RDWR);
	if (fd < 0) { perror("open /dev/cnuasgpu0"); return 1; }

	struct cnuasgpu_link_status st = {0};
	if (ioctl(fd, CNUASGPU_IOC_LINK_STATUS, &st) < 0) {
		perror("LINK_STATUS"); return 1;
	}
	printf("link: up=%u rx_ready=%u\n", st.link_up, st.rx_ready);
	if (!st.link_up) {
		fprintf(stderr, "link is down (no cnuaslink_socket configured?)\n");
		return 1;
	}

	uint8_t buf[1024];
	int n;

	/* DISCOVERY */
	n = build_frame(buf, sizeof(buf), CNUASLINK_TYPE_DISCOVERY, my_gpu, 0,
	                NULL, 0);
	struct cnuasgpu_link_xfer tx = {
		.user_ptr = (uintptr_t)buf, .size = (uint32_t)n,
	};
	if (ioctl(fd, CNUASGPU_IOC_LINK_SEND, &tx) < 0) {
		perror("LINK_SEND discovery"); return 1;
	}
	printf("sent DISCOVERY src=0x%04x len=%d\n", my_gpu, n);

	/* DATA broadcast */
	const char *msg = "hello-from-cnuasgpu";
	n = build_frame(buf, sizeof(buf), CNUASLINK_TYPE_DATA, my_gpu, 0xFFFF,
	                msg, strlen(msg));
	tx.user_ptr = (uintptr_t)buf;
	tx.size = (uint32_t)n;
	if (ioctl(fd, CNUASGPU_IOC_LINK_SEND, &tx) < 0) {
		perror("LINK_SEND data"); return 1;
	}
	printf("sent DATA broadcast len=%d payload='%s'\n", n, msg);

	printf("PASS\n");
	close(fd);
	return 0;
}
