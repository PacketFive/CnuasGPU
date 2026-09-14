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

/*
 * The frame layout used to be hand copied into this file. It now comes
 * from lib/libcnuasdev, so there is one restatement of the CnuasLink
 * wire format in this repository rather than two, and the one that
 * remains is covered by lib/test/cnuaslink_frame_smoke.c. Build with:
 *
 *   cc -I.. -I../../lib/libcnuasdev -o cnuasgpu_link_test \
 *      cnuasgpu_link_test.c ../../lib/libcnuasdev/cnuaslink_frame.c
 */
#include "cnuaslink_frame.h"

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

	/* DISCOVERY. The switch consumes these to learn a route back to
	 * us and never forwards them, hence dst 0. */
	n = (int)cnuaslink_frame_encode(buf, sizeof(buf),
	                                CNUASLINK_TYPE_DISCOVERY, my_gpu, 0,
	                                NULL, 0);
	if (n < 0) { fprintf(stderr, "encode discovery failed: %d\n", n); return 1; }
	struct cnuasgpu_link_xfer tx = {
		.user_ptr = (uintptr_t)buf, .size = (uint32_t)n,
	};
	if (ioctl(fd, CNUASGPU_IOC_LINK_SEND, &tx) < 0) {
		perror("LINK_SEND discovery"); return 1;
	}
	printf("sent DISCOVERY src=0x%04x len=%d\n", my_gpu, n);

	/* DATA broadcast */
	const char *msg = "hello-from-cnuasgpu";
	n = (int)cnuaslink_frame_encode(buf, sizeof(buf), CNUASLINK_TYPE_DATA,
	                                my_gpu, CNUASLINK_GPU_BROADCAST,
	                                msg, strlen(msg));
	if (n < 0) { fprintf(stderr, "encode data failed: %d\n", n); return 1; }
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
