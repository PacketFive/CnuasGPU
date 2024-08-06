/* SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 * vm-side: receive a CnuasLink frame and print payload.
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "cnuasgpu.h"

int main(void)
{
	int fd = open("/dev/cnuasgpu0", O_RDWR);
	if (fd < 0) { perror("open"); return 1; }

	uint8_t buf[2048];
	struct cnuasgpu_link_xfer rx = {
		.user_ptr = (uintptr_t)buf,
		.size = sizeof(buf),
		.timeout_ms = 10000,
	};
	if (ioctl(fd, CNUASGPU_IOC_LINK_RECV, &rx) < 0) {
		perror("LINK_RECV");
		return 1;
	}
	printf("RECV %u bytes\n", rx.size);
	if (rx.size >= 12) {
		uint16_t magic;
		uint8_t  ver, type;
		uint16_t src, dst;
		uint32_t len;
		memcpy(&magic, buf+0,  2);
		memcpy(&ver,   buf+2,  1);
		memcpy(&type,  buf+3,  1);
		memcpy(&src,   buf+4,  2);
		memcpy(&dst,   buf+6,  2);
		memcpy(&len,   buf+8,  4);
		printf("hdr: magic=0x%04x ver=%u type=0x%02x src=0x%04x "
		       "dst=0x%04x len=%u\n", magic, ver, type, src, dst, len);
		if (len > 0 && rx.size >= 12 + len) {
			fwrite(buf+12, 1, len, stdout);
			fputc('\n', stdout);
		}
	}
	return 0;
}
