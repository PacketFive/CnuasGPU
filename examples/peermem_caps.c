/* cnuas-peermem build/capability example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuas_peermem.h"

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv)
{
	printf("%s; dmabuf_mr=%s\n", cnuas_peermem_build_info(),
	       cnuas_peermem_have_dmabuf_mr() ? "yes" : "no");

	if (argc == 1)
		return 0;
	if (argc != 2) {
		fprintf(stderr, "usage: %s [/dev/cnuasgpuN]\n", argv[0]);
		return 2;
	}

	int fd = open(argv[1], O_RDWR | O_CLOEXEC);
	struct cnuas_peermem_caps caps;
	int rc;

	if (fd < 0) {
		perror(argv[1]);
		return 1;
	}
	rc = cnuas_peermem_query_caps(fd, &caps);
	close(fd);
	if (rc != 0) {
		fprintf(stderr, "query caps failed: %d\n", rc);
		return 1;
	}
	printf("device caps=0x%x align=%llu max=%llu\n", caps.caps,
	       (unsigned long long)caps.export_align,
	       (unsigned long long)caps.export_max);
	return 0;
}
