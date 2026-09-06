/* CnuasIR object parser example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuasir.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
	struct cnuasir_header header;
	enum cnuasir_status status;
	unsigned char *image;
	long size;
	FILE *file;

	if (argc != 2) {
		fprintf(stderr, "usage: %s KERNEL.cnuasir\n", argv[0]);
		return 2;
	}
	file = fopen(argv[1], "rb");
	if (file == NULL || fseek(file, 0, SEEK_END) != 0)
		return 2;
	size = ftell(file);
	if (size < 0 || fseek(file, 0, SEEK_SET) != 0)
		return 2;
	image = malloc((size_t)size);
	if (image == NULL || fread(image, 1, (size_t)size, file) != (size_t)size)
		return 2;
	fclose(file);

	status = cnuasir_parse(image, (size_t)size, &header);
	if (status != CNUASIR_OK) {
		fprintf(stderr, "%s: %s\n", argv[1], cnuasir_status_str(status));
		free(image);
		return 1;
	}
	if (cnuasir_text(image, (size_t)size) == NULL) {
		free(image);
		return 1;
	}

	printf("version=0x%04x flags=0x%04x args=%u instructions=%u PASS\n",
	       header.version, header.flags, header.arg_count,
	       header.text_size / 4);
	free(image);
	return 0;
}
