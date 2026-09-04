/* Compile-to-CnuasIR and cnuasLaunchKernel example. SPDX-License-Identifier: Apache-2.0 */
#include "cnuasrt.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define RT(call) do {                                                       \
	cnuasError_t e_ = (call);                                            \
	if (e_ != cnuasSuccess) {                                            \
		fprintf(stderr, "%s: %s\n", #call, cnuasGetErrorString(e_));  \
		return 1;                                                     \
	}                                                                     \
} while (0)

static void *read_file(const char *path, size_t *bytes)
{
	FILE *file = fopen(path, "rb");
	long size;
	void *image;

	if (file == NULL || fseek(file, 0, SEEK_END) != 0)
		return NULL;
	size = ftell(file);
	if (size <= 0 || fseek(file, 0, SEEK_SET) != 0) {
		fclose(file);
		return NULL;
	}
	image = malloc((size_t)size);
	if (image == NULL || fread(image, 1, (size_t)size, file) != (size_t)size) {
		free(image);
		fclose(file);
		return NULL;
	}
	fclose(file);
	*bytes = (size_t)size;
	return image;
}

int main(int argc, char **argv)
{
	const float x[] = { 1, 2, 3, 4 };
	const float y[] = { 10, 20, 30, 40 };
	const float alpha[] = { 2 };
	const float expected[] = { 12, 24, 36, 48 };
	float result[4] = { 0 };
	cnuasDevicePtr_t dy = 0, dx = 0, da = 0;
	struct cnuasKernelArg args[4] = { 0 };
	cnuasModule_t module = NULL;
	size_t image_bytes = 0;
	void *image;

	if (argc != 2) {
		fprintf(stderr, "usage: %s KERNEL.cnuasir\n", argv[0]);
		return 2;
	}
	image = read_file(argv[1], &image_bytes);
	if (image == NULL)
		return 2;

	RT(cnuasInit(0));
	RT(cnuasSetDevice(0));
	RT(cnuasMalloc(&dy, sizeof(y)));
	RT(cnuasMalloc(&dx, sizeof(x)));
	RT(cnuasMalloc(&da, sizeof(alpha)));
	RT(cnuasMemcpy((void *)(uintptr_t)dy, y, sizeof(y),
	               cnuasMemcpyHostToDevice));
	RT(cnuasMemcpy((void *)(uintptr_t)dx, x, sizeof(x),
	               cnuasMemcpyHostToDevice));
	RT(cnuasMemcpy((void *)(uintptr_t)da, alpha, sizeof(alpha),
	               cnuasMemcpyHostToDevice));
	RT(cnuasModuleLoad(&module, image, image_bytes));
	free(image);

	args[0].kind = cnuasArgDevicePtr;
	args[0].u.device.ptr = dy;
	args[0].u.device.bytes = sizeof(y);
	args[1].kind = cnuasArgDevicePtr;
	args[1].u.device.ptr = dx;
	args[1].u.device.bytes = sizeof(x);
	args[2].kind = cnuasArgDevicePtr;
	args[2].u.device.ptr = da;
	args[2].u.device.bytes = sizeof(alpha);
	args[3].kind = cnuasArgScalar;
	args[3].u.scalar = 4;

	RT(cnuasLaunchKernel(module, args, 4));
	RT(cnuasMemcpy(result, (void *)(uintptr_t)dy, sizeof(result),
	               cnuasMemcpyDeviceToHost));
	for (size_t i = 0; i < 4; i++)
		if (fabsf(result[i] - expected[i]) > 1e-6f)
			return 1;

	printf("cnuasLaunchKernel SAXPY: [%.0f %.0f %.0f %.0f] PASS\n",
	       result[0], result[1], result[2], result[3]);
	RT(cnuasModuleUnload(module));
	RT(cnuasFree(da));
	RT(cnuasFree(dx));
	RT(cnuasFree(dy));
	RT(cnuasShutdown());
	return 0;
}
