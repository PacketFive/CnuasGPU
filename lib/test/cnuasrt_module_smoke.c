/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Kernel module and launch API, host side.
 *
 * Covers everything cnuasModuleLoad, cnuasModuleUnload and
 * cnuasLaunchKernel do before they need a device: header validation at
 * load, the copy of the caller's image, and the argument checks that
 * refuse a launch. A successful launch writes to device memory and so
 * belongs to cnuasrt_smoke, which runs only where a device is present.
 *
 * The split is deliberate. These are the paths a caller hits when it has
 * made a mistake, which is exactly the set most likely to be untested on
 * a build machine with no hardware and most likely to matter when a user
 * first tries the API.
 */
#include "cnuasrt.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks;
static int g_fail;

#define CHECK(cond, msg)                                                      \
	do {                                                                  \
		g_checks++;                                                   \
		if (!(cond)) {                                                \
			printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__,      \
			       (msg));                                        \
			g_fail++;                                             \
		}                                                             \
	} while (0)

#define HDR 0x18u

static void put32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)v;
	p[1] = (uint8_t)(v >> 8);
	p[2] = (uint8_t)(v >> 16);
	p[3] = (uint8_t)(v >> 24);
}

/*
 * A minimal valid object: one `ret`, taking n arguments. Built here by
 * hand rather than pulled from the interpreter's kernel table, so that
 * this test exercises the runtime's own validation rather than agreeing
 * with whatever the interpreter happens to produce.
 */
static size_t make_object(uint8_t *buf, uint32_t arg_count)
{
	memset(buf, 0, HDR + 4);
	put32(buf + 0, 0x52494E43u);      /* CNIR */
	buf[4] = 0x01; buf[5] = 0x00;     /* version 1 */
	buf[6] = 0x07; buf[7] = 0x00;     /* flags: F, M, V */
	put32(buf + 8, 32u);              /* vlen_min */
	put32(buf + 12, 4u);              /* text_size */
	put32(buf + 16, arg_count);
	put32(buf + 20, 0u);
	put32(buf + HDR, 0x00008067u);    /* jalr x0, 0(x1) */
	return HDR + 4;
}

int main(void)
{
	/*
	 * This binary tests what the API does with no device behind it, so
	 * it has to say so. Since the device layer began selecting the host
	 * arena automatically when no character device node is present, the
	 * absence of a device is no longer the ambient default and an
	 * assertion that depends on it has to state the requirement rather
	 * than inherit it. Not overwritten, so a caller that deliberately
	 * runs this binary against a device still gets one.
	 */
	setenv("CNUAS_DEVICE_BACKEND", "device", 0);
	uint8_t obj[HDR + 4];
	size_t n = make_object(obj, 2);
	cnuasModule_t m = NULL;

	/*
	 * Force the interpreter unless the caller has already chosen a
	 * backend. Every other compute backend implements the numerical
	 * primitives only, so the interpreter is the one place where a
	 * launch can be carried through to a real result on a machine
	 * with no device.
	 */
	setenv("CNUAS_COMPUTE_BACKEND", "cnuasir", 0);

	printf("CnuasRT module and launch API\n");

	CHECK(cnuasModuleLoad(&m, obj, n) == cnuasSuccess, "load failed");
	CHECK(m != NULL, "load returned no module");

	/*
	 * The module must not depend on the caller's buffer. Scribbling
	 * over it has to leave the module usable, which is only true if
	 * the image was copied.
	 */
	memset(obj, 0xAA, sizeof(obj));
	CHECK(cnuasLaunchKernel(m, NULL, 0) == cnuasErrorInvalidValue,
	      "argument count mismatch was not refused");

	struct cnuasKernelArg args[2] = {
		{ .kind = cnuasArgScalar, .u.scalar = 1 },
		{ .kind = cnuasArgScalar, .u.scalar = 2 },
	};
	cnuasError_t e = cnuasLaunchKernel(m, args, 2);
	if (getenv("CNUAS_COMPUTE_BACKEND") &&
	    strcmp(getenv("CNUAS_COMPUTE_BACKEND"), "cnuasir") == 0)
		CHECK(e == cnuasSuccess, "launch of a valid kernel failed");
	else
		CHECK(e == cnuasSuccess || e == cnuasErrorNotSupported,
		      "launch failed for an unexpected reason");

	/* An argument kind the runtime does not know must be refused
	 * before it can be handed to the backend as a raw value. */
	struct cnuasKernelArg junk[2] = {
		{ .kind = (cnuasKernelArgKind)0x7F, .u.scalar = 0 },
		{ .kind = cnuasArgScalar, .u.scalar = 0 },
	};
	CHECK(cnuasLaunchKernel(m, junk, 2) == cnuasErrorInvalidValue,
	      "launch accepted an unknown argument kind");

	/* A device pointer with no device mapping cannot resolve. */
	struct cnuasKernelArg dp[2] = {
		{ .kind = cnuasArgDevicePtr,
		  .u.device = { .ptr = (cnuasDevicePtr_t)0x1000, .bytes = 16 } },
		{ .kind = cnuasArgScalar, .u.scalar = 0 },
	};
	CHECK(cnuasLaunchKernel(m, dp, 2) != cnuasSuccess,
	      "launch resolved a device pointer with no device");

	CHECK(cnuasModuleUnload(m) == cnuasSuccess, "unload failed");

	/* Null handling, on every entry point. */
	CHECK(cnuasModuleLoad(NULL, obj, n) == cnuasErrorInvalidValue,
	      "load accepted a null out parameter");
	CHECK(cnuasModuleLoad(&m, NULL, n) == cnuasErrorInvalidValue,
	      "load accepted a null image");
	CHECK(cnuasModuleLoad(&m, obj, 0) == cnuasErrorInvalidValue,
	      "load accepted a zero length");
	CHECK(cnuasModuleUnload(NULL) == cnuasErrorInvalidValue,
	      "unload accepted null");
	CHECK(cnuasLaunchKernel(NULL, args, 2) == cnuasErrorInvalidValue,
	      "launch accepted a null module");

	/* Objects the header validator must reject. Each one changes a
	 * single field, so a failure names the field. */
	struct {
		const char *what;
		size_t      off;
		uint8_t     val;
	} bad[] = {
		{ "bad magic",        0,  0x00 },
		{ "future version",   4,  0xFF },
		{ "unknown flag",     6,  0x80 },
		{ "reserved not zero", 20, 0x01 },
	};

	for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
		uint8_t b[HDR + 4];
		size_t sz = make_object(b, 0);
		char msg[128];

		b[bad[i].off] = bad[i].val;
		snprintf(msg, sizeof(msg), "load accepted %s", bad[i].what);
		CHECK(cnuasModuleLoad(&m, b, sz) == cnuasErrorInvalidValue,
		      msg);
	}

	{
		/* Truncated: the header claims more text than is present. */
		uint8_t b[HDR + 4];
		size_t sz = make_object(b, 0);

		CHECK(cnuasModuleLoad(&m, b, sz - 1) == cnuasErrorInvalidValue,
		      "load accepted a truncated object");
	}

	printf("\n%d checks, %d failures\n", g_checks, g_fail);
	return g_fail ? 1 : 0;
}
