/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR object header smoke test (Phase 6.4 stage A).
 *
 * The interpreter indexes memory using text_size and arg_count taken straight
 * from an untrusted header, so every rejection path below is a bound the
 * interpreter is entitled to rely on. Each case asserts the specific status
 * code, not merely that the object was refused, because a parser that rejects
 * everything for the wrong reason would still pass a weaker test.
 */

#include "../cnuasir/cnuasir.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void put_u16(unsigned char *base, size_t offset, uint16_t value)
{
	base[offset] = (unsigned char)(value & 0xFFu);
	base[offset + 1] = (unsigned char)((value >> 8) & 0xFFu);
}

static void put_u32(unsigned char *base, size_t offset, uint32_t value)
{
	base[offset] = (unsigned char)(value & 0xFFu);
	base[offset + 1] = (unsigned char)((value >> 8) & 0xFFu);
	base[offset + 2] = (unsigned char)((value >> 16) & 0xFFu);
	base[offset + 3] = (unsigned char)((value >> 24) & 0xFFu);
}

/* A well formed object with two instruction words. */
#define TEXT_WORDS 2u
#define OBJ_SIZE (CNUASIR_HEADER_SIZE + TEXT_WORDS * 4u)

static void build_valid(unsigned char *object)
{
	memset(object, 0, OBJ_SIZE);
	put_u32(object, 0x00, CNUASIR_MAGIC);
	put_u16(object, 0x04, CNUASIR_VERSION_V01);
	put_u16(object, 0x06, CNUASIR_FLAG_EXT_V | CNUASIR_FLAG_EXT_F);
	put_u32(object, 0x08, 128u); /* vlen_min */
	put_u32(object, 0x0C, TEXT_WORDS * 4u);
	put_u32(object, 0x10, 4u); /* arg_count */
	put_u32(object, 0x14, 0u); /* reserved */
	put_u32(object, CNUASIR_HEADER_SIZE + 0u, 0x0DEADBEEu);
	put_u32(object, CNUASIR_HEADER_SIZE + 4u, 0x0BADF00Du);
}

static void expect(const char *name, enum cnuasir_status got,
		   enum cnuasir_status want)
{
	if (got == want) {
		printf("  ok   %-28s %s\n", name, cnuasir_status_str(got));
		return;
	}

	printf("  FAIL %-28s got '%s', want '%s'\n", name,
	       cnuasir_status_str(got), cnuasir_status_str(want));
	failures++;
}

static void check(const char *name, int condition)
{
	if (condition) {
		printf("  ok   %s\n", name);
		return;
	}

	printf("  FAIL %s\n", name);
	failures++;
}

int main(void)
{
	unsigned char object[OBJ_SIZE];
	struct cnuasir_header header;

	printf("CnuasIR object header\n");

	build_valid(object);
	memset(&header, 0xAA, sizeof(header));
	expect("valid object", cnuasir_parse(object, sizeof(object), &header),
	       CNUASIR_OK);
	check("magic decoded", header.magic == CNUASIR_MAGIC);
	check("version decoded", header.version == CNUASIR_VERSION_V01);
	check("flags decoded",
	      header.flags == (CNUASIR_FLAG_EXT_V | CNUASIR_FLAG_EXT_F));
	check("vlen_min decoded", header.vlen_min == 128u);
	check("text_size decoded", header.text_size == TEXT_WORDS * 4u);
	check("arg_count decoded", header.arg_count == 4u);

	check("text points past the header",
	      cnuasir_text(object, sizeof(object)) ==
		      object + CNUASIR_HEADER_SIZE);
	check("null object rejected",
	      cnuasir_parse(NULL, sizeof(object), NULL) ==
		      CNUASIR_ERR_TRUNCATED);
	check("out may be null",
	      cnuasir_parse(object, sizeof(object), NULL) == CNUASIR_OK);

	build_valid(object);
	expect("short of a full header",
	       cnuasir_parse(object, CNUASIR_HEADER_SIZE - 1u, NULL),
	       CNUASIR_ERR_TRUNCATED);

	build_valid(object);
	expect("text runs past the buffer",
	       cnuasir_parse(object, sizeof(object) - 4u, NULL),
	       CNUASIR_ERR_TRUNCATED);

	build_valid(object);
	put_u32(object, 0x00, 0x52494948u); /* the pre rename HIIR magic */
	expect("wrong magic", cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_MAGIC);

	build_valid(object);
	put_u16(object, 0x04, 0u);
	expect("zero version", cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_VERSION);

	build_valid(object);
	put_u16(object, 0x04, (uint16_t)(CNUASIR_VERSION_MAX + 1u));
	expect("future version", cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_VERSION);

	build_valid(object);
	put_u16(object, 0x06, CNUASIR_FLAG_EXT_V | 0x8000u);
	expect("unknown flag", cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_FLAGS);

	build_valid(object);
	put_u16(object, 0x06, CNUASIR_FLAG_EXT_F);
	expect("vector flag missing",
	       cnuasir_parse(object, sizeof(object), NULL), CNUASIR_ERR_FLAGS);

	build_valid(object);
	put_u32(object, 0x08, 100u);
	expect("vlen_min not a power of two",
	       cnuasir_parse(object, sizeof(object), NULL), CNUASIR_ERR_VLEN);

	build_valid(object);
	put_u32(object, 0x08, 0u);
	expect("vlen_min zero means any",
	       cnuasir_parse(object, sizeof(object), NULL), CNUASIR_OK);

	build_valid(object);
	put_u32(object, 0x0C, 0u);
	expect("empty text section",
	       cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_TEXT_SIZE);

	build_valid(object);
	put_u32(object, 0x0C, 6u);
	expect("text not word aligned",
	       cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_TEXT_SIZE);

	build_valid(object);
	put_u32(object, 0x0C, CNUASIR_MAX_TEXT + 4u);
	expect("text over the cap", cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_TEXT_SIZE);

	/*
	 * A text_size chosen so that header + text_size wraps a 32-bit
	 * size_t. The size check must not be written as an addition.
	 */
	build_valid(object);
	put_u32(object, 0x0C, 0xFFFFFFF0u);
	expect("text size near the word limit",
	       cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_TEXT_SIZE);

	build_valid(object);
	put_u32(object, 0x10, CNUASIR_MAX_ARGS + 1u);
	expect("too many arguments",
	       cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_ARG_COUNT);

	build_valid(object);
	put_u32(object, 0x14, 1u);
	expect("reserved not zero", cnuasir_parse(object, sizeof(object), NULL),
	       CNUASIR_ERR_RESERVED);

	build_valid(object);
	put_u32(object, 0x00, CNUASIR_MAGIC - 1u);
	check("text refused for an invalid object",
	      cnuasir_text(object, sizeof(object)) == NULL);

	if (failures != 0) {
		printf("\n%d check(s) failed\n", failures);
		return EXIT_FAILURE;
	}

	printf("\nall checks passed\n");
	return EXIT_SUCCESS;
}
