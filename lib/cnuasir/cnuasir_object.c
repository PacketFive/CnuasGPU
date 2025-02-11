/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR object header parsing and validation.
 *
 * This is the front door for every CnuasIR program, so it treats its input as
 * hostile. A program can arrive from a file, from a guest, or from a compiler
 * that has gone wrong, and the interpreter behind it indexes memory using
 * values taken from this header. Everything is bounds checked here so that the
 * interpreter can trust what it is given.
 */

#include "cnuasir.h"

#include <string.h>

/* Field offsets, from docs/CnuasIR.md section 4. */
#define OFF_MAGIC 0x00u
#define OFF_VERSION 0x04u
#define OFF_FLAGS 0x06u
#define OFF_VLEN_MIN 0x08u
#define OFF_TEXT_SIZE 0x0Cu
#define OFF_ARG_COUNT 0x10u
#define OFF_RESERVED 0x14u

static uint16_t read_u16(const unsigned char *base, size_t offset)
{
	return (uint16_t)((uint16_t)base[offset] |
			  (uint16_t)((uint16_t)base[offset + 1] << 8));
}

static uint32_t read_u32(const unsigned char *base, size_t offset)
{
	return (uint32_t)base[offset] | ((uint32_t)base[offset + 1] << 8) |
	       ((uint32_t)base[offset + 2] << 16) |
	       ((uint32_t)base[offset + 3] << 24);
}

static int is_power_of_two(uint32_t value)
{
	return value != 0u && (value & (value - 1u)) == 0u;
}

enum cnuasir_status cnuasir_parse(const void *object, size_t bytes,
				  struct cnuasir_header *out)
{
	const unsigned char *base = object;
	struct cnuasir_header header;

	if (base == NULL || bytes < CNUASIR_HEADER_SIZE)
		return CNUASIR_ERR_TRUNCATED;

	header.magic = read_u32(base, OFF_MAGIC);
	if (header.magic != CNUASIR_MAGIC)
		return CNUASIR_ERR_MAGIC;

	header.version = read_u16(base, OFF_VERSION);
	if (header.version == 0u || header.version > CNUASIR_VERSION_MAX)
		return CNUASIR_ERR_VERSION;

	header.flags = read_u16(base, OFF_FLAGS);
	if ((header.flags & (uint16_t)~CNUASIR_FLAG_KNOWN) != 0u)
		return CNUASIR_ERR_FLAGS;
	/*
	 * Every v0.1 program is vector code, so the V bit is always set. A
	 * cleared bit means the producer built the header wrongly, and the
	 * program would then be accepted by a scalar only device that cannot
	 * run it.
	 */
	if ((header.flags & CNUASIR_FLAG_EXT_V) == 0u)
		return CNUASIR_ERR_FLAGS;

	header.vlen_min = read_u32(base, OFF_VLEN_MIN);
	if (header.vlen_min != 0u && !is_power_of_two(header.vlen_min))
		return CNUASIR_ERR_VLEN;

	header.text_size = read_u32(base, OFF_TEXT_SIZE);
	if (header.text_size == 0u || (header.text_size % 4u) != 0u ||
	    header.text_size > CNUASIR_MAX_TEXT)
		return CNUASIR_ERR_TEXT_SIZE;

	header.arg_count = read_u32(base, OFF_ARG_COUNT);
	if (header.arg_count > CNUASIR_MAX_ARGS)
		return CNUASIR_ERR_ARG_COUNT;

	header.reserved = read_u32(base, OFF_RESERVED);
	if (header.reserved != 0u)
		return CNUASIR_ERR_RESERVED;

	/*
	 * Compare by subtraction rather than adding the header size to
	 * text_size, which would overflow on a 32-bit size_t and let an
	 * oversized text section past the check.
	 */
	if (bytes - CNUASIR_HEADER_SIZE < header.text_size)
		return CNUASIR_ERR_TRUNCATED;

	if (out != NULL)
		memcpy(out, &header, sizeof(header));

	return CNUASIR_OK;
}

const void *cnuasir_text(const void *object, size_t bytes)
{
	if (cnuasir_parse(object, bytes, NULL) != CNUASIR_OK)
		return NULL;

	return (const unsigned char *)object + CNUASIR_HEADER_SIZE;
}

const char *cnuasir_status_str(enum cnuasir_status status)
{
	switch (status) {
	case CNUASIR_OK:
		return "ok";
	case CNUASIR_ERR_TRUNCATED:
		return "object truncated";
	case CNUASIR_ERR_MAGIC:
		return "not a CnuasIR object";
	case CNUASIR_ERR_VERSION:
		return "unsupported CnuasIR version";
	case CNUASIR_ERR_FLAGS:
		return "unknown or missing feature flag";
	case CNUASIR_ERR_TEXT_SIZE:
		return "invalid text section size";
	case CNUASIR_ERR_VLEN:
		return "vlen_min is not a power of two";
	case CNUASIR_ERR_ARG_COUNT:
		return "too many arguments";
	case CNUASIR_ERR_RESERVED:
		return "reserved field is not zero";
	}

	return "unknown status";
}
