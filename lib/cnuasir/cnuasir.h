/* SPDX-License-Identifier: Apache-2.0 */
/*
 * CnuasIR object format.
 *
 * A CnuasIR program is a packed stream of 32-bit little-endian RV64GCV
 * instructions behind a fixed 24-byte header. The header makes a program
 * self describing, so an interpreter or an FPGA fabric can refuse one that
 * needs a feature it does not have, instead of executing nonsense.
 *
 * The format is specified in docs/CnuasIR.md section 4. This header is the
 * normative C definition of it; keep the two in step.
 *
 * Fields are read byte by byte rather than by casting a struct over the
 * buffer. A program arrives as an untrusted byte stream with no alignment
 * guarantee, and casting would be both undefined behaviour and wrong on a
 * big endian host.
 */

#ifndef CNUASIR_H
#define CNUASIR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 'C','N','I','R' read as a little endian 32-bit word. */
#define CNUASIR_MAGIC 0x52494E43u

/* Header size in bytes. Fixed for every version of the format. */
#define CNUASIR_HEADER_SIZE 0x18u

/* Format versions. The interpreter reports the highest it can run. */
#define CNUASIR_VERSION_V01 0x0001u
#define CNUASIR_VERSION_MAX CNUASIR_VERSION_V01

/* flags bits */
#define CNUASIR_FLAG_EXT_F (1u << 0) /* needs the F extension */
#define CNUASIR_FLAG_EXT_M (1u << 1) /* needs the M extension */
#define CNUASIR_FLAG_EXT_V (1u << 2) /* needs the V extension */
#define CNUASIR_FLAG_KNOWN                                                     \
	(CNUASIR_FLAG_EXT_F | CNUASIR_FLAG_EXT_M | CNUASIR_FLAG_EXT_V)

/*
 * An argument is a u64 slot. The cap is a sanity bound, not an architectural
 * limit: it stops a corrupt header asking a caller to marshal four billion
 * arguments.
 */
#define CNUASIR_MAX_ARGS 64u

/* Largest text section accepted, 64 MiB. Guards allocation from a bad size. */
#define CNUASIR_MAX_TEXT (64u * 1024u * 1024u)

struct cnuasir_header {
	uint32_t magic;
	uint16_t version;
	uint16_t flags;
	uint32_t vlen_min; /* minimum VLEN in bits, 0 means any */
	uint32_t text_size; /* byte count of the instruction stream */
	uint32_t arg_count; /* number of u64 arguments expected */
	uint32_t reserved;
};

enum cnuasir_status {
	CNUASIR_OK = 0,
	CNUASIR_ERR_TRUNCATED, /* buffer shorter than the header or the text */
	CNUASIR_ERR_MAGIC, /* not a CnuasIR object */
	CNUASIR_ERR_VERSION, /* newer than this build understands */
	CNUASIR_ERR_FLAGS, /* unknown flag, or V not requested */
	CNUASIR_ERR_TEXT_SIZE, /* zero, not word aligned, or over the cap */
	CNUASIR_ERR_VLEN, /* not a power of two */
	CNUASIR_ERR_ARG_COUNT, /* over CNUASIR_MAX_ARGS */
	CNUASIR_ERR_RESERVED, /* reserved field not zero */
};

/*
 * Parse and validate a CnuasIR object.
 *
 * On success writes the decoded header to *out and returns CNUASIR_OK. On
 * failure *out is untouched. Passing a NULL out is allowed and validates
 * without decoding.
 *
 * The whole object must be in the buffer: bytes must cover the header and
 * the text section.
 */
enum cnuasir_status cnuasir_parse(const void *object, size_t bytes,
				  struct cnuasir_header *out);

/*
 * Pointer to the instruction stream of a validated object.
 *
 * Returns NULL if the object does not validate. Call cnuasir_parse first if
 * the reason matters.
 */
const void *cnuasir_text(const void *object, size_t bytes);

/* Human readable form of a status code. Never returns NULL. */
const char *cnuasir_status_str(enum cnuasir_status status);

#ifdef __cplusplus
}
#endif

#endif /* CNUASIR_H */
