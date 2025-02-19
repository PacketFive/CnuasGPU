# SPDX-License-Identifier: Apache-2.0
"""CnuasIR object format, Python side.

A restatement of ``lib/cnuasir/cnuasir.h``, which is the normative
definition. The two are kept in step by ``tools/test/test_cnuasir_tools.py``,
which parses the C header and compares every constant against the values
below, so a change to one that is not made to the other fails a test rather
than producing objects the interpreter rejects.

The validation order here matches ``cnuasir_object.c`` deliberately. A
packer that accepted a header the C parser refuses would produce files that
fail only once they reach the interpreter, which is the worst place to find
out.
"""

import struct

MAGIC = 0x52494E43  # 'C','N','I','R' little endian
HEADER_SIZE = 0x18

VERSION_V01 = 0x0001
VERSION_MAX = VERSION_V01

FLAG_EXT_F = 1 << 0
FLAG_EXT_M = 1 << 1
FLAG_EXT_V = 1 << 2
FLAG_KNOWN = FLAG_EXT_F | FLAG_EXT_M | FLAG_EXT_V

MAX_ARGS = 64
MAX_TEXT = 64 * 1024 * 1024

_HEADER_STRUCT = struct.Struct("<IHHIIII")


class CnuasIRError(Exception):
    """Raised when an object does not conform to the format."""


class Header:
    """A decoded CnuasIR object header."""

    __slots__ = ("magic", "version", "flags", "vlen_min", "text_size",
                 "arg_count", "reserved")

    def __init__(self, version=VERSION_V01, flags=FLAG_EXT_V, vlen_min=0,
                 text_size=0, arg_count=0, reserved=0):
        self.magic = MAGIC
        self.version = version
        self.flags = flags
        self.vlen_min = vlen_min
        self.text_size = text_size
        self.arg_count = arg_count
        self.reserved = reserved

    def pack(self):
        return _HEADER_STRUCT.pack(self.magic, self.version, self.flags,
                                   self.vlen_min, self.text_size,
                                   self.arg_count, self.reserved)

    def flag_names(self):
        names = []
        if self.flags & FLAG_EXT_F:
            names.append("F")
        if self.flags & FLAG_EXT_M:
            names.append("M")
        if self.flags & FLAG_EXT_V:
            names.append("V")
        return names

    def __repr__(self):
        return ("Header(version=0x%04x, flags=0x%04x, vlen_min=%u, "
                "text_size=%u, arg_count=%u)"
                % (self.version, self.flags, self.vlen_min, self.text_size,
                   self.arg_count))


def _is_power_of_two(value):
    return value != 0 and (value & (value - 1)) == 0


def check_fields(version, flags, vlen_min, text_size, arg_count, reserved=0):
    """Apply the format rules to already decoded field values.

    Shared by the packer, which has no buffer yet, and the parser. Raises
    CnuasIRError with the same wording the C status codes carry.
    """
    if version == 0 or version > VERSION_MAX:
        raise CnuasIRError(
            "version 0x%04x is not between 1 and 0x%04x"
            % (version, VERSION_MAX))
    if flags & ~FLAG_KNOWN:
        raise CnuasIRError("flags 0x%04x set a bit this format does not define"
                           % flags)
    if not flags & FLAG_EXT_V:
        raise CnuasIRError("flags must request the V extension in v0.1")
    if text_size == 0:
        raise CnuasIRError("text_size is zero, an object must carry code")
    if text_size % 4:
        raise CnuasIRError("text_size %u is not a multiple of 4" % text_size)
    if text_size > MAX_TEXT:
        raise CnuasIRError("text_size %u exceeds the %u byte cap"
                           % (text_size, MAX_TEXT))
    if vlen_min != 0 and not _is_power_of_two(vlen_min):
        raise CnuasIRError("vlen_min %u is neither 0 nor a power of two"
                           % vlen_min)
    if arg_count > MAX_ARGS:
        raise CnuasIRError("arg_count %u exceeds the cap of %u"
                           % (arg_count, MAX_ARGS))
    if reserved != 0:
        raise CnuasIRError("reserved field is 0x%08x, must be zero" % reserved)


def parse(data):
    """Decode and validate a CnuasIR object, returning its Header.

    ``data`` must hold the whole object. Treats the input as hostile, in the
    same order and with the same bounds as the C reference parser.
    """
    if len(data) < HEADER_SIZE:
        raise CnuasIRError("buffer of %u bytes is shorter than the %u byte "
                           "header" % (len(data), HEADER_SIZE))

    magic, version, flags, vlen_min, text_size, arg_count, reserved = \
        _HEADER_STRUCT.unpack_from(data, 0)

    if magic != MAGIC:
        raise CnuasIRError("magic 0x%08x is not CnuasIR (expected 0x%08x)"
                           % (magic, MAGIC))

    check_fields(version, flags, vlen_min, text_size, arg_count, reserved)

    # Subtraction rather than HEADER_SIZE + text_size so the comparison
    # cannot be defeated by a text_size close to the integer limit. Python
    # would be fine either way; the C parser is not, and the two are meant
    # to reject exactly the same inputs.
    if len(data) - HEADER_SIZE < text_size:
        raise CnuasIRError("text_size %u runs past the end of a %u byte "
                           "buffer" % (text_size, len(data)))

    return Header(version=version, flags=flags, vlen_min=vlen_min,
                  text_size=text_size, arg_count=arg_count,
                  reserved=reserved)


def text(data):
    """Instruction stream of a validated object, as bytes."""
    header = parse(data)
    return data[HEADER_SIZE:HEADER_SIZE + header.text_size]


def build(code, arg_count=0, vlen_min=0, flags=FLAG_EXT_V,
          version=VERSION_V01):
    """Wrap a raw instruction stream in a header, returning bytes."""
    check_fields(version, flags, vlen_min, len(code), arg_count, 0)
    header = Header(version=version, flags=flags, vlen_min=vlen_min,
                    text_size=len(code), arg_count=arg_count)
    return header.pack() + bytes(code)
