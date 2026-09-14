#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wrap a raw RV64GV instruction stream in a CnuasIR object header.

Documented in docs/CnuasIR.md section 6.1. The usual pipeline is:

    clang --target=riscv64 -march=rv64gv -mabi=lp64d -nostdlib \\
          -ffreestanding -c saxpy.c -o saxpy.o
    riscv64-unknown-elf-objcopy -O binary -j .text saxpy.o saxpy.bin
    cnuasir-pack.py --args 4 saxpy.bin saxpy.cnuasir

Note the architecture string. Compressed instructions are out of scope for
CnuasIR v0.1, so rv64gcv produces objects the validator refuses; use rv64gv,
or add .option norvc to a hand written source.

Packing validates the subset by default, because a packer that emits an
object the interpreter will refuse is not doing the caller a favour by
staying quiet about it. Pass --no-validate to build a deliberately bad
object, which the format tests need.
"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# In the source tree the package sits beside this script. Once installed the
# script is in <prefix>/bin and the package in <prefix>/lib/cnuas, so both
# places are searched and the source tree wins when it is present.
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "lib", "cnuas"))
sys.path.insert(0, _HERE)

from cnuasir import isa, objfmt  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="cnuasir-pack",
        description="Wrap a raw instruction stream in a CnuasIR header.")
    p.add_argument("input", help="raw little endian RV64GV text section")
    p.add_argument("output", help="CnuasIR object to write")
    p.add_argument("--args", type=int, default=0, dest="arg_count",
                   metavar="N",
                   help="number of u64 arguments the kernel expects "
                        "(default 0, maximum %d)" % objfmt.MAX_ARGS)
    p.add_argument("--vlen-min", type=int, default=0, metavar="BITS",
                   help="minimum VLEN in bits, a power of two; "
                        "0 means any (default)")
    p.add_argument("--no-ext-f", action="store_true",
                   help="do not set the F extension flag")
    p.add_argument("--no-ext-m", action="store_true",
                   help="do not set the M extension flag")
    p.add_argument("--no-validate", action="store_true",
                   help="skip the instruction subset check")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="print nothing on success")
    return p.parse_args(argv)


def required_flags(code):
    """Work out the extension flags a stream actually needs.

    Derived from the code rather than taken on trust, so the header cannot
    claim less than the program uses. V is always set in v0.1.
    """
    flags = objfmt.FLAG_EXT_V
    for _, _, insn in isa.disassemble(code):
        if insn is None:
            continue
        if insn.mnemonic in ("mul", "mulh", "div"):
            flags |= objfmt.FLAG_EXT_M
        if insn.mnemonic.startswith("f") or insn.mnemonic in ("flw", "fsw"):
            flags |= objfmt.FLAG_EXT_F
    return flags


def main(argv=None):
    args = parse_args(argv)

    try:
        with open(args.input, "rb") as fh:
            code = fh.read()
    except OSError as exc:
        print("cnuasir-pack: %s" % exc, file=sys.stderr)
        return 1

    if len(code) % 4:
        print("cnuasir-pack: %s is %d bytes, not a multiple of 4; is it a raw "
              "text section rather than an ELF file?"
              % (args.input, len(code)), file=sys.stderr)
        return 1

    flags = required_flags(code)
    if args.no_ext_f:
        flags &= ~objfmt.FLAG_EXT_F
    if args.no_ext_m:
        flags &= ~objfmt.FLAG_EXT_M

    if not args.no_validate:
        bad = [(off, word) for off, word, insn in isa.disassemble(code)
               if insn is None]
        if bad:
            print("cnuasir-pack: %d instruction(s) outside the CnuasIR v0.1 "
                  "subset:" % len(bad), file=sys.stderr)
            for off, word in bad[:10]:
                print("  0x%04x: %08x" % (off, word), file=sys.stderr)
            if len(bad) > 10:
                print("  ... and %d more" % (len(bad) - 10), file=sys.stderr)
            print("run cnuasir-validate.py for detail, or pass --no-validate "
                  "to pack anyway", file=sys.stderr)
            return 1

    try:
        blob = objfmt.build(code, arg_count=args.arg_count,
                            vlen_min=args.vlen_min, flags=flags)
    except objfmt.CnuasIRError as exc:
        print("cnuasir-pack: %s" % exc, file=sys.stderr)
        return 1

    try:
        with open(args.output, "wb") as fh:
            fh.write(blob)
    except OSError as exc:
        print("cnuasir-pack: %s" % exc, file=sys.stderr)
        return 1

    if not args.quiet:
        header = objfmt.parse(blob)
        print("%s: %d bytes, %d instruction(s), args %d, ext %s"
              % (args.output, len(blob), header.text_size // 4,
                 header.arg_count, "+".join(header.flag_names())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
