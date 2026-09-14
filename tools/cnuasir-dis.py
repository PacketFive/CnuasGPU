#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Disassemble a CnuasIR object, header included.

Documented in docs/CnuasIR.md section 6.2. The decoder is the same table the
validator uses, so anything printed as an instruction is by construction in
the v0.1 subset and anything outside it is printed as a bare word marked
.insn, in the style objdump uses for an encoding it does not know.

That is the useful property: a program is legal CnuasIR exactly when its
disassembly contains no .insn line.

For the wider RISC-V picture, or to check this tool, use
riscv64-unknown-elf-objdump -d -M no-aliases, which understands all of RVV
rather than the subset. The output format here is deliberately close enough
to diff against it.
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
        prog="cnuasir-dis",
        description="Disassemble a CnuasIR object.")
    p.add_argument("object", help="CnuasIR object file")
    p.add_argument("--raw", action="store_true",
                   help="treat the input as a bare instruction stream with "
                        "no CnuasIR header")
    p.add_argument("--no-header", action="store_true",
                   help="do not print the decoded header")
    p.add_argument("--no-bytes", action="store_true",
                   help="omit the raw instruction word column")
    return p.parse_args(argv)


def print_header(header, path, size):
    print("%s: CnuasIR object, %d bytes" % (path, size))
    print("  magic      0x%08x  CNIR" % header.magic)
    print("  version    0x%04x      v0.%d" % (header.version, header.version))
    print("  flags      0x%04x      %s"
          % (header.flags, "+".join(header.flag_names()) or "none"))
    print("  vlen_min   %-10s  %s"
          % (header.vlen_min, "any" if header.vlen_min == 0 else "bits"))
    print("  text_size  %-10s  %d instruction(s)"
          % (header.text_size, header.text_size // 4))
    print("  arg_count  %s" % header.arg_count)
    print()


def main(argv=None):
    args = parse_args(argv)

    try:
        with open(args.object, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        print("cnuasir-dis: %s" % exc, file=sys.stderr)
        return 2

    if args.raw:
        code = data
        if len(code) % 4:
            print("cnuasir-dis: %d bytes is not a multiple of 4"
                  % len(code), file=sys.stderr)
            return 2
    else:
        try:
            header = objfmt.parse(data)
        except objfmt.CnuasIRError as exc:
            print("cnuasir-dis: %s: %s" % (args.object, exc), file=sys.stderr)
            return 2
        if not args.no_header:
            print_header(header, args.object, len(data))
        code = objfmt.text(data)

    unknown = 0
    for off, word, insn in isa.disassemble(code):
        text = str(insn) if insn is not None else ".insn\t4, 0x%08x" % word
        if insn is None:
            unknown += 1
        if args.no_bytes:
            print("%6x:\t%s" % (off, text))
        else:
            print("%6x:\t%08x\t%s" % (off, word, text))

    if unknown:
        print("\n%d instruction(s) outside the CnuasIR v0.1 subset"
              % unknown, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
