#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reject any CnuasIR object that uses an instruction outside the v0.1 subset.

Documented in docs/CnuasIR.md section 6.3. Two things are checked: the
object header, against the same rules the C reference parser applies, and
every instruction word, against the subset table in section 2.

The point of the second check is that the interpreter's decoder is allowed
to be incomplete. It handles the subset and returns cnuasErrorNotSupported
for everything else, so an object that reaches it should already be known to
contain nothing else. Running this at build time turns a runtime failure
into a build failure.

Exit status is 0 when the object conforms, 1 when it does not, and 2 when
the object could not be read at all.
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
        prog="cnuasir-validate",
        description="Check a CnuasIR object against the v0.1 subset.")
    p.add_argument("objects", nargs="+", metavar="OBJECT",
                   help="CnuasIR object files to check")
    p.add_argument("--raw", action="store_true",
                   help="treat the input as a bare instruction stream with "
                        "no CnuasIR header")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="report only failures")
    p.add_argument("--max-report", type=int, default=20, metavar="N",
                   help="stop listing offending instructions after N "
                        "(default 20)")
    return p.parse_args(argv)


def validate_code(code, max_report):
    """Return a list of (offset, word) outside the subset."""
    return [(off, word) for off, word, insn in isa.disassemble(code)
            if insn is None]


def validate_one(path, raw, quiet, max_report):
    """Validate one file. Returns 0 ok, 1 nonconforming, 2 unreadable."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        print("cnuasir-validate: %s" % exc, file=sys.stderr)
        return 2

    if raw:
        code = data
        header = None
        if len(code) % 4:
            print("%s: FAIL, %d bytes is not a multiple of 4"
                  % (path, len(code)))
            return 1
    else:
        try:
            header = objfmt.parse(data)
        except objfmt.CnuasIRError as exc:
            print("%s: FAIL, bad header: %s" % (path, exc))
            return 1
        code = objfmt.text(data)

    bad = validate_code(code, max_report)
    total = len(code) // 4

    if bad:
        print("%s: FAIL, %d of %d instruction(s) outside the v0.1 subset"
              % (path, len(bad), total))
        for off, word in bad[:max_report]:
            print("  0x%04x: %08x  not in the CnuasIR v0.1 subset"
                  % (off, word))
        if len(bad) > max_report:
            print("  ... and %d more" % (len(bad) - max_report))
        return 1

    if header is not None and header.arg_count > objfmt.MAX_ARGS:
        # Unreachable through objfmt.parse, kept so the message exists if
        # the cap is ever raised in one place and not the other.
        print("%s: FAIL, arg_count %d over the cap"
              % (path, header.arg_count))
        return 1

    if not quiet:
        if header is not None:
            print("%s: ok, %d instruction(s), args %d, ext %s"
                  % (path, total, header.arg_count,
                     "+".join(header.flag_names())))
        else:
            print("%s: ok, %d instruction(s)" % (path, total))
    return 0


def main(argv=None):
    args = parse_args(argv)
    worst = 0
    for path in args.objects:
        rc = validate_one(path, args.raw, args.quiet, args.max_report)
        worst = max(worst, rc)
    return worst


if __name__ == "__main__":
    sys.exit(main())
