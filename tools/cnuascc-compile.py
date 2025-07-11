#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile a CnuasCC device source file.

The script is named cnuascc-compile.py so that it does not shadow the
cnuascc package that sits beside it; it installs as cnuascc, which is the
name the language and the datasheet use.

The language is documented in docs/CnuasCC_Language.md. The driver lexes,
parses, type checks and generates code, writing a CnuasIR object that the
runtime can load.

Exit status is 0 when the source is accepted, 1 when it is rejected, and
2 when the file could not be read or the object could not be written. The
three are kept apart so that a build script can tell a compile error from
a missing file.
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

from cnuascc import dump as dumper                      # noqa: E402
from cnuascc.codegen import generate                    # noqa: E402
from cnuascc.errors import Diagnostic                   # noqa: E402
from cnuascc.parser import parse                        # noqa: E402
from cnuascc.sema import check                          # noqa: E402
from cnuasir import objfmt                              # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="cnuascc",
        description="Compile a CnuasCC device source file to CnuasIR.")
    p.add_argument("source", help="device source file")
    p.add_argument("-o", "--output", help="object to write; defaults to "
                                          "the source name with .cnuasir")
    p.add_argument("--fsyntax-only", action="store_true",
                   help="check the source and produce nothing")
    p.add_argument("--dump-ast", action="store_true",
                   help="print the checked syntax tree, with the type of "
                        "every expression and every inserted conversion")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    try:
        with open(args.source, "r") as fh:
            src = fh.read()
    except OSError as e:
        sys.stderr.write("cnuascc: cannot read %s: %s\n"
                         % (args.source, e.strerror))
        return 2

    try:
        unit = check(parse(src))
        objects = None
        if not (args.dump_ast or args.fsyntax_only):
            objects = generate(unit)
    except Diagnostic as d:
        sys.stderr.write("%s:%s\n" % (args.source, d))
        return 1

    if args.dump_ast:
        sys.stdout.write(dumper.dump(unit))
        return 0

    if args.fsyntax_only:
        sys.stdout.write("ok: %s, %d kernel(s)\n"
                         % (args.source, len(unit.kernels)))
        return 0

    # The object format holds one kernel, because the runtime loads a
    # module and launches by argument count rather than by name. A source
    # with several kernels would therefore need several objects, and
    # silently writing only the first would be worse than refusing.
    if len(unit.kernels) != 1:
        sys.stderr.write(
            "cnuascc: %s defines %d kernels, but a CnuasIR object holds "
            "exactly one\n  note: put each kernel in its own source file\n"
            % (args.source, len(unit.kernels)))
        return 1

    kernel = unit.kernels[0]
    out = args.output or (os.path.splitext(args.source)[0] + ".cnuasir")
    blob = objfmt.build(objects[kernel.name],
                        arg_count=len(kernel.params))

    try:
        with open(out, "wb") as fh:
            fh.write(blob)
    except OSError as e:
        sys.stderr.write("cnuascc: cannot write %s: %s\n" % (out, e.strerror))
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
