#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests for the CnuasCC front end (roadmap milestone 8.3b).

Five groups.

1. The lexer, on the pieces of the grammar where a hand written scanner
   usually goes wrong: the two comment forms, the longest punctuation
   match, and the boundary between an integer and a float literal.

2. The parser, checked by the shape of the tree it produces rather than by
   whether it merely accepted the input. Precedence and associativity are
   the part a recursive descent parser gets silently wrong.

3. The checker on programs that must be accepted, including the exact
   conversions it is supposed to insert. A checker that inserted no
   conversions at all would pass an accept-only test.

4. The checker on programs that must be rejected, each with the fragment
   of the message that makes the rejection useful. This is the larger half
   on purpose: a compiler front end is mostly a machine for saying no, and
   the message is the feature.

5. The driver, over a real file, for its exit status and the object it
   writes.

6. Code generation, in three layers. Every word it emits must decode
   inside the v0.1 subset, or the interpreter would refuse the program.
   The lowerings it cannot express must be refused with a diagnostic
   rather than emitted wrongly. And the code must compute the right
   answer, which is checked by running it on the interpreter through
   ctypes and comparing against the same arithmetic done in Python, so a
   plausible looking instruction stream that is subtly wrong still
   fails.

Exit status is 0 on success, 1 on failure. There is no test framework
dependency, because nothing else in this repository has one.
"""

import ctypes
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, TOOLS)

from cnuascc import nodes as N                          # noqa: E402
from cnuascc.codegen import generate                    # noqa: E402
from cnuascc.dump import dump                           # noqa: E402
from cnuascc.errors import Diagnostic                   # noqa: E402
from cnuascc.lexer import tokenize                      # noqa: E402
from cnuascc.parser import parse                        # noqa: E402
from cnuascc.sema import check as sema_check            # noqa: E402
from cnuasir import isa, objfmt                         # noqa: E402

DRIVER = os.path.join(TOOLS, "cnuascc-compile.py")

failures = []
checks = 0


def check(cond, what):
    global checks
    checks += 1
    if cond:
        print("  ok   %s" % what)
    else:
        print("  FAIL %s" % what)
        failures.append(what)


def check_eq(got, want, what):
    check(got == want, "%s (got %r, want %r)" % (what, got, want)
          if got != want else what)


def accepts(src, what):
    try:
        sema_check(parse(src))
        check(True, what)
    except Diagnostic as d:
        check(False, "%s (rejected: %s)" % (what, str(d).splitlines()[0]))


def rejects(src, fragment, what):
    """Assert that src is rejected with a message mentioning fragment.

    The fragment is checked because an error that fires for the wrong
    reason is as bad as one that does not fire, and both look identical
    from a test that only counts exceptions.
    """
    global checks
    checks += 1
    try:
        sema_check(parse(src))
    except Diagnostic as d:
        text = str(d)
        if fragment in text:
            print("  ok   %s" % what)
            return
        print("  FAIL %s (wrong message: %s)" % (what, text.splitlines()[0]))
        failures.append(what)
        return
    print("  FAIL %s (accepted)" % what)
    failures.append(what)


# -- 1. lexer -------------------------------------------------------------

def test_lexer():
    print("lexer")

    kinds = [(t.kind, t.text) for t in tokenize("kernel void k(int *a)")]
    check_eq(kinds[0], ("kw", "kernel"), "kernel is a keyword")
    check_eq(kinds[2], ("ident", "k"), "a name is an identifier")

    src = "a /* comment\nspanning lines */ b // to end of line\nc"
    names = [t.text for t in tokenize(src) if t.kind == "ident"]
    check_eq(names, ["a", "b", "c"], "both comment forms are skipped")

    line = [t.line for t in tokenize(src) if t.text == "c"][0]
    check_eq(line, 3, "a block comment still advances the line number")

    # Longest match. If the table were scanned in the wrong order, <<= would
    # come out as < followed by <=, and the parser would accept nonsense.
    for text, want in [("<<=", "<<="), ("<<", "<<"), ("<=", "<="),
                       ("<", "<"), ("==", "=="), ("=", "="), ("!=", "!="),
                       (">>=", ">>="), ("&&", "&&"), ("&", "&")]:
        got = tokenize(text)[0].text
        check_eq(got, want, "%r lexes whole" % text)

    check_eq(tokenize("1")[0].value, 1, "decimal integer")
    check_eq(tokenize("0x10")[0].value, 16, "hex integer")
    check_eq(tokenize("1.5")[0].kind, "float", "1.5 is a float")
    check_eq(tokenize("1.5f")[0].value, 1.5, "the f suffix is accepted")
    check_eq(tokenize("1e3")[0].kind, "float", "an exponent makes a float")
    check_eq(tokenize("10")[0].kind, "int", "10 stays an integer")

    toks = tokenize("")
    check_eq(toks[-1].kind, "eof", "the stream ends with eof")

    for bad, why in [("@", "stray character"), ("'a'", "character literal"),
                     ('"s"', "string literal")]:
        try:
            tokenize(bad)
            check(False, "%s is rejected" % why)
        except Diagnostic:
            check(True, "%s is rejected" % why)


# -- 2. parser ------------------------------------------------------------

def one_kernel(src):
    return parse(src).kernels[0]


def first_expr(body_src):
    k = one_kernel("kernel void k(int *a, int n) { %s }" % body_src)
    return k.body.stmts[0].expr


def test_parser():
    print("\nparser")

    k = one_kernel("kernel void k(float *y, int n) { }")
    check_eq(k.name, "k", "kernel name")
    check_eq([p.name for p in k.params], ["y", "n"], "parameter names")
    check_eq(str(k.params[0].type), "float *", "a pointer parameter")

    # Precedence. Each of these would parse without error under the wrong
    # table, so the shape is what is asserted.
    e = first_expr("n + n * n;")
    check(isinstance(e, N.Binary) and e.op == "+"
          and isinstance(e.rhs, N.Binary) and e.rhs.op == "*",
          "* binds tighter than +")

    e = first_expr("n * n + n;")
    check(e.op == "+" and isinstance(e.lhs, N.Binary) and e.lhs.op == "*",
          "* binds tighter than + on the left")

    e = first_expr("n - n - n;")
    check(e.op == "-" and isinstance(e.lhs, N.Binary) and e.lhs.op == "-",
          "- is left associative")

    e = first_expr("n < n == n;")
    check(e.op == "==" and isinstance(e.lhs, N.Binary) and e.lhs.op == "<",
          "< binds tighter than ==")

    e = first_expr("n & n | n;")
    check(e.op == "|" and isinstance(e.lhs, N.Binary) and e.lhs.op == "&",
          "& binds tighter than |")

    e = first_expr("n || n && n;")
    check(e.op == "||" and isinstance(e.rhs, N.Binary) and e.rhs.op == "&&",
          "&& binds tighter than ||")

    e = first_expr("(n + n) * n;")
    check(e.op == "*" and isinstance(e.lhs, N.Binary) and e.lhs.op == "+",
          "parentheses override precedence")

    e = first_expr("a[0] = a[1] = n;")
    check(isinstance(e, N.Assign) and isinstance(e.value, N.Assign),
          "assignment is right associative")

    e = first_expr("-n * n;")
    check(e.op == "*" and isinstance(e.lhs, N.Unary),
          "unary minus binds tighter than *")

    # Compound assignment is sugar, and the tree must show it expanded so
    # that nothing downstream has to know the forms exist.
    e = first_expr("a[0] += n;")
    check(isinstance(e, N.Assign) and isinstance(e.value, N.Binary)
          and e.value.op == "+", "+= expands to an assignment of a sum")

    e = first_expr("a[0] ^= n;")
    check(isinstance(e.value, N.Binary) and e.value.op == "^",
          "^= expands to xor, not to and")

    k = one_kernel("kernel void k(int *a) { if (1) a[0] = 1; else a[0] = 2; }")
    check(isinstance(k.body.stmts[0], N.If)
          and k.body.stmts[0].otherwise is not None, "if with else")

    src = "kernel void k(int *a) { if (1) if (0) a[0] = 1; else a[0] = 2; }"
    outer = one_kernel(src).body.stmts[0]
    check(outer.otherwise is None
          and isinstance(outer.then, N.If)
          and outer.then.otherwise is not None,
          "a dangling else binds to the nearest if")

    k = one_kernel("kernel void k(int *a) { for (int i = 0; i < 4; i += 1) "
                   "a[i] = i; }")
    f = k.body.stmts[0]
    check(isinstance(f, N.For) and isinstance(f.init, N.VarDecl),
          "for with a declaration in the initialiser")

    f = one_kernel("kernel void k(int *a) { for (;;) break; }").body.stmts[0]
    check(f.init is None and f.cond is None and f.step is None,
          "for with all three parts empty")

    k = one_kernel("kernel void k(int *a) { } kernel void j(int *b) { }")
    check_eq(k.name, "k", "two kernels in one unit")

    for bad, why in [("kernel void k(int *a) { a[0] = 1 }", "missing semicolon"),
                     ("kernel void k(int *a) { a[0] = ; }", "missing operand"),
                     ("kernel void k(int *a) { ", "unclosed brace"),
                     ("kernel int k(int *a) { }", "non void kernel"),
                     ("void k(int *a) { }", "missing kernel keyword"),
                     ("kernel void k(int *a) { a[0] = f(1); }", "a call"),
                     ("kernel void k(int *a) { a[0]++; }", "increment"),
                     ("kernel void k(int *a) { int x = *a; }", "dereference"),
                     ("kernel void k(int *a) { a[0] = (1; }", "unclosed paren")]:
        try:
            parse(bad)
            check(False, "%s is a syntax error" % why)
        except Diagnostic:
            check(True, "%s is a syntax error" % why)


# -- 3. programs that must be accepted ------------------------------------

def test_accepts():
    print("\naccepted programs")

    accepts("kernel void k(int *a, float *b, int n) { }",
            "the three allowed parameter types")
    accepts("kernel void saxpy(float *y, float *x, float *alpha, int n) {"
            "  for (int i = 0; i < n; i = i + 1)"
            "    y[i] = alpha[0] * x[i] + y[i]; }", "saxpy")
    accepts("kernel void k(int *a, int n) { int s = 0;"
            " for (int i = 0; i < n; i += 1) { if (a[i] < 0) continue;"
            " if (a[i] > 100) break; s += a[i]; } a[0] = s; }",
            "break and continue inside a loop")
    accepts("kernel void k(int *a) { { int i; } { int i; } }",
            "the same name in two sibling scopes")
    accepts("kernel void k(int *a) { int i; { int i; } }",
            "an inner scope shadows an outer one")
    accepts("kernel void k(int *a) { return; }", "a bare return")
    accepts("kernel void k(int *a) { while (a[0]) a[0] -= 1; }",
            "while with a compound assignment")
    accepts("kernel void k(int *a) { for (int i = 0; i < 4; i += 1) { }"
            " for (int i = 0; i < 4; i += 1) { } }",
            "two loops may each declare i")
    accepts("kernel void k(int *a) { a[0] = 0x7fffffffffffffff; }",
            "a literal at the top of the signed range")
    accepts("kernel void a(int *p) { } kernel void b(int *p) { }",
            "two kernels with distinct names")
    accepts("kernel void k(%s) { }" % ", ".join("int a%d" % i
                                                for i in range(64)),
            "exactly 64 arguments")


# -- 4. the conversions the checker inserts -------------------------------

def checked(src):
    return sema_check(parse(src))


def test_conversions():
    print("\ninserted conversions")

    u = checked("kernel void k(float *f, int n) { f[0] = n; }")
    value = u.kernels[0].body.stmts[0].expr.value
    check(isinstance(value, N.Cast) and value.type == N.FLOAT,
          "int to float on assignment is made explicit")

    u = checked("kernel void k(int *a, float *f) { a[0] = f[0]; }")
    value = u.kernels[0].body.stmts[0].expr.value
    check(isinstance(value, N.Cast) and value.type == N.INT,
          "float to int on assignment is made explicit")

    u = checked("kernel void k(float *f, int n) { f[0] = f[1] + n; }")
    add = u.kernels[0].body.stmts[0].expr.value
    check(isinstance(add.rhs, N.Cast) and add.type == N.FLOAT,
          "mixed arithmetic converts the int operand")

    u = checked("kernel void k(int *a, int n) { a[0] = n + 1; }")
    add = u.kernels[0].body.stmts[0].expr.value
    check(not isinstance(add.lhs, N.Cast)
          and not isinstance(add.rhs, N.Cast),
          "int arithmetic gets no conversion at all")

    u = checked("kernel void k(int *a, float *f) { a[0] = f[0] < 1; }")
    cmp_ = u.kernels[0].body.stmts[0].expr.value
    check(cmp_.type == N.INT and isinstance(cmp_.rhs, N.Cast)
          and cmp_.rhs.type == N.FLOAT,
          "a mixed comparison converts to float and yields int")

    u = checked("kernel void k(int *a, int n) { a[n] = n; }")
    idx = u.kernels[0].body.stmts[0].expr.target
    check(idx.type == N.INT and idx.base.type.kind == "ptr",
          "indexing an int * yields int")

    u = checked("kernel void k(int *a, int n) { a[0] = n; }")
    sym = u.kernels[0].params[1].sym
    check(sym.kind == "param" and sym.index == 1,
          "a parameter keeps its argument position")

    u = checked("kernel void k(int *a) { int i; { int j; } }")
    names = [s.name for s in u.kernels[0].locals]
    check_eq(names, ["i", "j"], "every local is recorded for the kernel")

    u = checked("kernel void k(int *a, int n) { a[0] = n; }")
    body = u.kernels[0].body.stmts[0].expr
    check(body.target.base.sym is u.kernels[0].params[0].sym,
          "a name resolves to the declaration it refers to")


# -- 5. programs that must be rejected ------------------------------------

def test_rejects():
    print("\nrejected programs")

    rejects("kernel void k(float a) { }", "may not take a float argument",
            "a scalar float parameter")
    rejects("kernel void k(float a) { }", "float *",
            "the float parameter message says what to do instead")
    rejects("kernel void k(%s) { }" % ", ".join("int a%d" % i
                                                for i in range(65)),
            "at most 64", "65 arguments")

    rejects("kernel void k(int *a) { a[0] = z; }", "not declared",
            "an undeclared name")
    rejects("kernel void k(int *a) { int i; int i; }", "already declared",
            "a redeclared name in one scope")
    rejects("kernel void k(int *a, int a) { }", "already declared",
            "two parameters with one name")
    rejects("kernel void k(int *a) { } kernel void k(int *b) { }",
            "defined twice", "two kernels with one name")
    rejects("kernel void k(int *a) { { int i; } i = 1; }", "not declared",
            "a name that has left scope")

    rejects("kernel void k(int *a) { 1 = 2; }", "not assignable",
            "assignment to a literal")
    rejects("kernel void k(int *a, int n) { n + 1 = 2; }", "not assignable",
            "assignment to an expression")
    rejects("kernel void k(int *a, int *b) { a = b; }",
            "pointer may not be assigned", "assignment to a pointer")

    rejects("kernel void k(int n) { n[0] = 1; }", "cannot index",
            "indexing an int")
    rejects("kernel void k(int *a, float *f) { a[f[0]] = 1; }",
            "index has type float", "a float index")

    rejects("kernel void k(int *a, float *f) { a[0] = f[0] % 2; }",
            "integer operands", "remainder on a float")
    rejects("kernel void k(int *a, float *f) { a[0] = f[0] & 1; }",
            "integer operands", "bitwise and on a float")
    rejects("kernel void k(int *a, float *f) { a[0] = f[0] << 1; }",
            "integer operands", "shift of a float")
    rejects("kernel void k(int *a, float *f) { a[0] = ~f[0]; }",
            "needs an int", "complement of a float")

    rejects("kernel void k(int *a) { a[0] = a + 1; }",
            "pointer arithmetic is not in the subset", "pointer arithmetic")
    rejects("kernel void k(int *a, int *b) { if (a == b) { } }",
            "cannot be compared", "pointer comparison")
    rejects("kernel void k(int *a) { a[0] = -a; }", "cannot negate",
            "negating a pointer")
    rejects("kernel void k(int *a) { if (a) { } }",
            "always be true", "a pointer as a condition")
    rejects("kernel void k(int *a) { while (a) { } }",
            "cannot be used as the condition", "a pointer as a while test")
    rejects("kernel void k(int *a) { int *p; }",
            "pointer local", "a pointer local")

    rejects("kernel void k(int *a) { return 1; }", "returns void",
            "returning a value")
    rejects("kernel void k(int *a) { break; }", "outside a loop",
            "break outside a loop")
    rejects("kernel void k(int *a) { continue; }", "outside a loop",
            "continue outside a loop")
    rejects("kernel void k(int *a) { if (1) break; }", "outside a loop",
            "break inside an if but outside a loop")

    # The loop bookkeeping is a counter, so the case that catches a decrement
    # in the wrong place is a statement after a loop rather than inside one.
    rejects("kernel void k(int *a) { while (1) { break; } continue; }",
            "outside a loop", "continue after a loop has closed")


# -- 6. the driver --------------------------------------------------------

def run_driver(args):
    p = subprocess.run([sys.executable, DRIVER] + args,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p.returncode, p.stdout.decode(), p.stderr.decode()


def test_driver():
    print("\ndriver")

    good = (
        "kernel void saxpy(float *y, float *x, float *alpha, int n) {\n"
        "    for (int i = 0; i < n; i += 1)\n"
        "        y[i] = alpha[0] * x[i] + y[i];\n"
        "    y[n] = n;\n"
        "}\n")

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "saxpy.cc")
        with open(src, "w") as fh:
            fh.write(good)

        rc, out, err = run_driver(["--fsyntax-only", src])
        check(rc == 0, "a good source checks clean (rc %d, %s)" % (rc, err))
        check("1 kernel" in out, "the driver reports the kernel count")

        rc, out, err = run_driver(["--dump-ast", src])
        check(rc == 0, "--dump-ast succeeds")
        check("kernel void saxpy(float *y" in out,
              "the dump renders a pointer parameter as source would")
        check("cast to float" in out,
              "the dump shows an inserted conversion")

        bad = os.path.join(d, "bad.cc")
        with open(bad, "w") as fh:
            fh.write("kernel void k(float a) { }\n")
        rc, out, err = run_driver(["--fsyntax-only", bad])
        check(rc == 1, "a rejected source exits 1")
        check("bad.cc:1:" in err,
              "the diagnostic names the file, line and column")
        check("float *" in err, "the note reaches the terminal")

        rc, out, err = run_driver(["--fsyntax-only",
                                   os.path.join(d, "absent.cc")])
        check(rc == 2, "a missing file exits 2, not 1")

        # Code generation exists now, so the driver must write a loadable
        # object and exit 0. The header is checked here rather than the
        # instructions, which test_codegen covers.
        obj = os.path.join(d, "o.cnuasir")
        rc, out, err = run_driver([src, "-o", obj])
        check(rc == 0, "compiling to an object succeeds (rc %d, %s)"
              % (rc, err))
        check(os.path.exists(obj), "the object file is written")

        header = objfmt.parse(open(obj, "rb").read())
        check(header.arg_count == 4,
              "the header records the kernel's argument count")
        check(header.text_size > 0 and header.text_size % 4 == 0,
              "the text is a whole number of instructions")

        # A default output name means a build rule need not spell it out.
        rc, out, err = run_driver([src])
        check(rc == 0, "the output name defaults from the source name")
        check(os.path.exists(os.path.join(d, "saxpy.cnuasir")),
              "the default object sits beside the source")


def test_dump_is_stable():
    print("\ndump")
    src = "kernel void k(int *a, int n) { a[0] = n + 1; }"
    check_eq(dump(checked(src)), dump(checked(src)),
             "the dump is deterministic")


# --------------------------------------------------------------------------
# Group 6: code generation
# --------------------------------------------------------------------------

def compiled(src, name="k"):
    """Compile a source to the raw instruction stream of one kernel."""
    return generate(sema_check(parse(src)))[name]


def words(code):
    return [struct.unpack("<I", code[i:i + 4])[0]
            for i in range(0, len(code), 4)]


LOOP = ("kernel void k(float *out, float *a, float *b, int n)\n"
        "{\n"
        "    for (int i = 0; i < n; i = i + 1) {\n"
        "        %s\n"
        "    }\n"
        "}\n")


def test_codegen_subset():
    print("\ncode generation, subset")

    # Anything the decoder returns None for would be refused by the
    # interpreter, so this is the cheapest test that catches an
    # instruction that is real RISC-V but outside CnuasIR v0.1.
    sources = [
        LOOP % "out[i] = a[i] * 2.0f + b[i];",
        LOOP % "out[i] = (a[i] - b[i]) / (a[i] * a[i] + 1.0f);",
        LOOP % ("if (i > 2 && i < 7) { out[i] = a[i]; }"
                " else { out[i] = 0.0f; }"),
        LOOP % "out[i] = i * 3 - 1;",
        LOOP % ("int j = 0; float s = 0.0f;"
                " while (j < i) { s = s + b[j]; j = j + 1; } out[i] = s;"),
        LOOP % "out[i] = 0.1f;",
        LOOP % "out[i] = -0.0f;",
    ]
    bad = 0
    for src in sources:
        for w in words(compiled(src)):
            if isa.decode(w) is None:
                bad += 1
    check(bad == 0,
          "every emitted word decodes inside the v0.1 subset (%d bad)" % bad)

    # The stream must end in a return, or the interpreter would run off
    # the end of the text.
    code = compiled(LOOP % "out[i] = a[i];")
    check(isa.decode(words(code)[-1]).mnemonic == "jalr",
          "the kernel ends with a return")


def test_codegen_refusals():
    print("\ncode generation, refusals")

    def refused(src, fragment, what):
        try:
            compiled(src)
        except Diagnostic as d:
            check(fragment in str(d), what + " (message: %s)" % d)
            return
        check(False, what + " (nothing was raised)")

    # An int is 64 bits, so an int * needs ld and sd, which the subset
    # does not have. Emitting the 32 bit access would truncate silently,
    # which is the failure this refusal exists to prevent.
    refused(("kernel void k(int *out, int *a, int n)\n"
             "{ for (int i = 0; i < n; i = i + 1) { out[i] = a[i]; } }\n"),
            "int * cannot be subscripted",
            "an int * subscript is refused rather than truncated")

    # No stack means no spill, so running out of registers has to be a
    # diagnostic and not silent corruption of an argument.
    decls = "".join("    float v%d = a[%d];\n" % (i, i) for i in range(40))
    uses = " + ".join("v%d" % i for i in range(40))
    refused("kernel void k(float *out, float *a, int n)\n{\n%s"
            "    out[0] = %s;\n}\n" % (decls, uses),
            "more floating point registers",
            "running out of registers is a diagnostic, not bad code")


def _interpreter():
    """Return the interpreter entry points, or None when unavailable."""
    lib = os.path.join(os.path.dirname(TOOLS), "lib", "compute",
                       "libcnuasrt-cnuasir.so")
    if not os.path.exists(lib):
        return None
    try:
        return ctypes.CDLL(lib)
    except OSError:
        return None


def test_codegen_executes():
    print("\ncode generation, execution")

    so = _interpreter()
    if so is None or not hasattr(so, "cnuasir_cpu_init"):
        print("  skip  the interpreter shared object exports no entry "
              "points, so execution was not checked")
        return

    n = 16
    a = (ctypes.c_float * n)(*[i * 0.5 - 3.0 for i in range(n)])
    b = (ctypes.c_float * n)(*[(i % 5) + 1.0 for i in range(n)])
    out = (ctypes.c_float * n)()

    cases = [
        ("scale and add", "out[i] = 2.0f * a[i] + b[i];",
         lambda i: f32(f32(2.0 * a[i]) + b[i])),
        ("divide", "out[i] = a[i] / b[i];",
         lambda i: f32(a[i] / b[i])),
        ("branch", "if (a[i] < 0.0f) { out[i] = -a[i]; }"
                   " else { out[i] = a[i]; }",
         lambda i: abs(a[i])),
        ("short circuit", "if (i > 3 && i < 9) { out[i] = b[i]; }"
                          " else { out[i] = 0.0f; }",
         lambda i: b[i] if 3 < i < 9 else 0.0),
        ("integer arithmetic", "out[i] = i * 3 - 1;",
         lambda i: float(i * 3 - 1)),
        ("awkward literal", "out[i] = 0.1f * a[i];",
         lambda i: f32(f32(0.1) * a[i])),
    ]

    for name, body, want in cases:
        code = compiled(LOOP % body)
        for i in range(n):
            out[i] = 0.0
        status = _run(so, code, [ctypes.addressof(out), ctypes.addressof(a),
                                 ctypes.addressof(b), n])
        if status != 0:
            check(False, "%s: the interpreter refused the program (%d)"
                  % (name, status))
            continue
        wrong = [i for i in range(n) if out[i] != f32(want(i))]
        check(not wrong,
              "%s: %d/%d elements match the Python result"
              % (name, n - len(wrong), n))


def _run(so, code, args):
    """Run a text stream with the given argument registers seeded."""
    # The state struct is larger than anything this test needs to name,
    # so a generous opaque buffer is used and only the argument registers
    # are written, at the offsets the ABI fixes: x[0] is first.
    buf = ctypes.create_string_buffer(65536)
    text = ctypes.create_string_buffer(code, len(code))
    so.cnuasir_cpu_init(buf, text, ctypes.c_uint64(len(code)),
                        ctypes.c_uint64(0))
    regs = (ctypes.c_uint64 * 32).from_buffer(buf)
    for i, value in enumerate(args):
        regs[10 + i] = value
    so.cnuasir_run.restype = ctypes.c_int
    return so.cnuasir_run(buf)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


# --------------------------------------------------------------------------
# Group 7: vector code generation
#
# The compiler recognises a canonical elementwise ``for`` loop and lowers
# it to a stripmined RVV loop. The rest of the language remains scalar.
# This group has three shapes of check.
#
# 1. Instruction inspection. A SAXPY, a vector add and a scale must
#    contain the exact vector instructions the CnuasIR v0.1 subset lists
#    for them; a scalar-only implementation of the compiler could not
#    make ``vsetvli`` and ``vle32.v`` appear at all, so the check fails
#    it outright.
#
# 2. Execution over a range of trip counts. Zero, one, one less than
#    ``VLMAX``, exactly ``VLMAX``, one more, and two full blocks plus a
#    tail all have to match a Python reference. The interpreter's
#    ``VLMAX`` is 16, so 16 and 17 cover the boundary and 33 walks the
#    stripmine at least twice.
#
# 3. Fall back behaviour. Loops whose body is outside the vectorisable
#    subset must still compile, and their output must be scalar - the
#    tests would otherwise not catch a compiler that stopped emitting
#    scalar float code entirely.
# --------------------------------------------------------------------------

_VLMAX = 16


def _decoded_mnemonics(code):
    return [(isa.decode(w).mnemonic if isa.decode(w) is not None else None)
            for w in words(code)]


def _has(code, mnemonic):
    return mnemonic in _decoded_mnemonics(code)


def _count(code, mnemonic):
    return _decoded_mnemonics(code).count(mnemonic)


def test_codegen_vec_shape():
    print("\nvector code generation, instruction shape")

    saxpy = (
        "kernel void saxpy(float *y, float *x, float *alpha, int n)\n"
        "{\n"
        "    for (int i = 0; i < n; i = i + 1)\n"
        "        y[i] = alpha[0] * x[i] + y[i];\n"
        "}\n")
    saxpy_code = compiled(saxpy, "saxpy")

    for m in ("vsetvli", "vle32.v", "vfmacc.vf", "vse32.v"):
        check(_has(saxpy_code, m),
              "SAXPY emits %s (proof the compiler chose a vector lowering, "
              "not a scalar reimplementation of it)" % m)
    check(_has(saxpy_code, "flw") and not _has(saxpy_code, "fsw"),
          "SAXPY hoists alpha[0] with flw and stores nothing back "
          "through scalar fsw")
    check(_has(saxpy_code, "blt") and _has(saxpy_code, "bge"),
          "SAXPY has the two branches of the tail safe stripmine")
    # No scalar float multiply or add remains in the compiled SAXPY, which
    # is what would show up if the vectoriser silently gave up.
    for m in ("fmul.s", "fadd.s"):
        check(not _has(saxpy_code, m),
              "SAXPY does not use scalar %s once vectorised" % m)

    vadd = (
        "kernel void vadd(float *y, float *a, float *b, int n)\n"
        "{\n"
        "    for (int i = 0; i < n; i = i + 1)\n"
        "        y[i] = a[i] + b[i];\n"
        "}\n")
    vadd_code = compiled(vadd, "vadd")
    check(_has(vadd_code, "vfadd.vv"),
          "vector add emits vfadd.vv, not a scalar add")
    check(_count(vadd_code, "vle32.v") == 2,
          "vector add loads only the two source buffers, not the "
          "unused destination")
    check(_has(vadd_code, "vse32.v") and _count(vadd_code, "vse32.v") == 1,
          "vector add stores the result once")

    vsub = (
        "kernel void vsub(float *y, float *a, float *b, int n)\n"
        "{\n"
        "    for (int i = 0; i < n; i = i + 1)\n"
        "        y[i] = a[i] - b[i];\n"
        "}\n")
    check(_has(compiled(vsub, "vsub"), "vfsub.vv"),
          "vector subtract emits vfsub.vv")

    vscale = (
        "kernel void vscale(float *y, float *x, int n)\n"
        "{\n"
        "    for (int i = 0; i < n; i = i + 1)\n"
        "        y[i] = 2.5f * x[i];\n"
        "}\n")
    vscale_code = compiled(vscale, "vscale")
    check(_has(vscale_code, "vfmv.v.f"),
          "a float literal splat uses vfmv.v.f")
    check(_has(vscale_code, "vfmul.vv"),
          "the scaled product multiplies with vfmul.vv")

    # A refused shape must still compile: the source stays valid CnuasCC
    # and the compiler picks the scalar path rather than reject it. The
    # signature check is that no vsetvli survives.
    for source, why in [
        ("kernel void k(float *y, float *a, float *b, int n) {\n"
         "  for (int i = 0; i < n; i = i + 1) y[i] = a[i] / b[i];\n"
         "}", "division has no vfdiv.vv in the subset"),
        ("kernel void k(float *y, float *a, float *b, int n) {\n"
         "  for (int i = 0; i < n + 0; i = i + 1) y[i] = a[i] + b[i];\n"
         "}", "a trip count that is not a bare identifier or literal "
              "is not the canonical shape"),
        ("kernel void k(float *y, float *x, int n) {\n"
         "  for (int i = 0; i < n; i = i + 2) y[i] = x[i];\n"
         "}", "a stride of two is not the canonical shape"),
        ("kernel void k(float *y, float *x, int n) {\n"
         "  for (int i = 0; i < n; i = i + 1) if (i > 0) y[i] = x[i];\n"
         "}", "an if inside the loop is not vectorisable"),
        ("kernel void k(float *y, float *x, int n) {\n"
         "  for (int i = 0; i < n; i = i + 1) { float t = x[i];"
         "                                      y[i] = t; }\n"
         "}", "a local declaration inside the body is not vectorisable"),
    ]:
        code = compiled(source, "k")
        check(not _has(code, "vsetvli"),
              "%s: the loop falls back to scalar, no vsetvli emitted"
              % why)


def test_codegen_vec_executes():
    print("\nvector code generation, execution")

    so = _interpreter()
    if so is None or not hasattr(so, "cnuasir_cpu_init"):
        print("  skip  the interpreter shared object exports no entry "
              "points, so execution was not checked")
        return

    # Trip counts: zero, one, ``VLMAX - 1``, ``VLMAX``, ``VLMAX + 1``, two
    # full blocks plus a tail, and a big count that walks the stripmine
    # several times. A scalar-only interpreter would give the same
    # answers, but a compiler that got the tail wrong would fail on
    # ``VLMAX + 1`` and 33.
    trip_counts = [0, 1, _VLMAX - 1, _VLMAX, _VLMAX + 1, 33, 100]

    def _make(length, init_fn):
        length = max(length, 1)      # ctypes refuses a zero length array
        return (ctypes.c_float * length)(*[init_fn(i) for i in range(length)])

    def _run_saxpy(n):
        y = _make(n, lambda i: (i - 5) * 0.25)
        x = _make(n, lambda i: (i + 1) * 0.5)
        alpha = (ctypes.c_float * 1)(2.5)
        ref = [y[i] for i in range(max(n, 1))]
        for i in range(n):
            ref[i] = f32(f32(alpha[0] * x[i]) + y[i])
        src = ("kernel void saxpy(float *y, float *x, float *alpha, int n)\n"
               "{ for (int i = 0; i < n; i = i + 1)"
               "    y[i] = alpha[0] * x[i] + y[i]; }\n")
        code = compiled(src, "saxpy")
        st = _run(so, code, [ctypes.addressof(y), ctypes.addressof(x),
                             ctypes.addressof(alpha), n])
        if st != 0:
            check(False, "SAXPY n=%d: interpreter refused (%d)" % (n, st))
            return
        wrong = [i for i in range(max(n, 1)) if y[i] != ref[i]]
        check(not wrong,
              "SAXPY n=%d: %d/%d elements match the Python reference"
              % (n, max(n, 1) - len(wrong), max(n, 1)))

    for n in trip_counts:
        _run_saxpy(n)

    # A signed-negative n must not walk into the loop at all: the scalar
    # semantics of ``for (i = 0; i < n; ...)`` do not run when n is
    # non-positive, and the vector lowering has to match. A vector
    # implementation that treated n as an unsigned avl would take avl
    # near 2^64, split it into VLMAX-sized bites, and then wrap all the
    # buffers repeatedly - and there is no test more telling than the
    # buffers surviving intact.
    y = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
    x = (ctypes.c_float * 4)(9.0, 9.0, 9.0, 9.0)
    alpha = (ctypes.c_float * 1)(2.0)
    src = ("kernel void saxpy(float *y, float *x, float *alpha, int n)\n"
           "{ for (int i = 0; i < n; i = i + 1)"
           "    y[i] = alpha[0] * x[i] + y[i]; }\n")
    code = compiled(src, "saxpy")
    st = _run(so, code, [ctypes.addressof(y), ctypes.addressof(x),
                         ctypes.addressof(alpha),
                         ctypes.c_uint64(-5).value])  # signed -5
    check(st == 0, "SAXPY with n<0: interpreter accepts the program")
    check(list(y) == [1.0, 2.0, 3.0, 4.0],
          "SAXPY with n<0: the buffer is left untouched, matching the "
          "scalar for (i = 0; i < n; ...) semantics")

    # Vector add: no fmacc pattern, so the emit path goes through
    # vfadd.vv. Cover the tail as before.
    def _run_vadd(n):
        y = _make(n, lambda i: 0.0)
        a = _make(n, lambda i: i * 0.75)
        b = _make(n, lambda i: (i % 7) - 3.0)
        ref = [f32(a[i] + b[i]) for i in range(max(n, 1))]
        src = ("kernel void k(float *y, float *a, float *b, int n)\n"
               "{ for (int i = 0; i < n; i = i + 1) y[i] = a[i] + b[i]; }\n")
        code = compiled(src, "k")
        st = _run(so, code, [ctypes.addressof(y), ctypes.addressof(a),
                             ctypes.addressof(b), n])
        if st != 0:
            check(False, "vadd n=%d: interpreter refused (%d)" % (n, st))
            return
        wrong = [i for i in range(n) if y[i] != ref[i]]
        # Elements past n must not have been touched, since a canonical
        # scalar for stops at i == n. This catches a vector loop that
        # extends past the last full block.
        untouched = all(y[i] == 0.0 for i in range(n, max(n, 1)))
        check(not wrong and untouched,
              "vadd n=%d: %d matching elements and tail untouched"
              % (n, n - len(wrong)))

    for n in trip_counts:
        _run_vadd(n)

    # Constant scale: exercises the literal splat path.
    def _run_vscale(n):
        y = _make(n, lambda i: 0.0)
        x = _make(n, lambda i: (i + 1) * 0.125)
        ref = [f32(0.5 * x[i]) for i in range(max(n, 1))]
        src = ("kernel void k(float *y, float *x, int n)\n"
               "{ for (int i = 0; i < n; i = i + 1) y[i] = 0.5f * x[i]; }\n")
        code = compiled(src, "k")
        st = _run(so, code, [ctypes.addressof(y), ctypes.addressof(x), n])
        if st != 0:
            check(False, "vscale n=%d: interpreter refused (%d)" % (n, st))
            return
        wrong = [i for i in range(n) if y[i] != ref[i]]
        check(not wrong,
              "vscale n=%d: %d matching elements"
              % (n, n - len(wrong)))

    for n in trip_counts:
        _run_vscale(n)

    # Multiple stores in one loop: two outputs, one loaded coefficient.
    # A store that has to advance one pointer independently of the other
    # would show up as a mismatch on either buffer.
    def _run_multi(n):
        u = _make(n, lambda i: 0.0)
        v = _make(n, lambda i: 0.0)
        a = _make(n, lambda i: (i - 4) * 0.5)
        b = _make(n, lambda i: (i + 2) * 0.25)
        ref_u = [f32(a[i] + b[i]) for i in range(max(n, 1))]
        ref_v = [f32(a[i] - b[i]) for i in range(max(n, 1))]
        src = ("kernel void k(float *u, float *v, float *a, float *b, "
               "int n)\n"
               "{ for (int i = 0; i < n; i = i + 1) {\n"
               "    u[i] = a[i] + b[i];\n"
               "    v[i] = a[i] - b[i];\n"
               "} }\n")
        code = compiled(src, "k")
        check(_has(code, "vfadd.vv") and _has(code, "vfsub.vv"),
              "the two body statements each emit their own vector op")
        st = _run(so, code, [ctypes.addressof(u), ctypes.addressof(v),
                             ctypes.addressof(a), ctypes.addressof(b), n])
        if st != 0:
            check(False, "multi n=%d: interpreter refused (%d)"
                  % (n, st))
            return
        wrong = ([i for i in range(n) if u[i] != ref_u[i]] +
                 [i for i in range(n) if v[i] != ref_v[i]])
        check(not wrong,
              "multi n=%d: both outputs match the Python reference"
              % n)

    for n in trip_counts:
        _run_multi(n)


def test_codegen_vec_refusals():
    print("\nvector code generation, refusals and fall-backs")

    # The scalar refusal for an int * subscript must survive the vector
    # path: an int * loop that looks canonical still cannot be given a
    # 32-bit subscript, since the interpreter would then truncate every
    # element. This catches a vectoriser that quietly accepted an int
    # buffer by writing a vector load for it.
    src = ("kernel void k(int *out, int *a, int n) {\n"
           "  for (int i = 0; i < n; i = i + 1) out[i] = a[i];\n"
           "}\n")
    try:
        compiled(src, "k")
        check(False, "int * subscript is refused inside a canonical loop")
    except Diagnostic as d:
        check("int * cannot be subscripted" in str(d),
              "int * subscript inside a canonical loop is refused for "
              "the same reason as outside (message: %s)"
              % str(d).splitlines()[0])

    # A canonical loop that does not vectorise must still compile to
    # something the interpreter accepts, and every emitted word must
    # decode inside the v0.1 subset. This is the check that a fall-back
    # cannot accidentally emit an out of scope instruction.
    for src in [
        ("kernel void k(float *y, float *a, float *b, int n) {\n"
         "  for (int i = 0; i < n; i = i + 1) y[i] = a[i] / b[i];\n"
         "}\n"),
        ("kernel void k(float *y, float *x, int n) {\n"
         "  for (int i = 0; i < n; i = i + 2) y[i] = x[i];\n"
         "}\n"),
    ]:
        code = compiled(src, "k")
        for w in words(code):
            check(isa.decode(w) is not None,
                  "scalar fall-back stays inside the v0.1 subset (word "
                  "0x%08x)" % w)


def test_codegen_vec_packs():
    print("\nvector code generation, packing and validation")

    # An end-to-end proof that the emitted vector object survives the
    # packer's own validator, which is a stricter check than the
    # instruction-by-instruction one in the tests above. If the header
    # flags disagreed with the instructions - for example, a bit clear
    # for the V extension - the packer would refuse the file.
    src = ("kernel void saxpy(float *y, float *x, float *alpha, int n)\n"
           "{ for (int i = 0; i < n; i = i + 1)"
           "    y[i] = alpha[0] * x[i] + y[i]; }\n")
    unit = sema_check(parse(src))
    from cnuasir import objfmt as _objfmt
    blob = _objfmt.build(compiled(src, "saxpy"),
                         arg_count=len(unit.kernels[0].params))
    header = _objfmt.parse(blob)
    check(header.arg_count == 4,
          "the vectorised SAXPY still records four arguments in the header")
    check(header.flags & _objfmt.FLAG_EXT_V != 0,
          "the header flags the V extension, which the interpreter needs "
          "to accept the object")
    # Every instruction in the packed text must decode; the disassembler
    # walking the whole text is how tools/cnuasir-dis.py notes an out-of-
    # subset word.
    text = _objfmt.text(blob)
    for _, w, decoded in isa.disassemble(text):
        check(decoded is not None,
              "packed vector object decodes cleanly at every word "
              "(0x%08x)" % w)





def main():
    print("CnuasCC front end and code generator test\n")
    test_lexer()
    test_parser()
    test_accepts()
    test_conversions()
    test_rejects()
    test_driver()
    test_dump_is_stable()
    test_codegen_subset()
    test_codegen_refusals()
    test_codegen_executes()
    test_codegen_vec_shape()
    test_codegen_vec_executes()
    test_codegen_vec_refusals()
    test_codegen_vec_packs()

    print("\n%d check(s), %d failure(s)" % (checks, len(failures)))
    if failures:
        print("\nFAILED")
        for f in failures:
            print("  - %s" % f)
        return 1
    print("\nPASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
