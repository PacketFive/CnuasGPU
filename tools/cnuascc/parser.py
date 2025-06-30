# SPDX-License-Identifier: Apache-2.0
"""Recursive descent parser for the CnuasCC device language.

The grammar is the C expression grammar with the operators the subset
keeps, and a small statement set. Precedence is expressed as a table
rather than as one function per level, because the table is easier to
check against the C standard's list than a dozen near identical functions
are.
"""

from . import nodes as N
from .errors import Diagnostic
from .lexer import tokenize

# Binary operator precedence, lowest binding first. The C ordering, with
# the operators the subset does not have simply absent.
BINARY_LEVELS = [
    ["||"],
    ["&&"],
    ["|"],
    ["^"],
    ["&"],
    ["==", "!="],
    ["<", "<=", ">", ">="],
    ["<<", ">>"],
    ["+", "-"],
    ["*", "/", "%"],
]

COMPOUND = {"+=": "+", "-=": "-", "*=": "*", "/=": "/", "%=": "%",
            "&=": "&", "|=": "|", "^=": "^", "<<=": "<<", ">>=": ">>"}


class Parser:
    def __init__(self, src):
        self.toks = tokenize(src)
        self.pos = 0

    # -- token plumbing ---------------------------------------------------

    @property
    def tok(self):
        return self.toks[self.pos]

    def next(self):
        t = self.toks[self.pos]
        if t.kind != "eof":
            self.pos += 1
        return t

    def at(self, text):
        t = self.tok
        return t.text == text and t.kind in ("punct", "kw")

    def accept(self, text):
        if self.at(text):
            return self.next()
        return None

    def expect(self, text):
        if self.at(text):
            return self.next()
        got = "end of file" if self.tok.kind == "eof" else repr(self.tok.text)
        raise Diagnostic("expected %r but found %s" % (text, got),
                         self.tok.line, self.tok.col)

    def expect_ident(self):
        if self.tok.kind != "ident":
            got = ("end of file" if self.tok.kind == "eof"
                   else repr(self.tok.text))
            raise Diagnostic("expected a name but found %s" % got,
                             self.tok.line, self.tok.col)
        return self.next()

    # -- types ------------------------------------------------------------

    def at_type(self):
        return self.tok.kind == "kw" and self.tok.text in ("int", "float",
                                                           "void")

    def parse_type(self):
        t = self.next()
        base = {"int": N.INT, "float": N.FLOAT, "void": N.VOID}[t.text]
        stars = 0
        while self.accept("*"):
            stars += 1
        if stars > 1:
            raise Diagnostic("a pointer to a pointer is not in the subset",
                             t.line, t.col,
                             "kernel arguments are flat buffers")
        if stars == 1:
            if base is N.VOID:
                raise Diagnostic("void * is not in the subset", t.line, t.col,
                                 "give the buffer an element type, "
                                 "int * or float *")
            base = N.ptr_to(base)
        return base, t

    # -- expressions ------------------------------------------------------

    def parse_primary(self):
        t = self.tok
        if t.kind == "int":
            self.next()
            return N.IntLit(t.value, t.line, t.col)
        if t.kind == "float":
            self.next()
            return N.FloatLit(t.value, t.line, t.col)
        if t.kind == "ident":
            self.next()
            return N.Name(t.text, t.line, t.col)
        if self.at("("):
            self.next()
            e = self.parse_expr()
            self.expect(")")
            return e
        got = "end of file" if t.kind == "eof" else repr(t.text)
        raise Diagnostic("expected an expression but found %s" % got,
                         t.line, t.col)

    def parse_postfix(self):
        e = self.parse_primary()
        while True:
            if self.at("["):
                t = self.next()
                idx = self.parse_expr()
                self.expect("]")
                e = N.Index(e, idx, t.line, t.col)
            elif self.at("("):
                raise Diagnostic("calls are not in the subset",
                                 self.tok.line, self.tok.col,
                                 "a kernel may not call another function "
                                 "in v0.1")
            elif self.at("++") or self.at("--"):
                t = self.tok
                raise Diagnostic("%s is not in the subset" % t.text,
                                 t.line, t.col,
                                 "write i = i + 1, which has no ambiguity "
                                 "about when the update happens")
            else:
                return e

    def parse_unary(self):
        t = self.tok
        if self.at("-") or self.at("!") or self.at("~") or self.at("+"):
            self.next()
            operand = self.parse_unary()
            if t.text == "+":
                return operand
            return N.Unary(t.text, operand, t.line, t.col)
        if self.at("*") or self.at("&"):
            raise Diagnostic("%s is not in the subset as a unary operator"
                             % t.text, t.line, t.col,
                             "index the buffer instead, p[0]")
        if self.at("++") or self.at("--"):
            raise Diagnostic("%s is not in the subset" % t.text, t.line,
                             t.col, "write i = i + 1")
        return self.parse_postfix()

    def parse_binary(self, level=0):
        if level == len(BINARY_LEVELS):
            return self.parse_unary()
        lhs = self.parse_binary(level + 1)
        while self.tok.kind == "punct" and self.tok.text in BINARY_LEVELS[level]:
            t = self.next()
            rhs = self.parse_binary(level + 1)
            lhs = N.Binary(t.text, lhs, rhs, t.line, t.col)
        return lhs

    def parse_expr(self):
        lhs = self.parse_binary()
        t = self.tok
        if self.at("="):
            self.next()
            return N.Assign(lhs, self.parse_expr(), t.line, t.col)
        if t.kind == "punct" and t.text in COMPOUND:
            self.next()
            rhs = self.parse_expr()
            # a op= b becomes a = a op b. The subset has no side effecting
            # expressions, so evaluating the target twice cannot be
            # observed and the rewrite is exact.
            op = N.Binary(COMPOUND[t.text], lhs, rhs, t.line, t.col)
            return N.Assign(lhs, op, t.line, t.col)
        return lhs

    # -- statements -------------------------------------------------------

    def parse_block(self):
        t = self.expect("{")
        stmts = []
        while not self.at("}"):
            if self.tok.kind == "eof":
                raise Diagnostic("unterminated block", t.line, t.col)
            stmts.append(self.parse_stmt())
        self.expect("}")
        return N.Block(stmts, t.line, t.col)

    def parse_decl(self):
        ty, t = self.parse_type()
        if ty is N.VOID:
            raise Diagnostic("a variable may not have type void",
                             t.line, t.col)
        name = self.expect_ident()
        init = None
        if self.accept("="):
            init = self.parse_expr()
        self.expect(";")
        return N.VarDecl(name.text, ty, init, name.line, name.col)

    def parse_stmt(self):
        t = self.tok

        if self.at("{"):
            return self.parse_block()
        if self.at(";"):
            self.next()
            return N.Block([], t.line, t.col)
        if self.at_type():
            return self.parse_decl()
        if self.at("if"):
            self.next()
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            then = self.parse_stmt()
            otherwise = None
            if self.accept("else"):
                otherwise = self.parse_stmt()
            return N.If(cond, then, otherwise, t.line, t.col)
        if self.at("while"):
            self.next()
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            return N.While(cond, self.parse_stmt(), t.line, t.col)
        if self.at("for"):
            self.next()
            self.expect("(")
            if self.at(";"):
                self.next()
                init = None
            elif self.at_type():
                init = self.parse_decl()
            else:
                e = self.parse_expr()
                self.expect(";")
                init = N.ExprStmt(e, e.line, e.col)
            cond = None if self.at(";") else self.parse_expr()
            self.expect(";")
            step = None if self.at(")") else self.parse_expr()
            self.expect(")")
            return N.For(init, cond, step, self.parse_stmt(), t.line, t.col)
        if self.at("return"):
            self.next()
            value = None if self.at(";") else self.parse_expr()
            self.expect(";")
            return N.Return(value, t.line, t.col)
        if self.at("break"):
            self.next()
            self.expect(";")
            return N.Break(t.line, t.col)
        if self.at("continue"):
            self.next()
            self.expect(";")
            return N.Continue(t.line, t.col)

        e = self.parse_expr()
        self.expect(";")
        return N.ExprStmt(e, e.line, e.col)

    # -- declarations -----------------------------------------------------

    def parse_kernel(self):
        t = self.expect("kernel")
        ret, rt = self.parse_type()
        if ret is not N.VOID:
            raise Diagnostic("a kernel must return void", rt.line, rt.col,
                             "results leave a kernel through a buffer "
                             "argument, since there is nowhere to return to")
        name = self.expect_ident()
        self.expect("(")
        params = []
        if not self.at(")"):
            while True:
                pty, pt = self.parse_type()
                if pty is N.VOID:
                    raise Diagnostic("a parameter may not have type void",
                                     pt.line, pt.col)
                pname = self.expect_ident()
                params.append(N.Param(pname.text, pty, pname.line, pname.col))
                if not self.accept(","):
                    break
        self.expect(")")
        body = self.parse_block()
        return N.Kernel(name.text, params, body, name.line, name.col)

    def parse_unit(self):
        kernels = []
        while self.tok.kind != "eof":
            if not self.at("kernel"):
                raise Diagnostic(
                    "only kernel definitions may appear at file scope",
                    self.tok.line, self.tok.col,
                    "the subset has no global variables and no host code")
            kernels.append(self.parse_kernel())
        if not kernels:
            raise Diagnostic("the file defines no kernel", 1, 1)
        return N.Unit(kernels)


def parse(src):
    return Parser(src).parse_unit()
