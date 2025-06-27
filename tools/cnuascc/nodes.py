# SPDX-License-Identifier: Apache-2.0
"""Types and syntax tree nodes for the CnuasCC device language.

The module is called nodes rather than ast so that it cannot be confused
with, or accidentally shadow, the standard library module of that name.
"""


class Type:
    """A CnuasCC type: int, float, or a pointer to one of them."""

    __slots__ = ("kind", "pointee")

    def __init__(self, kind, pointee=None):
        self.kind = kind            # int, float, ptr, void
        self.pointee = pointee

    def __eq__(self, other):
        return (isinstance(other, Type) and self.kind == other.kind and
                self.pointee == other.pointee)

    def __hash__(self):
        return hash((self.kind, self.pointee))

    def __str__(self):
        if self.kind == "ptr":
            return "%s *" % self.pointee
        return self.kind

    @property
    def is_arith(self):
        return self.kind in ("int", "float")


INT = Type("int")
FLOAT = Type("float")
VOID = Type("void")


def ptr_to(t):
    return Type("ptr", t)


class Node:
    __slots__ = ("line", "col")

    def __init__(self, line, col):
        self.line = line
        self.col = col


# --------------------------------------------------------------------------
# Expressions. Every expression carries a type, filled in by the checker,
# and an lvalue flag, because assignment and indexing both need to know.
# --------------------------------------------------------------------------

class Expr(Node):
    __slots__ = ("type", "is_lvalue")

    def __init__(self, line, col):
        super().__init__(line, col)
        self.type = None
        self.is_lvalue = False


class IntLit(Expr):
    __slots__ = ("value",)

    def __init__(self, value, line, col):
        super().__init__(line, col)
        self.value = value


class FloatLit(Expr):
    __slots__ = ("value",)

    def __init__(self, value, line, col):
        super().__init__(line, col)
        self.value = value


class Name(Expr):
    __slots__ = ("name", "sym")

    def __init__(self, name, line, col):
        super().__init__(line, col)
        self.name = name
        self.sym = None


class Unary(Expr):
    __slots__ = ("op", "operand")

    def __init__(self, op, operand, line, col):
        super().__init__(line, col)
        self.op = op
        self.operand = operand


class Binary(Expr):
    __slots__ = ("op", "lhs", "rhs")

    def __init__(self, op, lhs, rhs, line, col):
        super().__init__(line, col)
        self.op = op
        self.lhs = lhs
        self.rhs = rhs


class Assign(Expr):
    __slots__ = ("target", "value")

    def __init__(self, target, value, line, col):
        super().__init__(line, col)
        self.target = target
        self.value = value


class Index(Expr):
    __slots__ = ("base", "index")

    def __init__(self, base, index, line, col):
        super().__init__(line, col)
        self.base = base
        self.index = index


class Cast(Expr):
    """An implicit conversion the checker inserted.

    Conversions are made explicit in the tree rather than left for the code
    generator to infer, so that the generator never has to reason about
    types and can lower each node on its own.
    """

    __slots__ = ("operand",)

    def __init__(self, to, operand):
        super().__init__(operand.line, operand.col)
        self.type = to
        self.operand = operand


# --------------------------------------------------------------------------
# Statements
# --------------------------------------------------------------------------

class Stmt(Node):
    __slots__ = ()


class Block(Stmt):
    __slots__ = ("stmts",)

    def __init__(self, stmts, line, col):
        super().__init__(line, col)
        self.stmts = stmts


class VarDecl(Stmt):
    __slots__ = ("name", "decl_type", "init", "sym")

    def __init__(self, name, decl_type, init, line, col):
        super().__init__(line, col)
        self.name = name
        self.decl_type = decl_type
        self.init = init
        self.sym = None


class ExprStmt(Stmt):
    __slots__ = ("expr",)

    def __init__(self, expr, line, col):
        super().__init__(line, col)
        self.expr = expr


class If(Stmt):
    __slots__ = ("cond", "then", "otherwise")

    def __init__(self, cond, then, otherwise, line, col):
        super().__init__(line, col)
        self.cond = cond
        self.then = then
        self.otherwise = otherwise


class While(Stmt):
    __slots__ = ("cond", "body")

    def __init__(self, cond, body, line, col):
        super().__init__(line, col)
        self.cond = cond
        self.body = body


class For(Stmt):
    __slots__ = ("init", "cond", "step", "body")

    def __init__(self, init, cond, step, body, line, col):
        super().__init__(line, col)
        self.init = init
        self.cond = cond
        self.step = step
        self.body = body


class Return(Stmt):
    __slots__ = ("value",)

    def __init__(self, value, line, col):
        super().__init__(line, col)
        self.value = value


class Break(Stmt):
    __slots__ = ()


class Continue(Stmt):
    __slots__ = ()


# --------------------------------------------------------------------------
# Declarations
# --------------------------------------------------------------------------

class Param:
    __slots__ = ("name", "type", "line", "col", "sym")

    def __init__(self, name, type_, line, col):
        self.name = name
        self.type = type_
        self.line = line
        self.col = col
        self.sym = None


class Kernel(Node):
    __slots__ = ("name", "params", "body", "locals")

    def __init__(self, name, params, body, line, col):
        super().__init__(line, col)
        self.name = name
        self.params = params
        self.body = body
        self.locals = []


class Unit(Node):
    __slots__ = ("kernels",)

    def __init__(self, kernels):
        super().__init__(1, 1)
        self.kernels = kernels
