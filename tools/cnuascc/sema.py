# SPDX-License-Identifier: Apache-2.0
"""Type checking and name resolution for the CnuasCC device language.

The checker does three things: it resolves every name to a declaration, it
gives every expression a type, and it makes every conversion explicit by
inserting a Cast node. The third is what lets the code generator lower one
node at a time without ever reasoning about types.

Several of the rules here exist because of the target rather than because
of C. They are marked where they appear, since a rule that looks arbitrary
is one that gets removed by the next person to read it.
"""

from . import nodes as N
from .errors import Diagnostic

# Kept in step with CNUASIR_MAX_ARGS in lib/cnuasir/cnuasir.h. A kernel
# that exceeds it would parse and check cleanly and then be refused at
# load, which is the wrong place to find out.
MAX_ARGS = 64

ARITH_OPS = {"+", "-", "*", "/"}
INT_ONLY_OPS = {"%", "&", "|", "^", "<<", ">>"}
COMPARE_OPS = {"==", "!=", "<", "<=", ">", ">="}
LOGICAL_OPS = {"&&", "||"}


class Symbol:
    __slots__ = ("name", "type", "kind", "index", "slot")

    def __init__(self, name, type_, kind, index=None):
        self.name = name
        self.type = type_
        self.kind = kind        # param or local
        self.index = index      # argument position, for params
        self.slot = None        # filled in by the code generator

    def __repr__(self):
        return "Symbol(%r, %s, %s)" % (self.name, self.type, self.kind)


class Scope:
    def __init__(self, parent=None):
        self.parent = parent
        self.names = {}

    def declare(self, sym, line, col):
        if sym.name in self.names:
            raise Diagnostic("%r is already declared in this scope"
                             % sym.name, line, col)
        self.names[sym.name] = sym
        return sym

    def lookup(self, name):
        s = self
        while s is not None:
            if name in s.names:
                return s.names[name]
            s = s.parent
        return None


class Checker:
    def __init__(self):
        self.scope = None
        self.kernel = None
        self.loop_depth = 0

    # -- helpers ----------------------------------------------------------

    def convert(self, expr, want):
        """Insert a conversion, or reject one that the subset will not do."""
        if expr.type == want:
            return expr
        if expr.type.is_arith and want.is_arith:
            return N.Cast(want, expr)
        raise Diagnostic("cannot convert %s to %s" % (expr.type, want),
                         expr.line, expr.col)

    def usual_conversions(self, lhs, rhs, op, line, col):
        """The arithmetic conversions, restricted to int and float."""
        if not lhs.type.is_arith or not rhs.type.is_arith:
            bad = lhs if not lhs.type.is_arith else rhs
            raise Diagnostic(
                "operand of %r has type %s, which is not a number"
                % (op, bad.type), line, col,
                "pointer arithmetic is not in the subset; index the "
                "buffer instead" if bad.type.kind == "ptr" else None)
        if lhs.type == N.FLOAT or rhs.type == N.FLOAT:
            return self.convert(lhs, N.FLOAT), self.convert(rhs, N.FLOAT), \
                N.FLOAT
        return lhs, rhs, N.INT

    def require_condition(self, expr, what):
        if expr.type.kind == "ptr":
            # C would allow this as a null test. Here it would always be
            # true, because a buffer argument is resolved to a mapping
            # before the kernel starts and a launch with a pointer that
            # does not resolve is refused. Accepting it would give the
            # reader a safety check that cannot fire.
            raise Diagnostic("a pointer cannot be used as the %s" % what,
                             expr.line, expr.col,
                             "a buffer argument is always valid by the "
                             "time the kernel runs, so the test would "
                             "always be true")
        if not expr.type.is_arith:
            raise Diagnostic("the %s has type %s, which cannot be tested"
                             % (what, expr.type), expr.line, expr.col)
        return expr

    # -- expressions ------------------------------------------------------

    def expr(self, e):
        method = getattr(self, "_" + type(e).__name__.lower())
        return method(e)

    def _intlit(self, e):
        # The immediate forms carry twelve signed bits, but a literal that
        # does not fit is materialised rather than refused, so the only
        # limit here is the width of the register.
        if not (-(1 << 63) <= e.value < (1 << 64)):
            raise Diagnostic("integer literal does not fit in 64 bits",
                             e.line, e.col)
        e.type = N.INT
        return e

    def _floatlit(self, e):
        e.type = N.FLOAT
        return e

    def _name(self, e):
        sym = self.scope.lookup(e.name)
        if sym is None:
            raise Diagnostic("%r is not declared" % e.name, e.line, e.col)
        e.sym = sym
        e.type = sym.type
        e.is_lvalue = True
        return e

    def _index(self, e):
        e.base = self.expr(e.base)
        e.index = self.expr(e.index)
        if e.base.type.kind != "ptr":
            raise Diagnostic("cannot index a value of type %s"
                             % e.base.type, e.line, e.col)
        if e.index.type != N.INT:
            if e.index.type == N.FLOAT:
                raise Diagnostic("the index has type float", e.line, e.col,
                                 "an index must be an integer; there is no "
                                 "implicit truncation")
            raise Diagnostic("the index has type %s" % e.index.type,
                             e.line, e.col)
        e.type = e.base.type.pointee
        e.is_lvalue = True
        return e

    def _unary(self, e):
        e.operand = self.expr(e.operand)
        if e.op == "-":
            if not e.operand.type.is_arith:
                raise Diagnostic("cannot negate a value of type %s"
                                 % e.operand.type, e.line, e.col)
            e.type = e.operand.type
        elif e.op == "~":
            if e.operand.type != N.INT:
                raise Diagnostic("~ needs an int, not %s" % e.operand.type,
                                 e.line, e.col)
            e.type = N.INT
        else:                              # !
            self.require_condition(e.operand, "operand of !")
            e.type = N.INT
        return e

    def _binary(self, e):
        e.lhs = self.expr(e.lhs)
        e.rhs = self.expr(e.rhs)

        if e.op in LOGICAL_OPS:
            self.require_condition(e.lhs, "left operand")
            self.require_condition(e.rhs, "right operand")
            e.type = N.INT
            return e

        if e.op in INT_ONLY_OPS:
            for side in (e.lhs, e.rhs):
                if side.type != N.INT:
                    raise Diagnostic(
                        "%r needs integer operands, but one has type %s"
                        % (e.op, side.type), e.line, e.col,
                        "there is no floating point remainder or bitwise "
                        "operation in the subset")
            e.type = N.INT
            return e

        if e.op in COMPARE_OPS:
            if e.lhs.type.kind == "ptr" or e.rhs.type.kind == "ptr":
                raise Diagnostic("pointers cannot be compared", e.line, e.col)
            e.lhs, e.rhs, _ = self.usual_conversions(e.lhs, e.rhs, e.op,
                                                     e.line, e.col)
            e.type = N.INT               # a comparison yields int, as in C
            return e

        e.lhs, e.rhs, t = self.usual_conversions(e.lhs, e.rhs, e.op,
                                                 e.line, e.col)
        e.type = t
        return e

    def _assign(self, e):
        e.target = self.expr(e.target)
        e.value = self.expr(e.value)
        if not e.target.is_lvalue:
            raise Diagnostic("the left side of = is not assignable",
                             e.line, e.col)
        if e.target.type.kind == "ptr":
            raise Diagnostic("a pointer may not be assigned", e.line, e.col,
                             "buffer arguments are fixed for the life of "
                             "the kernel")
        e.value = self.convert(e.value, e.target.type)
        e.type = e.target.type
        return e

    def _cast(self, e):
        return e

    # -- statements -------------------------------------------------------

    def stmt(self, s):
        name = type(s).__name__.lower()
        getattr(self, "_s_" + name)(s)

    def _s_block(self, s):
        outer = self.scope
        self.scope = Scope(outer)
        for st in s.stmts:
            self.stmt(st)
        self.scope = outer

    def _s_vardecl(self, s):
        if s.init is not None:
            s.init = self.convert(self.expr(s.init), s.decl_type)
        if s.decl_type.kind == "ptr":
            raise Diagnostic("a pointer local is not in the subset",
                             s.line, s.col,
                             "index a buffer argument directly")
        s.sym = self.scope.declare(Symbol(s.name, s.decl_type, "local"),
                                   s.line, s.col)
        self.kernel.locals.append(s.sym)

    def _s_exprstmt(self, s):
        s.expr = self.expr(s.expr)

    def _s_if(self, s):
        s.cond = self.require_condition(self.expr(s.cond), "condition")
        self.stmt(s.then)
        if s.otherwise is not None:
            self.stmt(s.otherwise)

    def _s_while(self, s):
        s.cond = self.require_condition(self.expr(s.cond), "condition")
        self.loop_depth += 1
        self.stmt(s.body)
        self.loop_depth -= 1

    def _s_for(self, s):
        # The init declaration is scoped to the loop, as in C99, so the
        # whole statement gets a scope of its own.
        outer = self.scope
        self.scope = Scope(outer)
        if s.init is not None:
            self.stmt(s.init)
        if s.cond is not None:
            s.cond = self.require_condition(self.expr(s.cond), "condition")
        if s.step is not None:
            s.step = self.expr(s.step)
        self.loop_depth += 1
        self.stmt(s.body)
        self.loop_depth -= 1
        self.scope = outer

    def _s_return(self, s):
        if s.value is not None:
            raise Diagnostic("a kernel returns void, so return takes no "
                             "value", s.line, s.col)

    def _s_break(self, s):
        if self.loop_depth == 0:
            raise Diagnostic("break outside a loop", s.line, s.col)

    def _s_continue(self, s):
        if self.loop_depth == 0:
            raise Diagnostic("continue outside a loop", s.line, s.col)

    # -- declarations -----------------------------------------------------

    def kernel_decl(self, k):
        self.kernel = k
        self.loop_depth = 0
        self.scope = Scope(None)
        if len(k.params) > MAX_ARGS:
            raise Diagnostic("a kernel takes at most %d arguments, but %r "
                             "takes %d" % (MAX_ARGS, k.name, len(k.params)),
                             k.line, k.col)
        for i, p in enumerate(k.params):
            if p.type == N.FLOAT:
                # This is a property of the instruction set, not a taste
                # decision: the v0.1 subset has no move between the integer
                # and floating point register files, so a float cannot be
                # taken out of an argument register at all.
                raise Diagnostic(
                    "a kernel may not take a float argument", p.line, p.col,
                    "pass a float * and read element zero; the launch API "
                    "has no floating point argument kind for the same "
                    "reason")
            p.sym = self.scope.declare(Symbol(p.name, p.type, "param", i),
                                       p.line, p.col)
        self.stmt(k.body)

    def unit(self, u):
        seen = {}
        for k in u.kernels:
            if k.name in seen:
                raise Diagnostic("kernel %r is defined twice" % k.name,
                                 k.line, k.col)
            seen[k.name] = k
            self.kernel_decl(k)
        return u


def check(unit):
    return Checker().unit(unit)
