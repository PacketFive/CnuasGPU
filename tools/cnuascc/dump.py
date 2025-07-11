# SPDX-License-Identifier: Apache-2.0
"""Render a checked syntax tree as text.

The dump is a debugging aid and a test surface: it shows the type the
checker gave every expression and every conversion it inserted, which is
the only way to see from outside whether the front end understood the
program the way the person writing it meant.
"""

from . import nodes as N


def _expr(e):
    if isinstance(e, N.IntLit):
        s = "int %d" % e.value
    elif isinstance(e, N.FloatLit):
        s = "float %r" % e.value
    elif isinstance(e, N.Name):
        s = "name %s" % e.name
    elif isinstance(e, N.Unary):
        s = "unary %s (%s)" % (e.op, _expr(e.operand))
    elif isinstance(e, N.Binary):
        s = "binary %s (%s) (%s)" % (e.op, _expr(e.lhs), _expr(e.rhs))
    elif isinstance(e, N.Assign):
        s = "assign (%s) (%s)" % (_expr(e.target), _expr(e.value))
    elif isinstance(e, N.Index):
        s = "index (%s) (%s)" % (_expr(e.base), _expr(e.index))
    elif isinstance(e, N.Cast):
        s = "cast to %s (%s)" % (e.type, _expr(e.operand))
    else:
        s = "?%s" % type(e).__name__
    return "%s : %s" % (s, e.type)


def _decl(type_, name):
    """Render a declaration the way it would be written in source."""
    if type_.kind == "ptr":
        return "%s%s" % (type_, name)   # str(ptr) already ends in *
    return "%s %s" % (type_, name)


def _stmt(s, out, depth):
    pad = "  " * depth

    if isinstance(s, N.Block):
        out.append(pad + "block")
        for st in s.stmts:
            _stmt(st, out, depth + 1)
    elif isinstance(s, N.VarDecl):
        init = " = " + _expr(s.init) if s.init is not None else ""
        out.append("%slocal %s%s" % (pad, _decl(s.decl_type, s.name), init))
    elif isinstance(s, N.ExprStmt):
        out.append(pad + _expr(s.expr))
    elif isinstance(s, N.If):
        out.append(pad + "if " + _expr(s.cond))
        _stmt(s.then, out, depth + 1)
        if s.otherwise is not None:
            out.append(pad + "else")
            _stmt(s.otherwise, out, depth + 1)
    elif isinstance(s, N.While):
        out.append(pad + "while " + _expr(s.cond))
        _stmt(s.body, out, depth + 1)
    elif isinstance(s, N.For):
        out.append(pad + "for")
        if s.init is not None:
            _stmt(s.init, out, depth + 1)
        else:
            out.append("  " * (depth + 1) + "no init")
        out.append("  " * (depth + 1) +
                   ("cond " + _expr(s.cond) if s.cond is not None
                    else "no cond"))
        out.append("  " * (depth + 1) +
                   ("step " + _expr(s.step) if s.step is not None
                    else "no step"))
        _stmt(s.body, out, depth + 1)
    elif isinstance(s, N.Return):
        out.append(pad + "return")
    elif isinstance(s, N.Break):
        out.append(pad + "break")
    elif isinstance(s, N.Continue):
        out.append(pad + "continue")
    else:
        out.append(pad + "?" + type(s).__name__)


def dump(unit):
    out = []
    for k in unit.kernels:
        params = ", ".join(_decl(p.type, p.name) for p in k.params)
        out.append("kernel void %s(%s)" % (k.name, params))
        _stmt(k.body, out, 1)
    return "\n".join(out) + "\n"
