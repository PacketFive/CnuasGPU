# SPDX-License-Identifier: Apache-2.0
"""Code generation for CnuasCC: checked syntax tree to CnuasIR machine code.

Roadmap 8.3c. The input is the tree the checker produced, so every type is
known and every implicit conversion is already a Cast node. The generator
therefore never asks what type an expression has in order to decide what to
emit; it reads ``expr.type`` and emits the one lowering for it.

Register allocation is deliberately simple, because CnuasIR v0.1 has no
stack and so nothing can be spilled. Every parameter and local occupies a
register for the whole kernel, and expression temporaries come from a small
pool used as a stack. When a kernel needs more registers than exist, the
generator says so at the declaration that ran out rather than emitting code
that quietly corrupts an argument.

The register budget comes from two places that have to agree. The runtime
seeds arguments into ``x10`` upwards and refuses more than 22 of them, so
``x10 + n_args`` is the first integer register free for anything else. The
calling convention in docs/CnuasIR.md reserves ``sp``, ``fp`` and the saved
registers, which this generator honours even though the interpreter does not
currently check it. Floating point is easier: the subset has no way to pass
a float in a register, so no kernel has a float parameter and the whole
floating point file is free.
"""

from . import encode as E
from . import nodes as N
from .errors import Diagnostic

import math
import struct


def _as_binary32(value):
    """Round a literal to the binary32 value the hardware would hold."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _binary32_parts(value):
    """Split a finite binary32 into ``(mant, scale)`` with value ==
    ``mant * 2 ** scale`` exactly and ``abs(mant) <= 2 ** 24``."""
    if value == 0.0:
        return 0, 0
    frac, exponent = math.frexp(value)
    mant = int(frac * (1 << 24))
    scale = exponent - 24
    while mant and mant % 2 == 0:
        mant //= 2
        scale += 1
    return mant, scale


# Integer registers usable for temporaries before the argument registers.
# t0 and t1 are held back as scratch for address computation and for the
# materialisation of large constants, so that lowering a subscript never has
# to find a free register in the middle of an expression.
SCRATCH_A = E.Reg.T0
SCRATCH_B = E.Reg.T1
_INT_POOL_LOW = [E.Reg.T2]

# Floating point registers. ft0 and ft1 are scratch, matching the integer side.
FSCRATCH_A = 0
FSCRATCH_B = 1
_FLOAT_POOL = list(range(2, 32))


class Label:
    """A branch target, resolved once its position is known."""

    __slots__ = ("name", "offset")

    def __init__(self, name):
        self.name = name
        self.offset = None

    def __repr__(self):
        return "Label(%s)" % self.name


class _Fixup:
    __slots__ = ("index", "label", "kind", "args")

    def __init__(self, index, label, kind, args):
        self.index = index
        self.label = label
        self.kind = kind          # branch or jump
        self.args = args


class Emitter:
    """An instruction buffer that resolves labels when it is finished."""

    def __init__(self):
        self.words = []
        self.fixups = []

    def emit(self, word):
        self.words.append(word)

    def emit_many(self, words):
        self.words.extend(words)

    def place(self, label):
        label.offset = len(self.words) * 4

    def branch(self, mnemonic, rs1, rs2, label):
        self.fixups.append(_Fixup(len(self.words), label, "branch",
                                  (mnemonic, rs1, rs2)))
        self.words.append(0)

    def jump(self, label):
        self.fixups.append(_Fixup(len(self.words), label, "jump", ()))
        self.words.append(0)

    def finish(self):
        for f in self.fixups:
            if f.label.offset is None:
                raise AssertionError("label %r was never placed"
                                     % f.label.name)
            delta = f.label.offset - f.index * 4
            if f.kind == "branch":
                mnemonic, rs1, rs2 = f.args
                self.words[f.index] = E.branch(mnemonic, rs1, rs2, delta)
            else:
                self.words[f.index] = E.jal(E.Reg.ZERO, delta)
        return self.words

    def to_bytes(self):
        return b"".join(w.to_bytes(4, "little") for w in self.finish())


class _Regs:
    """Register bookkeeping for one kernel."""

    def __init__(self, n_params, line, col):
        first_free = E.Reg.A0 + n_params
        self.int_pool = list(_INT_POOL_LOW)
        self.int_pool.extend(range(first_free, 32))
        self.float_pool = list(_FLOAT_POOL)
        self.line = line
        self.col = col
        # Temporaries are taken from the far end so that a long expression
        # and a long list of locals meet in the middle instead of the
        # temporaries always losing.
        self.int_temps = []
        self.float_temps = []

    def take_int(self, what):
        if not self.int_pool:
            raise Diagnostic(
                "the kernel needs more integer registers than CnuasIR has",
                self.line, self.col,
                "CnuasIR v0.1 has no stack, so nothing can be spilled; "
                "use fewer live variables or split the kernel")
        return self.int_pool.pop(0)

    def take_float(self, what):
        if not self.float_pool:
            raise Diagnostic(
                "the kernel needs more floating point registers than "
                "CnuasIR has", self.line, self.col,
                "CnuasIR v0.1 has no stack, so nothing can be spilled; "
                "use fewer live variables or split the kernel")
        return self.float_pool.pop(0)

    def give_back_int(self, reg):
        self.int_pool.insert(0, reg)

    def give_back_float(self, reg):
        self.float_pool.insert(0, reg)


class Generator:
    """Lowers one translation unit."""

    def __init__(self):
        self.e = None
        self.regs = None
        self.break_target = None
        self.continue_target = None

    # -- entry point ------------------------------------------------------

    def kernel(self, k):
        self.e = Emitter()
        self.regs = _Regs(len(k.params), k.line, k.col)

        for i, p in enumerate(k.params):
            if p.type == N.FLOAT:
                # The checker rejects this, so reaching it means the two
                # have drifted apart.
                raise AssertionError("float parameter reached code generation")
            p.sym.slot = E.Reg.A0 + i

        for sym in k.locals:
            if sym.type == N.FLOAT:
                sym.slot = self.regs.take_float(sym.name)
            else:
                sym.slot = self.regs.take_int(sym.name)

        self.stmt(k.body)
        self.e.emit(E.ret())
        return self.e

    # -- temporaries ------------------------------------------------------

    def _tmp_int(self):
        r = self.regs.take_int("temporary")
        self.regs.int_temps.append(r)
        return r

    def _is_int_temp(self, r):
        return r in self.regs.int_temps

    def _is_float_temp(self, r):
        return r in self.regs.float_temps

    def _free_int(self, r):
        if self.regs.int_temps and self.regs.int_temps[-1] == r:
            self.regs.int_temps.pop()
            self.regs.give_back_int(r)

    def _pick_int_out(self, lhs, rhs):
        """Choose a register to write a result into.

        A temporary may be overwritten, a variable may not. Reusing the
        right hand temporary is safe even when it is also a source, because
        every sequence emitted here reads its sources in the instruction
        that writes the destination.
        """
        if self._is_int_temp(lhs):
            self._free_int(rhs)
            return lhs
        if self._is_int_temp(rhs):
            return rhs
        return self._tmp_int()

    def _pick_float_out(self, lhs, rhs):
        if self._is_float_temp(lhs):
            self._free_float(rhs)
            return lhs
        if self._is_float_temp(rhs):
            return rhs
        return self._tmp_float()

    def _tmp_float(self):
        r = self.regs.take_float("temporary")
        self.regs.float_temps.append(r)
        return r

    def _free_float(self, r):
        if self.regs.float_temps and self.regs.float_temps[-1] == r:
            self.regs.float_temps.pop()
            self.regs.give_back_float(r)

    def _free(self, expr, reg):
        if expr.type == N.FLOAT:
            self._free_float(reg)
        else:
            self._free_int(reg)

    # -- statements -------------------------------------------------------

    def stmt(self, s):
        getattr(self, "_s_" + type(s).__name__.lower())(s)

    def _s_block(self, s):
        for st in s.stmts:
            self.stmt(st)

    def _s_vardecl(self, s):
        if s.init is None:
            return
        reg = self.expr(s.init)
        if s.sym.type == N.FLOAT:
            self.e.emit(E.fmv_s(s.sym.slot, reg))
        else:
            self.e.emit(E.mv(s.sym.slot, reg))
        self._free(s.init, reg)

    def _s_exprstmt(self, s):
        reg = self.expr(s.expr)
        self._free(s.expr, reg)

    def _s_if(self, s):
        else_label = Label("else")
        end_label = Label("endif")
        self.branch_if_false(s.cond, else_label)
        self.stmt(s.then)
        if s.otherwise is not None:
            self.e.jump(end_label)
            self.e.place(else_label)
            self.stmt(s.otherwise)
            self.e.place(end_label)
        else:
            self.e.place(else_label)

    def _s_while(self, s):
        top = Label("while")
        end = Label("endwhile")
        self.e.place(top)
        self.branch_if_false(s.cond, end)
        outer_b, outer_c = self.break_target, self.continue_target
        self.break_target, self.continue_target = end, top
        self.stmt(s.body)
        self.break_target, self.continue_target = outer_b, outer_c
        self.e.jump(top)
        self.e.place(end)

    def _s_for(self, s):
        if s.init is not None:
            self.stmt(s.init)
        top = Label("for")
        step_label = Label("forstep")
        end = Label("endfor")
        self.e.place(top)
        if s.cond is not None:
            self.branch_if_false(s.cond, end)
        outer_b, outer_c = self.break_target, self.continue_target
        self.break_target, self.continue_target = end, step_label
        self.stmt(s.body)
        self.break_target, self.continue_target = outer_b, outer_c
        self.e.place(step_label)
        if s.step is not None:
            reg = self.expr(s.step)
            self._free(s.step, reg)
        self.e.jump(top)
        self.e.place(end)

    def _s_return(self, s):
        self.e.emit(E.ret())

    def _s_break(self, s):
        if self.break_target is None:
            raise AssertionError(
                "break outside a loop reached code generation")
        self.e.jump(self.break_target)

    def _s_continue(self, s):
        if self.continue_target is None:
            raise AssertionError("continue outside a loop reached generation")
        self.e.jump(self.continue_target)

    # -- conditions -------------------------------------------------------

    def branch_if_false(self, cond, target):
        """Jump to ``target`` when ``cond`` is zero.

        Comparisons and the short circuit operators are lowered here rather
        than through a materialised zero or one, because a condition that is
        only ever branched on does not need its value.
        """
        if isinstance(cond, N.Binary) and cond.op == "&&":
            self.branch_if_false(cond.lhs, target)
            self.branch_if_false(cond.rhs, target)
            return
        if isinstance(cond, N.Binary) and cond.op == "||":
            taken = Label("ortrue")
            self.branch_if_true(cond.lhs, taken)
            self.branch_if_false(cond.rhs, target)
            self.e.place(taken)
            return
        if isinstance(cond, N.Unary) and cond.op == "!":
            self.branch_if_true(cond.operand, target)
            return
        if isinstance(cond, N.Binary) and cond.op in _INT_BRANCH:
            if cond.lhs.type == N.INT and cond.rhs.type == N.INT:
                a = self.expr(cond.lhs)
                b = self.expr(cond.rhs)
                self.e.branch(_INT_BRANCH_INVERSE[cond.op], a, b, target)
                self._free(cond.rhs, b)
                self._free(cond.lhs, a)
                return
        reg = self.expr(cond)
        self.e.branch("beq", reg, E.Reg.ZERO, target)
        self._free(cond, reg)

    def branch_if_true(self, cond, target):
        if isinstance(cond, N.Unary) and cond.op == "!":
            self.branch_if_false(cond.operand, target)
            return
        if isinstance(cond, N.Binary) and cond.op in _INT_BRANCH:
            if cond.lhs.type == N.INT and cond.rhs.type == N.INT:
                a = self.expr(cond.lhs)
                b = self.expr(cond.rhs)
                self.e.branch(_INT_BRANCH[cond.op], a, b, target)
                self._free(cond.rhs, b)
                self._free(cond.lhs, a)
                return
        reg = self.expr(cond)
        self.e.branch("bne", reg, E.Reg.ZERO, target)
        self._free(cond, reg)

    # -- expressions ------------------------------------------------------

    def expr(self, x):
        return getattr(self, "_e_" + type(x).__name__.lower())(x)

    def _e_intlit(self, x):
        r = self._tmp_int()
        self.e.emit_many(E.li(r, x.value))
        return r

    def _e_floatlit(self, x):
        """Materialise a float literal without a constant pool.

        The subset has no move from an integer to a floating point
        register, but it does have fcvt.s.w. Every finite binary32 value
        is M * 2**K for an integer M with |M| <= 2**24, so converting M
        and then scaling by a power of two reproduces it exactly: M
        converts exactly because it fits in the 24 bit significand, and
        scaling by a power of two only adjusts the exponent. The scale is
        applied in steps of at most 2**30 so that each step is itself an
        int32 that fcvt.s.w accepts.
        """
        value = _as_binary32(x.value)
        if math.isinf(value) or math.isnan(value):
            raise Diagnostic(
                "floating point literal %r is not finite in binary32"
                % x.value, x.line, x.col,
                "CnuasIR v0.1 has no way to materialise an infinity or a "
                "NaN without a constant pool")

        mant, scale = _binary32_parts(value)
        # Fold the scale into the mantissa while it still fits the int32
        # that fcvt.s.w takes, so ordinary literals such as 2.0f cost one
        # convert rather than a convert, a convert and a multiply.
        while scale > 0 and -(1 << 31) <= mant * 2 < (1 << 31):
            mant *= 2
            scale -= 1
        out = self._tmp_float()
        scratch = self._tmp_int()

        self.e.emit_many(E.li(scratch, mant))
        self.e.emit(E.fcvt_s_w(out, scratch))

        # fcvt.s.w cannot produce negative zero, since the integer zero
        # converts to +0.0, so the sign is restored explicitly.
        if value == 0.0 and math.copysign(1.0, value) < 0.0:
            self.e.emit(E.fneg_s(out, out))

        step = self._tmp_float()
        while scale:
            chunk = min(abs(scale), 30)
            self.e.emit_many(E.li(scratch, 1 << chunk))
            self.e.emit(E.fcvt_s_w(step, scratch))
            if scale > 0:
                self.e.emit(E.fp_arith("fmul.s", out, out, step))
                scale -= chunk
            else:
                self.e.emit(E.fp_arith("fdiv.s", out, out, step))
                scale += chunk

        self._free_float(step)
        self._free_int(scratch)
        return out

    def _e_name(self, x):
        return x.sym.slot

    def _e_cast(self, x):
        """Convert between int and float.

        The subset has only the 32 bit conversions, fcvt.s.w and
        fcvt.w.s; there is no fcvt.s.l or fcvt.l.s. An int is 64 bits, so
        a conversion is faithful only for values that fit in 32 bits.
        The value is not generally known here, so this cannot be checked
        at compile time; the limit is recorded in docs/CnuasIR.md.
        """
        src = self.expr(x.operand)
        if x.type == N.FLOAT and x.operand.type == N.INT:
            r = self._tmp_float()
            self.e.emit(E.fcvt_s_w(r, src))
            self._free_int(src)
            return r
        if x.type == N.INT and x.operand.type == N.FLOAT:
            r = self._tmp_int()
            self.e.emit(E.fcvt_w_s(r, src))
            self._free_float(src)
            return r
        return src

    def _e_index(self, x):
        addr = self._address_of_index(x)
        if x.type == N.FLOAT:
            r = self._tmp_float()
            self.e.emit(E.flw(r, addr, 0))
        else:
            r = self._tmp_int()
            self.e.emit(E.lw(r, addr, 0))
        return r

    def _address_of_index(self, x):
        """Compute ``base + index * 4`` into a scratch register.

        The result lives in SCRATCH_A and is consumed immediately by the
        load or store that follows, so no register is reserved for it.

        Only ``float *`` may be subscripted in v0.1. The element scale of
        four and the ``lw``/``sw`` pair below are a binary32 access, and
        an ``int`` is 64 bits, so an integer buffer would need ``ld`` and
        ``sd``. Those are outside the subset, and emitting the 32 bit
        access anyway would silently truncate every element and stride
        the buffer at half its true pitch, so the case is refused here.
        """
        if x.base.type == N.ptr_to(N.INT):
            raise Diagnostic(
                "an int * cannot be subscripted in CnuasIR v0.1",
                x.line, x.col,
                "an int is 64 bits, so this needs ld and sd, which are not "
                "in the v0.1 subset; pass the buffer as a float *, or keep "
                "integer data in scalar parameters")

        base = self.expr(x.base)
        idx = self.expr(x.index)
        self.e.emit(E.op_imm("slli", SCRATCH_A, idx, 2))
        self.e.emit(E.op("add", SCRATCH_A, base, SCRATCH_A))
        self._free(x.index, idx)
        self._free(x.base, base)
        return SCRATCH_A

    def _e_unary(self, x):
        if x.op == "+":
            return self.expr(x.operand)

        src = self.expr(x.operand)

        if x.op == "-":
            if x.type == N.FLOAT:
                out = src if self._is_float_temp(src) else self._tmp_float()
                self.e.emit(E.fneg_s(out, src))
                return out
            out = src if self._is_int_temp(src) else self._tmp_int()
            self.e.emit(E.op("sub", out, E.Reg.ZERO, src))
            return out

        if x.op == "~":
            out = src if self._is_int_temp(src) else self._tmp_int()
            self.e.emit(E.op_imm("xori", out, src, -1))
            return out

        if x.op == "!":
            out = src if self._is_int_temp(src) else self._tmp_int()
            self.e.emit(E.op_imm("sltiu", out, src, 1))
            return out

        raise AssertionError("unary %r reached code generation" % x.op)

    def _e_binary(self, x):
        if x.op in ("&&", "||"):
            return self._logical(x)
        if x.op in _COMPARE:
            return self._compare(x)

        lhs = self.expr(x.lhs)
        rhs = self.expr(x.rhs)

        if x.type == N.FLOAT:
            out = self._pick_float_out(lhs, rhs)
            self.e.emit(E.fp_arith(_FLOAT_ARITH[x.op], out, lhs, rhs))
            return out

        out = self._pick_int_out(lhs, rhs)
        self.e.emit(E.op(_INT_ARITH[x.op], out, lhs, rhs))
        return out

    def _logical(self, x):
        """``&&`` and ``||`` produce 0 or 1 and do not evaluate needlessly."""
        out = self._tmp_int()
        done = Label("logicdone")
        if x.op == "&&":
            false_label = Label("logicfalse")
            self.branch_if_false(x.lhs, false_label)
            self.branch_if_false(x.rhs, false_label)
            self.e.emit(E.op_imm("addi", out, E.Reg.ZERO, 1))
            self.e.jump(done)
            self.e.place(false_label)
            self.e.emit(E.mv(out, E.Reg.ZERO))
        else:
            true_label = Label("logictrue")
            self.branch_if_true(x.lhs, true_label)
            self.branch_if_true(x.rhs, true_label)
            self.e.emit(E.mv(out, E.Reg.ZERO))
            self.e.jump(done)
            self.e.place(true_label)
            self.e.emit(E.op_imm("addi", out, E.Reg.ZERO, 1))
        self.e.place(done)
        return out

    def _compare(self, x):
        lhs = self.expr(x.lhs)
        rhs = self.expr(x.rhs)
        operand_is_float = x.lhs.type == N.FLOAT

        if operand_is_float:
            out = self._tmp_int()
            op = x.op
            if op in ("<", "<=", "=="):
                self.e.emit(E.fp_compare(_FLOAT_COMPARE[op], out, lhs, rhs))
            elif op == ">":
                self.e.emit(E.fp_compare("flt.s", out, rhs, lhs))
            elif op == ">=":
                self.e.emit(E.fp_compare("fle.s", out, rhs, lhs))
            else:                                   # !=
                self.e.emit(E.fp_compare("feq.s", out, lhs, rhs))
                self.e.emit(E.op_imm("sltiu", out, out, 1))
            self._free_float(rhs)
            self._free_float(lhs)
            return out

        out = self._pick_int_out(lhs, rhs)
        op = x.op
        if op == "<":
            self.e.emit(E.op("slt", out, lhs, rhs))
        elif op == ">":
            self.e.emit(E.op("slt", out, rhs, lhs))
        elif op == "<=":
            self.e.emit(E.op("slt", out, rhs, lhs))
            self.e.emit(E.op_imm("xori", out, out, 1))
        elif op == ">=":
            self.e.emit(E.op("slt", out, lhs, rhs))
            self.e.emit(E.op_imm("xori", out, out, 1))
        elif op == "==":
            self.e.emit(E.op("sub", out, lhs, rhs))
            self.e.emit(E.op_imm("sltiu", out, out, 1))
        else:                                       # !=
            self.e.emit(E.op("sub", out, lhs, rhs))
            self.e.emit(E.op("sltu", out, E.Reg.ZERO, out))
        return out

    def _e_assign(self, x):
        value = self.expr(x.value)
        target = x.target

        if isinstance(target, N.Index):
            # The value is computed first, because computing the address
            # uses the scratch register that a nested subscript in the value
            # would also want.
            if x.type == N.FLOAT:
                held = self._tmp_float()
                self.e.emit(E.fmv_s(held, value))
                self._free_float(value)
                addr = self._address_of_index(target)
                self.e.emit(E.fsw(held, addr, 0))
                return held
            held = self._tmp_int()
            self.e.emit(E.mv(held, value))
            self._free_int(value)
            addr = self._address_of_index(target)
            self.e.emit(E.sw(held, addr, 0))
            return held

        slot = target.sym.slot
        if x.type == N.FLOAT:
            self.e.emit(E.fmv_s(slot, value))
            self._free_float(value)
        else:
            self.e.emit(E.mv(slot, value))
            self._free_int(value)
        return slot


_INT_ARITH = {
    "+": "add", "-": "sub", "*": "mul", "/": "div", "%": "rem",
    "&": "and", "|": "or", "^": "xor", "<<": "sll", ">>": "sra",
}

_FLOAT_ARITH = {
    "+": "fadd.s", "-": "fsub.s", "*": "fmul.s", "/": "fdiv.s",
}

_FLOAT_COMPARE = {"<": "flt.s", "<=": "fle.s", "==": "feq.s"}

_COMPARE = {"<", "<=", ">", ">=", "==", "!="}

# Branch taken when the comparison holds.
_INT_BRANCH = {
    "==": "beq", "!=": "bne", "<": "blt", ">=": "bge",
}

# Branch taken when it does not, which is what an if needs.
_INT_BRANCH_INVERSE = {
    "==": "bne", "!=": "beq", "<": "bge", ">=": "blt",
}


def generate(unit):
    """Lower every kernel in ``unit``, returning name to bytes."""
    out = {}
    for k in unit.kernels:
        out[k.name] = Generator().kernel(k).to_bytes()
    return out
