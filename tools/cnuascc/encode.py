# SPDX-License-Identifier: Apache-2.0
"""RV64 instruction encoder for the CnuasIR v0.1 subset.

This is the inverse of ``tools/cnuasir/isa.py``, which decodes. The two are
written from the same specification but not from each other, and
``tools/test/test_cnuascc.py`` round trips every instruction this module can
emit back through that decoder. An encoding mistake here therefore shows up
as a decode that disagrees rather than as a kernel that quietly computes the
wrong answer, which is the failure mode worth guarding against: a wrong
immediate field still executes.

The scalar subset is covered in full. The vector subset is covered only for
the specific instructions the code generator's loop lowering (§10.4 of
docs/CnuasCC_Language.md) actually emits: the vector loads and stores, the
three elementwise arithmetic forms, the two fused multiply-add forms, the
scalar-to-vector splat, and the `vsetvli` that configures them. A kernel
that would need any other vector instruction is refused by the front end
rather than assembled here from a wider table, so extending the table
without extending the front end is deliberately not enough to widen the
language.

Field layouts follow the RISC-V unprivileged specification, volume I. The
immediate scrambling in the branch and jump forms is the part most likely to
be got wrong by hand, so those two encoders are written out in full rather
than folded together.
"""

from .errors import Diagnostic


class Reg:
    """Register numbers, named as the ABI names the decoder prints."""

    ZERO = 0
    RA = 1
    SP = 2
    GP = 3
    TP = 4
    T0, T1, T2 = 5, 6, 7
    S0, S1 = 8, 9
    A0 = 10
    T3, T4, T5, T6 = 28, 29, 30, 31


def _check_reg(n, what):
    if not isinstance(n, int) or not 0 <= n < 32:
        raise ValueError("%s register %r out of range" % (what, n))


def _fits_signed(value, bits):
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return lo <= value <= hi


# ---------------------------------------------------------------------------
# Base formats
# ---------------------------------------------------------------------------

def r_type(opcode, rd, funct3, rs1, rs2, funct7):
    _check_reg(rd, "destination")
    _check_reg(rs1, "first source")
    _check_reg(rs2, "second source")
    return (opcode | (rd << 7) | (funct3 << 12) | (rs1 << 15) |
            (rs2 << 20) | (funct7 << 25))


def i_type(opcode, rd, funct3, rs1, imm):
    _check_reg(rd, "destination")
    _check_reg(rs1, "source")
    if not _fits_signed(imm, 12):
        raise ValueError("immediate %d does not fit in 12 signed bits" % imm)
    return (opcode | (rd << 7) | (funct3 << 12) | (rs1 << 15) |
            ((imm & 0xFFF) << 20))


def s_type(opcode, funct3, rs1, rs2, imm):
    _check_reg(rs1, "base")
    _check_reg(rs2, "source")
    if not _fits_signed(imm, 12):
        raise ValueError("offset %d does not fit in 12 signed bits" % imm)
    imm &= 0xFFF
    return (opcode | ((imm & 0x1F) << 7) | (funct3 << 12) | (rs1 << 15) |
            (rs2 << 20) | ((imm >> 5) << 25))


def b_type(opcode, funct3, rs1, rs2, imm):
    """Conditional branch. The immediate is a byte offset, always even.

    Bit order in the encoding is [12|10:5] in the high field and [4:1|11] in
    the low field, which is not the order anybody guesses.
    """
    _check_reg(rs1, "first source")
    _check_reg(rs2, "second source")
    if imm & 1:
        raise ValueError("branch offset %d is odd" % imm)
    if not _fits_signed(imm, 13):
        raise ValueError("branch offset %d is out of range" % imm)
    imm &= 0x1FFF
    bit12 = (imm >> 12) & 1
    bit11 = (imm >> 11) & 1
    bits10_5 = (imm >> 5) & 0x3F
    bits4_1 = (imm >> 1) & 0xF
    return (opcode | (bit11 << 7) | (bits4_1 << 8) | (funct3 << 12) |
            (rs1 << 15) | (rs2 << 20) | (bits10_5 << 25) | (bit12 << 31))


def u_type(opcode, rd, imm):
    """Upper immediate. ``imm`` is the raw 20-bit field, not shifted."""
    _check_reg(rd, "destination")
    if not 0 <= imm < (1 << 20):
        raise ValueError("upper immediate %d out of range" % imm)
    return opcode | (rd << 7) | (imm << 12)


def j_type(opcode, rd, imm):
    """Jump. Immediate bit order is [20|10:1|11|19:12]."""
    _check_reg(rd, "destination")
    if imm & 1:
        raise ValueError("jump offset %d is odd" % imm)
    if not _fits_signed(imm, 21):
        raise ValueError("jump offset %d is out of range" % imm)
    imm &= 0x1FFFFF
    bit20 = (imm >> 20) & 1
    bits10_1 = (imm >> 1) & 0x3FF
    bit11 = (imm >> 11) & 1
    bits19_12 = (imm >> 12) & 0xFF
    return (opcode | (rd << 7) | (bits19_12 << 12) | (bit11 << 20) |
            (bits10_1 << 21) | (bit20 << 31))


# ---------------------------------------------------------------------------
# Integer register-register, opcode 0x33
# ---------------------------------------------------------------------------

_OP = 0x33

_OP_TABLE = {
    "add":  (0x0, 0x00),
    "sub":  (0x0, 0x20),
    "sll":  (0x1, 0x00),
    "slt":  (0x2, 0x00),
    "sltu": (0x3, 0x00),
    "xor":  (0x4, 0x00),
    "srl":  (0x5, 0x00),
    "sra":  (0x5, 0x20),
    "or":   (0x6, 0x00),
    "and":  (0x7, 0x00),
    # M extension
    "mul":  (0x0, 0x01),
    "mulh": (0x1, 0x01),
    "div":  (0x4, 0x01),
    "divu": (0x5, 0x01),
    "rem":  (0x6, 0x01),
    "remu": (0x7, 0x01),
}


def op(mnemonic, rd, rs1, rs2):
    funct3, funct7 = _OP_TABLE[mnemonic]
    return r_type(_OP, rd, funct3, rs1, rs2, funct7)


# ---------------------------------------------------------------------------
# Integer register-immediate, opcode 0x13
# ---------------------------------------------------------------------------

_OP_IMM = 0x13

_OP_IMM_TABLE = {
    "addi":  0x0,
    "slti":  0x2,
    "sltiu": 0x3,
    "xori":  0x4,
    "ori":   0x6,
    "andi":  0x7,
}

_SHIFT_TABLE = {
    # RV64 shift immediates take six bits, so the funct7 field carries only
    # its top six bits and bit 25 belongs to the shift amount.
    "slli": (0x1, 0x00),
    "srli": (0x5, 0x00),
    "srai": (0x5, 0x10),
}


def op_imm(mnemonic, rd, rs1, imm):
    if mnemonic in _SHIFT_TABLE:
        funct3, top = _SHIFT_TABLE[mnemonic]
        if not 0 <= imm < 64:
            raise ValueError("shift amount %d out of range for RV64" % imm)
        _check_reg(rd, "destination")
        _check_reg(rs1, "source")
        return (_OP_IMM | (rd << 7) | (funct3 << 12) | (rs1 << 15) |
                (imm << 20) | (top << 26))
    return i_type(_OP_IMM, rd, _OP_IMM_TABLE[mnemonic], rs1, imm)


def lui(rd, imm):
    return u_type(0x37, rd, imm)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def lw(rd, rs1, offset):
    return i_type(0x03, rd, 0x2, rs1, offset)


def sw(rs2, rs1, offset):
    return s_type(0x23, 0x2, rs1, rs2, offset)


def flw(rd, rs1, offset):
    return i_type(0x07, rd, 0x2, rs1, offset)


def fsw(rs2, rs1, offset):
    return s_type(0x27, 0x2, rs1, rs2, offset)


# ---------------------------------------------------------------------------
# Control transfer
# ---------------------------------------------------------------------------

_BRANCH_TABLE = {
    "beq":  0x0,
    "bne":  0x1,
    "blt":  0x4,
    "bge":  0x5,
    "bltu": 0x6,
    "bgeu": 0x7,
}


def branch(mnemonic, rs1, rs2, offset):
    return b_type(0x63, _BRANCH_TABLE[mnemonic], rs1, rs2, offset)


def jal(rd, offset):
    return j_type(0x6F, rd, offset)


def jalr(rd, rs1, offset):
    return i_type(0x67, rd, 0x0, rs1, offset)


def ret():
    """``jr ra``, which is how a kernel returns to the interpreter."""
    return jalr(Reg.ZERO, Reg.RA, 0)


# ---------------------------------------------------------------------------
# Scalar floating point, opcode 0x53. Single precision only, so fmt is 00.
# ---------------------------------------------------------------------------

_OP_FP = 0x53
_RM_DYN = 0x7
_RM_RTZ = 0x1

_FP_ARITH = {
    "fadd.s": 0x00,
    "fsub.s": 0x04,
    "fmul.s": 0x08,
    "fdiv.s": 0x0C,
}

_FP_SIGN = {
    "fsgnj.s":  0x0,
    "fsgnjn.s": 0x1,
    "fsgnjx.s": 0x2,
}

_FP_MINMAX = {
    "fmin.s": 0x0,
    "fmax.s": 0x1,
}

_FP_COMPARE = {
    "fle.s": 0x0,
    "flt.s": 0x1,
    "feq.s": 0x2,
}


def fp_arith(mnemonic, rd, rs1, rs2):
    return r_type(_OP_FP, rd, _RM_DYN, rs1, rs2, _FP_ARITH[mnemonic])


def fp_sign(mnemonic, rd, rs1, rs2):
    return r_type(_OP_FP, rd, _FP_SIGN[mnemonic], rs1, rs2, 0x10)


def fp_minmax(mnemonic, rd, rs1, rs2):
    return r_type(_OP_FP, rd, _FP_MINMAX[mnemonic], rs1, rs2, 0x14)


def fp_compare(mnemonic, rd, rs1, rs2):
    """Compare two floats into an integer register."""
    return r_type(_OP_FP, rd, _FP_COMPARE[mnemonic], rs1, rs2, 0x50)


def fsqrt_s(rd, rs1):
    return r_type(_OP_FP, rd, _RM_DYN, rs1, 0, 0x2C)


def fcvt_s_w(rd, rs1):
    """Signed 32-bit integer to float."""
    return r_type(_OP_FP, rd, _RM_DYN, rs1, 0, 0x68)


def fcvt_w_s(rd, rs1):
    """Float to signed 32-bit integer, truncating, as C requires."""
    return r_type(_OP_FP, rd, _RM_RTZ, rs1, 0, 0x60)


# ---------------------------------------------------------------------------
# Pseudo-instructions expanded here so the generator does not repeat them
# ---------------------------------------------------------------------------

def li(rd, value):
    """Materialise a 64-bit constant.

    Twelve signed bits go in one ``addi``. Anything that fits in 32 signed
    bits takes the ``lui``/``addi`` pair, with the carry correction that a
    sign extended low half needs. Wider constants are built by shifting,
    which costs more instructions but keeps the generator free of a constant
    pool it would otherwise have to place and address.

    This deliberately differs from the expansion GNU as chooses. Given
    ``li t0,2048`` binutils emits ``lui`` followed by ``addiw``, because the
    word form makes the sign extension explicit on RV64. ``addiw`` is one of
    the RV64 word forms that CnuasIR v0.1 places out of scope, so the
    validator rejects it and the interpreter would refuse the object. The
    ``addi`` used here gives the same 64-bit result whenever the value fits
    in 32 signed bits, which is the only case that reaches this path, since
    ``lui`` already sign extends its result.

    The wide path shifts eleven bits at a time rather than twelve. ``ori``
    takes a signed twelve bit immediate, so a twelve bit chunk of 0x800 or
    more would encode as a negative number and set every high bit.
    """
    value &= (1 << 64) - 1
    if value >= (1 << 63):
        signed = value - (1 << 64)
    else:
        signed = value

    if _fits_signed(signed, 12):
        return [op_imm("addi", rd, Reg.ZERO, signed)]

    if _fits_signed(signed, 32):
        low = signed & 0xFFF
        if low >= 0x800:
            low -= 0x1000          # addi will sign extend, so pre-compensate
        high = (signed - low) >> 12
        # ``lui`` sign extends from bit 31 on RV64, so the pair is only
        # correct when the upper part is still in signed 32-bit range. It is
        # not for values just below 2^31, where the carry out of the low half
        # pushes the upper part to 0x80000000 and the sign extension turns a
        # positive constant negative. GNU as reaches for ``addiw`` at exactly
        # this point; the word forms are out of subset, so the shift path
        # below is used instead. The result is checked rather than assumed.
        upper = (high << 12) & 0xFFFFFFFF
        if upper & 0x80000000:
            upper -= 1 << 32
        if upper + low == signed:
            words = [lui(rd, high & 0xFFFFF)]
            if low:
                words.append(op_imm("addi", rd, rd, low))
            return words

    chunks = []
    remaining = value
    while remaining:
        chunks.append(remaining & 0x7FF)
        remaining >>= 11
    chunks.reverse()

    words = [op_imm("addi", rd, Reg.ZERO, chunks[0])]
    for chunk in chunks[1:]:
        words.append(op_imm("slli", rd, rd, 11))
        if chunk:
            words.append(op_imm("ori", rd, rd, chunk))
    return words


def mv(rd, rs):
    return op_imm("addi", rd, rs, 0)


def fmv_s(rd, rs):
    return fp_sign("fsgnj.s", rd, rs, rs)


def fneg_s(rd, rs):
    return fp_sign("fsgnjn.s", rd, rs, rs)


# ---------------------------------------------------------------------------
# Vector subset. Only the instructions the code generator's canonical for
# loop lowering (docs/CnuasCC_Language.md §10.4) actually emits. Extending
# the table without extending the front end will not widen the language:
# the code generator has no path that reaches, for example, ``vsub.vv``,
# and the parser has no syntax for a program to request one.
#
# All vector instructions are unmasked and hold vtype fixed at
# ``e32,m1,ta,ma``, so the mask and vtype fields are baked into the helpers
# rather than passed as arguments. This is the one configuration the
# interpreter accepts (docs/CnuasIR.md §2).
# ---------------------------------------------------------------------------

# vtype immediate for e32,m1,ta,ma: vsew=2 (SEW=32) in bits 3:5, vlmul=0
# (LMUL=1) in bits 0:2, vta=1 in bit 6, vma=1 in bit 7. All other bits zero.
VTYPE_E32M1_TA_MA = 0xD0

# Named funct3 values for the OP-V major opcode, so that the encoders below
# read as they do in the RVV manual.
_OPIVV = 0
_OPFVV = 1
_OPMVV = 2
_OPIVX = 4
_OPFVF = 5
_OPCFG = 7

# Unmasked; the mask bit is inverted with respect to the mnemonic, which
# spells the masked form with ``,v0.t``.
_VM_UNMASKED = 1


class VReg:
    """Vector register numbers.

    ``V0`` is reserved as the mask register in RVV, and none of the code
    generator's emissions use masked forms, so the code generator's vector
    register pool starts at ``V1`` to leave the mask alone.
    """

    def __init__(self):
        raise TypeError("VReg is a namespace")


for _i in range(32):
    setattr(VReg, "V%d" % _i, _i)


def _check_vreg(n, what):
    if not isinstance(n, int) or not 0 <= n < 32:
        raise ValueError("%s vector register %r out of range" % (what, n))


def _v_type(f6, vm, vs2, vs1, f3, vd):
    _check_vreg(vd, "destination")
    _check_vreg(vs2, "second vector source")
    _check_reg(vs1, "vector rs1 field")
    if not 0 <= f6 < 64:
        raise ValueError("funct6 %d out of range" % f6)
    return (0x57 | (vd << 7) | (f3 << 12) | (vs1 << 15) | (vs2 << 20) |
            ((vm & 1) << 25) | (f6 << 26))


def vsetvli(rd, rs1, vtype=VTYPE_E32M1_TA_MA):
    """``vsetvli rd, rs1, e32,m1,ta,ma``.

    The RVV convention that ``rs1 == x0`` with ``rd != x0`` asks for VLMAX
    is honoured by the interpreter and the FPGA fabric. Both call sites in
    the code generator write ``x0`` there when they want the whole vector,
    and pass the remaining count when they want the tail-safe minimum.
    """
    _check_reg(rd, "destination")
    _check_reg(rs1, "source")
    if not 0 <= vtype < (1 << 11):
        raise ValueError("vtype %d does not fit in 11 bits" % vtype)
    return (0x57 | (rd << 7) | (_OPCFG << 12) | (rs1 << 15) |
            (vtype << 20))


def vle32_v(vd, rs1):
    """Unit stride load, 32-bit elements. ``vle32.v vd, (rs1)``."""
    _check_vreg(vd, "destination")
    _check_reg(rs1, "base")
    return (0x07 | (vd << 7) | (6 << 12) | (rs1 << 15) |
            (_VM_UNMASKED << 25))


def vse32_v(vs3, rs1):
    """Unit stride store, 32-bit elements. ``vse32.v vs3, (rs1)``."""
    _check_vreg(vs3, "source")
    _check_reg(rs1, "base")
    return (0x27 | (vs3 << 7) | (6 << 12) | (rs1 << 15) |
            (_VM_UNMASKED << 25))


def vfadd_vv(vd, vs2, vs1):
    return _v_type(0x00, _VM_UNMASKED, vs2, vs1, _OPFVV, vd)


def vfsub_vv(vd, vs2, vs1):
    return _v_type(0x02, _VM_UNMASKED, vs2, vs1, _OPFVV, vd)


def vfmul_vv(vd, vs2, vs1):
    return _v_type(0x24, _VM_UNMASKED, vs2, vs1, _OPFVV, vd)


def vfmacc_vv(vd, vs1, vs2):
    """``vfmacc.vv vd, vs1, vs2`` computes ``vd += vs1 * vs2``.

    The operand order differs from the ordinary ``vv`` forms because ``vd``
    is read as well as written. The C encoder next door (encode.h) takes
    the same care, and for the same reason.
    """
    return _v_type(0x2C, _VM_UNMASKED, vs2, vs1, _OPFVV, vd)


def vfmacc_vf(vd, fs1, vs2):
    """``vfmacc.vf vd, fs1, vs2`` computes ``vd += fs1 * vs2``.

    ``fs1`` is a scalar float register and is splatted implicitly by the
    hardware. This is the instruction the SAXPY example in
    docs/CnuasIR.md §8 depends on; without it a scalar coefficient could
    not enter a vector loop without a separate splat.
    """
    return _v_type(0x2C, _VM_UNMASKED, vs2, fs1, _OPFVF, vd)


def vfmv_v_f(vd, fs1):
    """``vfmv.v.f vd, fs1`` splats a scalar float into every lane.

    Encoded as ``vmv.v.f`` in the RVV table, which shares funct6 0x17 with
    ``vmerge.vvm`` and ``vmv.v.x``; the three are told apart by the funct3
    and the mask bit. Here the form is unmasked with vs2=0, which is the
    splat.
    """
    return _v_type(0x17, _VM_UNMASKED, 0, fs1, _OPFVF, vd)


__all__ = [
    "Reg", "VReg", "Diagnostic", "r_type", "i_type", "s_type", "b_type",
    "u_type", "j_type", "op", "op_imm", "lui", "lw", "sw", "flw", "fsw",
    "branch", "jal", "jalr", "ret", "fp_arith", "fp_sign", "fp_minmax",
    "fp_compare", "fsqrt_s", "fcvt_s_w", "fcvt_w_s", "li", "mv", "fmv_s",
    "fneg_s",
    "VTYPE_E32M1_TA_MA", "vsetvli", "vle32_v", "vse32_v",
    "vfadd_vv", "vfsub_vv", "vfmul_vv", "vfmacc_vv", "vfmacc_vf",
    "vfmv_v_f",
]
