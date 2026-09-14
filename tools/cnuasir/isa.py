# SPDX-License-Identifier: Apache-2.0
"""The CnuasIR v0.1 instruction subset: decoder and membership test.

One table serves both ``cnuasir-validate`` and ``cnuasir-dis``. Keeping them
apart would let a program disassemble cleanly yet fail validation, or worse
pass validation and then disassemble as something else, and the two tools
exist precisely to agree with each other.

Scope is docs/CnuasIR.md section 2. Anything outside it decodes to None,
which is what the validator reports and what the interpreter is entitled to
reject with cnuasErrorNotSupported.

Encodings here were taken from GNU binutils 2.42 rather than written from
the specification by hand, and ``tools/test/test_cnuasir_tools.py``
cross-checks every mnemonic against ``riscv64-unknown-elf-objdump`` when a
RISC-V toolchain is present, so the table is checked against a real
assembler rather than against my reading of the manual.
"""

# Register names as objdump prints them, so output can be diffed directly
# against the reference disassembler.
XREG = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
]

FREG = [
    "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
    "fs0", "fs1", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5",
    "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7",
    "fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
]

SEW = {0: "e8", 1: "e16", 2: "e32", 3: "e64"}
LMUL = {0: "m1", 1: "m2", 2: "m4", 3: "m8", 5: "mf8", 6: "mf4", 7: "mf2"}

# The only vtype configuration CnuasIR v0.1 admits.
_SEW_32 = 2
_LMUL_1 = 0

# funct3 values in the OP-V major opcode.
OPIVV, OPFVV, OPMVV, OPIVI, OPIVX, OPFVF, OPMVX, OPCFG = range(8)


class Insn:
    """A decoded instruction."""

    __slots__ = ("mnemonic", "operands", "word", "offset")

    def __init__(self, mnemonic, operands, word, offset):
        self.mnemonic = mnemonic
        self.operands = operands
        self.word = word
        self.offset = offset

    def __str__(self):
        if self.operands:
            return "%s\t%s" % (self.mnemonic, self.operands)
        return self.mnemonic

    def __repr__(self):
        return "Insn(%r, %r)" % (self.mnemonic, self.operands)


def _x(n):
    return XREG[n & 31]


def _f(n):
    return FREG[n & 31]


def _v(n):
    return "v%d" % (n & 31)


def _sign_extend(value, bits):
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def _vtype_str(vtypei):
    """Render a vtype immediate, or None if it is outside the subset.

    CnuasIR v0.1 is SEW=32 and LMUL=1 only, tail agnostic and mask
    agnostic (docs/CnuasIR.md section 2). Every other vtype is a legal RVV
    encoding that this subset does not cover, so it is refused here rather
    than printed. That matters more than it looks: an interpreter written
    against the subset keeps one element width and one register grouping,
    and a vsetvli asking for e64 or m4 would silently reinterpret every
    later instruction in the program.
    """
    vlmul = vtypei & 7
    vsew = (vtypei >> 3) & 7
    vta = (vtypei >> 6) & 1
    vma = (vtypei >> 7) & 1
    if vsew != _SEW_32 or vlmul != _LMUL_1:
        return None
    if not vta or not vma:
        return None
    return "%s,%s,%s,%s" % (SEW[vsew], LMUL[vlmul],
                            "ta" if vta else "tu",
                            "ma" if vma else "mu")


def _mask_suffix(vm):
    """RVV prints a trailing v0.t on a masked instruction."""
    return "" if vm else ",v0.t"


# --------------------------------------------------------------------------
# Vector arithmetic, the OP-V major opcode (0x57)
#
# Keyed by (funct6, funct3). The value is a mnemonic and an operand shape.
# Shapes differ because RVV is not uniform: an ordinary binary op prints
# vd,vs2,vs1 while a fused multiply add prints vd,vs1,vs2, since it reads
# and writes vd.
# --------------------------------------------------------------------------
_VEC_OPS = {
    (0b000000, OPIVV): ("vadd.vv", "vv"),
    (0b000010, OPIVV): ("vsub.vv", "vv"),
    (0b100101, OPMVV): ("vmul.vv", "vv"),
    (0b000000, OPIVX): ("vadd.vx", "vx"),
    (0b100101, OPMVX): ("vmul.vx", "vx"),

    (0b000000, OPFVV): ("vfadd.vv", "vv"),
    (0b000010, OPFVV): ("vfsub.vv", "vv"),
    (0b100100, OPFVV): ("vfmul.vv", "vv"),
    (0b101100, OPFVV): ("vfmacc.vv", "fma_vv"),
    (0b101110, OPFVV): ("vfmsac.vv", "fma_vv"),
    (0b101100, OPFVF): ("vfmacc.vf", "fma_vf"),

    (0b000001, OPFVV): ("vfredusum.vs", "vv"),

    (0b011011, OPFVV): ("vmflt.vv", "vv"),
    (0b011000, OPFVV): ("vmfeq.vv", "vv"),
    (0b011000, OPMVV): ("vmandn.mm", "mm"),
}

# funct6 0b010111 is shared by vmerge and the splats, told apart by the
# mask bit and vs2. Handled explicitly below rather than in the table.
_F6_MERGE_MV = 0b010111
_F6_VWXUNARY = 0b010000


def _decode_opv(insn, offset):
    funct6 = (insn >> 26) & 0x3F
    vm = (insn >> 25) & 1
    vs2 = (insn >> 20) & 0x1F
    vs1 = (insn >> 15) & 0x1F
    funct3 = (insn >> 12) & 7
    vd = (insn >> 7) & 0x1F

    if funct3 == OPCFG:
        return _decode_vsetvl(insn, offset)

    if funct6 == _F6_MERGE_MV:
        if vm == 0 and funct3 == OPIVV:
            return Insn("vmerge.vvm", "%s,%s,%s,v0"
                        % (_v(vd), _v(vs2), _v(vs1)), insn, offset)
        # The splats are the unmasked form with vs2 tied to zero. A
        # nonzero vs2 here is vmv.v.v or a reserved encoding, neither of
        # which is in the subset.
        if vm == 1 and vs2 == 0:
            if funct3 == OPIVX:
                return Insn("vmv.v.x", "%s,%s" % (_v(vd), _x(vs1)),
                            insn, offset)
            if funct3 == OPFVF:
                return Insn("vfmv.v.f", "%s,%s" % (_v(vd), _f(vs1)),
                            insn, offset)
        return None

    if funct6 == _F6_VWXUNARY and vm == 1 and vs1 == 0:
        # Element zero extracted to a scalar register. rd occupies the vd
        # field, and vs2 is the vector source, so the operand order is the
        # reverse of everything else here.
        if funct3 == OPMVV:
            return Insn("vmv.x.s", "%s,%s" % (_x(vd), _v(vs2)), insn, offset)
        if funct3 == OPFVV:
            return Insn("vfmv.f.s", "%s,%s" % (_f(vd), _v(vs2)), insn, offset)
        return None

    entry = _VEC_OPS.get((funct6, funct3))
    if entry is None:
        return None
    mnemonic, shape = entry

    if shape == "vv":
        ops = "%s,%s,%s%s" % (_v(vd), _v(vs2), _v(vs1), _mask_suffix(vm))
    elif shape == "vx":
        ops = "%s,%s,%s%s" % (_v(vd), _v(vs2), _x(vs1), _mask_suffix(vm))
    elif shape == "fma_vv":
        ops = "%s,%s,%s%s" % (_v(vd), _v(vs1), _v(vs2), _mask_suffix(vm))
    elif shape == "fma_vf":
        ops = "%s,%s,%s%s" % (_v(vd), _f(vs1), _v(vs2), _mask_suffix(vm))
    elif shape == "mm":
        # Mask register logic is never itself masked.
        if vm == 0:
            return None
        ops = "%s,%s,%s" % (_v(vd), _v(vs2), _v(vs1))
    else:
        return None

    return Insn(mnemonic, ops, insn, offset)


def _decode_vsetvl(insn, offset):
    rd = (insn >> 7) & 0x1F
    rs1 = (insn >> 15) & 0x1F

    if (insn >> 31) & 1 == 0:
        vtype = _vtype_str((insn >> 20) & 0x7FF)
        if vtype is None:
            return None
        return Insn("vsetvli", "%s,%s,%s" % (_x(rd), _x(rs1), vtype),
                    insn, offset)

    if (insn >> 30) & 3 == 3:
        vtype = _vtype_str((insn >> 20) & 0x3FF)
        if vtype is None:
            return None
        return Insn("vsetivli", "%s,%d,%s" % (_x(rd), rs1, vtype),
                    insn, offset)

    if (insn >> 25) & 0x7F == 0b1000000:
        rs2 = (insn >> 20) & 0x1F
        return Insn("vsetvl", "%s,%s,%s" % (_x(rd), _x(rs1), _x(rs2)),
                    insn, offset)

    return None


# --------------------------------------------------------------------------
# Vector and scalar loads share major opcode 0x07, stores share 0x27.
# funct3 is the width field: 2 is the scalar 32-bit form (flw/fsw) and 6 is
# the vector 32-bit form. Nothing else is in the subset.
# --------------------------------------------------------------------------
_WIDTH_SCALAR_32 = 2
_WIDTH_VECTOR_32 = 6

_MOP_UNIT = 0
_MOP_STRIDED = 2


def _decode_load_fp(insn, offset):
    funct3 = (insn >> 12) & 7
    rd = (insn >> 7) & 0x1F
    rs1 = (insn >> 15) & 0x1F

    if funct3 == _WIDTH_SCALAR_32:
        imm = _sign_extend((insn >> 20) & 0xFFF, 12)
        return Insn("flw", "%s,%d(%s)" % (_f(rd), imm, _x(rs1)), insn, offset)

    if funct3 != _WIDTH_VECTOR_32:
        return None

    nf = (insn >> 29) & 7
    mew = (insn >> 28) & 1
    mop = (insn >> 26) & 3
    vm = (insn >> 25) & 1
    if nf != 0 or mew != 0:
        return None  # segment and extended width loads are out of scope

    if mop == _MOP_UNIT:
        if (insn >> 20) & 0x1F != 0:
            return None  # vle32ff, vlm and the whole register forms
        return Insn("vle32.v", "%s,(%s)%s"
                    % (_v(rd), _x(rs1), _mask_suffix(vm)), insn, offset)
    if mop == _MOP_STRIDED:
        rs2 = (insn >> 20) & 0x1F
        return Insn("vlse32.v", "%s,(%s),%s%s"
                    % (_v(rd), _x(rs1), _x(rs2), _mask_suffix(vm)),
                    insn, offset)
    return None  # indexed forms are gather/scatter, explicitly out of scope


def _decode_store_fp(insn, offset):
    funct3 = (insn >> 12) & 7
    rs1 = (insn >> 15) & 0x1F
    vs3 = (insn >> 7) & 0x1F

    if funct3 == _WIDTH_SCALAR_32:
        imm = _sign_extend((((insn >> 25) & 0x7F) << 5) | ((insn >> 7) & 0x1F),
                           12)
        rs2 = (insn >> 20) & 0x1F
        return Insn("fsw", "%s,%d(%s)" % (_f(rs2), imm, _x(rs1)), insn, offset)

    if funct3 != _WIDTH_VECTOR_32:
        return None

    nf = (insn >> 29) & 7
    mew = (insn >> 28) & 1
    mop = (insn >> 26) & 3
    vm = (insn >> 25) & 1
    if nf != 0 or mew != 0:
        return None

    if mop == _MOP_UNIT:
        if (insn >> 20) & 0x1F != 0:
            return None
        return Insn("vse32.v", "%s,(%s)%s"
                    % (_v(vs3), _x(rs1), _mask_suffix(vm)), insn, offset)
    if mop == _MOP_STRIDED:
        rs2 = (insn >> 20) & 0x1F
        return Insn("vsse32.v", "%s,(%s),%s%s"
                    % (_v(vs3), _x(rs1), _x(rs2), _mask_suffix(vm)),
                    insn, offset)
    return None


# --------------------------------------------------------------------------
# Scalar integer, RV64I and the M extension
# --------------------------------------------------------------------------
_OP_ALU = {
    (0b000, 0b0000000): "add",
    (0b001, 0b0000000): "sll",
    (0b010, 0b0000000): "slt",
    (0b011, 0b0000000): "sltu",
    (0b100, 0b0000000): "xor",
    (0b101, 0b0000000): "srl",
    (0b110, 0b0000000): "or",
    (0b111, 0b0000000): "and",
    (0b000, 0b0100000): "sub",
    (0b101, 0b0100000): "sra",
    (0b000, 0b0000001): "mul",
    (0b001, 0b0000001): "mulh",
    (0b100, 0b0000001): "div",
    (0b101, 0b0000001): "divu",
    (0b110, 0b0000001): "rem",
    (0b111, 0b0000001): "remu",
}


def _decode_op(insn, offset):
    funct3 = (insn >> 12) & 7
    funct7 = (insn >> 25) & 0x7F
    name = _OP_ALU.get((funct3, funct7))
    if name is None:
        return None
    return Insn(name, "%s,%s,%s" % (_x((insn >> 7) & 0x1F),
                                    _x((insn >> 15) & 0x1F),
                                    _x((insn >> 20) & 0x1F)), insn, offset)


def _decode_op_imm(insn, offset):
    funct3 = (insn >> 12) & 7
    rd = _x((insn >> 7) & 0x1F)
    rs1 = _x((insn >> 15) & 0x1F)

    _IMM_ALU = {0b000: "addi", 0b010: "slti", 0b011: "sltiu",
                0b100: "xori", 0b110: "ori", 0b111: "andi"}

    name = _IMM_ALU.get(funct3)
    if name is not None:
        imm = _sign_extend((insn >> 20) & 0xFFF, 12)
        return Insn(name, "%s,%s,%d" % (rd, rs1, imm), insn, offset)

    # RV64 shifts take a 6-bit amount, so the discriminating field is
    # funct6 rather than funct7.
    shamt = (insn >> 20) & 0x3F
    funct6 = (insn >> 26) & 0x3F
    if funct3 == 0b001 and funct6 == 0:
        return Insn("slli", "%s,%s,0x%x" % (rd, rs1, shamt), insn, offset)
    if funct3 == 0b101 and funct6 == 0:
        return Insn("srli", "%s,%s,0x%x" % (rd, rs1, shamt), insn, offset)
    if funct3 == 0b101 and funct6 == 0b010000:
        return Insn("srai", "%s,%s,0x%x" % (rd, rs1, shamt), insn, offset)
    return None


_BRANCH = {0b000: "beq", 0b001: "bne", 0b100: "blt", 0b101: "bge",
           0b110: "bltu", 0b111: "bgeu"}


def _decode_branch(insn, offset):
    funct3 = (insn >> 12) & 7
    name = _BRANCH.get(funct3)
    if name is None:
        return None
    imm = (((insn >> 31) & 1) << 12) | (((insn >> 7) & 1) << 11) | \
          (((insn >> 25) & 0x3F) << 5) | (((insn >> 8) & 0xF) << 1)
    target = offset + _sign_extend(imm, 13)
    return Insn(name, "%s,%s,0x%x" % (_x((insn >> 15) & 0x1F),
                                      _x((insn >> 20) & 0x1F), target),
                insn, offset)


def _decode_jal(insn, offset):
    imm = (((insn >> 31) & 1) << 20) | (((insn >> 12) & 0xFF) << 12) | \
          (((insn >> 20) & 1) << 11) | (((insn >> 21) & 0x3FF) << 1)
    target = offset + _sign_extend(imm, 21)
    return Insn("jal", "%s,0x%x" % (_x((insn >> 7) & 0x1F), target),
                insn, offset)


def _decode_jalr(insn, offset):
    if (insn >> 12) & 7 != 0:
        return None
    imm = _sign_extend((insn >> 20) & 0xFFF, 12)
    return Insn("jalr", "%s,%d(%s)" % (_x((insn >> 7) & 0x1F), imm,
                                       _x((insn >> 15) & 0x1F)), insn, offset)


def _decode_lui(insn, offset):
    return Insn("lui", "%s,0x%x" % (_x((insn >> 7) & 0x1F),
                                    (insn >> 12) & 0xFFFFF), insn, offset)


def _decode_load(insn, offset):
    if (insn >> 12) & 7 != 0b010:
        return None  # only lw is in the subset
    imm = _sign_extend((insn >> 20) & 0xFFF, 12)
    return Insn("lw", "%s,%d(%s)" % (_x((insn >> 7) & 0x1F), imm,
                                     _x((insn >> 15) & 0x1F)), insn, offset)


def _decode_store(insn, offset):
    if (insn >> 12) & 7 != 0b010:
        return None  # only sw
    imm = _sign_extend((((insn >> 25) & 0x7F) << 5) | ((insn >> 7) & 0x1F), 12)
    return Insn("sw", "%s,%d(%s)" % (_x((insn >> 20) & 0x1F), imm,
                                     _x((insn >> 15) & 0x1F)), insn, offset)


# --------------------------------------------------------------------------
# Scalar floating point, the F extension. Single precision only.
# --------------------------------------------------------------------------
_ROUND = {0: "rne", 1: "rtz", 2: "rdn", 3: "rup", 4: "rmm", 7: None}


# funct7 values whose funct3 field selects a mode rather than a rounding
# mode. They must be decoded before the rounding mode is validated,
# because fsgnjx.s and feq.s use selector 2, which is also rdn.
_FP_SGNJ = {0: "fsgnj.s", 1: "fsgnjn.s", 2: "fsgnjx.s"}
_FP_MINMAX = {0: "fmin.s", 1: "fmax.s"}
_FP_CMP = {0: "fle.s", 1: "flt.s", 2: "feq.s"}

_FP_ARITH = {
    0b0000000: "fadd.s",
    0b0000100: "fsub.s",
    0b0001000: "fmul.s",
    0b0001100: "fdiv.s",
}


def _decode_op_fp(insn, offset):
    funct7 = (insn >> 25) & 0x7F
    rd = (insn >> 7) & 0x1F
    rs1 = (insn >> 15) & 0x1F
    rs2 = (insn >> 20) & 0x1F
    rm = (insn >> 12) & 7

    if funct7 == 0b0010000:
        name = _FP_SGNJ.get(rm)
        if name is None:
            return None
        return Insn(name, "%s,%s,%s" % (_f(rd), _f(rs1), _f(rs2)),
                    insn, offset)
    if funct7 == 0b0010100:
        name = _FP_MINMAX.get(rm)
        if name is None:
            return None
        return Insn(name, "%s,%s,%s" % (_f(rd), _f(rs1), _f(rs2)),
                    insn, offset)
    if funct7 == 0b1010000:
        # The comparisons write an integer register, so rd is an x name.
        name = _FP_CMP.get(rm)
        if name is None:
            return None
        return Insn(name, "%s,%s,%s" % (_x(rd), _f(rs1), _f(rs2)),
                    insn, offset)

    if rm not in _ROUND:
        return None
    suffix = "" if _ROUND[rm] is None else "," + _ROUND[rm]

    name = _FP_ARITH.get(funct7)
    if name is not None:
        return Insn(name, "%s,%s,%s%s" % (_f(rd), _f(rs1), _f(rs2),
                                          suffix), insn, offset)
    if funct7 == 0b0101100 and rs2 == 0:
        return Insn("fsqrt.s", "%s,%s%s" % (_f(rd), _f(rs1), suffix),
                    insn, offset)
    if funct7 == 0b1101000 and rs2 == 0:
        return Insn("fcvt.s.w", "%s,%s%s" % (_f(rd), _x(rs1), suffix),
                    insn, offset)
    if funct7 == 0b1100000 and rs2 == 0:
        return Insn("fcvt.w.s", "%s,%s%s" % (_x(rd), _f(rs1), suffix),
                    insn, offset)
    return None


_MAJOR = {
    0x57: _decode_opv,
    0x07: _decode_load_fp,
    0x27: _decode_store_fp,
    0x53: _decode_op_fp,
    0x33: _decode_op,
    0x13: _decode_op_imm,
    0x63: _decode_branch,
    0x6F: _decode_jal,
    0x67: _decode_jalr,
    0x37: _decode_lui,
    0x03: _decode_load,
    0x23: _decode_store,
}


def decode(word, offset=0):
    """Decode one 32-bit instruction.

    Returns an Insn, or None when the word is not in the CnuasIR v0.1
    subset. A None covers both "not a valid RISC-V instruction" and "valid
    RISC-V but deliberately out of scope"; the validator does not need to
    tell those apart, since the interpreter refuses both.
    """
    if word & 3 != 3:
        return None  # a compressed instruction; the C extension is out of scope
    return _MAJOR.get(word & 0x7F, lambda *_: None)(word, offset)


def disassemble(code, base=0):
    """Decode a byte stream, yielding (offset, word, Insn or None)."""
    if len(code) % 4:
        raise ValueError("instruction stream of %u bytes is not a multiple "
                         "of 4" % len(code))
    for i in range(0, len(code), 4):
        word = int.from_bytes(code[i:i + 4], "little")
        offset = base + i
        yield offset, word, decode(word, offset)
