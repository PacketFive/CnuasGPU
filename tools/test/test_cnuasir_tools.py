#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests for the CnuasIR host tools (roadmap milestone 6.4b).

Four groups, in increasing order of how much they can catch.

1. The object format against hand built byte arrays, mirroring
   lib/test/cnuasir_object_smoke.c so the Python and C parsers are known to
   reject the same things. A packer that disagreed with the interpreter's
   parser would produce files that fail only at run time.

2. Every constant in tools/cnuasir/objfmt.py against the C header it
   restates, by parsing lib/cnuasir/cnuasir.h. The format is written down
   twice and this is what stops the copies drifting.

3. The instruction decoder against literal encodings, for the subset table
   itself.

4. The decoder against riscv64-unknown-elf-objdump over an assembled
   corpus, when a RISC-V toolchain is present. This is the only check that
   can catch a mnemonic I got wrong in the same way in both the table and
   the expectation, so it is the one that matters most; it skips rather
   than fails when the toolchain is absent.

Exit status is 0 on success, 1 on failure. There is no test framework
dependency, because nothing else in this repository has one.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)

from cnuasir import isa, objfmt  # noqa: E402

failures = []
checks = 0
skipped = []


def check(cond, what):
    global checks
    checks += 1
    if cond:
        print("  ok   %s" % what)
    else:
        print("  FAIL %s" % what)
        failures.append(what)


def check_raises(fn, fragment, what):
    """Assert that fn() raises CnuasIRError mentioning fragment.

    The message is checked, not merely the exception type, because a parser
    that rejects everything for the wrong reason would pass a weaker test.
    """
    global checks
    checks += 1
    try:
        fn()
    except objfmt.CnuasIRError as exc:
        if fragment.lower() in str(exc).lower():
            print("  ok   %s" % what)
            return
        print("  FAIL %s: raised %r, expected mention of %r"
              % (what, str(exc), fragment))
        failures.append(what)
        return
    except Exception as exc:  # noqa: BLE001
        print("  FAIL %s: raised %s, not CnuasIRError"
              % (what, type(exc).__name__))
        failures.append(what)
        return
    print("  FAIL %s: accepted an object it should have refused" % what)
    failures.append(what)


# A valid two instruction body: vadd.vv v5,v1,v2 then jalr zero,0(ra).
VALID_CODE = (0x021102d7).to_bytes(4, "little") + \
             (0x00008067).to_bytes(4, "little")


def valid_object(**kw):
    fields = dict(arg_count=2, vlen_min=0, flags=objfmt.FLAG_EXT_V)
    fields.update(kw)
    return objfmt.build(VALID_CODE, **fields)


def mutate(blob, offset, value, width):
    out = bytearray(blob)
    out[offset:offset + width] = value.to_bytes(width, "little")
    return bytes(out)


# --------------------------------------------------------------------------
def test_object_format():
    print("object format")
    blob = valid_object()
    check(len(blob) == objfmt.HEADER_SIZE + len(VALID_CODE),
          "a packed object is header plus text")

    header = objfmt.parse(blob)
    check(header.magic == objfmt.MAGIC, "magic round trips")
    check(header.version == objfmt.VERSION_V01, "version round trips")
    check(header.text_size == len(VALID_CODE), "text_size round trips")
    check(header.arg_count == 2, "arg_count round trips")
    check(objfmt.text(blob) == VALID_CODE, "text section round trips")

    # The header is 24 bytes at fixed offsets; a change to either would
    # silently break every object already written.
    check(objfmt.HEADER_SIZE == 0x18, "header is 24 bytes")
    check(blob[0:4] == b"CNIR", "magic reads as CNIR in file order")

    check_raises(lambda: objfmt.parse(blob[:objfmt.HEADER_SIZE - 1]),
                 "shorter than", "buffer shorter than the header")
    check_raises(lambda: objfmt.parse(mutate(blob, 0, 0x52494948, 4)),
                 "magic", "the retired HiCAIN magic is refused")
    check_raises(lambda: objfmt.parse(mutate(blob, 4, 0, 2)),
                 "version", "version zero")
    check_raises(lambda: objfmt.parse(
                     mutate(blob, 4, objfmt.VERSION_MAX + 1, 2)),
                 "version", "version newer than this build")
    check_raises(lambda: objfmt.parse(mutate(blob, 6, 0x0008, 2)),
                 "does not define", "an unknown flag bit")
    check_raises(lambda: objfmt.parse(mutate(blob, 6, objfmt.FLAG_EXT_F, 2)),
                 "V extension", "flags without the V extension")
    check_raises(lambda: objfmt.parse(mutate(blob, 8, 96, 4)),
                 "power of two", "a vlen_min that is not a power of two")
    check_raises(lambda: objfmt.parse(mutate(blob, 12, 0, 4)),
                 "zero", "a zero text_size")
    check_raises(lambda: objfmt.parse(mutate(blob, 12, 6, 4)),
                 "multiple of 4", "a text_size that is not word aligned")
    check_raises(lambda: objfmt.parse(
                     mutate(blob, 12, objfmt.MAX_TEXT + 4, 4)),
                 "cap", "a text_size over the cap")
    check_raises(lambda: objfmt.parse(mutate(blob, 12, 0x1000, 4)),
                 "past the end", "a text_size running past the buffer")
    check_raises(lambda: objfmt.parse(
                     mutate(blob, 16, objfmt.MAX_ARGS + 1, 4)),
                 "arg_count", "an arg_count over the cap")
    check_raises(lambda: objfmt.parse(mutate(blob, 20, 1, 4)),
                 "reserved", "a nonzero reserved field")

    # An oversized text_size must be caught rather than wrapping the bounds
    # arithmetic into an accept. 0xFFFFFFFC is word aligned, so it reaches
    # the cap check instead of stopping at the alignment one.
    check_raises(lambda: objfmt.parse(mutate(blob, 12, 0xFFFFFFFC, 4)),
                 "cap", "a word aligned 0xFFFFFFFC does not wrap the check")
    check_raises(lambda: objfmt.parse(mutate(blob, 12, 0xFFFFFFFF, 4)),
                 "multiple of 4", "0xFFFFFFFF stops at the alignment rule")

    check(objfmt.parse(valid_object(vlen_min=256)).vlen_min == 256,
          "a power of two vlen_min is accepted")
    check(objfmt.parse(valid_object(arg_count=objfmt.MAX_ARGS)).arg_count
          == objfmt.MAX_ARGS, "an arg_count exactly at the cap is accepted")


# --------------------------------------------------------------------------
def test_matches_c_header():
    """Every shared constant must equal the value in cnuasir.h."""
    print("agreement with the C header")
    path = os.path.join(REPO, "lib", "cnuasir", "cnuasir.h")
    try:
        with open(path) as fh:
            source = fh.read()
    except OSError as exc:
        skipped.append("C header cross-check: %s" % exc)
        print("  SKIP cannot read %s" % path)
        return

    defines = dict(re.findall(
        r"^#define\s+(CNUASIR_\w+)\s+([^\n\\]+)$", source, re.M))

    def cvalue(name):
        raw = defines.get(name)
        if raw is None:
            return None
        # Strip the u suffix wherever it appears, including inside
        # expressions like (1u << 0) and (64u * 1024u * 1024u).
        raw = re.sub(r"/\*.*?\*/", "", raw)          # trailing C comment
        raw = re.sub(r"//.*$", "", raw)
        raw = re.sub(r"(0[xX][0-9a-fA-F]+|\d+)[uU]+", r"\1", raw.strip())
        try:
            return eval(raw, {"__builtins__": {}}, {})  # noqa: S307
        except Exception:  # noqa: BLE001
            return None

    expected = {
        "CNUASIR_MAGIC": objfmt.MAGIC,
        "CNUASIR_HEADER_SIZE": objfmt.HEADER_SIZE,
        "CNUASIR_VERSION_V01": objfmt.VERSION_V01,
        "CNUASIR_FLAG_EXT_F": objfmt.FLAG_EXT_F,
        "CNUASIR_FLAG_EXT_M": objfmt.FLAG_EXT_M,
        "CNUASIR_FLAG_EXT_V": objfmt.FLAG_EXT_V,
        "CNUASIR_MAX_ARGS": objfmt.MAX_ARGS,
        "CNUASIR_MAX_TEXT": objfmt.MAX_TEXT,
    }
    for name, want in expected.items():
        got = cvalue(name)
        check(got == want,
              "%s is %s in both (C gave %s)"
              % (name, hex(want) if want > 9 else want,
                 hex(got) if isinstance(got, int) and got > 9 else got))

    check("0x18" in defines.get("CNUASIR_HEADER_SIZE", ""),
          "the C header still states the size as 0x18")


# --------------------------------------------------------------------------
# Literal encodings, taken from GNU as. Kept as a table so a change to the
# decoder that alters an operand order shows up here.
KNOWN = [
    (0x0d0572d7, "vsetvli", "t0,a0,e32,m1,ta,ma"),
    (0xcd0272d7, "vsetivli", "t0,4,e32,m1,ta,ma"),
    (0x80b572d7, "vsetvl", "t0,a0,a1"),
    (0x0205e087, "vle32.v", "v1,(a1)"),
    (0x02066127, "vse32.v", "v2,(a2)"),
    (0x0ad5e187, "vlse32.v", "v3,(a1),a3"),
    (0x0ad66227, "vsse32.v", "v4,(a2),a3"),
    (0x021102d7, "vadd.vv", "v5,v1,v2"),
    (0x0a1102d7, "vsub.vv", "v5,v1,v2"),
    (0x961122d7, "vmul.vv", "v5,v1,v2"),
    (0x021542d7, "vadd.vx", "v5,v1,a0"),
    (0x961562d7, "vmul.vx", "v5,v1,a0"),
    (0x021112d7, "vfadd.vv", "v5,v1,v2"),
    (0x0a1112d7, "vfsub.vv", "v5,v1,v2"),
    (0x921112d7, "vfmul.vv", "v5,v1,v2"),
    (0xb22092d7, "vfmacc.vv", "v5,v1,v2"),
    (0xba2092d7, "vfmsac.vv", "v5,v1,v2"),
    (0xb21552d7, "vfmacc.vf", "v5,fa0,v1"),
    (0x061112d7, "vfredusum.vs", "v5,v1,v2"),
    (0x5e0542d7, "vmv.v.x", "v5,a0"),
    (0x5e0552d7, "vfmv.v.f", "v5,fa0"),
    (0x42102557, "vmv.x.s", "a0,v1"),
    (0x42101557, "vfmv.f.s", "fa0,v1"),
    (0x6e1112d7, "vmflt.vv", "v5,v1,v2"),
    (0x621112d7, "vmfeq.vv", "v5,v1,v2"),
    (0x621122d7, "vmandn.mm", "v5,v1,v2"),
    (0x5c1102d7, "vmerge.vvm", "v5,v1,v2,v0"),
    (0xffb58513, "addi", "a0,a1,-5"),
    (0x00c58533, "add", "a0,a1,a2"),
    (0x40c58533, "sub", "a0,a1,a2"),
    (0x00231293, "slli", "t0,t1,0x2"),
    (0x01f35293, "srli", "t0,t1,0x1f"),
    (0x12345537, "lui", "a0,0x12345"),
    (0xff85a503, "lw", "a0,-8(a1)"),
    (0x00c6a623, "sw", "a2,12(a3)"),
    (0x02c58533, "mul", "a0,a1,a2"),
    (0x02c59533, "mulh", "a0,a1,a2"),
    (0x02c5c533, "div", "a0,a1,a2"),
    (0x0045a507, "flw", "fa0,4(a1)"),
    (0xfeb62e27, "fsw", "fa1,-4(a2)"),
    (0x00c5f553, "fadd.s", "fa0,fa1,fa2"),
    (0x10c5f553, "fmul.s", "fa0,fa1,fa2"),
    (0xd005f553, "fcvt.s.w", "fa0,a1"),
    (0xc005f553, "fcvt.w.s", "a0,fa1"),
    (0x00008067, "jalr", "zero,0(ra)"),
]

# Valid RISC-V that CnuasIR v0.1 deliberately excludes.
OUT_OF_SCOPE = [
    (0x028a, "c.slli, a compressed instruction"),
    (0x9596, "c.add, a compressed instruction"),
    (0x8082, "c.jr, a compressed instruction"),
    (0x0205d087, "vle16.v, SEW other than 32"),
    (0x0205f087, "vle64.v, SEW other than 32"),
    (0x0225e087, "a segment load"),
    (0x0e05e087, "an indexed load, gather"),
    (0x0013029b, "addiw, the RV64 word forms are out of scope"),
    (0x00833283, "ld, only lw is in the subset"),
    (0x00533423, "sd, only sw is in the subset"),
    (0x00001297, "auipc, no pc relative addressing"),
    (0x203170c3, "fmadd.s, the fused scalar forms are out of scope"),
    (0x0063a2af, "amoadd.w, the A extension is out of scope"),
    (0x8621a0d7, "vdiv.vv, not in the vector subset"),
    (0x322180d7, "vrgather.vv, explicitly out of scope"),
    (0x010675d7, "vsetvli asking for tu,mu rather than ta,ma"),
    (0x0c0675d7, "vsetvli asking for e8"),
    (0x0d8675d7, "vsetvli asking for e64"),
    (0x0d2675d7, "vsetvli asking for m4"),
    (0xffffffff, "an all ones word"),
    (0x00000000, "an all zeroes word"),
]


def test_decoder_literals():
    print("instruction decoder, literal encodings")
    for word, mnemonic, operands in KNOWN:
        insn = isa.decode(word, 0)
        if insn is None:
            check(False, "%08x decodes as %s" % (word, mnemonic))
            continue
        check(insn.mnemonic == mnemonic and insn.operands == operands,
              "%08x is %s %s (got %s %s)"
              % (word, mnemonic, operands, insn.mnemonic, insn.operands))

    for word, why in OUT_OF_SCOPE:
        check(isa.decode(word, 0) is None, "rejected: %s" % why)


def test_compressed_guard():
    """The 16-bit encoding space must never decode to anything.

    decode() refuses any word whose low two bits are not 0b11 before it
    looks at the opcode table. That check is belt and braces today, because
    every major opcode in the table happens to end in 0b11 and so a
    compressed word would miss the table anyway. The assertion below pins
    that coincidence: if someone later adds an entry that does not end in
    0b11, the explicit guard becomes load bearing and this test says so.
    """
    print("compressed encoding space")
    check(all(op & 3 == 3 for op in isa._MAJOR),
          "every major opcode in the table ends in 0b11, which is why the "
          "guard in decode() is currently redundant")
    # Sweep the whole 16-bit space rather than sampling: the claim is that
    # nothing in it decodes, and that is cheap to check exhaustively.
    leaked = [w for w in range(0x10000) if w & 3 != 3
              and isa.decode(w, 0) is not None]
    check(not leaked,
          "no word in the 16-bit compressed space decodes (%d leaked)"
          % len(leaked))


def test_decoder_branches():
    print("instruction decoder, pc relative targets")
    # bne a0,a1,-0x14 assembled at offset 0x44 targets 0x30.
    insn = isa.decode(0xfab51ce3, 0x48)
    check(insn is not None and insn.mnemonic == "bne",
          "a backward bne decodes")
    check(insn is not None and insn.operands.endswith(",0x0"),
          "its target is resolved against the instruction offset, not zero")
    insn0 = isa.decode(0xfab51ce3, 0x0)
    check(insn0 is not None and insn0.operands != insn.operands,
          "the same word at a different offset gives a different target")


# --------------------------------------------------------------------------
def _riscv_tool(name):
    for prefix in ("riscv64-unknown-elf-", "riscv64-linux-gnu-"):
        path = shutil.which(prefix + name)
        if path:
            return path
    return None


CORPUS = """
 vsetvli t0,a0,e32,m1,ta,ma
 vsetivli t0,4,e32,m1,ta,ma
 vsetvl t0,a0,a1
 vle32.v v1,(a1)
 vle32.v v31,(sp)
 vse32.v v2,(a2)
 vlse32.v v3,(a1),a3
 vsse32.v v4,(a2),a3
 vadd.vv v5,v1,v2
 vadd.vv v0,v31,v16
 vsub.vv v5,v1,v2
 vmul.vv v5,v1,v2
 vadd.vx v5,v1,a0
 vadd.vx v9,v8,zero
 vmul.vx v5,v1,a0
 vfadd.vv v5,v1,v2
 vfsub.vv v5,v1,v2
 vfmul.vv v5,v1,v2
 vfmacc.vv v5,v1,v2
 vfmacc.vv v20,v21,v22
 vfmsac.vv v5,v1,v2
 vfmacc.vf v5,fa0,v1
 vfmacc.vf v30,ft11,v29
 vfredusum.vs v5,v1,v2
 vmv.v.x v5,a0
 vfmv.v.f v5,fa0
 vmv.x.s a0,v1
 vmv.x.s t6,v31
 vfmv.f.s fa0,v1
 vmflt.vv v5,v1,v2
 vmfeq.vv v5,v1,v2
 vmandn.mm v5,v1,v2
 vmerge.vvm v5,v1,v2,v0
 vadd.vv v5,v1,v2,v0.t
 vfmacc.vv v5,v1,v2,v0.t
 vle32.v v1,(a1),v0.t
 vse32.v v2,(a2),v0.t
 vlse32.v v3,(a1),a3,v0.t
 addi a0,a1,-5
 addi zero,zero,0
 addi t6,t5,2047
 addi a0,a1,-2048
 add a0,a1,a2
 sub a0,a1,a2
 slli t0,t1,0x2
 slli t0,t1,0x3f
 srli t0,t1,0x1f
 lui a0,0x12345
 lui t6,0xfffff
 lw a0,-8(a1)
 lw s11,2047(s10)
 sw a2,12(a3)
 sw t0,-2048(t1)
 mul a0,a1,a2
 mulh a0,a1,a2
 div a0,a1,a2
 flw fa0,4(a1)
 flw ft11,-2048(t6)
 fsw fa1,-4(a2)
 fadd.s fa0,fa1,fa2
 fmul.s fa0,fa1,fa2
 fcvt.s.w fa0,a1
 fcvt.w.s a0,fa1
 jalr zero,0(ra)
 jalr ra,16(a0)
 slti a0,a1,-3
 sltiu a0,a1,3
 xori a0,a1,-1
 ori a0,a1,42
 andi a0,a1,255
 srai t0,t1,0x11
 srai t0,t1,0x3f
 sll a0,a1,a2
 slt a0,a1,a2
 sltu a0,a1,a2
 xor a0,a1,a2
 srl a0,a1,a2
 or a0,a1,a2
 and a0,a1,a2
 sra a0,a1,a2
 divu a0,a1,a2
 rem a0,a1,a2
 remu a0,a1,a2
 fsub.s fa0,fa1,fa2
 fdiv.s fa0,fa1,fa2
 fsqrt.s fa0,fa1
 fsgnj.s fa0,fa1,fa2
 fsgnjn.s fa0,fa1,fa2
 fsgnjx.s fa0,fa1,fa2
 fmin.s fa0,fa1,fa2
 fmax.s fa0,fa1,fa2
 fle.s a0,fa1,fa2
 flt.s a0,fa1,fa2
 feq.s a0,fa1,fa2
"""


def test_against_objdump():
    """Cross-check every decode against the reference disassembler."""
    print("cross-check against riscv64 objdump")
    as_tool = _riscv_tool("as")
    objdump = _riscv_tool("objdump")
    if not as_tool or not objdump:
        skipped.append("objdump cross-check: no RISC-V toolchain found")
        print("  SKIP no riscv64 assembler or objdump on PATH")
        return

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "corpus.S")
        obj = os.path.join(tmp, "corpus.o")
        with open(src, "w") as fh:
            fh.write(".option arch, rv64gv\ncorpus:\n")
            fh.write(CORPUS)
        try:
            subprocess.run([as_tool, "-march=rv64gv", "-o", obj, src],
                           check=True, capture_output=True)
            out = subprocess.run(
                [objdump, "-d", "-M", "no-aliases", obj],
                check=True, capture_output=True, text=True).stdout
        except (subprocess.CalledProcessError, OSError) as exc:
            detail = getattr(exc, "stderr", b"")
            if isinstance(detail, bytes):
                detail = detail.decode("utf-8", "replace")
            check(False, "assembling the corpus succeeded: %s" % detail[:400])
            return

    pattern = re.compile(r"^\s+([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)\s*(.*)$")
    seen = 0
    for line in out.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        offset = int(m.group(1), 16)
        word = int(m.group(2), 16)
        want_mnemonic = m.group(3)
        want_operands = m.group(4).strip()
        # objdump appends a resolved address as a trailing comment on
        # anything it can compute a target for. That is presentation, not
        # encoding, so drop it before comparing.
        want_operands = want_operands.split("#", 1)[0].strip()
        insn = isa.decode(word, offset)
        seen += 1
        if insn is None:
            check(False, "%08x (%s) is in the subset but decoded to nothing"
                  % (word, want_mnemonic))
            continue
        check(insn.mnemonic == want_mnemonic
              and insn.operands == want_operands,
              "%08x objdump says %s %s, we say %s %s"
              % (word, want_mnemonic, want_operands,
                 insn.mnemonic, insn.operands))

    check(seen >= 60, "the corpus disassembled %d instruction(s), at least 60"
          % seen)


# --------------------------------------------------------------------------
def _run_tool(name, args):
    return subprocess.run([sys.executable, os.path.join(TOOLS, name)] + args,
                          capture_output=True, text=True)


def test_rejects_compressed_build():
    """The rv64gcv recipe must be caught, because it is easy to reach.

    A compressed instruction is two bytes, so a stream containing one is no
    longer a sequence of aligned 32-bit words and everything after it
    decodes as garbage rather than as anything the interpreter could run.
    Assembling for rv64gcv rather than rv64gv is the obvious way to produce
    one by accident, which is why docs/CnuasIR.md section 6.1 names the
    architecture string explicitly.
    """
    print("compressed instructions are refused")
    as_tool = _riscv_tool("as")
    objcopy = _riscv_tool("objcopy")
    if not as_tool or not objcopy:
        skipped.append("compressed build check: no RISC-V toolchain found")
        print("  SKIP no riscv64 toolchain on PATH")
        return

    saxpy = """.option arch, rv64gcv
saxpy:
1:  vsetvli  t0, a0, e32, m1, ta, ma
    vle32.v  v1, (a1)
    vle32.v  v2, (a2)
    vfmacc.vf v2, fa0, v1
    vse32.v  v2, (a2)
    sub      a0, a0, t0
    slli     t0, t0, 2
    add      a1, a1, t0
    add      a2, a2, t0
    bnez     a0, 1b
    jr       ra
"""
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "saxpy.S")
        obj = os.path.join(tmp, "saxpy.o")
        binf = os.path.join(tmp, "saxpy.bin")
        with open(src, "w") as fh:
            fh.write(saxpy)
        try:
            subprocess.run([as_tool, "-march=rv64gcv", "-o", obj, src],
                           check=True, capture_output=True)
            subprocess.run([objcopy, "-O", "binary", "-j", ".text",
                            obj, binf], check=True, capture_output=True)
        except (subprocess.CalledProcessError, OSError):
            skipped.append("compressed build check: toolchain refused")
            print("  SKIP toolchain could not build the sample")
            return

        with open(binf, "rb") as fh:
            code = fh.read()
        check(len(code) % 4 != 0 or
              any(insn is None for _, _, insn in isa.disassemble(
                  code[:len(code) // 4 * 4])),
              "a compressed build does not validate as CnuasIR")

        r = _run_tool("cnuasir-pack.py",
                      ["--args", "4", binf, os.path.join(tmp, "c.cnuasir")])
        check(r.returncode == 1, "pack refuses a compressed build")

        # The same source assembled for rv64gv must sail through, so the
        # rejection above is about the encoding rather than the program.
        src2 = os.path.join(tmp, "ok.S")
        with open(src2, "w") as fh:
            fh.write(saxpy.replace("rv64gcv", "rv64gv"))
        obj2 = os.path.join(tmp, "ok.o")
        bin2 = os.path.join(tmp, "ok.bin")
        subprocess.run([as_tool, "-march=rv64gv", "-o", obj2, src2],
                       check=True, capture_output=True)
        subprocess.run([objcopy, "-O", "binary", "-j", ".text", obj2, bin2],
                       check=True, capture_output=True)
        r = _run_tool("cnuasir-pack.py",
                      ["--args", "4", bin2, os.path.join(tmp, "ok.cnuasir")])
        check(r.returncode == 0,
              "the same source built for rv64gv packs cleanly")
        r = _run_tool("cnuasir-validate.py",
                      [os.path.join(tmp, "ok.cnuasir")])
        check(r.returncode == 0, "and validates")


def test_tools_end_to_end():
    print("command line tools")
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "k.bin")
        obj = os.path.join(tmp, "k.cnuasir")
        with open(raw, "wb") as fh:
            fh.write(VALID_CODE)

        r = _run_tool("cnuasir-pack.py", ["--args", "3", raw, obj])
        check(r.returncode == 0, "pack succeeds on a valid stream")
        check(os.path.exists(obj), "pack writes the object")

        header = objfmt.parse(open(obj, "rb").read())
        check(header.arg_count == 3, "pack records the argument count")

        r = _run_tool("cnuasir-validate.py", [obj])
        check(r.returncode == 0, "validate accepts it")
        check("ok" in r.stdout, "validate says so")

        r = _run_tool("cnuasir-dis.py", [obj])
        check(r.returncode == 0, "dis succeeds")
        check("vadd.vv" in r.stdout, "dis prints the instruction")
        check("CNIR" in r.stdout, "dis prints the header")
        check(".insn" not in r.stdout,
              "a conforming object disassembles with no unknown words")

        # A stream containing something out of scope must be refused by
        # the packer, not quietly wrapped.
        bad_raw = os.path.join(tmp, "bad.bin")
        with open(bad_raw, "wb") as fh:
            fh.write(VALID_CODE + (0x00533423).to_bytes(4, "little"))
        r = _run_tool("cnuasir-pack.py", ["--args", "0", bad_raw,
                                          os.path.join(tmp, "bad.cnuasir")])
        check(r.returncode == 1, "pack refuses an out of scope instruction")
        check("outside the CnuasIR v0.1 subset" in r.stderr,
              "and says why")
        check(not os.path.exists(os.path.join(tmp, "bad.cnuasir")),
              "and writes no object")

        r = _run_tool("cnuasir-pack.py",
                      ["--no-validate", "--args", "0", bad_raw,
                       os.path.join(tmp, "bad.cnuasir")])
        check(r.returncode == 0, "--no-validate packs it anyway")

        r = _run_tool("cnuasir-validate.py",
                      [os.path.join(tmp, "bad.cnuasir")])
        check(r.returncode == 1, "validate then rejects that object")
        check("FAIL" in r.stdout, "and reports a failure")

        r = _run_tool("cnuasir-dis.py", [os.path.join(tmp, "bad.cnuasir")])
        check(r.returncode == 1, "dis reports it too")
        check(".insn" in r.stdout,
              "and marks the offending word rather than inventing a mnemonic")

        # Truncation is the case most likely to arise from a broken build
        # pipeline, so it must fail loudly rather than validate a prefix.
        trunc = os.path.join(tmp, "trunc.cnuasir")
        with open(trunc, "wb") as fh:
            fh.write(open(obj, "rb").read()[:-2])
        r = _run_tool("cnuasir-validate.py", [trunc])
        check(r.returncode == 1, "validate rejects a truncated object")

        r = _run_tool("cnuasir-validate.py", [os.path.join(tmp, "nope")])
        check(r.returncode == 2, "a missing file is distinguished from a "
                                 "nonconforming one")

        r = _run_tool("cnuasir-validate.py", ["--raw", raw])
        check(r.returncode == 0, "--raw validates a headerless stream")


def test_pack_derives_flags():
    print("packer derives extension flags from the code")
    # mul needs M, fadd.s needs F, and V is always required in v0.1.
    code = b"".join(w.to_bytes(4, "little") for w in
                    (0x021102d7, 0x02c58533, 0x00c5f553))
    blob = objfmt.build(code, flags=__import__("cnuasir.objfmt",
                                               fromlist=["x"]).FLAG_EXT_V)
    check(objfmt.parse(blob).flags == objfmt.FLAG_EXT_V,
          "build honours the flags it is given")

    sys.path.insert(0, TOOLS)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "packmod", os.path.join(TOOLS, "cnuasir-pack.py"))
    packmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packmod)

    flags = packmod.required_flags(code)
    check(flags & objfmt.FLAG_EXT_V, "V is always required")
    check(flags & objfmt.FLAG_EXT_M, "mul sets the M flag")
    check(flags & objfmt.FLAG_EXT_F, "fadd.s sets the F flag")

    vonly = packmod.required_flags((0x021102d7).to_bytes(4, "little"))
    check(not vonly & objfmt.FLAG_EXT_M,
          "a program with no multiply does not claim M")
    check(not vonly & objfmt.FLAG_EXT_F,
          "a program with no float does not claim F")


# --------------------------------------------------------------------------
def main():
    print("CnuasIR tools test\n")
    test_object_format()
    test_matches_c_header()
    test_decoder_literals()
    test_decoder_branches()
    test_compressed_guard()
    test_against_objdump()
    test_rejects_compressed_build()
    test_tools_end_to_end()
    test_pack_derives_flags()

    print("\n%d check(s), %d failure(s)" % (checks, len(failures)))
    for note in skipped:
        print("  skipped: %s" % note)
    if failures:
        print("\nFAILED")
        for f in failures:
            print("  - %s" % f)
        return 1
    print("\nPASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
