# CnuasIR - Portable Compute IR

> Status: design, Phase 6.0c.
> Author: Cnuas VDC project.
> Companion docs: `CnuasGPU_Compute_Backends.md`, `CnuasGPU_Device_Backends.md`.
> Audience: implementers of the CnuasIR interpreter, compute-backend authors
> who want to lower a portable kernel rather than ship hand-written SIMD,
> and FPGA designers wiring up an CnuasIR command processor in fabric.

## 1. Why an IR?

After Phase 6.0a/b, CnuasGPU has a clean split:

```
user code  ──→  cnuasrt API (cnuasSgemm, cnuasVectorAddF32, ...)
                       │
                       ▼
              compute backend vtable (struct cnuas_compute_ops)
                       │
   ┌───────┬──────────┬──────────┬──────────┐
   ▼       ▼          ▼          ▼          ▼
 scalar  AVX2/512  Neon/SVE     RVV       FPGA
```

That covers the **named** primitives (GEMM, vector add, dot, scale).
But the project also wants to support:

1. User-written kernels (e.g., a RoPE layer for a transformer).
2. A common form that the FPGA fabric can decode without re-synthesising
   for every new kernel.
3. A teaching artefact: a small SIMD ISA students can read in 2 hours.

The answer is **CnuasIR**: a RISC-V Vector (RVV 1.0) subset, cut down to the
ops we actually need. RISC-V V was chosen because it is:

- **Open** (no licence/IP issues).
- **Length-agnostic** (`vsetvli` runtime VL - matches scalar, AVX, Neon,
  SVE, RVV, and FPGA fabric of any width with the same code).
- **Already implemented** in QEMU, gem5, and Spike - we can cross-check.
- **Documented** in a single 100-page spec.

CnuasIR is a **strict subset** of RVV: any CnuasIR program is legal RVV.
Only a small slice of RVV is CnuasIR, though.

## 2. Scope

### In scope (v0.1)

| Category | Instructions |
|---|---|
| VL control | `vsetvli`, `vsetivli`, `vsetvl` |
| Loads/stores | `vle32.v`, `vse32.v`, strided `vlse32.v` / `vsse32.v` |
| Integer arithmetic (i32) | `vadd.vv`, `vsub.vv`, `vmul.vv`, `vadd.vx`, `vmul.vx` |
| Float arithmetic (f32) | `vfadd.vv`, `vfsub.vv`, `vfmul.vv`, `vfmacc.vv`, `vfmsac.vv`, `vfmacc.vf` |
| Float reduction | `vfredusum.vs` (unordered sum) |
| Splat / mv | `vmv.v.x`, `vfmv.v.f`, `vmv.x.s`, `vfmv.f.s` |
| Compare / mask | `vmflt.vv`, `vmfeq.vv`, `vmandn.mm` |
| Mask-based select | `vmerge.vvm` |
| Scalar (RV64I) | `addi`, `add`, `sub`, `lui`, `lw`, `sw` |
| Scalar logical | `and`, `or`, `xor` and the `andi`, `ori`, `xori` forms |
| Scalar shifts | `sll`, `srl`, `sra` and the `slli`, `srli`, `srai` forms |
| Scalar compare | `slt`, `sltu`, `slti`, `sltiu` |
| Scalar branches | `beq`, `bne`, `blt`, `bge`, `bltu`, `bgeu`, `j`, `jr` |
| Scalar mul/div | `mul`, `mulh`, `div`, `divu`, `rem`, `remu` (M extension) |
| Scalar FP (F) | `flw`, `fsw`, `fadd.s`, `fsub.s`, `fmul.s`, `fdiv.s`, `fsqrt.s` |
| Scalar FP sign | `fsgnj.s`, `fsgnjn.s`, `fsgnjx.s`, spelled `fmv.s`, `fneg.s`, `fabs.s` |
| Scalar FP compare | `feq.s`, `flt.s`, `fle.s`, `fmin.s`, `fmax.s` |
| Scalar FP convert | `fcvt.s.w`, `fcvt.w.s` |

Standard 32-bit RV64GCV encoding. SEW=32 (single-precision FP, i32) only.
LMUL=1 only. Tail-agnostic, mask-agnostic.

`vsetvli` and friends therefore accept exactly one configuration,
`e32,m1,ta,ma`. Any other is a legal RVV encoding that this subset does not
cover, and `tools/cnuasir-validate.py` rejects it: a `vsetvli` selecting a
different element width would change the meaning of every instruction after
it, so accepting one and ignoring it is not an option.

The scalar operand forms (`.vf`, `.vx`) are in scope because a splat is how
a scalar coefficient enters a vector loop; the SAXPY in section 8 needs
`vfmacc.vf` and could not be written without it.

The scalar side was completed in roadmap 8.3a, before starting the
compiler. The original subset carried only the instructions the hand
written kernels happened to use, which left it unable to express ordinary
code: there was no `fsub.s`, so `a - b` on floats had no lowering at all,
and no logical or compare instructions, so neither a bitmask nor a
predicate could be computed. A compiler cannot target a subset with holes
of that shape, so the holes were filled first. Every addition is an
ordinary RV64IMF instruction; none is an invention, and all of them are
checked against `riscv64-unknown-elf-as`.

### Out of scope (deferred or never)

- SEW≠32 (no f64 / i8 / i16 in v0.1; f16/bf16 deferred to v0.2)
- LMUL≠1 (deferred to v0.3)
- Segment loads / strided that overlap, gather/scatter (`vrgather`)
- Compressed encoding (`C`)
- Atomics (`A`)
- Privileged / supervisor (`S`)
- Floating-point exception flags. Nothing raises or reports them, and
  there is no `fcsr`, so a program cannot observe inexact or overflow.
  The results themselves are IEEE: an infinity or a NaN is produced
  where the standard says one should be. Sign injection preserves a NaN
  payload, because `fneg.s` on a NaN is required to flip only the sign,
  and an implementation that returns a default NaN there is wrong.
- The RV64 word forms (`addiw`, `addw`, `sllw` and the rest). All
  arithmetic is 64-bit, and `lw` sign extends.
- Doubleword memory (`ld`, `sd`), pc relative addressing (`auipc`), and
  the fused scalar forms (`fmadd.s` and its siblings). The missing
  doubleword access is why `cnuascc` refuses to subscript an `int *`: a
  CnuasCC `int` is 64 bits, so a 32-bit access would truncate every
  element and stride the buffer at half its pitch. Integer buffers
  therefore wait for v0.2, while `float *` works today.
- The 64-bit conversions (`fcvt.s.l`, `fcvt.l.s`). Only the 32-bit
  `fcvt.s.w` and `fcvt.w.s` are present, so converting between `int` and
  `float` is faithful only for values that fit in 32 bits. The value is
  not generally known when the code is generated, so this cannot be
  diagnosed and is documented instead.
- Moves between the integer and floating point register files
  (`fmv.x.w`, `fmv.w.x`). A float reaches a kernel through memory, which
  is why the launch API has no floating point argument kind.

## 3. Programming model

### 3.1 Registers

- **`x0..x31`**  scalar integer (RV64). `x0` reads as zero.
- **`f0..f31`**  scalar f32.
- **`v0..v31`**  vector regs. Length = `VLMAX = VLEN/32` 32-bit lanes.
- **`vtype`**, **`vl`** as per RVV.

Implementations choose `VLEN`:

| Backend | VLEN | VLMAX (SEW=32) |
|---|---|---|
| scalar interpreter | 256 (configurable) | 8 |
| x86 AVX2 | 256 | 8 |
| x86 AVX-512 | 512 | 16 |
| ARM Neon | 128 | 4 |
| ARM SVE | 128..2048 | 4..64 |
| RISC-V V (real) | 128..16384 | 4..512 |
| PolarFire fabric | 256 (Phase 6.5) | 8 |

The kernel writes loops with `vsetvli` and is correct for **any** VLEN,
matching native RVV semantics.

### 3.2 Calling convention

A CnuasIR kernel is a function with the prototype:

```c
void cnuasir_kernel(uint64_t a0, uint64_t a1, ..., uint64_t a7);
```

- Arguments arrive in `x10..x17` (RVV's `a0..a7`).
- Return is by store to a buffer pointed to by an argument.
- No callee-save vector regs; all `v*` are caller-save.
- No stack - pure leaf functions in v0.1. (Will revisit when we add a
  software pipeliner / register allocator in v0.3.)

The calling convention is the standard **RV64GV LP64D** with one restriction:
no kernel may modify `x2 (sp)`, `x8 (fp)`, or `x9..` callee-save regs.
The interpreter checks this on entry/exit.

### 3.3 Memory model

- **Single linear address space** per kernel invocation.
- Pointers are 64-bit; arithmetic is wrap-around modulo 2⁶⁴.
- Loads/stores must be **naturally aligned** for v0.1 (4-byte for i32/f32).
  Misaligned access traps.
- No coherence model: two kernels running concurrently on the same buffer
  is **undefined behaviour**. (FPGA fabric has no caches; CPU
  interpreters rely on the host memory model.)

### 3.4 Mask register

`v0` is the implicit mask register for masked instructions (RVV
convention). `vm=0` in the encoding means "use v0.t". `v0` retains its
bit interpretation under SEW=32 - bit `i` masks element `i`.

## 4. Encoding

Standard 32-bit RV64GCV (no `C`). CnuasIR programs are stored as a packed
stream of 32-bit little-endian words, prefixed by a **CnuasIR object header**:

```
offset  size   field
------  ----   -----
0x00     4    magic       'C','N','I','R'  (0x52494E43 LE)
0x04     2    version     0x0001
0x06     2    flags       bit0: requires F ext
                          bit1: requires M ext
                          bit2: requires V ext (always set in v0.1)
0x08     4    vlen_min    minimum VLEN required (0 = any)
0x0c     4    text_size   byte count of code section
0x10     4    arg_count   number of u64 args expected
0x14     4    reserved
0x18    text_size   instruction stream
```

A CnuasIR program is therefore self-describing: an interpreter or fabric
can refuse it cleanly if it requires a feature not present.

The header layout is frozen. `lib/cnuasir/cnuasir.h` is the normative C
definition and `lib/cnuasir/cnuasir_object.c` is the reference parser; keep
this table and those files in step. The parser treats the object as hostile
input, since the interpreter indexes memory with `text_size` and `arg_count`,
so it also enforces bounds the table above does not state:

| Field | Accepted |
|---|---|
| `version` | 1 to the highest the build supports, never 0 |
| `flags` | Known bits only, and bit 2 always set in v0.1 |
| `vlen_min` | 0 for any, otherwise a power of two |
| `text_size` | Non zero, a multiple of 4, at most 64 MiB, and inside the buffer |
| `arg_count` | At most 64 |
| `reserved` | 0 |

Note that the magic was `'H','I','I','R'` while the project was named HiCAIN.
No object using it was ever produced, and the reference parser rejects it.

## 5. Execution semantics

### 5.1 Reference build of `qemu-system-riscv64` with V

The ground-truth semantics for any v0.1 instruction are: **whatever
`qemu-system-riscv64 -cpu rv64,v=true` does for that 32-bit word.**

We pin a specific QEMU version in the test harness (the same
`cnuas-qemu-v0.1.0` tag we ship for Cnuas). Any divergence between
Cnuas's interpreter and QEMU is a Cnuas bug.

### 5.2 Determinism

- Integer ops are bit-exact.
- FP ops are IEEE-754 round-to-nearest-even, default NaN.
- Reductions (`vfredusum.vs`) are **explicitly unordered** by RVV - so two
  backends may produce different bit patterns. Tests use relative tolerance.

### 5.3 Faults

| Fault | Action |
|---|---|
| Misaligned load/store | Interpreter returns `cnuasErrorIoError`; FPGA raises an interrupt. |
| Division by zero (i32) | Returns `0xFFFFFFFF` per RV64M. |
| FP divide by zero | Returns ±∞, no trap. |
| FP invalid (0/0) | Returns default NaN, no trap. |
| Illegal instruction | Returns `cnuasErrorNotSupported`. |
| Out-of-bounds memory | Detected by the host backend's mapping; returns `cnuasErrorIoError`. |

## 6. Toolchain

### 6.1 Assembler / compiler

`cnuascc` compiles the CnuasCC device language, a small C subset, to
CnuasIR and writes an object directly; see docs/CnuasCC_Language.md.
The scalar part of the subset is covered by the general lowering path,
and one canonical elementwise `for` loop shape is auto-vectorised into a
stripmined length-agnostic RVV loop using `vsetvli`, `vle32.v`,
`vfadd.vv`/`vfsub.vv`/`vfmul.vv`/`vfmacc.vf`, and `vse32.v`. Anything
outside that shape stays scalar; see the CnuasCC document for the exact
pattern the compiler recognises. Kernels that need the parts of RVV
outside this pattern - masks, gather/scatter, mixed LMUL, or division -
are still written by hand or through the upstream toolchain below.

For anything outside the CnuasCC subset, use upstream rather than a tool of ours:

- **clang/LLVM 18+** with `--target=riscv64 -march=rv64gv -mabi=lp64d`
- **GNU as** (binutils 2.42+) for hand-written `.S`

Note `rv64gv`, not `rv64gcv`. The compressed extension is out of scope per
section 2, and both clang and GNU as emit compressed instructions whenever
`c` is in the architecture string. A compressed instruction is two bytes, so
one of them turns the rest of the stream into something that no longer
decodes as aligned 32-bit words at all. Hand-written `.S` can use
`.option norvc` instead. `tools/cnuasir-pack.py` refuses such a build rather
than wrapping it.

Build a `.o` then strip it to the raw text segment + wrap with the CnuasIR
header using a small Python tool: `tools/cnuasir-pack.py`.

```bash
clang --target=riscv64 -march=rv64gv -mabi=lp64d -nostdlib -ffreestanding \
      -c saxpy.c -o saxpy.o
riscv64-unknown-elf-objcopy -O binary -j .text saxpy.o saxpy.bin
python3 tools/cnuasir-pack.py --args 4 saxpy.bin saxpy.cnuasir
```

### 6.2 Disassembler

`tools/cnuasir-dis.py` prints the decoded header and then the instruction
stream. It decodes the v0.1 subset itself rather than shelling out, and
prints anything outside the subset as a bare `.insn` word in the style
objdump uses for an encoding it does not know. So a program is legal
CnuasIR exactly when its disassembly contains no `.insn` line.

`riscv64-unknown-elf-objdump -d -M no-aliases` remains the reference for the
wider picture, since it understands all of RVV rather than the subset. The
output format here is close enough to diff against it, and the tool tests do
exactly that.

### 6.3 Validator

`tools/cnuasir-validate.py` checks the header against the same rules as the
C reference parser, then walks the text section and rejects any instruction
outside the v0.1 subset (§2). It exits 0 when the object conforms, 1 when it
does not, and 2 when the file could not be read, so the three cases can be
told apart in a build script. `tools/cnuasir-pack.py` runs the same check
before writing, so an object that fails only at run time has to be produced
deliberately with `--no-validate`.

The point of validating ahead of time is that the interpreter's decoder is
allowed to be incomplete: it covers the subset and returns
`cnuasErrorNotSupported` for everything else. Checking at build time turns
that runtime failure into a build failure.

### 6.4 Shared decoder

`tools/cnuasir/isa.py` holds the subset table and `tools/cnuasir/objfmt.py`
the object format; the three commands are thin wrappers. Keeping one table
is what stops a program disassembling cleanly yet failing validation.

`objfmt.py` restates `lib/cnuasir/cnuasir.h`, which stays normative.
`tools/test/test_cnuasir_tools.py` parses that header and compares every
shared constant, so the two copies cannot drift apart silently. The same
suite cross-checks the instruction decoder against
`riscv64-unknown-elf-objdump` over an assembled corpus when a RISC-V
toolchain is present, and skips that group when it is not.

Run with `make -C tools check`, or `make check` from the repository root.

## 7. Interpreter

`compute/cnuasir/libcnuasrt-cnuasir.so` is a compute backend (per
`CnuasGPU_Compute_Backends.md`) whose op table maps the named primitives
(VectorAdd, VectorScale, VectorDot, Sgemm) to CnuasIR programs, and which
additionally exposes `execute_cnuasir` so that the runtime can run an
arbitrary object through `cnuasLaunchKernel`.

The implementation is plain C:

```
compute/cnuasir/
  state.h             # struct cnuasir_cpu { x[32], f[32], v[32][VLMAX], vl, vtype, pc }
  interp.h            # cnuasir_cpu_init / _step / _run, status enum, step budget
  interp.c            # decode and execute, all instruction classes in one file
  encode.h            # instruction encoders, used to build the shipped kernels
  kernels.h
  kernels.c           # the four primitives, written as CnuasIR programs
  cnuasir_backend.c   # backend vtable, argument marshalling, selection gate
```

Two structural choices apply to this layout.

The instruction classes are not split across `insn_int.c`, `insn_float.c` and
`insn_vec.c`. They are one file, because the vector path needs the scalar
register file and the element width on every access, and splitting them meant
either a wide shared header or passing the same state through three
translation units for no gain in clarity.

The kernels are **not** assembled from `.S` sources at build time. They are
built at run time by the encoders in `encode.h`. Assembling them would make
the backend's capabilities depend on whether a RISC-V toolchain happened to be
installed on the build machine, which is a poor property for a backend that
exists to run everywhere. The encoders are held to the assembler anyway:
`lib/test/cnuasir_interp_smoke` cross checks all 44 of them against
`riscv64-unknown-elf-as` when a toolchain is present, and skips that group
when it is not.

### 7.1 Machine parameters and conventions

| Item | Value | Why |
|---|---|---|
| `VLEN` | 512 bits | Gives `VLMAX` 16 at SEW=32, LMUL=1 |
| Step budget | 100000000 instructions | A malformed object that branches to itself returns `CNUASIR_EXEC_ERR_STEP_LIMIT` instead of hanging the caller's thread |
| Termination | `x1` starts at `text_size` | An ordinary `ret` lands exactly on the end of the text, so the ISA needs no halt instruction |
| Tail elements | Undisturbed past `vl` | Permitted under `vta`, and it makes a result reproducible |
| `vfredusum.vs` order | Ascending, from the scalar seed | The specification permits any order; the interpreter is the reference, so it fixes one |

Registers that a kernel has not defined are **poisoned** before it runs:
`0xDEADBEEFDEADBEEF` in `x5` through `x31`, and a quiet NaN in every `f` and
`v` register. A kernel that reads an undefined register produces an obviously
wrong answer rather than a plausible one that only holds on a zeroed machine.

### 7.2 Trust model

Memory access resolves straight to host addresses. `execute_cnuasir` is
neither safer nor less safe than calling a function pointer the caller
supplied: an object that computes a bad address writes to it. The bounds
check that matters is in the runtime, where `cnuasLaunchKernel` translates a
device pointer and its declared extent, and that is the only place a wrong
length is caught.

### 7.3 Performance

The interpreter is built for correctness and teaching, not throughput. It is
several hundred times slower than the AVX2 backend, and it is deliberately
kept out of the automatic backend race: its `probe()` returns false unless
`CNUAS_COMPUTE_BACKEND=cnuasir` or `CNUAS_CNUASIR_ENABLE` asks for it by name.
It still passes the same numerical conformance suite as every other backend,
including a 128 by 128 by 128 sgemm.

## 8. Worked example, SAXPY in CnuasIR

```asm
# y[i] = a*x[i] + y[i],  i = 0..n-1
# Args: a0=n, a1=x_ptr, a2=y_ptr, fa0=a (scalar f32)
# Assemble with -march=rv64gv; rv64gcv would compress the scalar tail.

saxpy:
1:  vsetvli  t0, a0, e32, m1, ta, ma   # vl = min(a0, VLMAX)
    vle32.v  v1, (a1)                   # x
    vle32.v  v2, (a2)                   # y
    vfmacc.vf v2, fa0, v1               # y = a*x + y
    vse32.v  v2, (a2)
    sub      a0, a0, t0
    slli     t0, t0, 2                  # bytes
    add      a1, a1, t0
    add      a2, a2, t0
    bnez     a0, 1b
    jr       ra
```

The same source compiles unchanged for: real RVV silicon (SiFive U740,
P670), QEMU `-cpu rv64,v`, the Cnuas interpreter, and (Phase 6.5) the
PolarFire fabric.

The equivalent CnuasCC source

```
kernel void saxpy(float *y, float *x, float *alpha, int n) {
    for (int i = 0; i < n; i = i + 1)
        y[i] = alpha[0] * x[i] + y[i];
}
```

compiles through `cnuascc` to the same stripmine shape - the compiler's
`_try_vec_for` path recognises the loop, snapshots `alpha[0]` once with
`flw`, and emits `vsetvli`, `vle32.v`, `vfmacc.vf`, and `vse32.v` in the
same order as above. The scalar tail this hand-written version has (a
`bnez` on `a0`) is replaced by a `bge zero, remaining, end` before the
loop plus a `blt zero, remaining, top` at the bottom, since the source
`for (i = 0; i < n; ...)` is signed and does nothing when `n <= 0`.

## 9. Conformance test suite

`tests/cnuasir/`- a battery of small kernels with known outputs:

| Test | Cover |
|---|---|
| `t_vadd.cnuasir`     | basic `vadd.vv` |
| `t_vfmacc.cnuasir`   | FMA precision |
| `t_mask.cnuasir`     | `vmflt.vv` + `vmerge.vvm` |
| `t_reduce.cnuasir`   | `vfredusum.vs` (allow tolerance) |
| `t_strided.cnuasir`  | strided load/store |
| `t_sgemm_8x8.cnuasir`| inner kernel of SGEMM |
| `t_branch.cnuasir`   | scalar control flow |
| `t_align.cnuasir`    | misaligned load → fault |

Each test runs against:
1. The Cnuas interpreter (`CNUAS_COMPUTE_BACKEND=cnuasir`).
2. `qemu-system-riscv64` (oracle).

Pass = bit-exact match (FP) or within tolerance (reductions).

## 10. Versioning

Header `version` field gates compatibility:

| version | meaning |
|---|---|
| `0x0001` | v0.1 (this doc): SEW=32, LMUL=1 |
| `0x0002` | v0.2: + f16/bf16 |
| `0x0003` | v0.3: + LMUL>1, segment loads |

Interpreter advertises the highest version it supports via
`CNUAS_DCAP_CNUASIR_v01` etc. cap bits in the compute-backend `caps` field.

## 11. Design rationale, questions already settled

Each entry below records a decision that has been taken, with the reasoning
that led to it. None of them is waiting on an answer, and nothing in the
software stack is blocked on this section.

1. **Why not SPIR-V or MLIR?** Both require a substantial parser and
   data-model. RVV is just 32-bit words. For a teaching project the lower
   cognitive load wins. We can add a SPIR-V → CnuasIR translator later if
   demand appears.

2. **Why not WebAssembly SIMD?** Wasm-SIMD is fixed-width 128-bit; we
   want length-agnostic so the same kernel runs on AVX-512 and a
   3-element FPGA fabric. RVV is the natural fit.

3. **Handwritten vs LLVM-generated.** v0.1 ships hand-written kernels,
   because we know exactly which ops the interpreter must support. They are
   built by the encoders in `compute/cnuasir/encode.h` rather than assembled
   from `.S`, for the reason given in section 7. v0.2 and later admit
   LLVM-emitted `.o` after running through the validator.

4. **JIT.** A `compute/cnuasir-jit/` backend that lowers CnuasIR to native
   AVX2/Neon at load time would be Phase 6.4+. Out of scope for v0.1.

5. **Multi-core CnuasIR**. `vsetvli` plus loop = one core. Multi-core needs
   either (a) launch multiple kernel invocations with different argument
   slices (current plan: OpenMP at the C-shim level around the
   interpreter), or (b) add a `gridDim`/`blockIdx` concept to CnuasIR.
   Defer (b) to Phase 7.

6. **FPGA encoding compatibility.** The PolarFire fabric (Phase 6.5)
   will likely not implement a full RVV decoder in v0.1 - instead it
   accepts a compiled "macro-op" stream produced by a host-side CnuasIR →
   FPGA-bitstream translator. The `.cnuasir` source remains the same;
   only the back-end changes. Discussed in `CnuasGPU_FPGA_PolarFire.md`.
