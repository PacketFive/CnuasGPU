# CnuasCC device language, v0.1

Status: front end and code generation available (roadmap 8.3b, 8.3c)

CnuasCC is the device language for CnuasGPU. It is a small subset of C,
cut down to what the CnuasIR v0.1 instruction set can express directly.
This document is the reference for the subset. It is written so that a
reader can tell, for any restriction, whether it is there because of the
hardware model or because of a decision that could be revisited.

## 1. Why a subset rather than C

The obvious alternative was to accept C and diagnose the parts that
cannot be lowered. That was rejected. A compiler that accepts a language
and then rejects half of its programs at the code generation stage
produces errors a long way from the cause, in terms the author of the
source did not use. Cutting the grammar instead means every rejection
happens in the front end, at a token, with a note saying what to write.

The cost is that a CnuasCC file is not a C file, so it cannot be compiled
by a host compiler for comparison. Programs used for testing therefore
have a twin written outside the compiler, and the tests compare
the two.

## 2. Grammar

A translation unit is a sequence of kernels. There are no global
variables, no type declarations, no preprocessor and no includes.

```
unit    = kernel*
kernel  = "kernel" "void" name "(" params? ")" block
params  = param ("," param)*
param   = ("int" | "float") "*"? name
block   = "{" statement* "}"
```

Statements are `block`, a local declaration, an expression statement,
`if` with an optional `else`, `while`, `for`, `return` with no value,
`break` and `continue`.

```
decl    = ("int" | "float") name ("=" expr)? ";"
if      = "if" "(" expr ")" statement ("else" statement)?
while   = "while" "(" expr ")" statement
for     = "for" "(" (decl | expr? ";") expr? ";" expr? ")" statement
```

Expressions are integer and floating literals, names, indexing, the
unary operators `-`, `!` and `~`, the binary operators `* / % + - << >>
< <= > >= == != & ^ | && ||`, plain assignment and the compound
assignments. Assignment is right associative and everything else is left
associative, with the precedence C uses.

`&&` and `||` evaluate their right operand only when the result is not
already known, as in C.

## 3. Types

There are three types a program can name: `int`, `float`, and pointer to
either.

`int` is 64 bits and signed. `float` is IEEE 754 binary32. There is no
`double`, no unsigned type, and no integer type of any other width. A
narrower type would need the RV64 word forms, which are not in the v0.1
subset.

An `int` converts to a `float` and back wherever C would convert them,
and the conversion is written into the syntax tree by the type checker
rather than left for the code generator to infer.

## 4. What is deliberately absent

Each entry says why, because the reasons are not all the same and only
some of them are permanent.

**No scalar `float` parameter.** The v0.1 instruction subset has no move
between the integer and the floating point register files, so a float
handed over in an argument register could not be got out of it. Pass a
`float *` and read element zero. The launch API has no floating point
argument kind for the same reason. This lifts when `fmv.w.x` enters the
subset.

**No pointer arithmetic, no pointer comparison, no pointer local, no
assignment to a pointer.** A pointer in CnuasCC is a buffer argument
resolved by the runtime before the kernel starts, not an address the
program computes. Indexing is the only operation on it. This keeps every
memory access attributable to a named buffer, which is what makes the
bounds check at launch meaningful.

**No pointer in a condition.** C would read `if (p)` as a null test.
Here it would always be true, because a launch with a pointer that does
not resolve is refused before the kernel runs. Accepting it would give
the reader a safety check that cannot fire.

**No function calls.** There is no call ABI in v0.1 and no stack
discipline. A kernel is a leaf.

**No `++` or `--`.** These are refused rather than unlexed, so the error
can suggest `i = i + 1`. They would be straightforward to add; they are
out because the increment forms in expressions raise sequencing
questions the subset has no answer for.

**No unary `*` or `&`.** Indexing covers the first and there is nothing
the second could be used for without addresses.

**No `switch`, no `goto`, no `do while`, no comma operator, no ternary.**
Each is expressible with what is present. They are out to keep the code
generator small, and any of them could be added later.

**No arrays, no structures, no unions, no `sizeof`.** There is no
aggregate model in v0.1.

**No `double`, no string or character literal.** There is nothing to
lower them to.

## 5. Limits

A kernel takes at most 64 arguments, which is `CNUASIR_MAX_ARGS` in
`lib/cnuasir/cnuasir.h`. The front end checks it so that the failure
arrives at the declaration rather than at load time.

An integer literal must fit in 64 bits. Literals wider than the twelve
signed bits of an immediate are materialised by the code generator, so
only the register width limits them.

## 6. Diagnostics

A diagnostic carries a line, a column, a message, and usually a note
saying what to write instead. The note is the part that matters for a
restricted language: a reader who hits `a kernel may not take a float
argument` needs to be told to pass a `float *` in the same breath, or
the restriction reads as a defect.

Compilation stops at the first error. There is no recovery and no error
cascade, which is a deliberate trade: recovery in a recursive descent
parser produces follow-on errors that are usually wrong, and the subset
is small enough that fixing one error and running again is cheap.

## 7. Using the compiler

```
cnuascc --fsyntax-only kernel.cc     # check, produce nothing
cnuascc --dump-ast     kernel.cc     # print the checked syntax tree
```

The dump shows the type of every expression and every conversion the
checker inserted, which is the only way to see from outside whether the
front end read the program the way it was meant.

Exit status is 0 when the source is accepted, 1 when it is rejected, and
2 when the file could not be read. The last two are kept apart so a build
rule can tell a compile error from a missing file.

`-o` names the object to write; without it the object takes the name of
the source with a `.cnuasir` suffix. A source must define exactly one
kernel, because a CnuasIR object holds one and writing only the first
would be worse than refusing.

In the source tree the driver is `tools/cnuascc-compile.py`, named so it
does not shadow the `tools/cnuascc` package beside it. It installs as
`cnuascc`.

## 8. Example

```c
kernel void saxpy(float *y, float *x, float *alpha, int n)
{
    for (int i = 0; i < n; i += 1)
        y[i] = alpha[0] * x[i] + y[i];
}
```

`alpha` is a buffer rather than a scalar for the reason in section 4.

## 9. Structure of the implementation

| File | Role |
| --- | --- |
| `tools/cnuascc/lexer.py` | tokens, comments, literals |
| `tools/cnuascc/nodes.py` | syntax tree and the type system |
| `tools/cnuascc/parser.py` | recursive descent, precedence table |
| `tools/cnuascc/sema.py` | name resolution, type checking, conversions |
| `tools/cnuascc/dump.py` | text form of a checked tree |
| `tools/cnuascc/encode.py` | RV64 instruction encoder |
| `tools/cnuascc/codegen.py` | checked tree to machine code |
| `tools/cnuascc-compile.py` | driver |
| `tools/test/test_cnuascc.py` | tests, run by `make -C tools check` |

The stages are separate files so each can be tested on its own. The
tests are weighted towards programs that must be rejected, and towards
the exact wording of the rejection, because a front end for a restricted
language is mostly a machine for saying no.

## 10. Code generation

Code generation lowers the checked tree to the CnuasIR v0.1 subset and
emits an object through the existing packer, which
`cnuasir-validate.py` accepts. Every emitted word is required to decode
inside the subset; a word the decoder does not recognise would be
refused by the interpreter at run time, so the tests reject it at
compile time instead.

The lowering has two paths: a scalar one that covers the whole language,
and a vector one that recognises a canonical elementwise `for` loop and
emits a stripmined RVV loop instead. The two paths agree bit for bit on
the loops the vector path takes, because the operations it uses are the
same operations the scalar path would have used and both sides are
binary32. That agreement is what lets the vector path fall back to the
scalar one whenever a body does not fit the pattern below, without
changing the observable result.

Correctness is checked by running compiled kernels on the interpreter and
comparing against the same arithmetic evaluated outside the compiler,
because agreement between the compiler and the disassembler would prove
only that they share an opinion. Floating point results are compared
exactly rather than within a tolerance, since both sides are binary32.

### 10.1 Registers

There is no stack, so nothing can be spilled. Every parameter and local
holds a register for the whole kernel and expression temporaries come
from a pool used as a stack. A kernel that needs more registers than
exist is refused at the declaration that ran out, rather than compiled
into code that quietly overwrites an argument.

### 10.2 Floating point literals

The subset has no move between the integer and floating point register
files and no constant pool, so a literal cannot simply be loaded. It is
materialised instead: every finite binary32 value is an integer times a
power of two, where the integer fits in the 24 bit significand, so
`fcvt.s.w` converts it exactly and a multiply or divide by a power of two
adjusts the exponent without rounding. Ordinary literals such as `2.0f`
fold into the converted integer and cost a single conversion.

### 10.3 Two limits that come from the instruction set

An `int` is 64 bits, but the subset has no `ld` or `sd`, so an `int *`
cannot be subscripted. The 32 bit access would truncate every element and
stride the buffer at half its pitch, so the compiler refuses it and says
why. Integer data belongs in scalar parameters, and buffers are
`float *`, which is what the example in section 8 does.

Conversion between `int` and `float` uses `fcvt.s.w` and `fcvt.w.s`;
there is no `fcvt.s.l` or `fcvt.l.s` in the subset. A conversion is
therefore faithful only for values that fit in 32 bits. The value is not
generally known at compile time, so this cannot be diagnosed.

Both limits are properties of CnuasIR v0.1, not of the language, and
would go away if the subset gained the instructions.

### 10.4 Vector lowering of canonical for-loops

The vector lowering path recognises one exact shape and lowers it to a
length-agnostic stripmined RVV loop. Any deviation from the shape falls
back to scalar code, which is safe because both paths compute in
binary32.

The shape is

```
for (int I = 0; I < N; I = I + 1) {
    B[I] = <vector expression>;
    ...
}
```

with these constraints on the header:

- `I` is fresh in the for-init and has type `int`.
- The termination is `I < N` where `N` is a bare `int` parameter or an
  `int` literal. `n + 1` or a call are not the canonical shape.
- The step is exactly `I = I + 1` (or `1 + I`). A stride of two or any
  other update is not the canonical shape.

Every statement in the body is an assignment `B[I] = E;` where `B` is a
`float *` parameter and `E` is built from:

- `B[I]` (element load, becomes `vle32.v`),
- `B[0]` (loop-invariant scalar snapshot taken once before the loop
  with `flw`, then splat with `vfmv.v.f` when the operator requires a
  vector operand),
- a binary32 literal (materialised in a scalar float register the same
  way section 10.2 describes, then splat if needed),
- unary `-` on any of the above,
- binary `+`, `-`, `*` on any of the above.

Division is not vectorised because CnuasIR v0.1 has no `vfdiv.vv`. It
falls back to scalar and stays inside the subset. Integer arithmetic in
the body, or an assignment to an `int` local, is not vectorised for the
same reason: there is no `vfcvt.f.x.v` in the subset, so the vector
path would have to reject the code rather than silently truncate.

A read of `B[0]` and a write of `B[I]` to the same buffer in the same
loop is refused, because the scalar snapshot is taken before the loop
runs and a later store to `B[I]` would then race with the fixed value.
The loop falls back to scalar so `B[0]` is reloaded per iteration and
the observable behaviour matches the source.

The emitted stripmine uses one `vsetvli t0, remaining, e32, m1, ta, ma`
per iteration, so a request for zero to `VLMAX` elements is handled by
`vl` directly and the tail after the last full block is one more
iteration with a smaller `vl`. A signed-negative trip count is caught
by a `bge zero, remaining, end` before the loop, matching the scalar
`for (i = 0; i < n; ...)` semantics; without that guard the unsigned
`avl` would wrap and walk the whole 64-bit address space one block at
a time.

Two special patterns are folded into single instructions rather than a
multiply and an add:

- `B[I] + M * V` or `M * V + B[I]`, where `M` is a splat (`B[0]` or a
  literal) and `V` is `B[I]`, uses `vfmacc.vf vd, fs1, vs2` if the
  target of the assignment is also the accumulator side. That is the
  SAXPY pattern, so `y[i] = alpha[0] * x[i] + y[i]` compiles to a
  single fused multiply-add per element.
- Unary `-E` uses a zero splat plus `vfsub.vv`, since v0.1 has no
  `vfneg.v`.

Vector register allocation is a simple bump per stripmine iteration
starting at `v1`, since `v0` is the mask register (CnuasIR §3.4).
Expressions that need more than 31 live vectors are refused with a
diagnostic rather than compiled into code that overwrites `v0`.
