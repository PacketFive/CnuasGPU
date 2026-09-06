# Guide: CnuasCC

CnuasCC is the delivered Python compiler in `tools/cnuascc/`. It accepts the
restricted device language documented in `docs/CnuasCC_Language.md` and emits
one CnuasIR object containing one kernel.

## Compile

```sh
python3 tools/cnuascc-compile.py --fsyntax-only examples/cnuascc/saxpy.cnuascc
python3 tools/cnuascc-compile.py --dump-ast examples/cnuascc/saxpy.cnuascc
mkdir -p examples/build
python3 tools/cnuascc-compile.py \
  -o examples/build/saxpy.cnuasir examples/cnuascc/saxpy.cnuascc
```

Installed, the command is named `cnuascc`.

[`examples/cnuascc/saxpy.cnuascc`](../../examples/cnuascc/saxpy.cnuascc)
uses the canonical vectorizable loop form:

```c
kernel void saxpy(float *y, float *x, float *alpha, int n)
```

`alpha` is a one-element buffer because scalar float kernel arguments are not
representable in the CnuasIR v0.1 calling convention.

## Validate

```sh
make -C examples check-cnuascc
make -C examples check-cnuasir
make -C examples check-cnuasrt
make -C tools check
```

These commands check syntax, emit and validate the object, confirm vector
lowering in the disassembly, and execute it through `cnuasLaunchKernel`.

CnuasCC is not a general C/C++ compiler: no calls, structs, recursion,
dynamic allocation, arbitrary pointer arithmetic, or multiple kernels per
object are delivered.
