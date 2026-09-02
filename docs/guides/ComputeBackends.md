# Guide: compute backends

Compute backends receive host virtual addresses after CnuasDev has mapped
device memory. The delivered ABI is `struct cnuas_compute_ops` version 0.3 in
`lib/compute/common/cnuas_compute_ops.h`.

## Delivered artifacts

| Artifact | Availability |
|---|---|
| `libcnuasrt-scalar.so` | All architectures |
| `libcnuasrt-cnuasir.so` | All architectures |
| `libcnuasrt-avx2.so` | x86-64 builds |
| `libcnuasrt-avx512.so` | x86-64 builds |

The loader probes CPU support and normally selects the highest-priority usable
backend. CnuasIR is explicit opt-in.

```sh
CNUAS_COMPUTE_BACKEND=scalar ...
CNUAS_COMPUTE_BACKEND=cnuasir ...
CNUAS_BACKEND_DIR=$PWD/lib/compute ...
CNUAS_COMPUTE_LIST=1 CNUAS_COMPUTE_VERBOSE=1 ...
```

The implemented operations are vector add/scale/dot, FP32 GEMM, FP32
GEMM-NT, FP32 activations/softmax on scalar and x86 backends, and CnuasIR
execution on the interpreter backend. Capability bits must be checked before
calling optional vtable entries.

## Direct ABI example

```sh
make -C examples check-compute
```

[`examples/compute_backend.c`](../../examples/compute_backend.c) links the
backend archive with `--whole-archive`, selects scalar for deterministic
validation, obtains the vtable, and calls `vector_add_f32`.

## Validation

```sh
make -C lib/test compute_backend_smoke compute_so_smoke
lib/test/compute_backend_smoke
lib/test/compute_so_smoke
```

The first checks built-in backends and numerical operations; the second loads
the actual shared objects. ARM Neon/SVE, RISC-V RVV, and FPGA-offload backends
are described in design material but are not present in this tree.
