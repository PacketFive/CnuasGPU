# Guide: CnuasBLAS

`libcnuasblas` is a cuBLAS-shaped FP32 layer over CnuasRT. Matrices are
**column-major**, while the underlying runtime primitives are row-major; the
library performs the required argument/layout adaptation.

## Delivered calls

- Handle/status: `cnuasblasCreate`, `Destroy`, `GetVersion`,
  `GetStatusString`
- Level 1: `Sscal`, `Saxpy`, `Sdot`, `Snrm2`
- Level 2: `Sgemv`
- Level 3: `Sgemm`

Version 0.1 requires unit vector strides. SGEMV and SGEMM require packed
leading dimensions; SGEMM supports `OP_N` or `OP_T` for A and only `OP_N`
for B. Unsupported layouts return `CNUASBLAS_STATUS_NOT_SUPPORTED`.

## SAXPY example

```sh
make -C examples check-cnuasblas
```

[`examples/cnuasblas_saxpy.c`](../../examples/cnuasblas_saxpy.c) initializes
CnuasRT, uploads `x` and `y`, computes `y = 2*x + y`, and verifies the
downloaded vector using the portable host and scalar backends.

## Full validation

```sh
make -C lib/test cnuasblas_host_smoke
lib/test/cnuasblas_host_smoke
```

The host smoke covers the full v0.1 BLAS logic, including asymmetric
column-major GEMM and transpose cases. Batched, FP16/BF16, and FP64 BLAS are
not delivered.
