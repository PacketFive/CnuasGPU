# Guide: CnuasRT

`libcnuasrt` is the public compute runtime in `lib/libcnuasrt/cnuasrt.h`.
Device pointers are 64-bit offsets, so pass them to `cnuasMemcpy` by casting
through `uintptr_t`.

## Delivered API groups

- Runtime/device: `cnuasInit`, `Shutdown`, `GetDeviceCount`, `SetDevice`,
  `GetDevice`, `GetDeviceProperties`
- Memory: `cnuasMalloc`, `cnuasFree`, `cnuasMemcpy`,
  `cnuasDeviceSynchronize`
- Compute: vector add/scale/dot, ReLU/GELU/SiLU/sigmoid/tanh, row softmax,
  `cnuasSgemm`, `cnuasSgemmNT`
- Modules: `cnuasModuleLoad`, `cnuasLaunchKernel`, `cnuasModuleUnload`

## Named-operation example

```sh
make -C examples check-cnuasrt
```

[`examples/cnuasrt_vector_add.c`](../../examples/cnuasrt_vector_add.c) uses
the host device backend and scalar compute backend. It allocates three
buffers, uploads two vectors, runs `cnuasVectorAddF32`, downloads, and checks
the answer.

The same target also runs
[`examples/cnuasrt_launch.c`](../../examples/cnuasrt_launch.c) with
`CNUAS_COMPUTE_BACKEND=cnuasir`, loading the CnuasCC-built SAXPY object once
and passing three bounded device-pointer arguments plus one scalar.

## Build and validate

```sh
make -C lib
make -C lib check
```

The host arena makes the runtime, compute, activation, SGEMM, BLAS, and module
paths hardware-independent. `multi_gpu_smoke` still needs two real devices.

Streams, events, UVM, JIT, convolution, FFT, FP16/BF16/TF32, and sparse
operations are not delivered APIs.
