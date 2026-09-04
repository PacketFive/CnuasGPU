# CnuasGPU component guides

These guides describe software that is present in this tree. Design documents
elsewhere under `docs/` also discuss future phases; those are not treated as
delivered here.

All commands assume the CnuasGPU repository root. The portable validation was
run on 2026-08-23 with:

```sh
make -C examples check
```

Result: **PASS** for every portable example target.

The gated wrapper was also run:

```sh
make check-device
```

Result: **0 failures, 3 skips** (`cnuasgpu_host_device_smoke`,
`peermem_lifetime_smoke`, and `cnuas-peermem-smoke`) because no kernel
device/RDMA gate was present.

## Delivered-component matrix

| Component | Delivered surface | Guide | Practical example | Validation and result | Gate |
|---|---|---|---|---|---|
| Kernel/device backends | `cnuasgpu.ko`, `cnuasgpu_host.ko`; PCI, host-arena, and host-character-device paths | [CnuasDev and device backends](CnuasDev.md) | [`examples/cnuasdev_host.c`](../../examples/cnuasdev_host.c) | `make -C examples check-cnuasdev` — **PASS**; `make -C lib/test check-device` for a real host node | Kernel headers to build; loaded module/device node to execute gated paths |
| CnuasDev | Enumeration, info/caps, allocation, copies, mapping, hostdev pinned/dma-buf/async calls, CnuasLink frames | [CnuasDev and device backends](CnuasDev.md) | [`examples/cnuasdev_host.c`](../../examples/cnuasdev_host.c) | `make -C examples check-cnuasdev` — **PASS**; covered more deeply by `make -C lib check` | Pinned, dma-buf, async, and live CnuasLink require the relevant kernel backend |
| CnuasRT | Device lifecycle/memory, vector ops, activations, softmax, SGEMM/SGEMM-NT, module load/launch | [CnuasRT](CnuasRT.md) | [`examples/cnuasrt_vector_add.c`](../../examples/cnuasrt_vector_add.c), [`examples/cnuasrt_launch.c`](../../examples/cnuasrt_launch.c) | `make -C examples check-cnuasrt` — **PASS** for scalar and CnuasIR paths | Real PCI/host-character-device execution requires its node; host arena is portable |

## Explicitly not delivered

- No ARM Neon, ARM SVE, RISC-V RVV, FPGA-offload, CUDA, ROCm, or oneAPI
  compute backend is present. The delivered compute sources are scalar,
  CnuasIR, x86 AVX2, and x86 AVX-512.
- The FPGA documents and RTL are bring-up/design material, not a delivered
  `pcie_fpga` userspace compute backend.
- CnuasCCL has an injectable transport vtable, but no
  `cnuasccl_link_transport_from_device()` convenience constructor.
- CnuasRT has no streams, UVM, JIT, convolution, FFT, FP16/BF16 GEMM, TF32,
  or sparse GEMM entry points.
- CnuasBLAS has no batched, half-precision, or double-precision BLAS surface.
- The ggml backend handles the documented `MUL_MAT` cases plus view/no-op graph
  nodes; it is not a complete ggml accelerator backend.
