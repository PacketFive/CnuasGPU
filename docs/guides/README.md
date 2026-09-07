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
| Compute backends | Loader ABI 0.3; scalar, CnuasIR, and x86 AVX2/AVX-512 artifacts on x86-64 | [Compute backends](ComputeBackends.md) | [`examples/compute_backend.c`](../../examples/compute_backend.c) | `make -C examples check-compute` — **PASS**; `compute_backend_smoke` and `compute_so_smoke` run in `make -C lib check` | ISA-specific artifacts depend on build architecture and CPU probe |
| CnuasIR and tools | C object parser plus pack, validate, and disassemble tools; interpreting backend | [CnuasIR and tools](CnuasIR.md) | [`examples/cnuasir_object_info.c`](../../examples/cnuasir_object_info.c) | `make -C examples check-cnuasir` — **PASS** | GNU/LLVM RISC-V tools are optional only for cross-checks and hand assembly |
| CnuasRT | Device lifecycle/memory, vector ops, activations, softmax, SGEMM/SGEMM-NT, module load/launch | [CnuasRT](CnuasRT.md) | [`examples/cnuasrt_vector_add.c`](../../examples/cnuasrt_vector_add.c), [`examples/cnuasrt_launch.c`](../../examples/cnuasrt_launch.c) | `make -C examples check-cnuasrt` — **PASS** for scalar and CnuasIR paths | Real PCI/host-character-device execution requires its node; host arena is portable |
| CnuasBLAS | Handle API; SSCAL, SAXPY, SDOT, SNRM2, SGEMV, SGEMM | [CnuasBLAS](CnuasBLAS.md) | [`examples/cnuasblas_saxpy.c`](../../examples/cnuasblas_saxpy.c) | `make -C examples check-cnuasblas` — **PASS**; full host smoke runs in `make -C lib check` | None for host arena; real device is optional |
| CnuasCCL | Bootstrap/membership, broadcast, all-reduce, all-gather, injectable CnuasLink payload transport | [CnuasCCL](CnuasCCL.md) | [`examples/cnuasccl_single_rank.c`](../../examples/cnuasccl_single_rank.c) | `make -C examples check-cnuasccl` — **PASS**; multi-rank fake-link smoke runs in `make -C lib check` | Live fabric needs a caller-supplied transport adapter and CnuasLink device |
| CnuasCC | CnuasCC subset compiler to one CnuasIR object | [CnuasCC](CnuasCC.md) | [`examples/cnuascc/saxpy.cnuascc`](../../examples/cnuascc/saxpy.cnuascc) | `make -C examples check-cnuascc` — **PASS**; compiler suite runs in `make -C tools check` | None |
| CnuasSMI | Table/list output and CSV/JSON queries | [CnuasSMI](CnuasSMI.md) | [`examples/cnuassmi_query.sh`](../../examples/cnuassmi_query.sh) | `make -C examples check-cnuassmi` — **PASS** with host backend | Some sysfs-backed fields require a kernel device |
| ggml/Ollama backend | Out-of-tree `libggml-cnuas.so` implementing supported `MUL_MAT` cases | [ggml and Ollama](GGML_Ollama.md) | [`examples/ggml/run-llama.sh`](../../examples/ggml/run-llama.sh), [`run-ollama.sh`](../../examples/ggml/run-ollama.sh) | `make -C examples check-ggml LLAMA_CPP=/path/to/matching/llama.cpp` — **EXTERNAL GATE**, not run in this checkout | Matching shared ggml build, llama.cpp/Ollama, and model/test data |
| Peer memory | dma-buf export wrapper and optional `ibv_reg_dmabuf_mr` registration | [Peer memory](PeerMemory.md) | [`examples/peermem_caps.c`](../../examples/peermem_caps.c) | `make -C examples check-peermem` — **PASS**; `make -C peermem check` is portable | Export lifetime needs `/dev/cnuasgpuN`; end-to-end needs CnuasNIC/RDMA |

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
