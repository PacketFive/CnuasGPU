# CnuasGPU - Compute Backends

> Status: design, Phase 6.0a.
> Author: Cnuas VDC project.
> Audience: implementers of `libcnuasrt` compute backends and of CnuasGPU
> device drivers. Reviewers familiar with NVIDIA's libcublas / CUDA driver
> split and with cpu-feature-based dispatch (Intel iFunc, libsimdpp, OpenBLAS
> capability table) will recognise most patterns here.

## 1. Why split out a compute-backend layer?

Today `libcnuasrt`'s compute primitives (`cnuasVectorAddF32`, `cnuasSgemm`, …)
embed x86 AVX2/FMA intrinsics directly in `cnuasrt.c`. That is workable while
the only target is the QEMU-emulated CnuasGPU running on a host with AVX2; it is
unworkable as soon as we want to run on:

- An AVX512-capable host (we want to use it).
- An ARM64 host (Neon / SVE).
- A RISC-V host (Vector extension when present, scalar otherwise).
- A PolarFire SoC where the actual compute happens in fabric, not on the CPU.

The compute-backend layer abstracts "what runs `cnuasSgemm`" behind a vtable
and lets us ship multiple implementations side by side.

## 2. Two orthogonal axes

The CnuasGPU stack has **two** decisions to make at runtime, not one:

| Axis | Question | Lives in |
|---|---|---|
| Device backend | *Where does memory and the control plane live?* (`/dev/cnuasgpuN`, in-process anonymous shm, PCIe FPGA) | `libcnuasdev`, see `CnuasGPU_Device_Backends.md` |
| Compute backend | *What machine code (or fabric) actually executes a kernel?* | `libcnuasrt`- this document |

A binary is the cross-product. e.g.:

| Device | Compute | Use case |
|---|---|---|
| chardev | x86_avx2  | Today: AVX2 host, QEMU guest |
| chardev | x86_avx512 | AVX512 host, QEMU guest |
| host    | x86_avx512 | Native developer laptop, no VM |
| host    | scalar    | Cross-compiled CI, qemu-user |
| host    | arm_neon  | Apple Silicon native |
| pcie_fpga | fpga_offload | PolarFire SoC, fabric does SGEMM |

The two axes are mostly independent: any device backend can in principle pair
with any compute backend, although obvious combinations dominate (FPGA device
usually pairs with FPGA-offload compute).

## 3. ABI

### 3.1 Capability bitmap

```c
typedef uint64_t cnuas_compute_caps_t;

#define CNUAS_CAP_VEC_F32         (1ull <<  0)  /* VectorAdd/Scale/Dot */
#define CNUAS_CAP_GEMM_F32        (1ull <<  1)
#define CNUAS_CAP_GEMM_F16        (1ull <<  2)
#define CNUAS_CAP_GEMM_BF16       (1ull <<  3)
#define CNUAS_CAP_CONV2D_F32      (1ull <<  4)
#define CNUAS_CAP_FFT_C32         (1ull <<  5)
#define CNUAS_CAP_TENSOR_CORE     (1ull <<  6)  /* native mma units */
#define CNUAS_CAP_CNUASIR_EXEC       (1ull <<  7)  /* can run CnuasIR bytecode */
#define CNUAS_CAP_REDUCE          (1ull <<  8)
#define CNUAS_CAP_ACTIVATION_F32  (1ull <<  9)  /* relu/gelu/silu/... */
#define CNUAS_CAP_AVX512          (1ull << 16)  /* informational */
#define CNUAS_CAP_NEON            (1ull << 17)
#define CNUAS_CAP_SVE             (1ull << 18)
#define CNUAS_CAP_RVV             (1ull << 19)
```

A backend reports the set of capabilities it implements; the dispatcher can
then route operations or fall back. A backend that does not implement an op
must leave the corresponding function pointer NULL (it is **not** required to
provide a slow scalar fallback - the dispatcher handles that).

### 3.2 Vtable

```c
struct cnuas_compute_ops {
    const char           *name;          /* "x86_avx512", "fpga_polarfire" */
    const char           *version;       /* "0.2.0" */
    cnuas_compute_caps_t   caps;

    /* Lifecycle */
    cnuasError_t (*init)(void);
    void        (*shutdown)(void);

    /* Linear algebra (v1 set) */
    cnuasError_t (*vector_add_f32)(float *c, const float *a,
                                  const float *b, size_t n);
    cnuasError_t (*vector_scale_f32)(float *y, const float *x,
                                    float alpha, size_t n);
    cnuasError_t (*vector_dot_f32)(const float *a, const float *b,
                                  size_t n, float *out);
    cnuasError_t (*sgemm)(int M, int N, int K,
                         float alpha,
                         const float *A, int lda,
                         const float *B, int ldb,
                         float beta,
                         float       *C, int ldc);

    /* Optional: execute CnuasIR bytecode (Phase 6.4). NULL if not supported. */
    cnuasError_t (*execute_cnuasir)(const void *program, size_t bytes,
                                void **args, size_t n_args);

    /* Elementwise activations (ABI 0.2). Present iff CAP_ACTIVATION_F32. */
    cnuasError_t (*act_relu_f32)(float *y, const float *x, size_t n);
    cnuasError_t (*act_gelu_f32)(float *y, const float *x, size_t n);
    cnuasError_t (*act_silu_f32)(float *y, const float *x, size_t n);
    cnuasError_t (*act_sigmoid_f32)(float *y, const float *x, size_t n);
    cnuasError_t (*act_tanh_f32)(float *y, const float *x, size_t n);
    cnuasError_t (*act_softmax_f32)(float *y, const float *x,
                                    size_t rows, size_t cols);

    /* Row-major C = alpha * A * B' + beta * C (ABI 0.3).
       Present iff CAP_GEMM_NT_F32. */
    cnuasError_t (*sgemm_nt)(int M, int N, int K,
                            float alpha,
                            const float *A, int lda,
                            const float *B, int ldb,
                            float beta,
                            float       *C, int ldc);

    /* Reserved for future expansion (conv, fft, batched gemm). */
    void       *reserved[9];
};
```

#### 3.2.1 Activations (ABI 0.2)

The six activation entry points were added in ABI 0.2. They occupy the front
of what was previously `reserved[16]`, so the struct size and every earlier
field offset are unchanged, and a backend compiled against ABI 0.1
zero-fills them and remains loadable. A caller must therefore test
`CAP_ACTIVATION_F32` (or the pointer) before calling, exactly as it already
does for `execute_cnuasir`.

They are separate entry points rather than one call taking a selector
because a backend that maps them onto a device unit needs a distinct
dispatch per function, and a selector would have to be decoded on every
call.

All of them permit `y == x`. Activation in place is the normal case in an
inference graph, and every implementation reads element `i` before writing
it, which is what makes that safe. `act_softmax_f32` is row-wise over a
row-major `rows x cols` matrix and subtracts the row maximum before
exponentiating, so a row of large logits yields a distribution rather than
`NaN`.

All six activations are vectorised in the AVX2 and AVX-512 backends. The
ordering was deliberate. `relu` came first because `max(x, 0)` is exact
and needs no polynomial; the other five were held back until a vector
`exp` existed that had been checked rather than assumed, because an
activation that is merely slow is a performance problem, whereas one
whose `exp` is wrong in a tail is a correctness problem that surfaces as
a model producing plausible nonsense.

The vector kernels live in `lib/compute/common/cnuas_activations_simd.h`
as one macro-parameterised algorithm instantiated per instruction set,
so that AVX2 and AVX-512 cannot drift apart as they would if each were
written out by hand. `exp` uses a Cody-Waite range reduction and a Cephes
degree-6 polynomial, and applies `2^k` in two halves rather than one:
scaling in a single step overflows the exponent field near the top of the
range and flushes results that should be denormal to zero, which is what
would otherwise make `silu(-100)` return `0`.

They are checked two ways. `lib/test/compute_backend_smoke.c` runs the
differential test against an independent double-precision oracle on every
backend, including the saturating tails. `lib/test/activation_exhaustive.c`
goes further and sweeps **all 2^32 binary32 bit patterns** per function
against the same oracle; it is not part of `make check` because it is a
full-domain evidence run. Reproduce one backend with:

```sh
CNUAS_EXHAUSTIVE_BACKEND=avx2 make -C lib/test exhaustive
```

At revision `f3e5f47ed84fe22840469c07cc4117e4acc69901`, the AVX2 run on a
12-thread AMD Ryzen 5 PRO 5650GE completed all five unary functions in
3 minutes 35.79 seconds, consumed 215.77 CPU seconds, and reached
2,816 KiB maximum resident memory. Both AVX2 and AVX-512 have been run
over the full domain on hardware, with identical error figures: `relu`
bit-exact, `sigmoid` 3 ulp, `tanh` 1 ulp, `silu` worst case 1.5 percent of
the conformance tolerance, and `gelu` within tolerance.

The sweep judges by the conformance tolerance pair rather than by raw ulp,
and the reason is visible in the `gelu` figures, which show a maximum of
roughly 8.7e8 ulp yet pass. For negative `x`, `0.5x(1 + erf(x/sqrt(2)))`
cancels catastrophically, and no finite-precision `erf` can carry relative
accuracy through that cancellation. The maximum absolute error is 4.7e-7,
inside the 1e-6 absolute tolerance. `gelu` uses the Abramowitz and Stegun
7.1.26 `erf` rather than the more common `tanh` approximation of GELU,
because the `tanh` form is out by about 3e-4 near `|x| = 2.3` and would
fail the 1e-4 conformance tolerance outright.

One consequence of the AVX-512 activations is worth recording. They are
the first genuine dependency in the tree on the AVX-512 DQ subset, through
`_mm512_and_ps` and its siblings; the pre-existing `_mm512_reduce_add_ps`
is synthesised by the compiler and needs only F. The backend has always
been compiled with `-mavx512dq`, but `avx512_probe()` checked only F and
FMA, so on a Knights Landing or Knights Mill part, which have F but not
DQ, the backend would have won selection and then died with SIGILL. The
probe now checks DQ as well.

One detail worth recording because it is easy to get backwards: `vmaxps`
returns its **second** operand when the comparison is unordered. The
vectorised ReLU therefore computes `max(x, zero)`, which maps `NaN` to
`0.0f` and agrees with the scalar expression `x > 0 ? x : 0`. Written the
other way round it would propagate the `NaN` and disagree with the scalar
backend on precisely the inputs a test is least likely to cover. This was
established by running it, not by reading the manual.

Pointers are operating on **host virtual addresses**. The device backend is
responsible for `mmap`-ing device memory into the caller's address space (or,
in the `host` device backend, simply returning the anonymous allocation).
Compute backends never see `cnuasDevicePtr_t` directly - they see plain
`float *`.

Rationale: by the time compute is dispatched, the address translation has
happened. This keeps compute backends free of device-specific knowledge,
which is what allows the same `x86_avx512` backend to work whether memory
came from `/dev/cnuasgpu0` or from `malloc`.

#### 3.2.2 Transposed GEMM (ABI 0.3)

`sgemm_nt` computes `C = alpha * A * B' + beta * C` with every matrix
row-major, where `A` is `M` by `K` with leading dimension `lda` and `B` is
`N` by `K` with leading dimension `ldb`. `B` is therefore indexed by
(column of `C`, position along `K`), which is the transpose of what `sgemm`
takes. It occupies the front of what was `reserved[10]`, so as with the
activations the struct size and every earlier offset are unchanged and a
backend compiled against ABI 0.2 zero-fills it and remains loadable.
Callers must test `CAP_GEMM_NT_F32`, or the pointer, before calling.

It is a separate entry point rather than a flag on `sgemm` because a flag
would have to be tested in the inner loop or dispatched around, and more
importantly because the two have different memory behaviour that the
kernel wants to know at compile time. In `sgemm_nt` both operands advance
contiguously along `K`, so the reduction is two unit-stride streams; in
`sgemm` the second operand is strided by `ldb`.

This is the shape a neural network actually asks for. A weight matrix
stored one row per output neuron, applied to a batch of activations, is
`A` times `B` transposed, and a caller without this entry point has to
materialise the transpose in a scratch buffer first, at the cost of a
full pass over the weights and an allocation on the critical path.

Adding it cost almost nothing in the vectorised backends, which is worth
recording because it is not obvious. The blocked kernel already packs
both operands into its own panel layout before the microkernel sees them,
so the transposed case differs only in which address the packing step
reads. `pack_B_t` is four lines; the blocking, the microkernel and the
edge handling are shared verbatim with `sgemm`. Because the packed panel
and hence the summation order are identical, `sgemm_nt` and `sgemm` are
required to agree bit for bit given the same mathematical operands, and
`compute_backend_smoke` asserts exactly that alongside a double-precision
oracle. The bit-exact comparison is the stronger of the two: an injected
one-part-in-10^4 perturbation of a single packed element trips it at every
shape, while passing the oracle's tolerance unnoticed.

The compatibility claim above was checked by construction rather than by
reading the struct. A copy of the tree was reverted to the ABI 0.2 header,
with the `sgemm_nt` member and its capability bit removed outright rather
than merely left unset, and `libcnuasrt-scalar.so` and `libcnuasrt-avx2.so`
were rebuilt from it. Loaded through `CNUAS_BACKEND_DIR` into a loader
built at 0.3, both report `abi_minor` 2, present `sgemm_nt` as `NULL` and
`CAP_GEMM_NT_F32` as clear, and still give correct results from `sgemm`
and the activations. On the caller side `cnuasSgemmNT` returns
`cnuasErrorNotSupported` and `cnuasblasSgemm` with `CNUASBLAS_OP_T`
returns `CNUASBLAS_STATUS_NOT_SUPPORTED`, while the untransposed paths are
unaffected. Repeating the same two binaries against the 0.3 backends
reverses every one of those outcomes, which is what shows the check is
discriminating rather than vacuous.

This matters more than it might appear. The `ggml` integration described
in `CnuasGPU_GGML_Backend.md` ran into precisely the opposite situation
upstream, where a structure gained a field without a version change, so
the loader's check could not tell the two layouts apart. The property
relied on here, that a member added at the front of the reserved area is
read as `NULL` by a newer loader against an older backend, is cheap to
assert and expensive to discover the absence of.

### 3.3 Backend object instances

Each backend exposes a single, statically-allocated `struct cnuas_compute_ops`
via a known symbol:

```c
extern struct cnuas_compute_ops cnuas_compute_backend;
```

The build system links exactly one backend object into each shared library:

| Artefact | Backend |
|---|---|
| `libcnuasrt-scalar.so` | Always-available scalar fallback |
| `libcnuasrt-avx2.so`   | x86-64 + AVX2 + FMA |
| `libcnuasrt-avx512.so` | x86-64 + AVX-512F/VL/DQ/BW |
| `libcnuasrt-neon.so`   | ARM64 + Neon |
| `libcnuasrt-sve.so`    | ARM64 + SVE |
| `libcnuasrt-rvv.so`    | RISC-V + V (RVV 1.0) |
| `libcnuasrt-fpga.so`   | FPGA offload (Phase 6.5+) |

## 4. Loader and dispatch

### 4.1 Always-built loader: `libcnuasrt.so`

`libcnuasrt.so` is **not** a compute backend. It is a thin (~300 LOC) loader
that:

1. Walks a search path looking for `libcnuasrt-${name}.so`, stopping at the
   first directory that yields any backend:

   | Order | Directory |
   |---|---|
   | 1 | `$CNUAS_BACKEND_DIR`, if set |
   | 2 | the directory holding `libcnuasrt.so` itself |
   | 3 | `<that directory>/cnuas/` |
   | 4 | `<that directory>/../compute/` (the un-installed build tree) |
   | 5 | `/usr/local/lib/cnuas/` |
   | 6 | `/usr/lib/cnuas/` |

   Directories are **not** merged. Mixing a backend from a build tree with
   a loader from an installed copy is the kind of skew that produces a bug
   report nobody can reproduce.

   The directory is resolved with `dladdr()` at runtime rather than baked
   in as an rpath, because `dlopen()` does not expand `$ORIGIN`.

2. `dlsym()`s `cnuas_compute_backend` from each and rejects any whose
   `abi_major` differs from the loader's: a vtable from another ABI major
   may have been reordered, so calling through it would be undefined
   rather than merely unsupported.

3. Asks each surviving backend's `probe()` whether it can run on this CPU.
   The CPU-feature test lives *inside* the backend - `__builtin_cpu_supports`
   on x86, `getauxval(AT_HWCAP)` on ARM64 and RISC-V - which is why the
   objects have to be opened before they can be interrogated. Opening a
   library is not executing its SIMD, so this is safe on a CPU that cannot
   run the code.

4. Honours `CNUAS_COMPUTE_BACKEND` if set, accepting either the artefact
   name (`avx2`) or the backend's own name (`x86_avx2`). If the named
   backend is missing or fails its probe, the loader warns and falls
   through to auto-selection rather than failing outright.

5. Otherwise picks the highest-priority backend whose probe passed
   (see §4.2), and exposes its function pointers as the public `libcnuasrt`
   API.

`cnuasInit(flags)` is what triggers this. If no backend can be loaded,
`cnuasInit` returns `cnuasErrorInitializationError` and the loader prints the
directory to set `CNUAS_BACKEND_DIR` to.

If the caller linked `libcnuas_compute.a` instead, the backends compiled
into it are used as a last resort when the search finds nothing. That
fallback only engages if the archive was linked with `--whole-archive`:
the loader refers to the built-ins through weak undefined symbols, and a
weak undefined reference does not pull a member out of an archive.

### 4.2 Priority order (default auto-detect)

```
x86-64:        avx512 > avx2 > scalar
arm64:         sve    > neon > scalar
riscv64:       rvv    > scalar
otherwise:     scalar
```

When a CnuasGPU device with `CNUAS_CAP_FPGA_FABRIC` is opened, the device
metadata can force `fpga_offload` to top of the list even on an AVX2 host.

### 4.3 Override

| Env var | Effect |
|---|---|
| `CNUAS_COMPUTE_BACKEND=avx2` | Force AVX2 even if AVX512 is available. Error if AVX2 not present. |
| `CNUAS_COMPUTE_BACKEND=scalar` | Force scalar. Useful for correctness debugging. |
| `CNUAS_BACKEND_DIR=/path` | Override library search path. |
| `CNUAS_COMPUTE_LIST=1` | Print probed CPU features + chosen backend at init time and exit. |
| `CNUAS_COMPUTE_VERBOSE=1` | Log dispatch decisions to stderr. |

### 4.4 Multi-version cohabitation

Multiple `libcnuasrt-${name}.so` files can be installed at once. They are
mutually exclusive **per process** but two processes on the same host can
each load their own backend. This is how a developer can compare AVX2 vs
AVX512 performance on the same host without reboot or rebuild.

### 4.5 Backends are never unloaded

Once a backend is `dlopen()`ed it stays mapped for the life of the process.
The loader must not `dlclose()` it, even on `cnuasShutdown()`.

This is not tidiness, it is a correctness requirement. The SIMD backends
parallelise with OpenMP, and libgomp keeps its worker threads parked in a
pool between parallel regions with return addresses pointing into the
backend's text. Unmapping that text while the pool is alive makes the
*next* parallel region fault inside libgomp, a long way from the
`dlclose()` that caused it. Selection happens once per process, so there is
nothing to gain from unloading, and `lib/test/compute_so_smoke.c` documents
the failure mode at the call site.

## 5. Build system

### 5.1 Layout inside CnuasGPU repo

```
compute/
  common/                # shared headers
    cnuas_compute_ops.h
    cpu_caps.h
  loader/                # libcnuasrt.so
    loader.c
    Makefile
  scalar/                # libcnuasrt-scalar.so
    backend.c
    sgemm_scalar.c
    vector_scalar.c
    Makefile
  x86_avx2/              # libcnuasrt-avx2.so
    backend.c
    sgemm_avx2.c
    vector_avx2.c
    Makefile
  x86_avx512/            # libcnuasrt-avx512.so
    backend.c
    sgemm_avx512.c
    vector_avx512.c
    Makefile
  arm_neon/              # libcnuasrt-neon.so
  arm_sve/               # libcnuasrt-sve.so
  riscv_rvv/             # libcnuasrt-rvv.so
  cnuasir/                  # CnuasIR interpreter (Phase 6.4)
    interp.c
    isa.h
    Makefile
```

### 5.2 Conditional building

Each backend's `Makefile` has a `precondition` check:

| Backend | Built when |
|---|---|
| scalar | Always |
| x86_avx2 | `$(shell uname -m)` ∈ {`x86_64`, `i686` (32-bit no)}, compiler has `-mavx2 -mfma` |
| x86_avx512 | x86-64 + compiler has `-mavx512f -mavx512vl -mavx512dq -mavx512bw` |
| arm_neon | `aarch64` |
| arm_sve | `aarch64` + compiler has `-march=armv8.2-a+sve` |
| riscv_rvv | `riscv64` + compiler has `-march=rv64gcv1p0` |

A top-level `compute/Makefile` iterates over backends; ones whose precondition
fails are skipped silently with a single-line note.

### 5.3 Installation

```
${PREFIX}/lib/
    libcnuasrt.so                  (loader, ABI-stable)
${PREFIX}/lib/cnuas/
    libcnuasrt-scalar.so
    libcnuasrt-avx2.so
    libcnuasrt-avx512.so
    ...                            (variant backends)
${PREFIX}/include/cnuas/
    cnuasrt.h                      (public API; unchanged)
```

Variant backends live in a subdirectory so they do not pollute the global
linker namespace and so distros can ship architecture-specific subpackages
(`cnuas-compute-x86_avx512`, etc.).

## 6. Numerical contract

All backends must produce results within these tolerances of an IEEE-754
double-precision reference:

| Op | Max relative error |
|---|---|
| `cnuasVectorAddF32` | bit-exact |
| `cnuasVectorScaleF32` | bit-exact |
| `cnuasVectorDotF32` | 1 × ulp per element pair (i.e. ε·N) |
| `cnuasSgemm` | 8 × ulp per inner-product (8·ε·K) |
| `cnuasConv2dF32` | 16 × ulp per output element |
| `cnuasFftC32` | (TBD, follows fftw conventions) |

Backends are **not** required to produce identical bit patterns across
implementations (FMA fusion, summation order, register-blocking choices). The
test suite checks tolerances, never exact bytes. Tests with deterministic
expectation use the scalar backend as the reference.

## 7. Performance contract

Each backend reports a self-describing `caps & PERF_*` annotation in its
banner so tools like `cnuassmi` and `vdc-status` can render expected GFLOPS.
There is no hard performance contract; an FPGA backend with a half-finished
bitstream may legitimately run at 1 GFLOP/s. The contract is **correctness**;
performance is observability.

## 8. Compatibility / versioning

- Public `cnuasrt.h` stays at v0.x as long as no existing function pointer
  semantics change.
- The compute-ops vtable carries its own version field. Loaders refuse to
  load backends whose major version disagrees with the loader's expectation.
- Adding a new optional op to `struct cnuas_compute_ops` is a minor version
  bump (new fields after `reserved[]` shifts boundaries; reserve space).
- Renaming or removing an op is a major bump.

## 9. Testing

- `tests/compute_smoke.c` and `tests/sgemm_smoke.c` are backend-agnostic.
  CI runs them once per available backend by setting
  `CNUAS_COMPUTE_BACKEND=<name>` in the environment.
- A new `tests/compute_dispatch.c` verifies that:
  1. With `CNUAS_COMPUTE_BACKEND` unset, the loader picks the highest-
     priority backend available.
  2. Setting `CNUAS_COMPUTE_BACKEND=scalar` on an AVX512 host forces scalar
     and `cnuasInit` reports the choice.
  3. Setting `CNUAS_COMPUTE_BACKEND=nonexistent` returns the documented
     error.

## 10. Future directions

- **CnuasIR JIT**: a tile-aware JIT that emits AVX2/AVX512/SVE/RVV machine code
  from CnuasIR bytecode. Phase 7+. Once present, a single CnuasIR-compiled kernel
  can target every CPU backend, removing the need for per-arch hand-coded
  kernels for new operations.
- **GPU offload**: a backend that calls real CUDA / ROCm / oneAPI. Not in
  the academic scope but possible.
- **Asynchronous compute queues**: today every op is synchronous. Adding
  streams (CUDA-style) is API-additive (`cnuasSgemmAsync`, `cnuasStream_t`)
  and does not invalidate this contract.

## 11. Deferred decisions

Decisions that remain open for this component are carried in the
[Cnuas Roadmap](https://packetfive.github.io/cnuas/Cnuas_Roadmap/).
