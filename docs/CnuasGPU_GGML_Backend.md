# CnuasGPU as a ggml backend

## 1. What this is

`integration/ggml/ggml-cnuas.cpp` builds `libggml-cnuas.so`, a ggml
backend that makes CnuasGPU appear as an accelerator to any program
built on ggml. In practice that means llama.cpp and Ollama, which is
llama.cpp's `llama-server` under a Go supervisor.

Nothing in llama.cpp or Ollama has to be patched. Both discover
out-of-tree backends at run time through the `GGML_BACKEND_PATH`
environment variable, so the integration is a shared object that lives
in this repository and is loaded by an unmodified upstream binary.

The purpose is bring-up, conformance and continuous integration without
hardware. It is emphatically not a performance path. Every matrix
multiply pays a full round trip through `cnuasMalloc`, `cnuasMemcpy` and
`cnuasFree`, which is exactly the traffic that a driver and a firmware
bring-up needs to exercise and exactly what you would never do if you
cared about throughput. A model runs; it does not run fast.

## 2. Why it matters

The Cnuas accelerator stack is validated from below, by unit tests that
know what answer they expect. That is necessary but it is not
sufficient, because a unit test only exercises the shapes and the call
sequences the test author thought of. A real transformer exercises
shapes nobody would write by hand, in an order nobody would choose, for
millions of calls in a row, and it has an end-to-end oracle: the tokens
either come out right or they do not.

Running an actual language model through the stack therefore tests
something the unit tests cannot, which is whether the pieces compose.

## 3. Build

```sh
# 1. a ggml with dynamic backend loading enabled
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
      -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON
cmake --build build -j

# 2. the Cnuas libraries
cd /path/to/cnuasgpu/lib && make

# 3. the backend
cd /path/to/cnuasgpu/integration/ggml
make LLAMA_CPP=/path/to/llama.cpp
```

`GGML_NATIVE=ON` is rejected in combination with `GGML_BACKEND_DL`;
`GGML_CPU_ALL_VARIANTS=ON` is the supported way to get a dynamically
loadable build.

## 4. Run

```sh
CNUAS_DEVICE_BACKEND=host \
GGML_BACKEND_PATH=/path/to/libggml-cnuas.so \
  ./llama-cli -m model.gguf -p "Once upon a time" -n 30 \
              --no-conversation --no-warmup -st
```

Two things about `GGML_BACKEND_PATH` are easy to get wrong and cost time.

It is the path to **the shared object itself**, not to a directory
containing it. Pointing it at a directory produces
`failed to load .: ... Is a directory` and the backend is silently
absent; the run then completes normally on the CPU, so the mistake looks
like a backend that loaded and did nothing rather than one that never
loaded.

`CNUAS_DEVICE_BACKEND=host` is required unless a real `/dev/cnuasgpu0`
is present. Without it `cnuasInit` reports no device, the backend
registers zero devices, and again the run falls back to the CPU. The
backend logs `cnuas_bring_up: cnuasInit failed` in that case, which is
the thing to grep for.

## 5. What the backend claims

`supports_op()` returns true for `MUL_MAT` and for the view and no-op
nodes (`NONE`, `RESHAPE`, `VIEW`, `PERMUTE`, `TRANSPOSE`). Everything
else is declined and handled by the CPU backend, with
`ggml_backend_sched` splitting the graph.

The conservatism is not modesty, it is a correctness requirement.
`ggml_backend_sched` assigns a node on the strength of `supports_op()`
alone, and `graph_compute` is then obliged to run it. Claiming an op
that `graph_compute` cannot execute is not a graceful fallback; it is an
abort in the middle of a user's inference.

`MUL_MAT` is claimed only when both sources are contiguous, `src1` and
the destination are fp32, and `src0` is either fp32 or a quantised type
with a `to_float` conversion. Quantised weights are dequantised into a
scratch plane before the multiply, so `q4_0`, `q8_0`, `mxfp4`, `f16` and
`bf16` all work.

### 5.1 The batch threshold

By default the backend declines any multiply whose extents are all below
32, matching what `ggml-blas` does and for the same reason: below that
size the device round trip dominates so completely that the CPU is the
better answer, and ggml has no way to express "I can do this but you
should not ask".

That default has a direct consequence. Every token of an
autoregressive decode is an `n = 1` multiply, so at the default
threshold CnuasGPU carries prompt processing and the CPU carries
generation. For a validation run that is the wrong trade, because it
means most of the model never touches the accelerator.

`CNUAS_GGML_MIN_BATCH=1` lowers the threshold so the backend claims
essentially every matrix multiply in the model. That is the setting for
conformance work. It is much slower.

A non-numeric or non-positive value is ignored rather than taken as
zero, so that exporting an empty string by accident does not silently
turn a typo into an inference that runs orders of magnitude slower.

## 6. Two findings this integration produced

**`cnuasblasSgemm` had no transpose, and now does.** ggml's `mul_mat`
computes `C = B * A^T`, and `cnuasblasSgemm` originally accepted
`CNUASBLAS_OP_N` only. The first version of this backend therefore
transposed `src0` into a scratch plane before upload, which is a whole
extra pass over the weights on every call and a second scratch plane to
hold the result of it.

That gap has since been closed in the library rather than worked around
here. `CNUASBLAS_OP_T` on the first operand is supported, backed by a
new `cnuasSgemmNT` runtime entry point and a `sgemm_nt` compute backend
operation, and this backend now hands `src0` to the device exactly as
ggml laid it out. The transpose and the second scratch plane are gone.

The detail that made this cheap is that the blocked kernel already packs
both operands into its own panel layout before the microkernel sees
them, so a transposed operand changes only which address the packing
step reads. The blocking, the microkernel and the edge handling are
shared verbatim between the two entry points. It is worth recording that
this is the kind of gap only a workload with its own layout conventions
was ever going to find: nothing in the library's own tests wanted
`A * B^T`, and every neural network does.

**Allocation order matters to the caller.** The v0.1 device allocator is
a bump allocator that can only release the most recent block. The
backend therefore frees its three buffers in exact reverse order of
allocation. Any other order leaks for the lifetime of the process, which
over a long Ollama session is a slow death rather than a bug that shows
up in a unit test.

## 7. Evidence

`test-backend-ops` is llama.cpp's differential test: it runs each op on
the backend under test and on the CPU reference and compares.

```
CNUAS_GGML_MIN_BATCH=1 CNUAS_DEVICE_BACKEND=host \
GGML_BACKEND_PATH=.../libggml-cnuas.so ./test-backend-ops -o MUL_MAT

  648/648 tests passed
  Backend CnuasGPU: OK
```

End to end, greedy decoding produces byte-identical output on the CPU
backend and on CnuasGPU, which is the strongest statement available
short of a proof:

```
=== CPU ===
> Once upon a time
"Here?" Asked Jack.
They ran around and saw a big,

=== CnuasGPU ===
> Once upon a time
"Here?" Asked Jack.
They ran around and saw a big,
```

Greedy is the right sampler for this comparison. Under temperature
sampling the two runs diverge after the first token whose ordering is
perturbed by a last-bit difference, and the outputs then look unrelated
whether or not the backend is correct, which makes the comparison
worthless.

## 8. Ollama

Ollama does not have its own inference engine for GGUF models; it runs
llama.cpp's `llama-server` as a subprocess and sets `GGML_BACKEND_PATH`
in that subprocess's environment when it finds a GPU backend
(`llm/llama_server.go`). The same shared object therefore works, subject
to one hard constraint.

The backend must be built against the same ggml that will load it.
Ollama pins a specific llama.cpp revision, recorded in the
`LLAMA_CPP_VERSION` file at the root of the Ollama tree. Build
`libggml-cnuas.so` against that revision, not against llama.cpp master.
`GGML_BACKEND_API_VERSION` is compiled into the shared object and a
mismatch is refused at load time rather than crashing later, but the
refusal is quiet, and the symptom is once again a model that runs
correctly on the CPU while the accelerator is simply absent.

### 8.1 The version check does not catch everything

Building against Ollama's pin exposes a hazard that the obvious mental model
of the ABI does not predict.

Between the pinned revision and llama.cpp master,
`struct ggml_backend_dev_caps` gained an `mmap_support` field.
`GGML_BACKEND_API_VERSION` is **2 on both sides of that change**. So the
load-time version check passes in either direction while the struct
layouts differ, and a backend compiled against the newer header and
loaded by the older runtime writes one byte past the end of a structure
the loader owns.

This backend therefore does not brace-initialise `caps`. It
value-initialises and assigns by name, and sets `mmap_support` through a
detection helper that compiles to nothing when the field is absent. That
compiles unchanged against both revisions and leaves any field it does
not know about zeroed, which is the safe default for a capability flag.
It does not make the ABI safe in general; it makes this one shared
object source portable across the versions in use. The general advice
stands: build against the ggml you will load into.

Verified on both: 648 of 648 `test-backend-ops` cases and byte-identical
greedy output against the CPU backend, on llama.cpp master and on
Ollama's pinned revision.

### 8.2 Ollama, run rather than reasoned about

The above was written from reading Ollama's source. Running it found
something reading it had missed, and the correction matters enough to
state here as well as in `CnuasGPU_SoftGPU.md`.

Ollama does not give the runner its own environment. It passes exactly
`GGML_BACKEND_PATH`, `PATH` and `LD_LIBRARY_PATH`. Every other variable
is dropped, including all of ours. The first end-to-end attempt therefore
aborted in the device `sgemm`, because `CNUAS_DEVICE_BACKEND=host` set in
the parent never reached the process that loads this backend, and the
device layer went looking for a character device that cannot exist on a
host with no kernel module.

Two consequences follow, and both are now permanent properties of the
integration rather than things a user can configure around.

1. The device layer selects the host arena automatically when no
   character device node is present, so no variable is required to reach
   the Soft-GPU.
2. `CNUAS_GGML_MIN_BATCH` is unreachable from Ollama, so its default of
   32 is the only value in effect. Prompt processing runs on CnuasGPU and
   autoregressive decode stays on the CPU, which is the same split
   `ggml-blas` produces.

Measured on Ollama 0.32.9, which ships ggml 0.19.0, with `qwen3:0.6b` and
no Cnuas variable set anywhere: the answer is correct and 41 matrix
multiplications executed on CnuasGPU, at 1024x510x1024 and
1024x510x3072, totalling 71.7 GFLOP. No performance claim is attached to
that figure; it is there to show the work went where it is said to go.

## 9. Limitations

- `MUL_MAT` only. Attention, normalisation, rope and the elementwise ops
  stay on the CPU. `OUT_PROD`, which `ggml-blas` implements, is not
  implemented here, so training graphs are not covered.
- fp32 accumulation only.
- No asynchronous execution and no events, so `ggml_backend_sched` cannot
  overlap CnuasGPU work with CPU work.
- The device round trip per multiply is inherent to the current design,
  not an oversight. Removing it means giving CnuasGPU a real ggml buffer
  type and keeping weights resident, which is a larger change and is
  only worth making once there is hardware for the residency to matter
  on.
