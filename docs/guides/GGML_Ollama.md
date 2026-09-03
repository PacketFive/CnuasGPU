# Guide: ggml, llama.cpp, and Ollama

`integration/ggml/ggml-cnuas.cpp` is a delivered out-of-tree ggml backend. It
builds as `libggml-cnuas.so` and uses CnuasBLAS/CnuasRT for supported
`MUL_MAT` nodes. The loading application does not need a source patch.

## Build against the exact loader revision

```sh
make -C lib
make -C integration/ggml LLAMA_CPP=/path/to/llama.cpp
```

The llama.cpp tree must use shared libraries and `GGML_BACKEND_DL=ON`. For
Ollama, build against its pinned llama.cpp revision from
`LLAMA_CPP_VERSION`, not llama.cpp master.

Portable syntax checks run in the normal example suite. Functional build is
an explicit external gate:

```sh
make -C examples check-ggml LLAMA_CPP=/path/to/matching/llama.cpp
```

## llama.cpp

```sh
./examples/ggml/run-llama.sh \
  "$PWD/integration/ggml/libggml-cnuas.so" \
  /path/to/llama-cli -m /path/to/model.gguf -p "Hello" -n 16
```

The wrapper sets the host device backend and
`CNUAS_GGML_MIN_BATCH=1`, suitable for conformance rather than performance.
For differential validation:

```sh
CNUAS_DEVICE_BACKEND=host CNUAS_GGML_MIN_BATCH=1 \
GGML_BACKEND_PATH=$PWD/integration/ggml/libggml-cnuas.so \
  /path/to/test-backend-ops -o MUL_MAT
```

## Ollama

```sh
./examples/ggml/run-ollama.sh "$PWD/integration/ggml/libggml-cnuas.so"
# In another terminal:
ollama run qwen3:0.6b "Hello"
```

Ollama forwards `GGML_BACKEND_PATH` to its runner but not other Cnuas
variables. Automatic host-arena selection handles machines without a device
node; the default batch threshold remains 32.

## Limits and gates

The backend implements the documented contiguous `MUL_MAT` cases and view/no-op
nodes. Other operations remain on the CPU. It has no resident device buffer,
events, or asynchronous execution. Validation requires matching external ggml
headers/libraries and, for end-to-end runs, a model; it was therefore not run
as part of the portable checkout validation.
