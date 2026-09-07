#!/bin/sh
# Start Ollama with the CnuasGPU ggml backend. SPDX-License-Identifier: Apache-2.0
set -eu

if [ "$#" -ne 1 ]; then
	echo "usage: $0 LIBGGML-CNUAS.SO" >&2
	exit 2
fi

backend=$1
test -f "$backend"

# Ollama forwards GGML_BACKEND_PATH to its llama-server subprocess. Other
# Cnuas variables are intentionally omitted because Ollama does not forward
# them; the device layer auto-selects the host arena when no device node exists.
GGML_BACKEND_PATH="$backend" exec ollama serve
