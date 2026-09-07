#!/bin/sh
# Run llama.cpp with the CnuasGPU ggml backend. SPDX-License-Identifier: Apache-2.0
set -eu

if [ "$#" -lt 2 ]; then
	echo "usage: $0 LIBGGML-CNUAS.SO LLAMA-COMMAND [ARGS...]" >&2
	exit 2
fi

backend=$1
runner=$2
shift 2

test -f "$backend"
test -x "$runner"

CNUAS_DEVICE_BACKEND=${CNUAS_DEVICE_BACKEND:-host} \
CNUAS_GGML_MIN_BATCH=${CNUAS_GGML_MIN_BATCH:-1} \
GGML_BACKEND_PATH="$backend" \
	exec "$runner" "$@"
