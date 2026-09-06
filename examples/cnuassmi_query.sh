#!/bin/sh
# CnuasSMI machine-readable query example. SPDX-License-Identifier: Apache-2.0
set -eu

tool=${1:-../tools/cnuassmi/cnuassmi}
CNUAS_DEVICE_BACKEND=${CNUAS_DEVICE_BACKEND:-host} \
	"$tool" --query-gpu=index,name,memory.total,memory.used --format=json
