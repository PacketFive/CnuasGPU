# Runnable CnuasGPU software-stack examples.
# SPDX-License-Identifier: Apache-2.0

ROOT    := ..
BUILD   := build
CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11

DEV_INC     := -I$(ROOT)/lib/libcnuasdev
RT_INC      := -I$(ROOT)/lib/libcnuasrt
BLAS_INC    := -I$(ROOT)/lib/libcnuasblas
CCL_INC     := -I$(ROOT)/lib/libcnuasccl
IR_INC      := -I$(ROOT)/lib/cnuasir
COMPUTE_INC := -I$(ROOT)/lib/compute/common
PEERMEM_INC := -I$(ROOT)/peermem

DEV_LINK := -L$(ROOT)/lib/libcnuasdev -lcnuasdev \
	-Wl,-rpath,'$$ORIGIN/../../lib/libcnuasdev'
RT_LINK := -L$(ROOT)/lib/libcnuasrt -lcnuasrt $(DEV_LINK) \
	-Wl,-rpath,'$$ORIGIN/../../lib/libcnuasrt'
BLAS_LINK := -L$(ROOT)/lib/libcnuasblas -lcnuasblas $(RT_LINK) -lm \
	-Wl,-rpath,'$$ORIGIN/../../lib/libcnuasblas'
CCL_LINK := -L$(ROOT)/lib/libcnuasccl -lcnuasccl -lm \
	-Wl,-rpath,'$$ORIGIN/../../lib/libcnuasccl'
PEERMEM_LINK := -L$(ROOT)/peermem -lcnuaspeermem \
	-Wl,-rpath,'$$ORIGIN/../../peermem'

PROGRAMS := $(BUILD)/cnuasdev_host \
	$(BUILD)/compute_backend \
	$(BUILD)/cnuasrt_vector_add \
	$(BUILD)/cnuasrt_launch \
	$(BUILD)/cnuasblas_saxpy \
	$(BUILD)/cnuasccl_single_rank \
	$(BUILD)/cnuasir_object_info \
	$(BUILD)/peermem_caps

CNUASCC_OBJECT := $(BUILD)/saxpy.cnuasir

all: deps $(PROGRAMS) $(CNUASCC_OBJECT)

deps:
	$(MAKE) -C $(ROOT)/lib
	$(MAKE) -C $(ROOT)/tools/cnuassmi
	$(MAKE) -C $(ROOT)/peermem

$(BUILD):
	mkdir -p $@

$(BUILD)/cnuasdev_host: cnuasdev_host.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(DEV_INC) -o $@ $< $(DEV_LINK)

$(BUILD)/compute_backend: compute_backend.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(COMPUTE_INC) -fopenmp -o $@ $< \
	    -Wl,--whole-archive $(ROOT)/lib/compute/libcnuas_compute.a \
	    -Wl,--no-whole-archive -lpthread -lm -lgomp -ldl

$(BUILD)/cnuasrt_vector_add: cnuasrt_vector_add.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(RT_INC) -o $@ $< $(RT_LINK)

$(BUILD)/cnuasrt_launch: cnuasrt_launch.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(RT_INC) -o $@ $< $(RT_LINK)

$(BUILD)/cnuasblas_saxpy: cnuasblas_saxpy.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(RT_INC) $(BLAS_INC) -o $@ $< $(BLAS_LINK)

$(BUILD)/cnuasccl_single_rank: cnuasccl_single_rank.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(CCL_INC) -o $@ $< $(CCL_LINK)

$(BUILD)/cnuasir_object_info: cnuasir_object_info.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(IR_INC) -o $@ $< $(ROOT)/lib/cnuasir/libcnuasir.a

$(BUILD)/peermem_caps: peermem_caps.c | deps $(BUILD)
	$(CC) $(CFLAGS) $(PEERMEM_INC) -o $@ $< $(PEERMEM_LINK)

$(CNUASCC_OBJECT): cnuascc/saxpy.cnuascc | deps $(BUILD)
	python3 $(ROOT)/tools/cnuascc-compile.py -o $@ $<

check-cnuasdev: $(BUILD)/cnuasdev_host
	CNUAS_DEVICE_BACKEND=host $<

check-compute: $(BUILD)/compute_backend
	CNUAS_COMPUTE_BACKEND=scalar CNUAS_BACKEND_DIR=$(abspath $(ROOT)/lib/compute) $<

check-cnuascc: $(CNUASCC_OBJECT)
	python3 $(ROOT)/tools/cnuascc-compile.py --fsyntax-only cnuascc/saxpy.cnuascc

check-cnuasir: $(CNUASCC_OBJECT) $(BUILD)/cnuasir_object_info
	python3 $(ROOT)/tools/cnuasir-validate.py --quiet $(CNUASCC_OBJECT)
	python3 $(ROOT)/tools/cnuasir-dis.py --no-header $(CNUASCC_OBJECT) | grep -q 'vfmacc'
	$(BUILD)/cnuasir_object_info $(CNUASCC_OBJECT)

check-cnuasrt: $(BUILD)/cnuasrt_vector_add $(BUILD)/cnuasrt_launch $(CNUASCC_OBJECT)
	CNUAS_DEVICE_BACKEND=host CNUAS_COMPUTE_BACKEND=scalar \
	    CNUAS_BACKEND_DIR=$(abspath $(ROOT)/lib/compute) \
	    $(BUILD)/cnuasrt_vector_add
	CNUAS_DEVICE_BACKEND=host CNUAS_COMPUTE_BACKEND=cnuasir \
	    CNUAS_BACKEND_DIR=$(abspath $(ROOT)/lib/compute) \
	    $(BUILD)/cnuasrt_launch $(CNUASCC_OBJECT)

check-cnuasblas: $(BUILD)/cnuasblas_saxpy
	CNUAS_DEVICE_BACKEND=host CNUAS_COMPUTE_BACKEND=scalar \
	    CNUAS_BACKEND_DIR=$(abspath $(ROOT)/lib/compute) $<

check-cnuasccl: $(BUILD)/cnuasccl_single_rank
	$<

check-cnuassmi: cnuassmi_query.sh | deps
	./cnuassmi_query.sh $(ROOT)/tools/cnuassmi/cnuassmi | grep -q '"index"'

check-peermem: $(BUILD)/peermem_caps
	$<

check-scripts:
	sh -n cnuassmi_query.sh ggml/run-llama.sh ggml/run-ollama.sh

# External gate: LLAMA_CPP must be the exact llama.cpp tree used by the
# application that will load the backend.
check-ggml:
	@if [ -z "$(LLAMA_CPP)" ]; then \
	    echo "SKIP: set LLAMA_CPP to a shared, GGML_BACKEND_DL-enabled llama.cpp tree"; \
	    exit 77; \
	fi
	$(MAKE) -C $(ROOT)/integration/ggml LLAMA_CPP="$(LLAMA_CPP)"
	test -f "$(ROOT)/integration/ggml/libggml-cnuas.so"

check: check-cnuasdev check-compute check-cnuascc check-cnuasir \
	check-cnuasrt check-cnuasblas check-cnuasccl check-cnuassmi \
	check-peermem check-scripts
	@echo "CnuasGPU examples: PASS (portable checks)"

clean:
	rm -rf $(BUILD)

.PHONY: all deps check check-cnuasdev check-compute check-cnuascc \
	check-cnuasir check-cnuasrt check-cnuasblas check-cnuasccl \
	check-cnuassmi check-peermem check-scripts check-ggml clean
