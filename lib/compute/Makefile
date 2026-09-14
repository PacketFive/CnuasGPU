# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
#
# Builds the Cnuas compute-backend collection into a single static
# archive (libcnuas_compute.a) for Phase 6.1 Stage A.
#
# Each backend is compiled with its own ISA flags so the per-backend
# translation unit only emits the SIMD it needs; the loader picks at
# runtime via probe(). The whole archive can be linked into libcnuasrt
# without further ceremony.
#
# Since Phase 6.1c the loader dlopen()s the per-backend .so files below
# and libcnuasrt.so links only libcnuas_loader.a. The full archive is kept
# for callers that want one self-contained object; note that it must be
# linked with --whole-archive for the loader's built-in fallback to
# engage, because the loader refers to the backends through weak
# undefined symbols and those do not pull members out of an archive.

ARCH := $(shell uname -m)

CC      ?= gcc
CFLAGS  ?= -O3 -g -Wall -Wextra -fPIC -std=gnu11
LDFLAGS ?=

COMMON_CFLAGS := $(CFLAGS)

# Per-file flags
SCALAR_CFLAGS := $(COMMON_CFLAGS)
LOADER_CFLAGS := $(COMMON_CFLAGS)

# The interpreter is the one backend whose speed comes from the compiler
# rather than from intrinsics, so it is built at the same -O as the rest
# and carries no ISA flags of its own: it must run wherever it is built.
CNUASIR_CFLAGS := $(COMMON_CFLAGS)
CNUASIR_OBJS   := cnuasir/interp.o cnuasir/kernels.o \
                  cnuasir/cnuasir_backend.o cnuasir/cnuasir_object.o

ifeq ($(ARCH),x86_64)
  AVX2_CFLAGS   := $(COMMON_CFLAGS) -mavx2 -mfma -fopenmp
  AVX2_OBJS     := x86_avx2/x86_avx2.o
  AVX512_CFLAGS := $(COMMON_CFLAGS) -mavx512f -mavx512dq -mfma -fopenmp
  AVX512_OBJS   := x86_avx512/x86_avx512.o
else
  AVX2_OBJS     :=
  AVX512_OBJS   :=
endif

OBJS := scalar/scalar.o \
        $(AVX2_OBJS) \
        $(AVX512_OBJS) \
        $(CNUASIR_OBJS) \
        loader/loader.o

TARGET := libcnuas_compute.a

# The loader on its own. libcnuasrt.so links this and nothing else: from
# Phase 6.1c the backends are dlopen()ed, so linking them in as well would
# defeat the split and put AVX-512 text back inside a library that has to
# load on machines without it. libcnuas_compute.a keeps both loader and
# backends for callers that want a single self-contained archive.
LOADER_AR := libcnuas_loader.a

# ---- Per-backend shared objects (Stage B) -------------------------------
#
# The same sources built a second time with -DCNUAS_COMPUTE_SHARED, one .so
# per backend, each exporting the vtable as `cnuas_compute_backend`. These
# are what the loader opens at runtime, so they are the primary artefact,
# not an extra. The short names match the artefact table in
# docs/CnuasGPU_Compute_Backends.md and are the names the loader
# searches for.
#
# Nothing links against these, so they carry no SONAME version: a backend
# is selected by name at runtime, not resolved by the dynamic linker.

PREFIX     ?= /usr/local
LIBDIR     ?= $(PREFIX)/lib
BACKENDDIR ?= $(LIBDIR)/cnuas

SO_CFLAGS := -DCNUAS_COMPUTE_SHARED

ifeq ($(ARCH),x86_64)
  BACKEND_SOS := libcnuasrt-scalar.so libcnuasrt-avx2.so libcnuasrt-avx512.so \
                 libcnuasrt-cnuasir.so
else
  BACKEND_SOS := libcnuasrt-scalar.so libcnuasrt-cnuasir.so
endif

all: $(TARGET) $(LOADER_AR) $(BACKEND_SOS)

$(TARGET): $(OBJS)
	$(AR) rcs $@ $^

$(LOADER_AR): loader/loader.o
	$(AR) rcs $@ $^

# Every backend translation unit includes the activation headers as well as
# the ABI header. Listing only cnuas_compute_ops.h meant that editing an
# activation kernel left a stale object in the archive while the shared
# object was rebuilt, so the two disagreed and the conformance test failed
# against code that was no longer in the tree.
COMPUTE_HDRS := common/cnuas_compute_ops.h \
                common/cnuas_activations_ref.h \
                common/cnuas_activations_simd.h

scalar/scalar.o: scalar/scalar.c $(COMPUTE_HDRS)
	$(CC) $(SCALAR_CFLAGS) -c -o $@ $<

x86_avx2/x86_avx2.o: x86_avx2/x86_avx2.c $(COMPUTE_HDRS)
	$(CC) $(AVX2_CFLAGS) -c -o $@ $<

x86_avx512/x86_avx512.o: x86_avx512/x86_avx512.c $(COMPUTE_HDRS)
	$(CC) $(AVX512_CFLAGS) -c -o $@ $<

loader/loader.o: loader/loader.c $(COMPUTE_HDRS)
	$(CC) $(LOADER_CFLAGS) -c -o $@ $<

# The interpreter links the object parser from lib/cnuasir. It is
# compiled here rather than linked from libcnuasir.a so that the backend
# shared object stays self contained: a backend is dlopen()ed by name and
# has no chance to pull in a static archive at that point.
CNUASIR_DEPS := cnuasir/interp.h cnuasir/state.h cnuasir/encode.h \
                cnuasir/kernels.h ../cnuasir/cnuasir.h

cnuasir/interp.o: cnuasir/interp.c $(CNUASIR_DEPS)
	$(CC) $(CNUASIR_CFLAGS) -c -o $@ $<

cnuasir/kernels.o: cnuasir/kernels.c $(CNUASIR_DEPS)
	$(CC) $(CNUASIR_CFLAGS) -c -o $@ $<

cnuasir/cnuasir_backend.o: cnuasir/cnuasir_backend.c $(CNUASIR_DEPS) \
                           $(COMPUTE_HDRS)
	$(CC) $(CNUASIR_CFLAGS) -c -o $@ $<

cnuasir/cnuasir_object.o: ../cnuasir/cnuasir_object.c ../cnuasir/cnuasir.h
	$(CC) $(CNUASIR_CFLAGS) -c -o $@ $<

cnuasir/interp.so.o: cnuasir/interp.c $(CNUASIR_DEPS)
	$(CC) $(CNUASIR_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

cnuasir/kernels.so.o: cnuasir/kernels.c $(CNUASIR_DEPS)
	$(CC) $(CNUASIR_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

cnuasir/cnuasir_backend.so.o: cnuasir/cnuasir_backend.c $(CNUASIR_DEPS) \
                              $(COMPUTE_HDRS)
	$(CC) $(CNUASIR_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

cnuasir/cnuasir_object.so.o: ../cnuasir/cnuasir_object.c ../cnuasir/cnuasir.h
	$(CC) $(CNUASIR_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

scalar/scalar.so.o: scalar/scalar.c $(COMPUTE_HDRS)
	$(CC) $(SCALAR_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

x86_avx2/x86_avx2.so.o: x86_avx2/x86_avx2.c $(COMPUTE_HDRS)
	$(CC) $(AVX2_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

x86_avx512/x86_avx512.so.o: x86_avx512/x86_avx512.c $(COMPUTE_HDRS)
	$(CC) $(AVX512_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

libcnuasrt-scalar.so: scalar/scalar.so.o
	$(CC) $(SCALAR_CFLAGS) -shared -o $@ $< $(LDFLAGS) -lm

libcnuasrt-avx2.so: x86_avx2/x86_avx2.so.o
	$(CC) $(AVX2_CFLAGS) -shared -o $@ $< $(LDFLAGS) -lm

libcnuasrt-avx512.so: x86_avx512/x86_avx512.so.o
	$(CC) $(AVX512_CFLAGS) -shared -o $@ $< $(LDFLAGS) -lm

CNUASIR_SO_OBJS := cnuasir/interp.so.o cnuasir/kernels.so.o \
                   cnuasir/cnuasir_backend.so.o cnuasir/cnuasir_object.so.o

libcnuasrt-cnuasir.so: $(CNUASIR_SO_OBJS)
	$(CC) $(CNUASIR_CFLAGS) -shared -o $@ $^ $(LDFLAGS) -lm -lpthread

install: all
	install -d $(DESTDIR)$(BACKENDDIR)
	install -m 0755 $(BACKEND_SOS) $(DESTDIR)$(BACKENDDIR)/

clean:
	rm -f $(OBJS) $(TARGET) $(LOADER_AR) $(BACKEND_SOS) \
	      scalar/scalar.so.o x86_avx2/x86_avx2.so.o \
	      x86_avx512/x86_avx512.so.o $(CNUASIR_SO_OBJS)

.PHONY: all clean install
