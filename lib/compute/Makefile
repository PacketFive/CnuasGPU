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
  BACKEND_SOS := libcnuasrt-scalar.so libcnuasrt-avx2.so libcnuasrt-avx512.so
else
  BACKEND_SOS := libcnuasrt-scalar.so
endif

all: $(TARGET) $(LOADER_AR) $(BACKEND_SOS)

$(TARGET): $(OBJS)
	$(AR) rcs $@ $^

$(LOADER_AR): loader/loader.o
	$(AR) rcs $@ $^

scalar/scalar.o: scalar/scalar.c common/cnuas_compute_ops.h
	$(CC) $(SCALAR_CFLAGS) -c -o $@ $<

x86_avx2/x86_avx2.o: x86_avx2/x86_avx2.c common/cnuas_compute_ops.h
	$(CC) $(AVX2_CFLAGS) -c -o $@ $<

x86_avx512/x86_avx512.o: x86_avx512/x86_avx512.c common/cnuas_compute_ops.h
	$(CC) $(AVX512_CFLAGS) -c -o $@ $<

loader/loader.o: loader/loader.c common/cnuas_compute_ops.h
	$(CC) $(LOADER_CFLAGS) -c -o $@ $<

scalar/scalar.so.o: scalar/scalar.c common/cnuas_compute_ops.h
	$(CC) $(SCALAR_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

x86_avx2/x86_avx2.so.o: x86_avx2/x86_avx2.c common/cnuas_compute_ops.h
	$(CC) $(AVX2_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

x86_avx512/x86_avx512.so.o: x86_avx512/x86_avx512.c common/cnuas_compute_ops.h
	$(CC) $(AVX512_CFLAGS) $(SO_CFLAGS) -c -o $@ $<

libcnuasrt-scalar.so: scalar/scalar.so.o
	$(CC) $(SCALAR_CFLAGS) -shared -o $@ $< $(LDFLAGS) -lm

libcnuasrt-avx2.so: x86_avx2/x86_avx2.so.o
	$(CC) $(AVX2_CFLAGS) -shared -o $@ $< $(LDFLAGS) -lm

libcnuasrt-avx512.so: x86_avx512/x86_avx512.so.o
	$(CC) $(AVX512_CFLAGS) -shared -o $@ $< $(LDFLAGS) -lm

install: all
	install -d $(DESTDIR)$(BACKENDDIR)
	install -m 0755 $(BACKEND_SOS) $(DESTDIR)$(BACKENDDIR)/

clean:
	rm -f $(OBJS) $(TARGET) $(LOADER_AR) $(BACKEND_SOS) \
	      scalar/scalar.so.o x86_avx2/x86_avx2.so.o x86_avx512/x86_avx512.so.o

.PHONY: all clean install
