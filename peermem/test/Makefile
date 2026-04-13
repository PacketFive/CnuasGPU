# cnuas-peermem host tests.
# SPDX-License-Identifier: Apache-2.0
#
# Everything here runs on a build machine: no cnuasgpu module, no RDMA
# device, no guest. The gated end-to-end exerciser lives one directory
# up as cnuas-peermem-smoke and reports 77 when its gates are absent.

CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11
LDFLAGS ?=

HAVE_VERBS := $(shell echo 'int main(void){return 0;}' \
	| $(CC) -x c - -include infiniband/verbs.h -o /dev/null -libverbs \
	  >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(HAVE_VERBS),1)
VERBS_DEFS := -DCNUAS_PEERMEM_HAVE_VERBS=1
VERBS_LIBS := -libverbs -ldl
else
VERBS_DEFS := -DCNUAS_PEERMEM_NO_VERBS=1
VERBS_LIBS :=
endif

ALL_CFLAGS := $(CFLAGS) $(VERBS_DEFS)

TESTS := peermem_abi_smoke peermem_api_smoke

# Needs a real /dev/cnuasgpuN. Built everywhere, run only by
# `make check-device`; reports 77 when the device is absent.
GATED := peermem_lifetime_smoke

all: $(TESTS) $(GATED)

# Kernel ABI only: struct layout, ioctl numbers, flags, and the shared
# validator. Includes the driver header directly and links nothing.
peermem_abi_smoke: peermem_abi_smoke.c ../../driver/cnuasgpu.h
	$(CC) $(CFLAGS) -o $@ $<

# Library contract: ownership, NULL handling, errno convention.
# Compiles the library source directly so a failure is attributable to
# the code under test rather than to a stale shared object.
peermem_api_smoke: peermem_api_smoke.c ../cnuas_peermem.c ../cnuas_peermem.h
	$(CC) $(ALL_CFLAGS) $(LDFLAGS) -o $@ peermem_api_smoke.c \
	    ../cnuas_peermem.c $(VERBS_LIBS)

# Export lifetime against a live driver: orphaning, EBUSY on free,
# reclaim, sub-range independence.
peermem_lifetime_smoke: peermem_lifetime_smoke.c ../cnuas_peermem.c \
                        ../cnuas_peermem.h ../../driver/cnuasgpu.h
	$(CC) $(ALL_CFLAGS) $(LDFLAGS) -o $@ peermem_lifetime_smoke.c \
	    ../cnuas_peermem.c $(VERBS_LIBS)

# Exit 77 is a skip. Nothing in this set should normally use it: these
# tests have no gates.
check: $(TESTS)
	@fail=0; skip=0; \
	for t in $(TESTS); do \
	    printf '== %s\n' "$$t"; \
	    if ./$$t >/dev/null 2>&1; then \
	        echo "   PASS"; \
	    elif [ $$? -eq 77 ]; then \
	        echo "   SKIP"; skip=$$((skip+1)); \
	    else \
	        echo "   FAIL"; ./$$t 2>&1 | tail -20; fail=$$((fail+1)); \
	    fi; \
	done; \
	echo; echo "peermem host tests: $$fail failure(s), $$skip skipped"; \
	[ $$fail -eq 0 ]

# Device-gated group: needs /dev/cnuasgpuN (and, for the end-to-end
# tool, a CnuasNIC RDMA device). Skips cleanly when they are absent.
check-device: $(GATED) ../cnuas-peermem-smoke
	@fail=0; skip=0; \
	for t in $(GATED) ../cnuas-peermem-smoke; do \
	    printf '== %s\n' "$$t"; \
	    if ./$$t >/dev/null 2>&1; then \
	        echo "   PASS"; \
	    elif [ $$? -eq 77 ]; then \
	        echo "   SKIP"; skip=$$((skip+1)); \
	    else \
	        echo "   FAIL"; ./$$t 2>&1 | tail -20; fail=$$((fail+1)); \
	    fi; \
	done; \
	echo; echo "peermem device tests: $$fail failure(s), $$skip skipped"; \
	[ $$fail -eq 0 ]

clean:
	rm -f $(TESTS) $(GATED)

.PHONY: all check check-device clean
