# cnuas-peermem: CnuasGPU dma-buf export + RDMA registration.
# SPDX-License-Identifier: Apache-2.0
#
# libibverbs is optional. The probe below decides whether the
# registration half of the API is compiled in; without it the library
# still builds and still exports dma-bufs, and cnuas_peermem_have_verbs()
# tells callers which build they got. There is deliberately no fallback
# that invents a private verbs command: it is standard
# ibv_reg_dmabuf_mr() or nothing.

CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -fPIC -std=gnu11
LDFLAGS ?=

LIB_NAME   := libcnuaspeermem
SO_VERSION := 0.1.0
SO_MAJOR   := 0
SO_NAME    := $(LIB_NAME).so.$(SO_MAJOR)
SO_REAL    := $(LIB_NAME).so.$(SO_VERSION)
SO_LINK    := $(LIB_NAME).so
AR_LIB     := $(LIB_NAME).a

PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCDIR ?= $(PREFIX)/include/cnuas
BINDIR ?= $(PREFIX)/bin

# Build-time libibverbs probe. Runs the compiler rather than guessing
# from a distro package name, so a hand-built rdma-core in a non-default
# prefix works as long as it is on the include path.
HAVE_VERBS := $(shell echo 'int main(void){return 0;}' \
	| $(CC) -x c - -include infiniband/verbs.h -o /dev/null $(VERBS_CFLAGS) -libverbs \
	  >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(HAVE_VERBS),1)
VERBS_DEFS := -DCNUAS_PEERMEM_HAVE_VERBS=1
VERBS_LIBS := -libverbs -ldl
else
VERBS_DEFS := -DCNUAS_PEERMEM_NO_VERBS=1
VERBS_LIBS :=
endif

ALL_CFLAGS := $(CFLAGS) $(VERBS_DEFS)

SRCS := cnuas_peermem.c
OBJS := $(SRCS:.c=.o)

TOOL := cnuas-peermem-smoke

all: $(SO_REAL) $(SO_NAME) $(SO_LINK) $(AR_LIB) $(TOOL)
	@echo "cnuas-peermem: libibverbs support = $(HAVE_VERBS)"

$(SO_REAL): $(OBJS)
	$(CC) $(LDFLAGS) -shared -Wl,-soname,$(SO_NAME) -o $@ $^ $(VERBS_LIBS)

$(SO_NAME): $(SO_REAL)
	ln -sf $(SO_REAL) $@

$(SO_LINK): $(SO_NAME)
	ln -sf $(SO_NAME) $@

$(AR_LIB): $(OBJS)
	$(AR) rcs $@ $^

%.o: %.c cnuas_peermem.h ../driver/cnuasgpu.h
	$(CC) $(ALL_CFLAGS) -c -o $@ $<

# The smoke tool links the static archive so it can be run straight out
# of the build tree without an rpath dance.
$(TOOL): cnuas_peermem_smoke.c $(AR_LIB)
	$(CC) $(ALL_CFLAGS) $(LDFLAGS) -o $@ $< $(AR_LIB) $(VERBS_LIBS)

# Host tests: no device, no module, no RDMA hardware. See test/.
check: all
	$(MAKE) -C test check

# Device-gated tests, including the end-to-end RDMA exerciser. Skips
# cleanly (exit 77) without a CnuasGPU node or a CnuasNIC RDMA device.
check-device: all
	$(MAKE) -C test check-device

test: all
	$(MAKE) -C test

install: all
	install -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCDIR) $(DESTDIR)$(BINDIR)
	install -m 0644 $(SO_REAL) $(DESTDIR)$(LIBDIR)/
	ln -sf $(SO_REAL) $(DESTDIR)$(LIBDIR)/$(SO_NAME)
	ln -sf $(SO_NAME) $(DESTDIR)$(LIBDIR)/$(SO_LINK)
	install -m 0644 $(AR_LIB) $(DESTDIR)$(LIBDIR)/
	install -m 0644 cnuas_peermem.h $(DESTDIR)$(INCDIR)/
	install -m 0755 $(TOOL) $(DESTDIR)$(BINDIR)/

clean:
	rm -f $(OBJS) $(SO_REAL) $(SO_NAME) $(SO_LINK) $(AR_LIB) $(TOOL)
	$(MAKE) -C test clean

.PHONY: all check check-device clean install test
