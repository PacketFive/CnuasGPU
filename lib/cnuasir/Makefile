# SPDX-License-Identifier: Apache-2.0
#
# CnuasIR object format library (Phase 6.4 stage A).
#
# Builds libcnuasir.a, the reader and validator for the CnuasIR object
# header. The interpreter backend, the packing tool, and the disassembler all
# start by parsing this header, so it lives in one place with one set of
# bounds checks rather than being reimplemented per consumer.
#
# Built with -fPIC because the interpreter compute backend is a shared object
# and will link this archive into it.

CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -fPIC -std=gnu11

OBJS := cnuasir_object.o
LIB  := libcnuasir.a

all: $(LIB)

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

cnuasir_object.o: cnuasir_object.c cnuasir.h
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJS) $(LIB)

.PHONY: all clean
