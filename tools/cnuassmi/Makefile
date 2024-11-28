CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11 -I../../lib/libcnuasrt
LDFLAGS ?= -L../../lib/libcnuasrt -L../../lib/libcnuasdev \
           -Wl,-rpath,'$$ORIGIN/../../lib/libcnuasrt' \
           -Wl,-rpath,'$$ORIGIN/../../lib/libcnuasdev'
LIBS    := -lcnuasrt -lcnuasdev

PREFIX  ?= /usr/local
BINDIR  ?= $(PREFIX)/bin

all: cnuassmi

cnuassmi: cnuassmi.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

install: all
	install -d $(DESTDIR)$(BINDIR)
	install -m 0755 cnuassmi $(DESTDIR)$(BINDIR)/

clean:
	rm -f cnuassmi

.PHONY: all install clean
