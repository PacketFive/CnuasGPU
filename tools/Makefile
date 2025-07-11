# CnuasIR host tooling.
# SPDX-License-Identifier: Apache-2.0
#
# The tools are Python, so there is nothing to build. This Makefile exists
# for the check target, so that tools/ joins the same "make check" habit the
# rest of the tree already has.

PYTHON ?= python3

PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
PKGDIR ?= $(PREFIX)/lib/cnuas/cnuasir
CCDIR ?= $(PREFIX)/lib/cnuas/cnuascc

TOOLS := cnuasir-pack.py cnuasir-validate.py cnuasir-dis.py

# cnuassmi is a C program and lives in its own subdirectory; the CnuasIR
# tools are Python and sit here. Both are reached from this file so the
# top level does not have to know the difference.
all:
	$(MAKE) -C cnuassmi

check:
	@$(PYTHON) test/test_cnuasir_tools.py
	@$(PYTHON) test/test_cnuascc.py

install:
	$(MAKE) -C cnuassmi install
	install -d $(DESTDIR)$(BINDIR) $(DESTDIR)$(PKGDIR)
	install -m 0644 cnuasir/*.py $(DESTDIR)$(PKGDIR)/
	install -m 0755 $(TOOLS) $(DESTDIR)$(BINDIR)/
	install -d $(DESTDIR)$(CCDIR)
	install -m 0644 cnuascc/*.py $(DESTDIR)$(CCDIR)/
	install -m 0755 cnuascc-compile.py $(DESTDIR)$(BINDIR)/cnuascc

clean:
	$(MAKE) -C cnuassmi clean
	rm -rf cnuasir/__pycache__ cnuascc/__pycache__ test/__pycache__

.PHONY: all check install clean
