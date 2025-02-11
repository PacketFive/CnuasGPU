SUBDIRS := libcnuasdev compute cnuasir libcnuasrt libcnuasblas test

all: $(SUBDIRS)

libcnuasdev:
	$(MAKE) -C libcnuasdev

compute:
	$(MAKE) -C compute

cnuasir:
	$(MAKE) -C cnuasir

libcnuasrt: libcnuasdev compute
	$(MAKE) -C libcnuasrt

libcnuasblas: libcnuasrt
	$(MAKE) -C libcnuasblas

test: libcnuasrt libcnuasblas compute cnuasir
	$(MAKE) -C test

# Runs only the tests that need no device and no guest.
check: test
	$(MAKE) -C test check

clean:
	for d in $(SUBDIRS); do $(MAKE) -C $$d clean; done

install:
	$(MAKE) -C libcnuasdev install
	$(MAKE) -C libcnuasrt install
	$(MAKE) -C libcnuasblas install

.PHONY: all check clean install $(SUBDIRS)
