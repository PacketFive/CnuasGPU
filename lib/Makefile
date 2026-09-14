SUBDIRS := libcnuasdev compute cnuasir libcnuasrt libcnuasblas libcnuasccl test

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

# No dependency on libcnuasrt: v0.1 moves collective payloads over the
# caller's bootstrap channel, so nothing here touches a device.
libcnuasccl:
	$(MAKE) -C libcnuasccl

test: libcnuasrt libcnuasblas libcnuasccl compute cnuasir
	$(MAKE) -C test

# Runs only the tests that need no device and no guest.
check: test
	$(MAKE) -C test check

# Adds the group that needs a loaded cnuasgpu_host.ko. Each test skips
# (exit 77) rather than failing when its gate is missing.
check-device: test
	$(MAKE) -C test check-device

clean:
	for d in $(SUBDIRS); do $(MAKE) -C $$d clean; done

install:
	$(MAKE) -C libcnuasdev install
	$(MAKE) -C libcnuasrt install
	$(MAKE) -C libcnuasblas install
	$(MAKE) -C libcnuasccl install

.PHONY: all check check-device clean install $(SUBDIRS)
