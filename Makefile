SUBDIRS := driver lib tools peermem

all: $(SUBDIRS)

driver:
	$(MAKE) -C driver

lib:
	$(MAKE) -C lib

tools: lib
	$(MAKE) -C tools

# Peer memory: the userspace half of the CnuasGPU -> dma-buf -> RDMA
# path. Depends on driver/cnuasgpu.h for the ABI but not on building
# the module, so it is buildable on any host.
peermem:
	$(MAKE) -C peermem

examples: lib tools peermem
	$(MAKE) -C examples

# Everything that runs without an emulated device or a guest. This is the
# gate to run before sending a change.
check:
	$(MAKE) -C lib check
	$(MAKE) -C tools check
	$(MAKE) -C peermem check
	$(MAKE) -C examples check

# Adds the groups that need a device: run this inside a guest with
# cnuasgpu.ko loaded, or with cnuasgpu_host.ko loaded for the host
# character-device group. Each test skips (exit 77) rather than failing
# when its gate is missing.
check-device:
	$(MAKE) -C lib check-device
	$(MAKE) -C peermem check-device

clean:
	for d in driver lib tools peermem examples; do $(MAKE) -C $$d clean; done

.PHONY: all check check-device clean examples $(SUBDIRS) tools
