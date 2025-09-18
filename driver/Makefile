KDIR ?= /lib/modules/$(shell uname -r)/build
PWD := $(shell pwd)

# Two independent modules. cnuasgpu.ko binds the emulated PCI function
# and owns /dev/cnuasgpuN; cnuasgpu_host.ko needs no PCI function and
# owns /dev/cnuasgpu_hostN. Either can be loaded without the other.
obj-m += cnuasgpu.o
obj-m += cnuasgpu_host.o

all:
	make -C $(KDIR) M=$(PWD) modules

clean:
	make -C $(KDIR) M=$(PWD) clean

install:
	make -C $(KDIR) M=$(PWD) modules_install
	depmod -a
