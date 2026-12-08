# CnuasGPU vfio-user server

`cnuasgpu-vfu` emulates the CnuasGPU PCIe device as a standalone
[vfio-user](https://github.com/nutanix/libvfio-user) server. QEMU attaches
it with the `vfio-user-pci` device, so no QEMU changes are needed.

The device model in the [PacketFive QEMU fork](https://github.com/PacketFive/qemu)
(`cnuasgpu`) remains available as the reference implementation. Both expose
the same register interface and work with the same guest driver.

## Device

| Property | Value |
|---|---|
| Vendor:device | `1b36:0018` |
| Subsystem | `1af4:1100` |
| Class | `0x0b40` (co-processor) |
| Link | PCIe Gen5 x16 (reported only) |
| BAR0 | 64 KiB register block |
| BAR2 | Device memory, 64-bit prefetchable, 16 MiB to 1 TiB (default 256 MiB) |
| Interrupts | INTx (pin A) and one MSI vector |
| Maximum CnuasLink frame | 64 KiB |

Device memory is a shared-memory file that the server maps and offers to
QEMU, so guest accesses to BAR2 do not pass through the server.

CnuasLink frames travel over a `SOCK_SEQPACKET` UNIX socket to a
[CnuasLink](https://github.com/PacketFive/CnuasLink) switch port, one frame
per message. The guest names a buffer in BAR2 and rings a doorbell; the
server sends from, and receives into, device memory directly.

## Build

Requirements: a C compiler, `make`, `meson`, `ninja`, `pkg-config`, and the
json-c and cmocka development packages (cmocka is only needed to configure
libvfio-user).

```sh
git submodule update --init third_party/libvfio-user
make -C vfio-user
```

This builds libvfio-user from the submodule as a static library. To link an
installed copy instead:

```sh
make -C vfio-user LIBVFIO_USER_CFLAGS=-I/usr/local/include/vfio-user \
     LIBVFIO_USER_LIBS="-L/usr/local/lib64 -lvfio-user"
```

## Run

Start the CnuasLink switch, then one server per guest GPU:

```sh
cnuasgpu-link-switchd --run-dir /var/run/cnuaslink --ports 8 &
vfio-user/cnuasgpu-vfu --link /var/run/cnuaslink/port_0.sock --gpu-id 0 \
    /run/cnuas/gpu0.sock &
```

Options:

| Option | Meaning |
|---|---|
| `-l`, `--link PATH` | CnuasLink switch port socket. Retried every second until it is available. Without it the link stays down. |
| `-d`, `--devmem-size SIZE` | Device memory size, a power of two from `16M` to `1T`. Default: `256M`. |
| `-i`, `--gpu-id N` | Value of `GPU_ID`. Default: 0. |
| `--sm-count N` | Value of `SM_COUNT`. Default: 16. |
| `--lanes-per-sm N` | Value of `LANES_PER_SM`. Default: 32. |
| `--tensor-size N` | Value of `TENSOR_SIZE`. Default: 16. |
| `-v`, `--verbose` | Log debug messages. |

Start QEMU 10.1 or later:

```sh
qemu-system-x86_64 -machine q35,memory-backend=mem \
    -object memory-backend-memfd,id=mem,size=4G,share=on -m 4G \
    -device pcie-root-port,id=rp0,chassis=1 \
    -device '{"driver": "vfio-user-pci", "bus": "rp0",
              "socket": {"path": "/run/cnuas/gpu0.sock", "type": "unix"}}' \
    ...
```

The server serves one client at a time and waits for the next one when QEMU
exits. Device memory keeps its contents across clients and resets.

## Guest driver

Until the driver carries the `1b36:0018` ID, bind it by hand:

```sh
sudo insmod cnuasgpu.ko
echo 1b36 0018 | sudo tee /sys/bus/pci/drivers/cnuasgpu/new_id
```

## Test

```sh
make -C vfio-user check QEMU=/path/to/qemu-system-x86_64
```

The test runs QEMU under the qtest accelerator against a stand-in CnuasLink
port. No guest image or KVM is required.

## Differences from the QEMU model

- Device memory is at BAR2, not BAR1. libvfio-user only accepts 64-bit
  BARs at even indices, and a 32-bit BAR1 of 1 GiB does not fit below
  4 GiB on q35, so the firmware leaves it unmapped. The driver uses BAR1
  when it is present and BAR2 otherwise. The register map is unchanged.

## Limitations

- One receive slot. Further frames wait in the switch socket until the
  driver writes `LINK_RX_CONSUME`.
- No live migration. QEMU blocks migration of vfio-user devices without
  migration support.

## License

`cnuasgpu-vfu.c`, the Makefile and the test are GPL-2.0-or-later OR MIT.
libvfio-user is BSD-3-Clause.
