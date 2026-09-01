# Guide: CnuasDev and device backends

`libcnuasdev` is the low-level C API over three delivered memory backends:

| Selector | Implementation | Requirement |
|---|---|---|
| `host` | In-process arena in `cnuasdev_host.c` | None |
| `device` | `/dev/cnuasgpuN` from `cnuasgpu.ko` | QEMU/PCI device and module |
| `hostdev` | `/dev/cnuasgpu_hostN` from `cnuasgpu_host.ko` | Host module |

Unset, `CNUAS_DEVICE_BACKEND` chooses PCI, then hostdev, then host. The
implementation is one `libcnuasdev.so`; there are no delivered
`libcnuasdev-*.so` backend plugins.

## Core API

Include `lib/libcnuasdev/cnuasdev.h`.

- `cnuasdev_get_device_count`, `cnuasdev_open`, `cnuasdev_close`
- `cnuasdev_query_info`, `cnuasdev_query_caps`
- `cnuasdev_alloc`, `cnuasdev_alloc_flags`, `cnuasdev_free`
- `cnuasdev_memcpy`, `cnuasdev_mmap`, `cnuasdev_munmap`
- `cnuasdev_export_dmabuf`
- `cnuasdev_async_submit`, `poll`, `wait`, `synchronize`, `async_fd`
- `cnuasdev_link_id/status/send/recv`

The host and PCI paths provide ordinary allocation, copies, mapping, and
zero-copy capability. Pinned allocation, dma-buf export, and asynchronous
queues are hostdev-only and return `CNUASDEV_ERR_UNSUPPORTED` elsewhere.
CnuasLink calls require a live PCI CnuasGPU link.

## Run the portable example

```sh
make -C examples check-cnuasdev
```

[`examples/cnuasdev_host.c`](../../examples/cnuasdev_host.c) opens the host
backend, allocates memory, writes through both copy and mapped views, checks
the result, and prints the reported backend and capabilities.

## Validate deeper paths

```sh
make -C lib check
make -C lib/test check-device        # skips without /dev/cnuasgpu_hostN
./scripts/run-hostdev-vm.sh          # kernel/VM gate
```

`cnuasgpu_host_abi_smoke` and `cnuasdev_hostdev_fake_smoke` are portable.
Pinned/export/async execution against the real module is kernel-gated.
