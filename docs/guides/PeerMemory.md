# Guide: CnuasGPU peer memory

`peermem/` is a delivered software-stack component for exporting a CnuasGPU
allocation as dma-buf and optionally registering it with
`ibv_reg_dmabuf_mr`. It is separate from CnuasLink.

## Build and inspect capabilities

```sh
make -C peermem
make -C examples check-peermem
./examples/build/peermem_caps
```

[`examples/peermem_caps.c`](../../examples/peermem_caps.c) reports whether
the build has libibverbs and whether `ibv_reg_dmabuf_mr` is resolvable. With
a device path it also calls `cnuas_peermem_query_caps`:

```sh
./examples/build/peermem_caps /dev/cnuasgpu0
```

## API flow

1. Allocate page-aligned CnuasGPU memory through the driver.
2. Call `cnuas_peermem_export`.
3. If verbs support is available, call `cnuas_peermem_register`.
4. Use `cnuas_peermem_lkey`/`rkey`.
5. Call `cnuas_peermem_unregister` and `cnuas_peermem_close`.

The caller retains ownership of the GPU descriptor and protection domain.
The region owns only its dma-buf descriptor and memory region.

## Validation and gates

```sh
make -C peermem check          # ABI/API, no hardware
make -C peermem check-device   # exit 77 when gates are absent
```

The device group checks export lifetime with `/dev/cnuasgpuN`. The
`cnuas-peermem-smoke` end-to-end path additionally requires a CnuasNIC RDMA
device/provider. Missing libibverbs still leaves the export/capability API
buildable and is reported rather than emulated.
