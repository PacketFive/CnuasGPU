# CnuasGPU - Cnuas Virtual GPU

CnuasGPU is a **virtual GPU** for the [Cnuas Virtual
Datacenter](https://github.com/PacketFive/vdc), mirroring NVIDIA's GPU stack
(driver, runtime API, system-management tools) but emulated entirely in
software on top of QEMU/KVM.

This repository is the **standalone** form of CnuasGPU. It builds and runs
independently - see [`docs/CnuasGPU_Design.md`](docs/CnuasGPU_Design.md)
for the architecture spec.

## Components

| Path | Description |
|---|---|
| `driver/` | Two kernel modules: `cnuasgpu.ko` for the CnuasGPU PCIe device, and `cnuasgpu_host.ko`, which serves the same character-device ABI from host pages with no PCI function |
| `lib/libcnuasdev/` | Low-level userspace shim over the driver (the `libnvidia-ml` equivalent) |
| `lib/libcnuasrt/` | CUDA-Runtime-style API: `cnuasMalloc`, `cnuasMemcpy`, `cnuasVectorAddF32`, ... |
| `lib/compute/` | Compute backends, each built as a `libcnuasrt-${name}.so` the loader opens at runtime |
| `lib/test/` | Smoke tests (memory roundtrip, multi-GPU isolation, SIMD compute) |
| `peermem/` | `cnuas-peermem`: export device memory as a dma-buf and register it with an RDMA provider. See [`peermem/README.md`](peermem/README.md) |
| `scripts/` | `run-smoke-vm.sh` and `run-hostdev-vm.sh`, which run the device-dependent smoke tests in a throwaway guest |
| `tools/cnuassmi/` | `nvidia-smi`-equivalent CLI |
| `vfio-user/` | `cnuasgpu-vfu`: the device as a standalone vfio-user server for unmodified QEMU (see [`vfio-user/README.md`](vfio-user/README.md)) |
| `third_party/libvfio-user` | Submodule: [nutanix/libvfio-user](https://github.com/nutanix/libvfio-user), used by `vfio-user/` |
| `docs/` | Design document |

## Component guides and examples

The delivered-only guide matrix is
[`docs/guides/README.md`](docs/guides/README.md). It maps each implemented
software-stack component to its API guide, runnable example, validation
command, and hardware/kernel/external gates.

```sh
make examples                 # build the example programs
make -C examples check        # portable, hardware-free checks
make check                    # existing host suite plus the examples
```

## Quick build

```sh
# Get the public software stack
git clone git@github.com:PacketFive/CnuasGPU.git
cd CnuasGPU

# Build both kernel modules (against your host kernel headers)
make -C driver KDIR=/lib/modules/$(uname -r)/build

# Build libs + tools
make -C lib
make -C tools/cnuassmi

# vfio-user device server (cnuasgpu-vfu)
git submodule update --init third_party/libvfio-user
make -C vfio-user
```

## Run

In one terminal, launch a guest VM with the CnuasGPU device:

```sh
qemu/build/qemu-system-x86_64 \
    -machine q35,accel=kvm -cpu host -m 4G \
    -kernel <bzImage> -drive file=<disk.qcow2>,format=qcow2,if=virtio \
    -device cnuasgpu,gpu_id=1
```

Inside the guest:

```sh
sudo insmod cnuasgpu.ko
ls /dev/cnuasgpu*                    # /dev/cnuasgpu0
cnuassmi                            # nvidia-smi-style table
cnuassmi --query-gpu=name,memory.used --format=csv
```

### Running the smoke tests

`compute_backend_smoke` and `compute_so_smoke` exercise the compute
backends directly and run anywhere:

```sh
make -C lib
lib/test/compute_backend_smoke
lib/test/compute_so_smoke
```

`compute_smoke` and `sgemm_smoke` go through libcnuasrt's device-pointer
layer, so they need a real `/dev/cnuasgpu0` and cannot run on the host.
`scripts/run-smoke-vm.sh` boots the host's own kernel with a purpose-built
initramfs, so the driver is guaranteed to load, runs both tests inside the
guest and exits nonzero if either fails:

```sh
./scripts/run-smoke-vm.sh
```

It uses KVM with `-cpu host` when `/dev/kvm` is usable, which matters for
more than speed: without the host CPU model the guest advertises no AVX2
and the loader silently falls back to scalar.

### Running without QEMU

Two forms need no guest. `CNUAS_DEVICE_BACKEND=host` serves device memory
from process memory with no kernel module at all. `cnuasgpu_host.ko`
creates `/dev/cnuasgpu_hostN` from host pages with no PCI function, and
adds zero-copy mapping, pinned allocation, dma-buf export and batched
asynchronous submission, each switchable with a module parameter:

```sh
sudo insmod driver/cnuasgpu_host.ko          # defaults: 1 node, 64 MiB
ls -l /dev/cnuasgpu_host0
cat /sys/class/cnuasgpu_host/cnuasgpu_host0/caps
CNUAS_DEVICE_BACKEND=hostdev cnuassmi
sudo rmmod cnuasgpu_host
```

Unset, `CNUAS_DEVICE_BACKEND` searches `/dev/cnuasgpuN`, then
`/dev/cnuasgpu_hostN`, then the in-process arena, so a host node is never
chosen in preference to an emulated device. See
[`docs/CnuasGPU_Host_CharDev.md`](docs/CnuasGPU_Host_CharDev.md) for the
module parameters, the ABI extension, the security model and the
benchmarking methodology.

`scripts/run-hostdev-vm.sh` runs the gated host-node tests in a throwaway
guest, once per feature configuration, for machines where a module cannot
be loaded:

```sh
./scripts/run-hostdev-vm.sh
```

### Choosing a compute backend

The backends are not linked into `libcnuasrt.so`; it `dlopen()`s them at
first use. Two environment variables control this:

| Variable | Effect |
|---|---|
| `CNUAS_COMPUTE_LIST=1` | Print every backend found, its priority and whether it is usable on this CPU, then continue |
| `CNUAS_COMPUTE_VERBOSE=1` | Trace the search path and each open attempt |
| `CNUAS_COMPUTE_BACKEND=avx2` | Force a backend. Accepts the artefact name (`avx2`) or the backend's own name (`x86_avx2`). Warns and auto-selects if it is missing or unusable |
| `CNUAS_BACKEND_DIR=/path` | Search this directory first, ahead of the install and build-tree locations |

If nothing is found, `cnuasInit()` fails with
`cnuasErrorInitializationError` and names the variable to set. See
`docs/CnuasGPU_Compute_Backends.md` §4.1 for the full search path.

## Versioning

CnuasGPU follows semantic versioning. Device-model integration is versioned separately until its upstream identity is accepted.

## License

Dual-licensed under GPL-2.0-or-later **OR** MIT. The kernel driver is
GPL-2.0-or-later only (uses GPL-only kernel APIs).

## Project context

CnuasGPU is one of three independent components used by the
[Cnuas Virtual Datacenter (vdc)](https://github.com/PacketFive/vdc):

- **[CnuasGPU](https://github.com/PacketFive/CnuasGPU)** - virtual GPU (this repo)
- **[CnuasLink](https://github.com/PacketFive/CnuasLink)** - NVSwitch-equivalent GPU
  interconnect
- **[CnuasSwitch](https://github.com/PacketFive/CnuasSwitch)** - virtual Ethernet /
  InfiniBand switch (RoCEv2)
