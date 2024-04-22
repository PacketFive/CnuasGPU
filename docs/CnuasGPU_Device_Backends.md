# CnuasGPU - Device Backends

> Status: the `host` and `hostdev` backends are implemented. The
> remaining backends in section 3.4 are design.
>
> The `hostdev` backend, `lib/libcnuasdev/cnuasdev_hostdev.c` over
> `driver/cnuasgpu_host.c`, serves the device surface from
> `/dev/cnuasgpu_hostN`, a character device backed by host pages with no
> PCI function. It is described in section 3.5 and in full in
> [CnuasGPU_Host_CharDev.md](CnuasGPU_Host_CharDev.md).
>
> The host backend, `lib/libcnuasdev/cnuasdev_host.c`, serves the device
> surface from an arena in process memory, so the runtime needs no
> `/dev/cnuasgpuN`, no kernel module and no guest. It is chosen
> automatically when no character device node of either kind is present,
> and `CNUAS_DEVICE_BACKEND` forces the choice, `host`, `device` or
> `hostdev`. It is covered by
> `lib/test/cnuasdev_host_smoke` (29 checks, backend level) and
> `lib/test/cnuasrt_activation_smoke` (19 checks, through the public
> runtime API); both run in the ordinary host suite.
>
> Note that `lib/test/cnuasblas_host_smoke` still passes without a device
> for a different reason: it links the test stub
> `lib/test/cnuasblas_host_stub.c`. That stub is not a device backend and
> is unrelated to this one.
>
> Author: Cnuas VDC project.
> Companion doc: `CnuasGPU_Compute_Backends.md` (compute axis).
> Audience: implementers of `libcnuasdev` device backends and the `cnuasgpu.ko`
> kernel driver; integrators building non-QEMU deployment configurations.

## 1. What a device backend provides

A **device backend** is the answer to:
*"Where does CnuasGPU memory live, and how does the control plane get to it?"*

The four capabilities a backend must provide are:

| Capability | Concrete action |
|---|---|
| **Open / enumerate** | Discover N CnuasGPU devices; open one. |
| **Memory allocate / free** | Carve out a region of device memory addressable by `cnuasDevicePtr_t`. |
| **Memcpy** | Transfer data between host heap and device memory (H2D, D2H, D2D). |
| **Mmap** | Map a region of device memory into the calling process's virtual address space so the compute backend can use it as a plain `float *`. |

Optionally:

| Capability | Concrete action |
|---|---|
| **Query** | Return a `struct cnuasdev_device_info` (gpu_id, SM count, devmem_size, fw_version, caps). |
| **IRQ / completion** | Block until an in-flight command completes (device-specific; some backends may be synchronous and have no need). |

The separation between device and compute was established in §2 of the
Compute-Backends doc. To recap: once `mmap()` has produced a `float *`,
the compute backend cannot tell whether the memory came from BAR1 of a QEMU
device or from `posix_memalign`. That is intentional.

## 2. ABI

### 2.1 Device-info struct

```c
struct cnuasdev_device_info {
    uint32_t  gpu_id;          /* device-assigned; 1..N */
    uint32_t  sm_count;        /* streaming multiprocessors (1 for emulator) */
    uint32_t  lanes_per_sm;    /* vector width in 32-bit lanes */
    uint32_t  tensor_units;    /* matrix accelerator units (0 if none) */
    uint64_t  devmem_size;     /* usable device memory in bytes */
    uint32_t  fw_version;      /* BCD: 0x00010200 = 1.2.0 */
    uint32_t  revision;        /* PCIe device revision register */
    uint64_t  caps;            /* cnuas_device_caps_t */
};

typedef uint64_t cnuas_device_caps_t;
#define CNUAS_DCAP_CNUASLINK       (1ull << 0) /* CnuasLink port connected */
#define CNUAS_DCAP_ECC          (1ull << 1) /* ECC on device memory */
#define CNUAS_DCAP_FPGA_FABRIC  (1ull << 2) /* FPGA compute fabric present */
#define CNUAS_DCAP_HOST_MEMORY  (1ull << 3) /* devmem is plain host RAM */
#define CNUAS_DCAP_PEER_RDMA    (1ull << 4) /* P2P DMA between devices */
```

### 2.2 Vtable

```c
struct cnuasdev_device_ops {
    const char   *name;         /* "chardev", "host", "pcie_fpga" */
    const char   *version;      /* "0.2.0" */

    /* --- Lifecycle -------------------------------------------------------- */

    /* Probe: return the number of devices this backend sees. */
    int (*probe)(void);

    /* Open device index idx (0-based). On success fills *state.
     * *state is an opaque backend-private pointer.          */
    cnuasError_t (*open)(int idx, void **state);

    /* Close a previously opened device.                     */
    void (*close)(void *state);

    /* Query device properties.                              */
    cnuasError_t (*query)(void *state, struct cnuasdev_device_info *out);

    /* --- Memory ----------------------------------------------------------- */

    /* Allocate n bytes of device memory. *offset is the opaque
     * address token passed to memcpy/mmap/free as 'off'.    */
    cnuasError_t (*alloc)(void *state, size_t n, uint64_t *offset);

    /* Free a previous allocation.                           */
    cnuasError_t (*free)(void *state, uint64_t offset);

    /* Bulk transfer. dir is one of:
     *   CNUASDEV_H2D  host→device   (src=host pointer, dst=offset)
     *   CNUASDEV_D2H  device→host   (src=offset, dst=host pointer)
     *   CNUASDEV_D2D  device→device (src, dst both are offsets)    */
    cnuasError_t (*memcpy)(void *state, uint64_t dst, const void *src,
                          size_t n, cnuasdev_memcpy_dir_t dir);

    /* Map 'n' bytes starting at 'offset' into the process's
     * virtual address space. Returns a host pointer in *out.
     * Mapping is valid until cnuasdev_munmap() or close().         */
    cnuasError_t (*mmap)(void *state, uint64_t offset, size_t n, void **out);

    /* Unmap a host pointer previously returned by mmap().
     * Must be called before close(). NULL is a no-op.        */
    void (*munmap)(void *state, void *ptr, size_t n);

    /* --- Compute sync ----------------------------------------------------- */

    /* Optional. If non-NULL, block until all in-flight device-side
     * operations on this device have completed.              */
    cnuasError_t (*synchronize)(void *state);

    /* Reserved for future expansion (peer access, P2P, profiling). */
    void        *reserved[16];
};
```

Each backend exposes one statically-allocated `struct cnuasdev_device_ops` via
the symbol `cnuasdev_device_backend`. The backend library is `libcnuasdev-${name}.so`,
loaded by the `libcnuasdev` dispatcher in the same way that `libcnuasrt` loads
compute backends.

### 2.3 Error codes (subset relevant to device backends)

```c
typedef enum {
    cnuasSuccess              =  0,
    cnuasErrorInvalidDevice   =  1,  /* idx out of range, or probe failed */
    cnuasErrorInvalidValue    =  2,
    cnuasErrorMemoryAllocation=  3,
    cnuasErrorNotMapped       =  4,  /* mmap not called, or offset not found */
    cnuasErrorIoError         =  5,  /* kernel ioctl or PCIe transaction failed */
    cnuasErrorNotSupported    =  6,  /* operation not implemented by this backend */
    cnuasErrorInitializationError = 7,
    cnuasErrorDriverNotLoaded = 8,   /* chardev backend: /dev/cnuasgpuN not found */
    cnuasErrorNoDevice        = 9,   /* probe returns 0 */
    /* ... */
} cnuasError_t;
```

## 3. Backend implementations

### 3.1 `chardev`- `/dev/cnuasgpuN` via kernel driver (default)

The original and reference backend. Uses the `cnuasgpu.ko` kernel driver
exposed via the `CNUASGPU_IOC_*` ioctl family.

| Op | Mechanism |
|---|---|
| probe | Scan `/dev/cnuasgpu0`..`/dev/cnuasgpu7` for openable char devices. |
| open | `open("/dev/cnuasgpuN", O_RDWR)`, store fd. |
| close | `close(fd)`. |
| query | `CNUASGPU_IOC_INFO` ioctl; fills `cnuasdev_device_info`. |
| alloc | `CNUASGPU_IOC_ALLOC` ioctl; returns a 64-bit offset into BAR1 space. |
| free | `CNUASGPU_IOC_FREE` ioctl. |
| memcpy H2D | `CNUASGPU_IOC_MEMCPY` with `dir=H2D`. The driver bounces through a per-device 64 KiB staging buffer in chunks. |
| memcpy D2H | `CNUASGPU_IOC_MEMCPY` with `dir=D2H`. Same staging. |
| memcpy D2D | `CNUASGPU_IOC_MEMCPY` with `dir=D2D`. In-kernel copy inside BAR1. |
| mmap | `mmap(NULL, n, PROT_READ|PROT_WRITE, MAP_SHARED, fd, offset)`- the driver sets up a writecombine PTE covering BAR1. |
| munmap | `munmap(ptr, n)`. |
| synchronize | No-op (current ioctl implementations are synchronous). |

**Use cases:**
- QEMU guest with `cnuasgpu.ko` loaded.
- PolarFire SoC host with the same driver targeting real PCIe BAR1 (Phase 6.5).

**Build / install:**
`devices/chardev/libcnuasdev-chardev.so` always built on Linux.

**Kernel module requirement:**
`cnuasgpu.ko` must be loaded. If `/dev/cnuasgpu0` is absent, `probe()` returns 0
and `open()` returns `cnuasErrorDriverNotLoaded`.

### 3.2 `host`- in-process anonymous memory (no kernel module, no VM)

Intended for:
- Native developer workflow (laptop without a QEMU session).
- CI environments where you want to test libcnuasrt correctness without
  booting a VM.
- ARM / RISC-V developer boards where building QEMU is impractical.
- Unit tests.

All device memory lives in one anonymous `mmap` in the calling process.
There is no kernel involvement. Implemented in
`lib/libcnuasdev/cnuasdev_host.c`.

| Op | Mechanism |
|---|---|
| probe | Returns 1 virtual device. Real nodes are not enumerated as well, so a caller that asked for the host backend cannot be handed a real device. |
| open | One anonymous `mmap` arena, default 512 MiB. `fd` is set to -1. Index must be 0. |
| close | Unregister and `munmap` the arena. |
| query | Synthetic `cnuasdev_device_info`: `gpu_id=0`, `sm_count=1`, `lanes_per_sm=1`, `tensor_size=0`, `devmem_size` = arena size, `devmem_used` = bytes handed out. |
| alloc | Bump pointer, 64 byte aligned so the widest vector loads are legal. |
| free | Reclaims only the most recent block, as the kernel driver does. Everything is reclaimed on close. |
| memcpy H2D | `memcpy(arena + offset, src, n)`, bounds checked. |
| memcpy D2H | `memcpy(dst, arena + offset, n)`, bounds checked. |
| memcpy D2D | `host_ptr` carries the source offset, matching the driver's ioctl. Both offsets bounds checked. |
| mmap | Returns `arena + offset` directly, no OS call. |
| munmap | No-op on an arena pointer, since the arena outlives the mapping. |

The allocator is deliberately no better than the driver's. A free list
here would let code work on the host and then fail against real hardware,
which is the opposite of what a test backend is for.

**Use cases:**
- `CNUAS_DEVICE_BACKEND=host cnuassmi`- inspect a synthetic device.
- `CNUAS_DEVICE_BACKEND=host ./sgemm_smoke`- correctness test without VM.

**Arena size:**
`CNUAS_HOST_ARENA_MB` (default `512`). A value that is not a positive
whole number is ignored rather than used to size the arena.

**Thread safety:**
Allocation and the arena registry are guarded by a mutex, because
CnuasCCL runs its ranks as real threads and an unguarded bump pointer
would hand the same offset to two of them. Verified with ThreadSanitizer
over 8 threads: no races and no duplicate offsets, where removing the
lock reports races. Copies are not serialised; they address disjoint
regions.

**Limits:**
Up to 16 host arenas per process. `mmap` returns an interior pointer
rather than a fresh mapping, so it must not be passed to the OS `munmap`;
`cnuasdev_munmap` recognises it and does nothing.

### 3.3 `pcie_fpga`- PolarFire SoC Icicle Kit (Phase 6.5)

This backend runs on the **host** Linux system where the PolarFire SoC FPGA
is physically attached via PCIe. The FPGA fabric implements the CnuasGPU
device interface (BAR0 register file, BAR1 block RAM, MSI). From the host
kernel's perspective, the device appears as a PCIe endpoint with
vendor/device IDs `1AF4:10F1`- identical to the QEMU emulation.

Because the PCIe device presents the same BARs, **`cnuasgpu.ko` does not change**
for PolarFire. The driver probes the same device IDs; the only difference is
that accesses now cross the PCIe bus to FPGA logic instead of to QEMU's memory
region callbacks.

The `pcie_fpga` libcnuasdev backend is therefore identical to `chardev` in
implementation - the distinction is only conceptual (for documentation and
for the `CNUAS_DCAP_FPGA_FABRIC` capability bit set by the FPGA design).

Future extension: if the FPGA adds DMA engines or compute doorbells that
bypass the ioctl path, a specialised `pcie_fpga` backend with those fast
paths will be added (while keeping `chardev` as the fallback).

See `CnuasGPU_FPGA_PolarFire.md` for the FPGA design.

### 3.5 `hostdev`, `/dev/cnuasgpu_hostN` with no PCI function

`lib/libcnuasdev/cnuasdev_hostdev.c` over `driver/cnuasgpu_host.c`.

A character device served from host pages by a second kernel module,
`cnuasgpu_host.ko`. It keeps the CnuasGPU ioctl ABI and adds a versioned
extension for the three features a node makes possible and an in-process
arena cannot: pinned allocation, dma-buf export and batched asynchronous
submission.

| Op | Mechanism |
|---|---|
| probe | Counts `/dev/cnuasgpu_hostN` nodes. Real PCI nodes are not enumerated as well. |
| open | `open` plus one `CNUASGPU_HOST_IOC_CAPS`, cached for the life of the handle because the module parameters behind it are read-only after load. A node that does not answer that ioctl is refused rather than reported as having no capabilities. |
| query | `CNUASGPU_IOC_INFO`, unchanged. `sm_count` is the online CPU count and `lanes_per_sm` is 1: the geometry describes the host, since that is what runs the arithmetic. |
| alloc | `CNUASGPU_IOC_ALLOC`, unchanged, or `CNUASGPU_HOST_IOC_ALLOC` for the pinned flag. |
| free | `CNUASGPU_IOC_FREE`. Refused with `EBUSY` while a dma-buf export of the range is live. |
| memcpy | `CNUASGPU_IOC_MEMCPY`, page by page through the arena. Overlapping D2D is refused. |
| mmap | Real `mmap`, served by a fault handler that hands out arena pages, so mapping the whole arena does not commit it. |
| export | `CNUASGPU_IOC_EXPORT_DMABUF`, the same request `cnuasgpu.ko` takes, over a pinned allocation. |
| async | `CNUASGPU_HOST_IOC_SUBMIT` and `_WAIT`, plus `poll` on the node descriptor. |

The features are independently switchable with module parameters and are
reported through `CNUASGPU_HOST_IOC_CAPS` and sysfs, so a consumer that
checks a capability and then uses it cannot be told yes and then refused.

Node naming is deliberately distinct from `/dev/cnuasgpuN`. Sharing the
name would mean sharing a major, a minor allocator and a class between
two modules that load in either order and unload independently.

### 3.4 Future backends (not yet in scope)

| Name | Description |
|---|---|
| `ivshmem` | Multi-VM shared memory (ivshmem QEMU device). Allows CnuasLink-free same-host peer copies. Originally in Phase 4 CnuasLink design. |
| `nvme_p2p` | NVMe over PCIe P2P - device memory is on a smart NIC / NVMe. |
| `rdma_mr` | Device memory is registered as an RDMA memory region; CnuasNIC provides RDMA verbs path. |

## 4. Dispatcher

### 4.1 Selection

`libcnuasdev` ships a loader (`libcnuasdev.so`) that mirrors the compute-backend loader:

1. Read `CNUAS_DEVICE_BACKEND` env var, if set to `host`, `device` or
   `hostdev`.
2. Otherwise: `chardev` when a `/dev/cnuasgpuN` node is present,
   `hostdev` when a `/dev/cnuasgpu_hostN` node is present, else
   `host`. A host node is never chosen in preference to an emulated
   device. The automatic case exists because an embedding application
   does not necessarily forward the environment to the process that loads
   the library, so a backend reachable only by variable is not reachable
   at all from such a caller. Ollama is the worked example, in
   `CnuasGPU_SoftGPU.md` section 3.2.1.
3. `dlopen("libcnuasdev-${name}.so", RTLD_NOW)` from:
     `$CNUAS_BACKEND_DIR` → `${ORIGIN}/../lib/cnuas/` → `/usr/local/lib/cnuas/`
4. Resolve `cnuasdev_device_backend` symbol.
5. Call `probe()`. If returns 0, try next candidate.

### 4.2 Multi-device

`libcnuasdev` maintains an array of up to `CNUAS_MAX_DEVICES` (8) opened device
states. `cnuasSetDevice(i)` selects which one the calling thread uses.
Each device state is private to the process; there is no kernel-side session.

```c
int  hiDeviceCount(void);                        /* probe result */
cnuasError_t hiOpen(int idx);                     /* open + store state */
cnuasError_t hiGetInfo(int idx, struct cnuasdev_device_info *out);
cnuasError_t hiAlloc(int idx, size_t n, uint64_t *off);
cnuasError_t hiFree(int idx, uint64_t off);
cnuasError_t cnuasMemcpy(int idx, uint64_t dst, const void *src,
                     size_t n, cnuasdev_memcpy_dir_t dir);
cnuasError_t hiMmap(int idx, uint64_t off, size_t n, void **out);
void        hiMunmap(int idx, void *ptr, size_t n);
cnuasError_t hiSync(int idx);
void        hiClose(int idx);
```

### 4.3 Env-var reference

| Var | Default | Effect | Status |
|---|---|---|---|
| `CNUAS_DEVICE_BACKEND` | auto | Unset searches `/dev/cnuasgpuN`, then `/dev/cnuasgpu_hostN`, then the in-process arena, so an emulated device is never passed over for a host node. `host`, `device` and `hostdev` force the choice and none of them falls back, so a caller that requires one backend can refuse a substitution. Any other value is reported on stderr and ignored, rather than being read as a request for the automatic behaviour, so that a typo does not hide behind a default that is usually right. | implemented, `cnuasdev_host.c` |
| `CNUAS_HOST_ARENA_MB` | `512` | Arena size for the `host` backend. | implemented, `cnuasdev_host.c` |
| `CNUAS_BACKEND_DIR` | (none) | Override the compute backend search path. | implemented, `compute/loader/loader.c` |
| `CNUAS_DEVICE_VERBOSE=1` | off | Log probe and open decisions to stderr. | **not implemented**, no source reads it |
| `CNUAS_DEVICE_LIST=1` | off | Print available backends and exit. | **not implemented**, no source reads it |

## 5. Build layout

```
devices/
  common/
    cnuasdev_device_ops.h        # struct cnuasdev_device_ops, cnuasdev_device_info, enums
    cnuasdev_dispatch.c          # loader / dispatcher
    Makefile
  chardev/
    libcnuasdev-chardev.so       # wraps cnuasgpu.ko ioctls
    chardev.c
    Makefile
  host/
    libcnuasdev-host.so          # in-process anon-mmap arena
    host.c
    Makefile
  pcie_fpga/               # Phase 6.5+; currently a stub
    stub.c
    Makefile
```

`libcnuasdev.so` (the loader) is always built. `libcnuasdev-chardev.so` is always
built on Linux. `libcnuasdev-host.so` is always built.

## 6. Relationship to the kernel driver `cnuasgpu.ko`

```
userspace:  libcnuasrt.so ──→ libcnuasdev.so ──→ libcnuasdev-chardev.so
               │                                  │
               │        (mmap returns float *)     │ ioctl / mmap
               │                                  ▼
kernel:                                     cnuasgpu.ko
                                                  │
                                           ┌──────┴──────┐
                                           ▼             ▼
                                     BAR0 (MMIO)   BAR1 (device mem)
                                     [QEMU emul.   [QEMU emul. OR
                                      OR FPGA]      FPGA block RAM]
```

The kernel driver is **shared** between QEMU emulation and FPGA silicon - 
this is a deliberate design constraint. Any FPGA-specific fast path (e.g., a
compute doorbell register at BAR0+0x300) will be surfaced as a new IOCTL in
`cnuasgpu.ko` rather than in a separate driver, unless the device needs to
register as a different kernel subsystem (DMA buf, RDMA, etc.).

## 7. Thread-safety model

| Backend | Safe for concurrent `cnuasMalloc` | Safe for concurrent `cnuasMemcpy` |
|---|---|---|
| chardev | Yes (kernel serialises) | Yes (ioctls are independent) |
| host | Yes (spinlock in allocator) | Yes (non-overlapping regions) |
| pcie_fpga | Yes (same as chardev) | Yes |

Multi-threaded code must **not** call `cnuasSetDevice` from multiple threads
simultaneously if they share the current-device state - use per-thread
device contexts (Phase 7+) for that use case.

## 8. Compatibility / versioning

Same policy as Compute-Backends doc §8. Major version in `cnuasdev_device_ops.version`
must match the loader's expectation. Adding fields behind `reserved[]` is a
minor bump.

## 9. Testing

- `tests/cnuasrt_smoke.c` runs with `CNUAS_DEVICE_BACKEND=host`- no kernel
  module or QEMU needed. This is the baseline CI test.
- `tests/device_backends.c` (new, Phase 6.2) exercises:
  1. `host` backend probe returns 1 device.
  2. `host` backend alloc/free/memcpy/mmap round-trips.
  3. `CNUAS_DEVICE_BACKEND=nonexistent` returns `cnuasErrorInitializationError`.
  4. (Optional if driver loaded) `chardev` backend probe returns ≥ 1.
- Performance tests: `tests/memcpy_bw.c` measures H2D/D2H bandwidth for
  both backends and prints a table.

## 10. Deferred decisions

Decisions that remain open for this component are carried in the
[Cnuas Roadmap](https://packetfive.github.io/cnuas/Cnuas_Roadmap/).

