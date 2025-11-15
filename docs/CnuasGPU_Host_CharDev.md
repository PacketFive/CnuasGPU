# CnuasGPU Host Character Device

`cnuasgpu_host.ko` serves the CnuasGPU character-device ABI from host
pages. There is no PCI function behind it, no BAR, no QEMU and no guest:
the nodes it creates, `/dev/cnuasgpu_hostN`, exist as soon as the module
is loaded.

It is a second kernel module, not a replacement for anything. Both of the
existing device backends keep working exactly as before:

| Backend | Where memory lives | What is needed |
|---|---|---|
| `host` | process memory, `lib/libcnuasdev/cnuasdev_host.c` | nothing |
| `device` | BAR1 of the emulated PCI function, `driver/cnuasgpu.c` | QEMU and a guest |
| `hostdev` | host pages behind `cnuasgpu_host.ko` | a loaded module, no guest |

Companion documents are `CnuasGPU_Device_Backends.md` for the backend
axis as a whole and `CnuasGPU_SoftGPU.md` for the standalone form.

---

## 1. Why a third backend

The in-process arena made CnuasGPU usable with no kernel component at
all, and that remains the configuration with the fewest moving parts. It
cannot offer three things, because no process can:

1. **A character device.** The ioctl path is the one part of the
   accelerator that could not be exercised without a guest. Two rows of
   the validation matrix were gated on that.
2. **Sharing between processes.** A process cannot hand another process
   a piece of its own heap. Passing a descriptor for kernel-owned pages
   is what dma-buf is for.
3. **Kernel-side asynchronous execution.** Work that continues after the
   submitting call returns needs something that is not the calling
   thread.

The host character device supplies all three without a PCI function,
because a character device is named by a major and minor from
`alloc_chrdev_region` rather than by a config-space vendor and device
pair. `/dev/kvm` and `/dev/fuse` are the familiar cases of a node with no
bus behind it.

CUSE is not an option here. Its `cuse_frontend_fops` in `fs/fuse/cuse.c`
provides read, write, open, release, ioctl and poll and no `mmap` at all,
so a device whose purpose is mapping device memory cannot be built on it.

---

## 2. Node naming and coexistence

The two modules are disjoint at runtime.

| | `cnuasgpu.ko` | `cnuasgpu_host.ko` |
|---|---|---|
| Node | `/dev/cnuasgpuN` | `/dev/cnuasgpu_hostN` |
| Major | its own `alloc_chrdev_region` | its own `alloc_chrdev_region` |
| Minor space | its own ida, per PCI probe | index of the node, fixed at load |
| Class | `cnuasgpu` | `cnuasgpu_host` |
| Default node mode | 0666 | 0600 |
| Created by | a PCI probe | module init |

Nothing is shared, so either module can be loaded, unloaded or absent
without affecting the other, and there is no ordering requirement between
them.

The nodes were given a distinct name rather than made to share
`/dev/cnuasgpuN`. Sharing the name would mean sharing a major, a minor
allocator and a class between two modules that can be loaded in either
order and unloaded independently, which is a lifetime problem with no
benefit: userspace already has to choose a backend, and it now chooses by
name. A node called `/dev/cnuasgpu0` that is not the emulated device
would also make `CNUAS_DEVICE_BACKEND=device` mean two different things.

The default node mode is 0600 rather than the 0666 the PCI driver uses.
The arena is one shared address space, exactly as BAR1 is: any descriptor
open on the node can copy from any offset, including offsets another
process allocated. The `devnode_mode` parameter relaxes that
deliberately, and the test harness passes `devnode_mode=0666` because it
runs in a throwaway guest.

---

## 3. Memory model

The device memory of a host node is an arena of `devmem_mb` MiB described
by an array of `struct page` pointers.

- A slot is NULL until something needs the page behind it, at which point
  it is filled from the page allocator. That is the same shape as the
  emulated BAR, where address space exists up front and host pages are
  committed as they are touched, and it is why declaring a large arena
  costs pointers rather than memory.
- Once populated, a page is retained until the device is torn down. That
  is what makes an `mmap`, a dma-buf export, a `CNUASGPU_IOC_MEMCPY` and
  an asynchronous copy of the same offset all address the same page.
- Offsets come from a bump allocator and are never reused, matching
  `cnuasgpu.ko`, so a freed range can never be re-issued under a
  different identity.

`CNUASGPU_IOC_INFO` reports `devmem_size` as the configured arena and
`devmem_used` as the total of the live allocations. Two sysfs attributes
report what that figure does not say. `devmem_reserved` is the high-water
mark of the bump allocator, which is what limits how much can still be
handed out, because offsets are never reused; a workload that allocates
and frees repeatedly leaves `devmem_used` low while `devmem_reserved`
climbs. `resident_bytes` is what is actually committed to host pages,
which is the figure to watch on a memory-constrained machine.

### 3.1 What the geometry fields say

A host node describes the host, because that is what runs the arithmetic
in this configuration. `sm_count` is the number of online CPUs,
`lanes_per_sm` is 1, and `tensor_size`, `fw_version` and `revision` are
zero, which is the value the ABI documents for "none". No SM array is
emulated behind a host node and no firmware exists, so none is claimed.

---

## 4. Configurable features

Every feature is independently switchable with a module parameter, and a
capability bit is reported only when the feature is both compiled in and
enabled. A consumer that checks the bit and then uses the feature cannot
be told yes and then refused.

All parameters are read-only after load. A capability a consumer has
already queried must not change underneath it, and there is no safe way
to shrink an arena or a queue that is in use.

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `devices` | 1 | 1 to 8 | number of nodes created |
| `devmem_mb` | 64 | 1 to 65536 | arena size per node |
| `pinned_max_mb` | 32 | up to `devmem_mb` | ceiling on concurrently pinned bytes |
| `zerocopy` | Y | Y or N | `mmap` of the arena |
| `pinned` | Y | Y or N | `CNUASGPU_HOST_ALLOC_F_PINNED` |
| `dmabuf` | Y | Y or N | `CNUASGPU_IOC_EXPORT_DMABUF` |
| `async` | Y | Y or N | batched submission, reaping and `poll` |
| `queue_depth` | 64 | 1 to 4096 | operations outstanding per descriptor |
| `batch_max` | 32 | 1 to 1024 | operations accepted in one submission |
| `devnode_mode` | 0600 | a permission mask | mode of the created nodes |

A value outside its range makes the module refuse to load, naming the
parameter in the kernel log, rather than being clamped into something
that works. `pinned_max_mb` above `devmem_mb` is refused when pinning is
enabled, because pinned allocations come out of the arena and a ceiling
above it could never be reached; with `pinned=N` the ceiling is unused
and is left alone.

`dmabuf=Y` with `pinned=N` loads, warns, and reports the dma-buf
capability absent, because an export needs a pinned allocation.

### 4.1 Zero copy

With `zerocopy=Y`, `mmap` on the node maps arena pages into the calling
process. The pages are the same ones `CNUASGPU_IOC_MEMCPY` and the
asynchronous engine write, so a store through the mapping is visible to a
following device-to-host copy with nothing copied in between, and the
reverse.

The mapping is served by a fault handler rather than established up
front, so mapping the whole arena, which is what `libcnuasrt` does, does
not commit every page of it.

This is zero copy into one process. It is not sharing between two. With
`zerocopy=N`, `mmap` returns `-EOPNOTSUPP` and the capability bit is
absent.

### 4.2 Pinned memory

`CNUASGPU_HOST_ALLOC_F_PINNED`, passed through `CNUASGPU_HOST_IOC_ALLOC`,
means three specific things and nothing else.

1. Every page of the range is allocated from the kernel page allocator at
   allocation time rather than on first touch, so the request either
   succeeds with its memory already present or fails immediately with
   `-ENOMEM`. An unpinned allocation is populated on demand and can
   therefore fail late, at fault time, as `SIGBUS`.
2. Those pages are held for the lifetime of the allocation and are never
   migrated or reclaimed. Kernel page allocations are not swappable to
   begin with; what the flag adds is that the pages exist now and keep
   existing, which is what a stable mapping or a dma-buf importer needs.
3. The bytes are charged against `pinned_max_mb`, because memory that
   cannot be swapped is a machine-wide resource. Exceeding the ceiling is
   refused with `-EDQUOT`, which is deliberately distinct from the
   `-ENOMEM` an exhausted allocator returns, so a caller can tell a
   policy limit from a full machine. The ceiling is checked before the
   arena, so the answer does not depend on how full the arena happened to
   be.

The flag does not pin user pages. No call in this module takes a
reference on memory the caller already owns, and `SetPageReserved` is not
used anywhere.

The extended allocation ioctl exists because `struct cnuasgpu_alloc` has
no spare field and its size is baked into `CNUASGPU_IOC_ALLOC`'s number,
so a flag cannot be added to it without breaking every compiled consumer.
`CNUASGPU_IOC_ALLOC` keeps working unchanged and means an unpinned
allocation.

