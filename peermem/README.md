# cnuas-peermem: CnuasGPU peer memory over dma-buf

<!-- SPDX-License-Identifier: CC-BY-4.0 -->

This directory is the userspace half of the Cnuas GPU-memory-to-RDMA
path. It lets an application hand a range of CnuasGPU device memory to
an RDMA provider so the NIC names those bytes directly, with no host
staging buffer in the application's data flow.

## What this is not

**This is not the legacy NVIDIA peer-memory API.** `nvidia-peermem` and
the out-of-tree `ib_register_peer_memory_client()` interface solve the
same problem for a kernel that has no other way to express "this memory
belongs to another device". The Cnuas kernel is not that kernel: it
carries `ib_device_ops.reg_user_mr_dmabuf` and
`UVERBS_METHOD_REG_DMABUF_MR`, so peer memory travels the standard verbs
surface. There is no side-channel registration API here, no symbol shim,
and nothing to load between the GPU driver and the RDMA driver.

**This is not CnuasLink.** CnuasLink moves bytes GPU-to-GPU across the
Cnuas GPU interconnect and never involves the RDMA stack; it has its own
BAR1 staging windows and its own ioctls (`CNUASGPU_IOC_LINK_*`). Peer
memory is the opposite direction of concern: it is about letting the
*NIC* reach GPU memory, over the fabric, to another host. The two are
independent and can be used together.

## Architecture

```
  application
      |
      | 1. CNUASGPU_IOC_ALLOC            -> dev_offset in BAR1
      | 2. CNUASGPU_IOC_EXPORT_DMABUF    -> dma-buf fd for a subrange
      v
  +---------------------------+
  |  cnuasgpu.ko              |   exporter
  |    dma_buf_ops:           |
  |      .vmap  -> iosys_map tagged is_iomem  (BAR1 + offset)
  |      .mmap  -> io_remap_pfn_range, write-combining, subrange only
  |      .map_dma_buf -> dma_map_resource, or a clean -EOPNOTSUPP
  +---------------------------+
      |
      | 3. ibv_reg_dmabuf_mr(pd, 0, len, iova, fd, access)
      |    -> UVERBS_METHOD_REG_DMABUF_MR
      |    -> ib_device_ops.reg_user_mr_dmabuf
      v
  +---------------------------+
  |  cnuas_ib.ko              |   importer
  |    dma_buf_get(fd)        |
  |    dma_buf_vmap_unlocked  -> struct iosys_map held for MR lifetime
  |    dma_buf_begin_cpu_access
  |    lkey/rkey from the device-wide xarray
  +---------------------------+
      |
      | 4. ibv_post_send / ibv_post_recv naming that lkey/rkey
      v
   fabric
```

## Exact data path

CnuasNIC is a software RNIC: there is no hardware DMA engine to hand a
scatter list to, so the CPU moves every byte. That single fact shapes
the whole design.

- The exporter's `.vmap` returns an `iosys_map` built with
  `iosys_map_set_vaddr_iomem()`. The `is_iomem` tag is not decoration:
  it forces the importer through `iosys_map_memcpy_to/from`, which
  compile to `memcpy_toio`/`memcpy_fromio`. BAR MMIO is never touched
  with a plain `memcpy`.
- The importer holds that mapping for the MR's lifetime. Re-establishing
  it per packet is impossible anyway: `dma_buf_vmap()` sleeps and the RX
  path runs in softirq.
- Every access funnels through `cnuas_mr_read()` / `cnuas_mr_write()` /
  `cnuas_mr_atomic()` in `cnuas_ib.c`. Those three functions are the
  only places that know whether an MR is backed by an `ib_umem` or a
  dma-buf. Send SGEs, posted receives, RDMA WRITE landing, RDMA READ
  responses and landing, and atomic operands and results all go through
  them, so a peer MR works everywhere a host MR does.
- `.map_dma_buf` attempts a genuine peer-to-peer mapping with
  `dma_map_resource()` for importers that want one, and fails with
  `-EOPNOTSUPP` when the importer did not request `peer2peer`, when the
  platform cannot route it, or when the window is 4 GiB or larger
  (scatterlist lengths are `unsigned int`, and publishing a truncated
  length while the full span stayed mapped would be worse than
  refusing). CnuasNIC never needs this path.

RC atomics are the one place where the two backings genuinely differ.
Host MRs get a real CPU atomic (`cmpxchg` / `atomic64_fetch_add`) on a
`kmap_local_page()` of the target. Device MMIO has no CPU atomic - an
8-byte BAR read-modify-write is three separate bus transactions - so
peer MRs are serialised driver-wide by `cnuas_peer_atomic_lock`. That
makes concurrent RDMA atomics against the same peer region correct with
respect to each other, which is what IBA C9-104 asks of the responder.
It cannot serialise against the GPU mutating the same location on its
own; nothing at this layer could.

## Kernel ABI

### `CNUASGPU_IOC_EXPORT_DMABUF`

```c
struct cnuasgpu_export_dmabuf {
	__u32 abi_version;   /* in:  CNUASGPU_EXPORT_ABI_VERSION (1) */
	__u32 flags;         /* in:  CNUASGPU_EXPORT_F_*             */
	__u64 dev_offset;    /* in:  BAR1 offset, page aligned       */
	__u64 size;          /* in:  bytes, page aligned, non-zero   */
	__s32 fd;            /* out: dma-buf descriptor              */
	__u32 reserved0;     /* in:  must be zero                    */
	__u64 reserved[2];   /* in:  must be zero                    */
};
```

Flags: `CNUASGPU_EXPORT_F_RDONLY`, `CNUASGPU_EXPORT_F_CLOEXEC`.

Validation lives in `cnuasgpu_export_check()` in `driver/cnuasgpu.h`,
deliberately free of kernel dependencies so the host ABI tests exercise
the same code the driver runs rather than a re-implementation that can
drift. It rejects: an unknown ABI version, unknown flag bits, non-zero
reserved fields, zero size, a misaligned offset or size, an
offset+size that wraps (`-EOVERFLOW`, never laundered into a
plausible-looking small end offset), and a range past the end of device
memory (`-ERANGE`). Ownership - does the caller actually hold an
allocation covering this range? - is checked in the driver, which is the
only place that knows.

Errors you will actually see: `-EINVAL` (malformed request), `-ENOENT`
(the range is not covered by a single allocation this fd owns),
`-ERANGE` (past the end of device memory), `-EOVERFLOW`, `-ENODEV` (the
PCI device is gone), `-ENOTTY` (driver predates peer memory).

### `CNUASGPU_IOC_CAPS`

`struct cnuasgpu_info` has no spare field and its size is baked into
`CNUASGPU_IOC_INFO`'s ioctl number, so capabilities get their own
versioned ioctl instead of a silent struct extension that would break
every compiled consumer. The same information is available without an
open descriptor through sysfs:

```sh
cat /sys/class/cnuasgpu/cnuasgpu0/peer_rdma      # 1 when usable
cat /sys/class/cnuasgpu/cnuasgpu0/export_align   # required alignment
cat /sys/class/cnuasgpu/cnuasgpu0/exports        # live export count
```

`peer_rdma` reads 1 only when the exporter is actually compiled in
(`CONFIG_DMA_SHARED_BUFFER=y`). Advertising the capability in a build
where `dma_buf_export()` is a stub would have consumers plan around a
path that cannot work.

## Lifetime and security

The interesting failure modes here are all lifetime, so they are worth
stating precisely.

**An export outlives the descriptor that created it.** Closing
`/dev/cnuasgpuN` does not invalidate an open dma-buf. The allocation is
marked orphaned and unlinked from the file, and the last dma-buf release
reclaims it. This is what lets a process export a region, hand the fd
over a unix socket, and exit.

**An exported allocation cannot be explicitly freed.**
`CNUASGPU_IOC_FREE` returns `-EBUSY` while exports exist. Closing the
file is not an error - a process exiting is normal - but an explicit
free of an actively-exported range is a consumer bug, and papering over
it would let the allocator hand the same BAR1 bytes to somebody else
while an importer was still reading them.

**PCI removal cannot become a use-after-free.** `struct
cnuasgpu_device` is refcounted rather than `devm`-allocated, with one
reference for the driver bind and one per live export. `cnuasgpu_remove()`
sets `removed` under an rwsem - which also waits for dma-buf operations
already in flight - and then drops the driver's reference. BAR1 stays
iomapped and its PCI regions stay claimed until the last export closes,
so an importer's established iomem mapping can never point into
torn-down page tables or a BAR another driver has since claimed. Every
new dma-buf operation after removal returns `-ENODEV`. Open file
descriptors hold their own device reference for the same reason.

**Only ranges the caller owns can be exported.** The export ioctl walks
the calling file's allocation list and requires the whole
`[dev_offset, dev_offset+size)` window to sit inside one allocation.
A range that straddles two allocations, or belongs to another file, is
`-ENOENT`.

**Access flags are enforced.** `CNUASGPU_EXPORT_F_RDONLY` refuses a
writable `mmap` (and clears `VM_MAYWRITE` so a later `mprotect` cannot
re-acquire it), refuses `map_dma_buf` in a writing direction, and
refuses `begin_cpu_access` in a writing direction. That last one
matters more than it looks: dma-buf has no read-only vmap, so an
importer that ignored `begin_cpu_access` could write through the
mapping anyway. `cnuas_ib.ko` therefore probes with
`DMA_BIDIRECTIONAL`, falls back to `DMA_FROM_DEVICE` on `-EPERM`, marks
the MR read-only, and rejects a registration that asked for
`IB_ACCESS_LOCAL_WRITE`, `IB_ACCESS_REMOTE_WRITE` or
`IB_ACCESS_REMOTE_ATOMIC`; `cnuas_mr_write()` and `cnuas_mr_atomic()`
refuse a read-only MR as a second line of defence. An importer that
implements neither check is not constrained by the flag - that is
inherent to dma-buf, not something this exporter can fix.

On the RDMA side, `cnuas_ib.ko` also records `IB_ACCESS_*` per MR and
checks it: a posted receive needs `LOCAL_WRITE`, a peer's RDMA WRITE
needs `REMOTE_WRITE`, serving a peer's RDMA READ needs `REMOTE_READ`,
and an RC atomic needs `REMOTE_ATOMIC` specifically.

**Deregistration is safe against in-flight work.** `ib_dereg_mr()`
unpublishes the key and drops the consumer's reference, but posted
receive WQEs and in-flight READ/atomic slots hold their own references.
The backing - umem pin or dma-buf vmap - is released when the last of
them drains. Lookups take the reference with
`kref_get_unless_zero()` under `rcu_read_lock()`, and the struct is
RCU-freed, so a lookup racing an erase either wins cleanly or reports
the key as unknown.

## Userspace API

Header `cnuas_peermem.h`, library `libcnuaspeermem`. Every function
returns 0 or a negative errno and also sets `errno`, so either idiom
works. Nothing aborts and nothing logs.

```c
int  cnuas_peermem_query_caps(int gpu_fd, struct cnuas_peermem_caps *out);
int  cnuas_peermem_export(int gpu_fd, uint64_t dev_offset, uint64_t size,
                          uint32_t flags, cnuas_peermem_region **out);
int  cnuas_peermem_register(cnuas_peermem_region *r, struct ibv_pd *pd,
                            uint64_t iova, int access);
int  cnuas_peermem_unregister(cnuas_peermem_region *r);
void cnuas_peermem_close(cnuas_peermem_region *r);

int      cnuas_peermem_fd(const cnuas_peermem_region *r);
uint64_t cnuas_peermem_offset(const cnuas_peermem_region *r);
uint64_t cnuas_peermem_size(const cnuas_peermem_region *r);
uint32_t cnuas_peermem_lkey(const cnuas_peermem_region *r);
uint32_t cnuas_peermem_rkey(const cnuas_peermem_region *r);

int         cnuas_peermem_have_verbs(void);
int         cnuas_peermem_have_dmabuf_mr(void);
const char *cnuas_peermem_build_info(void);
```

Ownership is deliberately boring:

- The caller owns the `/dev/cnuasgpuN` descriptor and the `struct
  ibv_pd`. The library never closes or frees either, including on any
  error path. `peermem_api_smoke` proves this by handing the library a
  live pipe descriptor, letting every call fail, and checking the
  descriptor is still open.
- A region owns exactly what it created: the dma-buf descriptor from the
  export ioctl and the `struct ibv_mr` from its own register call.
- `cnuas_peermem_close()` releases those and nothing else. It is safe on
  `NULL`, safe after a failed registration, and safe after the GPU
  descriptor has already been closed.

### libibverbs availability

`libibverbs` is optional at build time and `ibv_reg_dmabuf_mr()` is
optional at run time; both are handled without inventing a private
verbs command.

- Build time: the Makefile compiles a probe against
  `<infiniband/verbs.h>`. Without it the library still builds, still
  exports dma-bufs, and `cnuas_peermem_have_verbs()` returns 0. The
  public header makes the same decision independently via
  `__has_include`, so a consumer that includes the header sees a
  matching view. Force it with `-DCNUAS_PEERMEM_NO_VERBS`.
- Run time: `ibv_reg_dmabuf_mr()` is resolved through
  `dlsym(RTLD_DEFAULT, ...)` rather than linked directly. It only exists
  from rdma-core v33, and the build host is not the run host in any
  deployment worth caring about. Late resolution turns an old runtime
  into a clean `-ENOTSUP` from `cnuas_peermem_register()` instead of a
  load-time undefined-symbol failure that takes the whole application
  down.
- Provider side: a provider without `reg_user_mr_dmabuf` makes the verb
  fail with `EOPNOTSUPP`, which surfaces as `-ENOTSUP`. The smoke tool
  treats that as a skip, not a failure.

## Commands

```sh
# Build the library, the static archive, and the smoke tool.
make -C src/cnuasgpu/peermem

# Host tests: no module, no device, no RDMA hardware.
make -C src/cnuasgpu/peermem check

# Device-gated tests (inside a guest with cnuasgpu.ko loaded).
# Each reports exit 77 - a skip - when its gate is absent.
make -C src/cnuasgpu/peermem check-device

# End-to-end by hand.
./cnuas-peermem-smoke -v                    # autodetect
./cnuas-peermem-smoke -d /dev/cnuasgpu0 -i cnuas_0 -s 65536

# Force the no-libibverbs configuration.
make -C src/cnuasgpu/peermem HAVE_VERBS=0 \
     CFLAGS='-O2 -g -Wall -Wextra -fPIC -std=gnu11 -DCNUAS_PEERMEM_NO_VERBS=1'

# Kernel modules against the pinned tree.
make -C src/cnuasgpu/driver KDIR=/path/to/prepared/linux
make -C src/cnuasnic/kernel KDIR=/path/to/prepared/linux
```

## Tests

| Test | Needs | Covers |
|---|---|---|
| `test/peermem_abi_smoke` | nothing | struct layout and offsets, ioctl numbers recomputed from first principles, flag and capability bit values, `cnuasgpu_export_check()` across alignment, overflow, bounds, reserved fields, unknown flags, and non-4K page sizes |
| `test/peermem_api_smoke` | nothing | NULL safety on every entry point, `*out` cleared on failure, errno convention, wrong-fd-type handling, and the ownership property that caller descriptors are never closed |
| `test/peermem_lifetime_smoke` | `/dev/cnuasgpuN` | export survives closing the GPU fd (verified by reading seeded bytes back through an `mmap` of the dma-buf), `FREE` returns `EBUSY` while exported, out-of-allocation ranges refused, independent sub-range exports, orphan reclaim on last close |
| `cnuas-peermem-smoke` | `/dev/cnuasgpuN` + CnuasNIC RDMA device | full path: allocate, seed, export, close the GPU fd, register with a PD, RC loopback send from the peer MR into a host MR, byte-compare the result, deregister |

Exit 77 is a skip throughout, matching the rest of the tree.
