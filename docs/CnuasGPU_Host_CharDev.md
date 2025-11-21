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

### 4.3 Sharing through dma-buf

`CNUASGPU_IOC_EXPORT_DMABUF`, the same request structure `cnuasgpu.ko`
uses, exports a page-aligned window of a pinned allocation as a dma-buf
descriptor. That descriptor can be sent over a unix socket or inherited
across `fork`, and imported by another process or by a kernel subsystem.

What is exported is host RAM. Unlike the exporter in `cnuasgpu.c`, which
publishes a window of a PCI BAR:

- an importer needs no `peer2peer` capability, and `map_dma_buf` builds a
  real page-backed scatter list through `dma_map_sgtable`;
- `vmap` hands back an ordinary kernel pointer rather than one tagged
  `is_iomem`, so importers may `memcpy` instead of `memcpy_toio`;
- `mmap` of the descriptor inserts the same pages the node maps, so a
  write through the exported descriptor and a device-to-host copy see the
  same bytes.

For that reason the `peer_rdma` sysfs attribute of a host node reads 0
and `CNUASGPU_IOC_CAPS` reports no capability bits at all. Both of the
bits that ioctl can report describe things a host node does not have: a
CnuasLink fabric, and a dma-buf export that is peer memory in the
peer-to-peer sense. The dma-buf capability of a host node is reported by
`CNUASGPU_HOST_IOC_CAPS` and by the `dmabuf` sysfs attribute.

Ownership and lifetime follow `cnuasgpu.ko` exactly:

- the exported descriptor is independent of the node descriptor it came
  from, so closing the node orphans the allocation rather than reclaiming
  it, and the export stays valid until its last reference goes away;
- `CNUASGPU_IOC_FREE` of an exported range is refused with `-EBUSY`,
  because an explicit free of memory somebody is reading is a consumer
  bug rather than an ordinary teardown;
- an export holds a reference on the module, so the module cannot be
  unloaded out from under an importer;
- `CNUASGPU_EXPORT_F_RDONLY` refuses a writable mapping and clears
  `VM_MAYWRITE`, so a later `mprotect` cannot re-acquire what was
  refused, and refuses `begin_cpu_access` in a writing direction, which
  is how a CPU-access importer learns the window is read-only.

Exporting an unpinned allocation is refused with `-EOPNOTSUPP`: an
exporter has to publish a page list that stays valid for as long as the
importer holds the descriptor, and only a pinned allocation has one.
Exporting a pinned allocation whose pages are still being populated on
another thread is refused with `-EAGAIN`, which is a transient condition
rather than a refusal of the request.

An unmatched `DMA_BUF_IOCTL_SYNC` end is refused with `-EINVAL`. The
dma-buf core passes that ioctl straight through with no pairing check of
its own, so an unmatched end is something any holder of the descriptor
can ask for, which makes it a caller error to report rather than a kernel
invariant to warn about.

### 4.4 Batched asynchronous queues

A submission is a vector of operations that the driver executes in order
on a per-descriptor work item. Order is a property of the queue rather
than a hint: operation N+1 starts only after operation N has finished.

One unbound workqueue serves the whole module. A `work_struct` is never
run concurrently with itself, so a single item draining its own FIFO
gives strict per-descriptor ordering without a workqueue per open file.

| Opcode | Operands | Meaning |
|---|---|---|
| `COPY_H2D` | `src` a user address, `dev_offset` an arena offset | copy into the arena |
| `COPY_D2H` | `src` a user address, `dev_offset` an arena offset | copy out of the arena |
| `COPY_D2D` | both arena offsets, ranges disjoint | copy within the arena |
| `FILL` | `src` a byte value | fill a range |
| `BARRIER` | none | completes after everything submitted before it |
| `NOP` | none | completes immediately |

Completion semantics are the point of the design.

- Every accepted operation produces exactly one completion carrying its
  sequence number, its opcode, the caller's cookie and a result of 0 or a
  negative errno. There is no path on which an operation is accepted and
  then dropped, and none on which an operation is reported complete
  before its work has run.
- Submission stops at the first entry it cannot take and reports how many
  it took in `accepted`. Nothing is queued behind a rejected operation,
  so the order the caller wrote is the order that runs. A submission with
  nothing valid in it fails rather than reporting zero accepted.
- Capacity is reserved at submission time, so `inflight` plus ready
  completions never exceeds `queue_depth` and the completion ring cannot
  overflow. A submission to a full queue reports `-EAGAIN`.
- A copy from a user address the kernel cannot read completes with
  `-EFAULT`, and the operation behind it still runs.
- There is no fallback to synchronous execution. With `async=N`,
  `CNUASGPU_HOST_IOC_SUBMIT` and `CNUASGPU_HOST_IOC_WAIT` return
  `-EOPNOTSUPP`, `poll` reports `EPOLLERR` rather than leaving a poller
  asleep for good, and the caller uses `CNUASGPU_IOC_MEMCPY`.

`BARRIER` is the synchronisation primitive: submit work, submit a
barrier, wait for the barrier's sequence number. Because the executor is
serial per descriptor, a barrier is an ordering point a caller can wait
on rather than a fence across independent queues, of which there are
none.

Reaping through `CNUASGPU_HOST_IOC_WAIT` waits for work already submitted
on the descriptor and never for work that has not been submitted yet, so
a request that nothing in flight can satisfy is answered now rather than
slept on.

| `timeout_ms` | Fewer than `min_count` ready | Result |
|---|---|---|
| 0 | always | `-EAGAIN` |
| above 0 | unreachable or deadline missed | `-ETIMEDOUT` |
| below 0 | unreachable from work in flight | `-EAGAIN` |
| below 0 | reachable | sleeps until satisfied |

Nothing is consumed on any of those, so no completion is lost by asking
too early, and a failed copy out of the completions leaves them queued
for a retry. A caller submitting from another thread submits before it
waits.

`poll` reports `EPOLLIN | EPOLLRDNORM` when a completion is ready, so a
caller with its own event loop can use the node descriptor directly.

#### 4.4.1 How a copy reaches user memory from a worker

A workqueue worker is a kernel thread and has no user mapping of its own,
so `copy_from_user` in one would have nothing to copy from. Submission
takes a reference on the submitting address space with `mmget`, and the
worker borrows it with `kthread_use_mm` for the duration of the copy.
That reference is what keeps the address space intact until the copy is
done, even if the process has since exited, and it is dropped when the
operation completes or is cancelled.

Only copies take it. `FILL`, `BARRIER` and `NOP` never touch user memory.

---

## 5. Security and lifetime

**Bounds and overflow.** Every offset and length is checked with
`check_add_overflow` against the arena before use, so a range that wraps
is rejected rather than laundered into a plausible in-range value. Page
alignment is a wrapping add on a 64-bit size, so a size near the top
would round to zero and yield an allocation that never advanced the bump
allocator; both allocation entry points refuse it with `-EOVERFLOW`,
because the size rules live in the one function they share rather than in
either of them. The
shared validators in `driver/cnuasgpu_host.h` are free of kernel
dependencies, so the host-side ABI test exercises the code the driver
runs rather than a re-implementation that can drift.

**Ownership.** Allocations belong to the descriptor that made them and
are reclaimed when it closes. A dma-buf export is refused for a range
this descriptor does not own, and for a range that crosses an allocation
boundary.

**Isolation.** The arena is one shared address space. Any descriptor open
on the node can copy from any offset, exactly as any descriptor open on
`/dev/cnuasgpuN` can copy from any part of BAR1. That is why the default
node mode is 0600. A host node is not a multi-tenant boundary and should
not be published to untrusted processes.

**Overlap.** An overlapping device-to-device copy is refused rather than
turned into a `memmove`. The PCI driver copies through MMIO, where an
overlapping copy is undefined, and a host node that accepted it would let
code pass here and corrupt data against the emulated device.

**Close with work in flight.** Closing a descriptor marks it draining,
which makes the worker fail the rest of its FIFO with `-ECANCELED`
instead of executing it, then waits with `cancel_work_sync`. Nothing is
freed until that returns, so a work item can never outlive the state it
points at, and the close returns in bounded time however much was queued.

**Module unload.** An open descriptor, a live mapping and a live dma-buf
export each hold a reference on the module, so `rmmod` cannot run while
any of them exists. Teardown warns if it ever finds one anyway, so a
future change that breaks the invariant is loud rather than silently
reclaiming memory somebody is using.

**Resource bounds.** Host memory is bounded by `devmem_mb` per node.
Pinned memory is bounded by `pinned_max_mb`. Queued work is bounded by
`queue_depth`, and a single submission by `batch_max`. A submission
allocates at most `batch_max` operation records.

---

## 6. Installing, loading and unloading

```sh
# Build both modules against a kernel tree
make -C driver KDIR=/lib/modules/$(uname -r)/build

# Load with the defaults: one node, 64 MiB arena, every feature on
sudo insmod driver/cnuasgpu_host.ko

# Or with an explicit configuration
sudo insmod driver/cnuasgpu_host.ko \
    devices=2 devmem_mb=256 pinned_max_mb=64 \
    queue_depth=128 batch_max=64 devnode_mode=0660

ls -l /dev/cnuasgpu_host*
cat /sys/class/cnuasgpu_host/cnuasgpu_host0/caps

sudo rmmod cnuasgpu_host
```

`rmmod` fails with `EBUSY` while any descriptor, mapping or export is
open. That is the intended behaviour, not a bug to work around.

### 6.1 Sysfs

Per node, under `/sys/class/cnuasgpu_host/cnuasgpu_hostN/`:

| Attribute | Meaning |
|---|---|
| `backend` | always `host_cdev` |
| `caps` | the capability mask, matching `CNUASGPU_HOST_IOC_CAPS` |
| `devmem_size` | arena bytes |
| `devmem_used` | live allocations, bytes |
| `devmem_reserved` | high-water mark of the bump allocator, bytes |
| `resident_bytes` | arena bytes actually committed to host pages |
| `pinned_bytes` | pinned bytes committed now |
| `pinned_max` | the configured ceiling, 0 when pinning is off |
| `zerocopy`, `pinned`, `dmabuf`, `async` | the feature toggles |
| `queue_depth`, `batch_max` | async limits, 0 when async is off |
| `exports` | live dma-buf exports |
| `opens` | open descriptors |
| `export_align` | required export alignment |
| `peer_rdma` | always 0, see section 4.3 |

---

## 7. Userspace

### 7.1 Choosing a backend

`CNUAS_DEVICE_BACKEND` takes `host`, `device` or `hostdev`. Unset, the
search order is `/dev/cnuasgpuN`, then `/dev/cnuasgpu_hostN`, then the
in-process arena.

The order is deliberate. A host node is never chosen in preference to an
emulated device, because a machine with both is a machine running a real
CnuasGPU function with the host module also loaded, and picking the
software one there would silently take a consumer off the device it asked
for. Each of the three explicit values refuses to fall back, so a caller
that requires one backend can reject a substitution.

### 7.2 CnuasDev

```c
#include <cnuas/cnuasdev.h>

cnuasdev_device_t *dev;
struct cnuasdev_caps caps;
uint64_t off;
int dmabuf_fd;

cnuasdev_open(0, &dev);
cnuasdev_query_caps(dev, &caps);

if (caps.caps & CNUASDEV_CAP_PINNED)
        cnuasdev_alloc_flags(dev, 1 << 20, CNUASDEV_ALLOC_F_PINNED, &off);
else
        cnuasdev_alloc(dev, 1 << 20, &off);

if (caps.caps & CNUASDEV_CAP_DMABUF)
        cnuasdev_export_dmabuf(dev, off, 1 << 20,
                               CNUASDEV_EXPORT_F_CLOEXEC, &dmabuf_fd);
```

Asynchronous submission, with the completions reaped by hand:

```c
struct cnuasdev_op ops[3] = {
        { .opcode = CNUASDEV_OP_FILL,     .dev_offset = off,
          .src = 0, .size = 4096, .user_data = 1 },
        { .opcode = CNUASDEV_OP_COPY_H2D, .dev_offset = off,
          .src = (uint64_t)(uintptr_t)buf, .size = len, .user_data = 2 },
        { .opcode = CNUASDEV_OP_BARRIER,  .user_data = 3 },
};
struct cnuasdev_completion done[3];
size_t accepted, n;

cnuasdev_async_submit(dev, ops, 3, &accepted, NULL);
cnuasdev_async_wait(dev, done, 3, accepted, 1000, &n);
```

Or with the completions discarded and only the first failure reported:

```c
cnuasdev_async_submit(dev, ops, 2, &accepted, NULL);
cnuasdev_synchronize(dev, 1000);
```

`cnuasdev_async_fd` returns a descriptor that becomes readable when a
completion is ready, for a caller running its own event loop.

The other two backends report the capability bits clear and refuse these
calls with `CNUASDEV_ERR_UNSUPPORTED`. Nothing is emulated in their
place: an in-process arena cannot hand another process a descriptor for
its own heap, and `cnuasgpu.ko`'s BAR is not page-backed host memory.

### 7.3 CnuasRT

`libcnuasrt` is unchanged and behaves the same on all three backends. It
opens a device, maps offset 0 for the full device memory size once, and
caches the base, which the host node supports directly.

The asynchronous surface stops at CnuasDev on purpose. A CnuasRT stream
API is a larger design question than a device backend, and adding one
here would fix its shape before the question has been asked. Anything
that wants batched submission today calls CnuasDev.

---

## 8. Testing

| Test | Gate | What it covers |
|---|---|---|
| `lib/test/cnuasgpu_host_abi_smoke` | none | struct layout, ioctl numbers, flag and opcode values, the agreement between the kernel flag space and CnuasDev's, and the shared validators |
| `lib/test/cnuasdev_hostdev_fake_smoke` | none | the library half against a fake driver injected through the syscall table: backend selection order, capability gating, partial acceptance, error mapping, synchronise |
| `lib/test/cnuasgpu_host_device_smoke` | a loaded module | everything only the real module can show, listed below |
| `scripts/run-hostdev-vm.sh` | qemu, busybox, cpio | runs the gated test once per feature configuration in a throwaway guest |

The first two run in the ordinary `make -C lib check`. The third reports
77, a skip, when no node is present, and runs from `make -C lib
check-device`.

What the gated test covers:

- the node exists with no PCI function, and sysfs and the ioctls agree;
- a mapping and a copy address the same pages, in both directions;
- mappings and copies past the end of the arena are refused, as are
  ranges that wrap;
- a pinned allocation is refused by the ceiling with `-EDQUOT` while an
  unpinned one over the arena still reports `-ENOMEM`, and the accounting
  moves with the allocation;
- a dma-buf export outlives the descriptor that made it, is refused for
  an unpinned allocation, blocks an explicit free, refuses a writable
  mapping when read-only, and carries a write from a second process back
  through the device;
- asynchronous operations run in submission order, report their own
  errors, make the descriptor readable, fill the queue to exactly the
  advertised depth and then refuse, and are cancelled rather than leaked
  when the descriptor closes with work queued;
- the calls a host node does not implement return `-EOPNOTSUPP` rather
  than `-ENOTTY`, so a caller can tell an absent feature from an old
  driver;
- three cases share one descriptor between threads, which is where the
  races a single-threaded test cannot reach live: allocation against
  concurrent free of the same offset, export of a range that is still
  being populated, and two threads submitting at once, whose completions
  must still be strictly ordered.

The threaded cases were written against the bugs they catch. With the
allocation reference count removed, the first reports
`BUG: KASAN: slab-use-after-free in cnuasgpu_host_do_alloc`; with the
readiness check removed, the second warns from the export path; with
sequence numbering split from queueing, the third observes completions
out of order. All three fail the guest run, so they have detection power
rather than only passing.

The guest harness runs that test under the default configuration, with
each of `async`, `zerocopy`, `pinned` and `dmabuf` turned off, with the
smallest configuration the parameters allow, and on the third of three
nodes. It then checks that seven invalid parameter combinations refuse to
load, that `rmmod` succeeds and removes the nodes, and that the kernel
log contains no `BUG`, `WARNING`, general protection fault or
use-after-free report.

Pointing `KERNEL` and `KDIR` at a tree built with `CONFIG_KASAN`,
`CONFIG_PROVE_LOCKING`, `CONFIG_DEBUG_ATOMIC_SLEEP`, `CONFIG_DEBUG_LIST`,
`CONFIG_DEBUG_SPINLOCK` and `CONFIG_DEBUG_MUTEXES` runs the same suite
with those checks active, which is how the threaded cases above earn
their value.

---

## 9. Performance

There is no benchmark here, and no claim that the character device is
faster than the in-process arena. It is not obvious that it would be, and
the shape of the two paths says why.

The in-process arena resolves an allocation to a pointer with no system
call at all, and `cnuasdev_mmap` hands back an interior pointer into
memory the caller already owns. The character device does the same work
across a system call boundary. For the operations a compute backend
performs on already-mapped memory, both end up as ordinary loads and
stores to host RAM at the same speed, because after `mmap` there is no
kernel involvement in either.

Where they differ:

| Operation | In-process arena | Host character device |
|---|---|---|
| `alloc` | a locked bump, tens of nanoseconds | one ioctl |
| `memcpy` | `memcpy` | one ioctl plus `copy_to_user` or `copy_from_user` |
| `mmap` | pointer arithmetic | one `mmap`, then faults as pages are touched |
| load and store through the mapping | host RAM | host RAM |
| asynchronous batch | not available | one ioctl per batch, then a worker |
| sharing with another process | not available | dma-buf |

A system call on a current x86-64 host costs on the order of hundreds of
nanoseconds, and more with mitigations enabled; a page fault costs more
than that. Those are the costs the character device adds. Whether they
matter depends entirely on how much work each call carries, which is why
the asynchronous interface batches: one ioctl carrying `batch_max`
operations amortises the boundary crossing that one ioctl per operation
would pay every time.

Anyone wanting numbers should measure, and the measurement has to be
described before it means anything:

1. State the machine, the kernel version, the mitigation settings and
   whether the arena was pre-faulted, since the first touch of each page
   is a fault and the second is not.
2. Separate the fixed cost from the throughput. Time `NOP` submissions to
   get the boundary crossing, and large `FILL` or `COPY_D2D` operations
   to get the copy rate, rather than reporting one number that mixes
   them.
3. Compare like with like. An in-process `memcpy` against an ioctl
   `memcpy` measures the system call. An in-process store through a
   pointer against a store through a mapping measures nothing, because
   they are the same instruction.
4. Report the batch size. A submission of one operation and a submission
   of 32 have the same fixed cost, so throughput per operation is a
   function of the batch and quoting it without one is meaningless.

The reason to use the character device is not speed. It is the three
things section 1 lists: an exercised ioctl path, sharing between
processes, and work that continues after the call returns.

---

## 10. Limits

- The arena is committed on demand and never released while the device
  exists. Freeing an allocation releases its address space accounting and
  its pinned commitment, not its pages. Host memory therefore grows to
  the high-water mark of what has been touched, bounded by `devmem_mb`.
- Offsets are never reused, so a long-running process that allocates and
  frees repeatedly will exhaust the arena even though little is live.
  That matches `cnuasgpu.ko`, deliberately: a better allocator here would
  let code work against a host node and then fail against the driver.
- There is no CnuasLink fabric. The three link ioctls return
  `-EOPNOTSUPP`.
- There is no MSI, no interrupt and no register file. `CNUASGPU_IOC_INFO`
  answers from driver state rather than from MMIO.
- A dma-buf export is host RAM, so it is not peer memory in the
  peer-to-peer sense and `cnuas-peermem`'s capability probe reports it as
  such.
- The asynchronous executor is serial per descriptor. Two descriptors
  proceed independently, one does not.
