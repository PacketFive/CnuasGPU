/*
 * cnuas-peermem - export CnuasGPU device memory as a dma-buf and register
 * it as an RDMA memory region.
 * SPDX-License-Identifier: Apache-2.0
 *
 * What this is
 * ------------
 * A CnuasGPU allocation lives in the device's PCI BAR1. This library
 * asks the driver to wrap a page-aligned subrange of such an
 * allocation in a dma-buf (CNUASGPU_IOC_EXPORT_DMABUF) and then hands
 * that file descriptor to ibv_reg_dmabuf_mr() so an RDMA provider can
 * name the same bytes with an lkey/rkey. The result is a
 * GPU-memory-to-fabric path with no host bounce buffer in the
 * application's data flow.
 *
 * What this is NOT
 * ----------------
 * This is dma-buf peer memory. It is not the legacy out-of-tree
 * nvidia-peermem / ib_register_peer_memory_client interface, and it
 * does not emulate it. The kernel side registers
 * ib_device_ops.reg_user_mr_dmabuf, so peer memory travels the
 * standard verbs surface (IB_USER_VERBS_CMD_REG_DMABUF_MR).
 *
 * It is also distinct from CnuasLink, which moves bytes GPU-to-GPU
 * over the Cnuas GPU interconnect without involving the RDMA stack at
 * all. Peer memory is about letting the *NIC* reach GPU memory.
 *
 * Ownership rules (deliberately boring)
 * ------------------------------------
 *   - The caller owns the /dev/cnuasgpuN descriptor and the
 *     struct ibv_pd. This library never closes or frees either.
 *   - A region owns exactly the resources it created: the dma-buf
 *     descriptor returned by the export ioctl, and the struct ibv_mr
 *     returned by its own register call.
 *   - cnuas_peermem_close() releases those and nothing else. It is
 *     safe on a NULL region and safe to call after a failed
 *     registration.
 *
 * Errors
 * ------
 * Every function returns 0 on success or a negative errno
 * (-EINVAL, -ENOTSUP, ...) and leaves errno set to the positive value.
 * No function aborts, and no function logs.
 */
#ifndef CNUAS_PEERMEM_H
#define CNUAS_PEERMEM_H

#include <stddef.h>
#include <stdint.h>

/*
 * libibverbs is optional at build time.
 *
 * Consumers on a host without rdma-core headers still get the export
 * and capability half of the API; the registration half compiles out
 * and cnuas_peermem_have_verbs() returns 0. Define
 * CNUAS_PEERMEM_NO_VERBS to force that configuration.
 */
#if !defined(CNUAS_PEERMEM_NO_VERBS) && !defined(CNUAS_PEERMEM_HAVE_VERBS)
#  if defined(__has_include)
#    if __has_include(<infiniband/verbs.h>)
#      define CNUAS_PEERMEM_HAVE_VERBS 1
#    endif
#  endif
#endif

#ifdef CNUAS_PEERMEM_HAVE_VERBS
#include <infiniband/verbs.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CNUAS_PEERMEM_VERSION_MAJOR 0
#define CNUAS_PEERMEM_VERSION_MINOR 1
#define CNUAS_PEERMEM_VERSION_PATCH 0

/* Export the window read-only: the importer may not write it. */
#define CNUAS_PEERMEM_F_RDONLY   (1u << 0)
/* Set FD_CLOEXEC on the dma-buf descriptor. Recommended. */
#define CNUAS_PEERMEM_F_CLOEXEC  (1u << 1)

/* Capability bits reported by cnuas_peermem_query_caps(). */
#define CNUAS_PEERMEM_CAP_DMABUF (1u << 0)
#define CNUAS_PEERMEM_CAP_LINK   (1u << 1)

struct cnuas_peermem_caps {
	uint32_t caps;		/* CNUAS_PEERMEM_CAP_*                */
	uint32_t reserved;
	uint64_t export_align;	/* required alignment for a subrange  */
	uint64_t export_max;	/* largest exportable range, bytes    */
};

/* Opaque; allocated by cnuas_peermem_export, freed by cnuas_peermem_close. */
typedef struct cnuas_peermem_region cnuas_peermem_region;

/*
 * Build-time and run-time capability of this library itself.
 *
 * have_verbs()      the library was compiled against <infiniband/verbs.h>.
 * have_dmabuf_mr()  ibv_reg_dmabuf_mr() is resolvable in this process.
 *                   Checked at run time, so an old libibverbs at run
 *                   time is reported honestly even if the build host
 *                   had a new one.
 * build_info()      one-line human-readable summary, never NULL.
 */
int cnuas_peermem_have_verbs(void);
int cnuas_peermem_have_dmabuf_mr(void);
const char *cnuas_peermem_build_info(void);

/*
 * Query what the device behind @gpu_fd supports.
 *
 * Returns 0 and fills @out, or -errno. -ENOTTY means the driver
 * predates the capability ioctl, which also means it predates peer
 * memory; @out is zeroed in that case so callers can treat "old
 * driver" and "no support" identically.
 */
int cnuas_peermem_query_caps(int gpu_fd, struct cnuas_peermem_caps *out);

/*
 * Export [dev_offset, dev_offset+size) of an existing CnuasGPU
 * allocation as a dma-buf.
 *
 * @gpu_fd     an open /dev/cnuasgpuN that owns the allocation. Not
 *             consumed: the region does not keep or close it, and the
 *             export outlives it.
 * @dev_offset BAR1 offset from CNUASGPU_IOC_ALLOC, page aligned.
 * @size       bytes, page aligned, non-zero.
 * @flags      CNUAS_PEERMEM_F_*.
 * @out        receives the new region on success.
 *
 * Returns 0 or -errno. Common failures: -EINVAL (misaligned,
 * zero-length, unknown flag), -ENOENT (the range is not covered by a
 * single allocation this fd owns), -ERANGE (past the end of device
 * memory), -ENOTTY (driver too old).
 */
int cnuas_peermem_export(int gpu_fd, uint64_t dev_offset, uint64_t size,
			 uint32_t flags, cnuas_peermem_region **out);

/* Accessors. All are safe on NULL and return -1 / 0 in that case. */
int cnuas_peermem_fd(const cnuas_peermem_region *r);
uint64_t cnuas_peermem_offset(const cnuas_peermem_region *r);
uint64_t cnuas_peermem_size(const cnuas_peermem_region *r);
uint32_t cnuas_peermem_flags(const cnuas_peermem_region *r);

/*
 * Release a region: deregister its MR if it has one, close the dma-buf
 * descriptor, free the handle. Never touches the caller's gpu_fd or
 * PD. Safe on NULL.
 */
void cnuas_peermem_close(cnuas_peermem_region *r);

#ifdef CNUAS_PEERMEM_HAVE_VERBS
/*
 * Register the region's dma-buf with @pd.
 *
 * @iova    the address the remote peer will name. Its page offset must
 *          match the region's, exactly as ibv_reg_dmabuf_mr() requires.
 *          Pass 0 for the common "iova == 0" convention.
 * @access  IBV_ACCESS_* bits.
 *
 * Returns 0 or -errno. -ENOTSUP means either this build has no verbs
 * support or the running libibverbs has no ibv_reg_dmabuf_mr; -EOPNOTSUPP
 * (surfaced as -ENOTSUP by libibverbs on most platforms) means the
 * provider does not implement reg_user_mr_dmabuf. -EBUSY means the
 * region is already registered.
 *
 * The PD is borrowed, not owned.
 */
int cnuas_peermem_register(cnuas_peermem_region *r, struct ibv_pd *pd,
			   uint64_t iova, int access);

/*
 * Deregister the MR this region created. Returns 0 (also when there is
 * nothing registered) or -errno. The region stays usable and can be
 * registered again.
 */
int cnuas_peermem_unregister(cnuas_peermem_region *r);

/* The registered MR, or NULL. Borrowed: do not ibv_dereg_mr() it. */
struct ibv_mr *cnuas_peermem_mr(const cnuas_peermem_region *r);

/* Convenience accessors; 0 when not registered. */
uint32_t cnuas_peermem_lkey(const cnuas_peermem_region *r);
uint32_t cnuas_peermem_rkey(const cnuas_peermem_region *r);
#endif /* CNUAS_PEERMEM_HAVE_VERBS */

#ifdef __cplusplus
}
#endif

#endif /* CNUAS_PEERMEM_H */
