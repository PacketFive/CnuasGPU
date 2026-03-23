/*
 * cnuas-peermem - implementation.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Two ioctls and one verb. The value here is not the syscalls, it is
 * the ownership discipline around them: which descriptor belongs to
 * whom, and what happens on each partial failure.
 */
#include "cnuas_peermem.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#ifdef CNUAS_PEERMEM_HAVE_VERBS
#include <dlfcn.h>
#endif

#include "../driver/cnuasgpu.h"

struct cnuas_peermem_region {
	int fd;			/* dma-buf; owned */
	uint64_t dev_offset;
	uint64_t size;
	uint32_t flags;
#ifdef CNUAS_PEERMEM_HAVE_VERBS
	struct ibv_mr *mr;	/* owned when non-NULL */
	struct ibv_pd *pd;	/* borrowed, for diagnostics only */
#endif
};

/* Return -errno while leaving errno set to the positive value, so a
 * caller can use either convention. */
static int cnuas_peermem_fail(int err)
{
	errno = err;
	return -err;
}

int cnuas_peermem_have_verbs(void)
{
#ifdef CNUAS_PEERMEM_HAVE_VERBS
	return 1;
#else
	return 0;
#endif
}

#ifdef CNUAS_PEERMEM_HAVE_VERBS
/*
 * ibv_reg_dmabuf_mr() is resolved through dlsym rather than linked
 * directly.
 *
 * The build host and the run host are not the same machine in any
 * deployment we care about, and the verb only exists from rdma-core
 * v33. Resolving late means an older runtime libibverbs degrades to a
 * clean -ENOTSUP instead of a load-time "undefined symbol" that takes
 * the whole application down. It also keeps us honest about the
 * alternative the task rules out: there is no private Cnuas verbs
 * command here, only the standard one or nothing.
 */
typedef struct ibv_mr *(*cnuas_reg_dmabuf_fn)(struct ibv_pd *pd,
					      uint64_t offset, size_t length,
					      uint64_t iova, int fd,
					      int access);

static cnuas_reg_dmabuf_fn cnuas_peermem_resolve_reg(void)
{
	static cnuas_reg_dmabuf_fn cached;
	static int resolved;

	if (!resolved) {
		cached = (cnuas_reg_dmabuf_fn)(uintptr_t)
			 dlsym(RTLD_DEFAULT, "ibv_reg_dmabuf_mr");
		resolved = 1;
	}
	return cached;
}
#endif

int cnuas_peermem_have_dmabuf_mr(void)
{
#ifdef CNUAS_PEERMEM_HAVE_VERBS
	return cnuas_peermem_resolve_reg() != NULL;
#else
	return 0;
#endif
}

const char *cnuas_peermem_build_info(void)
{
#ifdef CNUAS_PEERMEM_HAVE_VERBS
	return cnuas_peermem_have_dmabuf_mr() ?
	       "cnuas-peermem: dma-buf export + ibv_reg_dmabuf_mr" :
	       "cnuas-peermem: dma-buf export only (libibverbs lacks ibv_reg_dmabuf_mr)";
#else
	return "cnuas-peermem: dma-buf export only (built without libibverbs)";
#endif
}

int cnuas_peermem_query_caps(int gpu_fd, struct cnuas_peermem_caps *out)
{
	struct cnuasgpu_caps caps;

	if (!out)
		return cnuas_peermem_fail(EINVAL);
	if (gpu_fd < 0)
		return cnuas_peermem_fail(EBADF);

	memset(out, 0, sizeof(*out));
	memset(&caps, 0, sizeof(caps));
	caps.abi_version = CNUASGPU_CAPS_ABI_VERSION;

	if (ioctl(gpu_fd, CNUASGPU_IOC_CAPS, &caps) < 0) {
		/* A driver without the ioctl is a driver without peer
		 * memory. Report zeroed caps so the caller has one
		 * code path for "no". */
		return cnuas_peermem_fail(errno);
	}

	if (caps.caps & CNUASGPU_CAP_PEER_RDMA_DMABUF)
		out->caps |= CNUAS_PEERMEM_CAP_DMABUF;
	if (caps.caps & CNUASGPU_CAP_LINK)
		out->caps |= CNUAS_PEERMEM_CAP_LINK;
	out->export_align = caps.export_align;
	out->export_max = caps.export_max;
	return 0;
}

int cnuas_peermem_export(int gpu_fd, uint64_t dev_offset, uint64_t size,
			 uint32_t flags, cnuas_peermem_region **out)
{
	struct cnuasgpu_export_dmabuf req;
	cnuas_peermem_region *r;
	uint32_t kflags = 0;

	if (!out)
		return cnuas_peermem_fail(EINVAL);
	*out = NULL;
	if (gpu_fd < 0)
		return cnuas_peermem_fail(EBADF);
	if (flags & ~(uint32_t)(CNUAS_PEERMEM_F_RDONLY |
				CNUAS_PEERMEM_F_CLOEXEC))
		return cnuas_peermem_fail(EINVAL);

	if (flags & CNUAS_PEERMEM_F_RDONLY)
		kflags |= CNUASGPU_EXPORT_F_RDONLY;
	if (flags & CNUAS_PEERMEM_F_CLOEXEC)
		kflags |= CNUASGPU_EXPORT_F_CLOEXEC;

	memset(&req, 0, sizeof(req));
	req.abi_version = CNUASGPU_EXPORT_ABI_VERSION;
	req.flags = kflags;
	req.dev_offset = dev_offset;
	req.size = size;
	req.fd = -1;

	/* Reject locally what the driver would reject anyway, so a
	 * caller gets the same errno with or without a device. */
	{
		long page = sysconf(_SC_PAGESIZE);
		int rc;

		if (page <= 0)
			page = 4096;
		rc = cnuasgpu_export_check(&req, (uint64_t)page, UINT64_MAX);
		if (rc)
			return cnuas_peermem_fail(-rc);
	}

	r = calloc(1, sizeof(*r));
	if (!r)
		return cnuas_peermem_fail(ENOMEM);

	if (ioctl(gpu_fd, CNUASGPU_IOC_EXPORT_DMABUF, &req) < 0) {
		int err = errno;

		free(r);
		return cnuas_peermem_fail(err);
	}
	if (req.fd < 0) {
		/* Driver said success but handed back no descriptor. */
		free(r);
		return cnuas_peermem_fail(EPROTO);
	}

	r->fd = req.fd;
	r->dev_offset = dev_offset;
	r->size = size;
	r->flags = flags;
	*out = r;
	return 0;
}

int cnuas_peermem_fd(const cnuas_peermem_region *r)
{
	return r ? r->fd : -1;
}

uint64_t cnuas_peermem_offset(const cnuas_peermem_region *r)
{
	return r ? r->dev_offset : 0;
}

uint64_t cnuas_peermem_size(const cnuas_peermem_region *r)
{
	return r ? r->size : 0;
}

uint32_t cnuas_peermem_flags(const cnuas_peermem_region *r)
{
	return r ? r->flags : 0;
}

void cnuas_peermem_close(cnuas_peermem_region *r)
{
	if (!r)
		return;

#ifdef CNUAS_PEERMEM_HAVE_VERBS
	if (r->mr) {
		ibv_dereg_mr(r->mr);
		r->mr = NULL;
	}
	/* r->pd is the caller's. Forget it, do not free it. */
	r->pd = NULL;
#endif

	if (r->fd >= 0) {
		close(r->fd);
		r->fd = -1;
	}
	free(r);
}

#ifdef CNUAS_PEERMEM_HAVE_VERBS

int cnuas_peermem_register(cnuas_peermem_region *r, struct ibv_pd *pd,
			   uint64_t iova, int access)
{
	cnuas_reg_dmabuf_fn reg = cnuas_peermem_resolve_reg();
	struct ibv_mr *mr;
	long page;

	if (!r || !pd)
		return cnuas_peermem_fail(EINVAL);
	if (r->fd < 0)
		return cnuas_peermem_fail(EBADF);
	if (r->mr)
		return cnuas_peermem_fail(EBUSY);
	if (!reg)
		return cnuas_peermem_fail(ENOTSUP);

	/* The uverbs core requires offset and iova to agree on their
	 * page offset. We export page-aligned windows and pass offset
	 * 0 into the dma-buf, so the rule reduces to "iova must be
	 * page aligned" -- worth catching here rather than as an
	 * opaque EINVAL from the kernel. */
	page = sysconf(_SC_PAGESIZE);
	if (page <= 0)
		page = 4096;
	if (iova & (uint64_t)(page - 1))
		return cnuas_peermem_fail(EINVAL);

	if ((r->flags & CNUAS_PEERMEM_F_RDONLY) &&
	    (access & (IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
		       IBV_ACCESS_REMOTE_ATOMIC)))
		return cnuas_peermem_fail(EPERM);

	errno = 0;
	mr = reg(pd, /*offset=*/0, (size_t)r->size, iova, r->fd, access);
	if (!mr)
		return cnuas_peermem_fail(errno ? errno : ENOTSUP);

	r->mr = mr;
	r->pd = pd;
	return 0;
}

int cnuas_peermem_unregister(cnuas_peermem_region *r)
{
	int rc;

	if (!r)
		return cnuas_peermem_fail(EINVAL);
	if (!r->mr)
		return 0;

	rc = ibv_dereg_mr(r->mr);
	if (rc)
		return cnuas_peermem_fail(rc > 0 ? rc : -rc);

	r->mr = NULL;
	r->pd = NULL;
	return 0;
}

struct ibv_mr *cnuas_peermem_mr(const cnuas_peermem_region *r)
{
	return r ? r->mr : NULL;
}

uint32_t cnuas_peermem_lkey(const cnuas_peermem_region *r)
{
	return (r && r->mr) ? r->mr->lkey : 0;
}

uint32_t cnuas_peermem_rkey(const cnuas_peermem_region *r)
{
	return (r && r->mr) ? r->mr->rkey : 0;
}

#endif /* CNUAS_PEERMEM_HAVE_VERBS */
