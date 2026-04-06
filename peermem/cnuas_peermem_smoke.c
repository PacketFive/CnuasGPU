/*
 * cnuas-peermem-smoke - end-to-end peer memory exerciser.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Allocates CnuasGPU device memory, exports it as a dma-buf, registers
 * it with a CnuasNIC protection domain, and moves bytes through the
 * resulting MR with a loopback RC send/receive so the data is verified
 * rather than merely registered.
 *
 * Exit codes follow the tree's convention:
 *   0   everything under test ran and passed
 *   77  a gate is absent (no /dev/cnuasgpu0, no RDMA device, no
 *       ibv_reg_dmabuf_mr, provider without dma-buf MR support) --
 *       reported as a skip, not a failure
 *   1   something that should have worked did not
 *
 * Usage: cnuas-peermem-smoke [-d /dev/cnuasgpu0] [-i <ibdev>] [-s bytes] [-v]
 */
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "cnuas_peermem.h"
#include "../driver/cnuasgpu.h"

#define SKIP 77

static int verbose;

static void vlog(const char *fmt, ...)
{
	va_list ap;

	if (!verbose)
		return;
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
}

static void skip(const char *why)
{
	fprintf(stderr, "SKIP: %s\n", why);
	exit(SKIP);
}

static void fail(const char *what, int err)
{
	fprintf(stderr, "FAIL: %s: %s\n", what, strerror(err > 0 ? err : -err));
	exit(1);
}

#ifdef CNUAS_PEERMEM_HAVE_VERBS

/*
 * Bring up a minimal loopback RC pair on @ctx and move @len bytes from
 * the peer MR (as the send source) into a host MR (as the receive
 * sink). Returns 0 on success, -errno on a hard failure, SKIP on a
 * missing gate.
 */
struct lb {
	struct ibv_context *ctx;
	struct ibv_pd *pd;
	struct ibv_cq *scq;
	struct ibv_cq *rcq;
	struct ibv_qp *sqp;
	struct ibv_qp *rqp;
	uint8_t port;
	uint16_t lid;
	union ibv_gid gid;
	int gid_index;
	int is_roce;
};

static int lb_qp_to_rts(struct lb *lb, struct ibv_qp *qp, uint32_t peer_qpn)
{
	struct ibv_qp_attr attr;
	int flags;

	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_INIT;
	attr.pkey_index = 0;
	attr.port_num = lb->port;
	attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE |
			       IBV_ACCESS_REMOTE_READ |
			       IBV_ACCESS_REMOTE_WRITE;
	flags = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
		IBV_QP_ACCESS_FLAGS;
	if (ibv_modify_qp(qp, &attr, flags))
		return -errno;

	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_RTR;
	attr.path_mtu = IBV_MTU_1024;
	attr.dest_qp_num = peer_qpn;
	attr.rq_psn = 0;
	attr.max_dest_rd_atomic = 1;
	attr.min_rnr_timer = 12;
	attr.ah_attr.port_num = lb->port;
	attr.ah_attr.sl = 0;
	if (lb->is_roce) {
		attr.ah_attr.is_global = 1;
		attr.ah_attr.grh.dgid = lb->gid;
		attr.ah_attr.grh.sgid_index = lb->gid_index;
		attr.ah_attr.grh.hop_limit = 1;
	} else {
		attr.ah_attr.is_global = 0;
		attr.ah_attr.dlid = lb->lid;
	}
	flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
		IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
		IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
	if (ibv_modify_qp(qp, &attr, flags))
		return -errno;

	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_RTS;
	attr.timeout = 14;
	attr.retry_cnt = 7;
	attr.rnr_retry = 7;
	attr.sq_psn = 0;
	attr.max_rd_atomic = 1;
	flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
		IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
	if (ibv_modify_qp(qp, &attr, flags))
		return -errno;

	return 0;
}

static int lb_poll(struct ibv_cq *cq, struct ibv_wc *wc, int tries)
{
	int n;

	while (tries-- > 0) {
		n = ibv_poll_cq(cq, 1, wc);
		if (n < 0)
			return -EIO;
		if (n > 0)
			return 0;
		usleep(1000);
	}
	return -ETIMEDOUT;
}

#endif /* CNUAS_PEERMEM_HAVE_VERBS */

int main(int argc, char **argv)
{
	const char *devnode = "/dev/cnuasgpu0";
	const char *ibname = NULL;
	size_t len = 4096;
	struct cnuas_peermem_caps caps;
	struct cnuasgpu_alloc alloc;
	cnuas_peermem_region *region = NULL;
	int gpu_fd;
	int opt;

	(void)ibname;
	int rc;

	while ((opt = getopt(argc, argv, "d:i:s:vh")) != -1) {
		switch (opt) {
		case 'd': devnode = optarg; break;
		case 'i': ibname = optarg; break;
		case 's': len = (size_t)strtoull(optarg, NULL, 0); break;
		case 'v': verbose = 1; break;
		default:
			fprintf(stderr,
				"usage: %s [-d devnode] [-i ibdev] [-s bytes] [-v]\n",
				argv[0]);
			return 2;
		}
	}

	printf("%s\n", cnuas_peermem_build_info());

	gpu_fd = open(devnode, O_RDWR | O_CLOEXEC);
	if (gpu_fd < 0) {
		if (errno == ENOENT || errno == EACCES)
			skip("no CnuasGPU device node");
		fail("open device", errno);
	}

	rc = cnuas_peermem_query_caps(gpu_fd, &caps);
	if (rc == -ENOTTY) {
		close(gpu_fd);
		skip("driver has no capability ioctl (predates peer memory)");
	}
	if (rc) {
		close(gpu_fd);
		fail("query caps", rc);
	}
	printf("caps=0x%08x export_align=%llu export_max=%llu\n",
	       caps.caps, (unsigned long long)caps.export_align,
	       (unsigned long long)caps.export_max);
	if (!(caps.caps & CNUAS_PEERMEM_CAP_DMABUF)) {
		close(gpu_fd);
		skip("device reports no dma-buf peer memory");
	}

	if (caps.export_align && (len % caps.export_align))
		len += caps.export_align - (len % caps.export_align);

	memset(&alloc, 0, sizeof(alloc));
	alloc.size = len;
	if (ioctl(gpu_fd, CNUASGPU_IOC_ALLOC, &alloc) < 0) {
		int err = errno;

		close(gpu_fd);
		fail("CNUASGPU_IOC_ALLOC", err);
	}
	printf("allocated %zu bytes at dev_offset=%llu\n", len,
	       (unsigned long long)alloc.dev_offset);

	/* Seed the device memory with a recognisable pattern so the
	 * transfer below proves the peer MR really names these bytes. */
	{
		unsigned char *seed = malloc(len);
		struct cnuasgpu_memcpy cp;

		if (!seed) {
			close(gpu_fd);
			fail("malloc", ENOMEM);
		}
		for (size_t i = 0; i < len; i++)
			seed[i] = (unsigned char)(i * 7 + 13);

		memset(&cp, 0, sizeof(cp));
		cp.dev_offset = alloc.dev_offset;
		cp.user_ptr = (uint64_t)(uintptr_t)seed;
		cp.size = len;
		cp.direction = CNUASGPU_MEMCPY_H2D;
		if (ioctl(gpu_fd, CNUASGPU_IOC_MEMCPY, &cp) < 0) {
			int err = errno;

			free(seed);
			close(gpu_fd);
			fail("CNUASGPU_IOC_MEMCPY H2D", err);
		}
		free(seed);
	}

	rc = cnuas_peermem_export(gpu_fd, alloc.dev_offset, len,
				  CNUAS_PEERMEM_F_CLOEXEC, &region);
	if (rc) {
		close(gpu_fd);
		fail("cnuas_peermem_export", rc);
	}
	printf("exported dma-buf fd=%d size=%llu\n",
	       cnuas_peermem_fd(region),
	       (unsigned long long)cnuas_peermem_size(region));

	/*
	 * The export is independent of the GPU fd from here on. Close
	 * it deliberately: if the lifetime rules are wrong, everything
	 * after this point fails.
	 */
	close(gpu_fd);
	vlog("closed GPU fd; dma-buf must remain valid\n");

#ifndef CNUAS_PEERMEM_HAVE_VERBS
	cnuas_peermem_close(region);
	skip("built without libibverbs; export path verified only");
#else
	if (!cnuas_peermem_have_dmabuf_mr()) {
		cnuas_peermem_close(region);
		skip("libibverbs has no ibv_reg_dmabuf_mr");
	}

	{
		struct ibv_device **list;
		struct ibv_device *chosen = NULL;
		struct lb lb;
		struct ibv_qp_init_attr qia;
		struct ibv_port_attr pattr;
		unsigned char *host_buf;
		struct ibv_mr *host_mr;
		struct ibv_sge sge;
		struct ibv_send_wr swr, *sbad;
		struct ibv_recv_wr rwr, *rbad;
		struct ibv_wc wc;
		int n = 0, i;

		list = ibv_get_device_list(&n);
		if (!list || n == 0) {
			if (list)
				ibv_free_device_list(list);
			cnuas_peermem_close(region);
			skip("no RDMA devices");
		}
		for (i = 0; i < n; i++) {
			const char *nm = ibv_get_device_name(list[i]);

			if (ibname ? !strcmp(nm, ibname)
				   : !strncmp(nm, "cnuas", 5)) {
				chosen = list[i];
				break;
			}
		}
		if (!chosen) {
			ibv_free_device_list(list);
			cnuas_peermem_close(region);
			skip("no CnuasNIC RDMA device (use -i to name one)");
		}

		memset(&lb, 0, sizeof(lb));
		lb.ctx = ibv_open_device(chosen);
		ibv_free_device_list(list);
		if (!lb.ctx) {
			cnuas_peermem_close(region);
			fail("ibv_open_device", errno);
		}

		lb.port = 1;
		if (ibv_query_port(lb.ctx, lb.port, &pattr)) {
			cnuas_peermem_close(region);
			fail("ibv_query_port", errno);
		}
		lb.lid = pattr.lid;
		lb.is_roce = (pattr.link_layer == IBV_LINK_LAYER_ETHERNET);
		lb.gid_index = 0;
		if (lb.is_roce && ibv_query_gid(lb.ctx, lb.port, 0, &lb.gid)) {
			cnuas_peermem_close(region);
			fail("ibv_query_gid", errno);
		}

		lb.pd = ibv_alloc_pd(lb.ctx);
		if (!lb.pd) {
			cnuas_peermem_close(region);
			fail("ibv_alloc_pd", errno);
		}

		/* The registration under test. */
		rc = cnuas_peermem_register(region, lb.pd, 0,
					    IBV_ACCESS_LOCAL_WRITE |
					    IBV_ACCESS_REMOTE_READ |
					    IBV_ACCESS_REMOTE_WRITE);
		if (rc == -ENOTSUP || rc == -EOPNOTSUPP) {
			ibv_dealloc_pd(lb.pd);
			ibv_close_device(lb.ctx);
			cnuas_peermem_close(region);
			skip("provider does not implement reg_user_mr_dmabuf");
		}
		if (rc) {
			ibv_dealloc_pd(lb.pd);
			ibv_close_device(lb.ctx);
			cnuas_peermem_close(region);
			fail("cnuas_peermem_register", rc);
		}
		printf("registered peer MR lkey=0x%08x rkey=0x%08x\n",
		       cnuas_peermem_lkey(region),
		       cnuas_peermem_rkey(region));

		/* Host landing buffer for the receive side. */
		host_buf = calloc(1, len);
		if (!host_buf)
			fail("calloc", ENOMEM);
		host_mr = ibv_reg_mr(lb.pd, host_buf, len,
				     IBV_ACCESS_LOCAL_WRITE);
		if (!host_mr)
			fail("ibv_reg_mr(host)", errno);

		lb.scq = ibv_create_cq(lb.ctx, 16, NULL, NULL, 0);
		lb.rcq = ibv_create_cq(lb.ctx, 16, NULL, NULL, 0);
		if (!lb.scq || !lb.rcq)
			fail("ibv_create_cq", errno);

		memset(&qia, 0, sizeof(qia));
		qia.qp_type = IBV_QPT_RC;
		qia.send_cq = lb.scq;
		qia.recv_cq = lb.rcq;
		qia.cap.max_send_wr = 8;
		qia.cap.max_recv_wr = 8;
		qia.cap.max_send_sge = 1;
		qia.cap.max_recv_sge = 1;
		lb.sqp = ibv_create_qp(lb.pd, &qia);
		if (!lb.sqp)
			fail("ibv_create_qp(send)", errno);
		qia.send_cq = lb.rcq;
		qia.recv_cq = lb.rcq;
		lb.rqp = ibv_create_qp(lb.pd, &qia);
		if (!lb.rqp)
			fail("ibv_create_qp(recv)", errno);

		rc = lb_qp_to_rts(&lb, lb.sqp, lb.rqp->qp_num);
		if (!rc)
			rc = lb_qp_to_rts(&lb, lb.rqp, lb.sqp->qp_num);
		if (rc)
			fail("qp to RTS", rc);

		/* Post the receive into host memory. */
		memset(&sge, 0, sizeof(sge));
		sge.addr = (uint64_t)(uintptr_t)host_buf;
		sge.length = (uint32_t)len;
		sge.lkey = host_mr->lkey;
		memset(&rwr, 0, sizeof(rwr));
		rwr.wr_id = 1;
		rwr.sg_list = &sge;
		rwr.num_sge = 1;
		if (ibv_post_recv(lb.rqp, &rwr, &rbad))
			fail("ibv_post_recv", errno);

		/*
		 * Send *from the peer MR*: the SGE names GPU BAR memory
		 * by lkey. This is the assertion the whole exercise
		 * exists for.
		 */
		memset(&sge, 0, sizeof(sge));
		sge.addr = 0;			/* iova we registered  */
		sge.length = (uint32_t)len;
		sge.lkey = cnuas_peermem_lkey(region);
		memset(&swr, 0, sizeof(swr));
		swr.wr_id = 2;
		swr.opcode = IBV_WR_SEND;
		swr.send_flags = IBV_SEND_SIGNALED;
		swr.sg_list = &sge;
		swr.num_sge = 1;
		if (ibv_post_send(lb.sqp, &swr, &sbad))
			fail("ibv_post_send from peer MR", errno);

		rc = lb_poll(lb.scq, &wc, 5000);
		if (rc)
			fail("send completion", rc);
		if (wc.status != IBV_WC_SUCCESS) {
			fprintf(stderr, "FAIL: send wc status %s\n",
				ibv_wc_status_str(wc.status));
			return 1;
		}
		rc = lb_poll(lb.rcq, &wc, 5000);
		if (rc)
			fail("recv completion", rc);
		if (wc.status != IBV_WC_SUCCESS) {
			fprintf(stderr, "FAIL: recv wc status %s\n",
				ibv_wc_status_str(wc.status));
			return 1;
		}

		for (size_t k = 0; k < len; k++) {
			unsigned char want = (unsigned char)(k * 7 + 13);

			if (host_buf[k] != want) {
				fprintf(stderr,
					"FAIL: byte %zu is 0x%02x, want 0x%02x\n",
					k, host_buf[k], want);
				return 1;
			}
		}
		printf("verified %zu bytes moved out of GPU memory via peer MR\n",
		       len);

		/* Deregistration must be clean and must not disturb the
		 * caller's PD. */
		rc = cnuas_peermem_unregister(region);
		if (rc)
			fail("cnuas_peermem_unregister", rc);
		if (cnuas_peermem_mr(region) != NULL) {
			fprintf(stderr, "FAIL: MR still present after unregister\n");
			return 1;
		}

		ibv_destroy_qp(lb.sqp);
		ibv_destroy_qp(lb.rqp);
		ibv_destroy_cq(lb.scq);
		ibv_destroy_cq(lb.rcq);
		ibv_dereg_mr(host_mr);
		free(host_buf);
		ibv_dealloc_pd(lb.pd);
		ibv_close_device(lb.ctx);
	}

	cnuas_peermem_close(region);
	printf("PASS\n");
	return 0;
#endif
}
