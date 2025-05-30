/*
 * ggml-cnuas: a ggml backend that runs matrix multiplication on CnuasGPU.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH Cnuas-geographic-rider
 * Copyright (c) Packet Five Networks Limited.
 *
 * This exists so that an unmodified llama.cpp or Ollama binary can be
 * pointed at the Cnuas accelerator stack and made to produce tokens. It
 * is a bring-up and conformance vehicle, not a performance play: every
 * matrix multiply pays a full round trip through cnuasMalloc and
 * cnuasMemcpy, which is exactly the traffic a driver and a firmware
 * bring-up needs to see and exactly what you would not do if you cared
 * about throughput.
 *
 * Four decisions are worth recording, because each of them is a place
 * where the obvious alternative is wrong rather than merely slower.
 *
 * 1. The buffer type is the plain CPU buffer type. ggml would happily
 *    let a backend advertise its own, but CnuasGPU device memory is
 *    reached through cnuasDevicePtr_t offsets rather than host
 *    pointers, and ggml assumes a buffer it can also read and write
 *    from the CPU when the scheduler splits a graph. Borrowing the CPU
 *    buffer type keeps the tensors host-resident and confines the
 *    device round trip to the inside of graph_compute, which is the
 *    same arrangement ggml-blas uses and for the same reason.
 *
 * 2. supports_op is deliberately narrow. ggml_backend_sched assigns a
 *    node to this backend on the strength of supports_op alone, and
 *    graph_compute is then obliged to run it. Claiming an op that
 *    graph_compute cannot execute is not a fallback, it is an abort in
 *    the middle of a user's inference. Everything not listed here is
 *    left to the CPU backend.
 *
 * 3. src0 is passed to cnuasblasSgemm with CNUASBLAS_OP_T and is not
 *    copied or transposed. ggml's mul_mat wants C = B * A^T, and the
 *    layout ggml already has is exactly what OP_T describes. Earlier
 *    revisions materialised the transpose in a scratch plane because
 *    CnuasBLAS v0.1 accepted OP_N only; that gap has since been closed
 *    in the library, where it belongs, rather than worked around here.
 *
 * 4. The backend takes the CnuasGPU device once, at reg time, and holds
 *    it. cnuasInit is not reentrant across threads and ggml may create
 *    more than one backend instance; a single process-wide
 *    initialisation guarded by std::once_flag is the only arrangement
 *    that survives ollama's habit of loading and unloading models.
 */

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cstring>
#include <mutex>
#include <vector>
#include <cstdio>
#include <cstdlib>

extern "C" {
#include "cnuasrt.h"
#include "cnuasblas.h"
}

#define CNUAS_GGML_NAME "CnuasGPU"

/*
 * Below this size the round trip through device memory dominates so
 * completely that the CPU backend is the better answer, and ggml has no
 * way to express "I can do this but you should not ask". The default is
 * the same shape test ggml-blas applies, for the same reason.
 *
 * It is tunable because conformance and performance want opposite
 * things here. At the default of 32 the backend declines every n=1
 * multiply, which is every token of an autoregressive decode, so a
 * validation run exercises only a handful of shapes. Setting
 * CNUAS_GGML_MIN_BATCH=1 makes the backend claim essentially every
 * matrix multiply in the model, which is what a differential run
 * against test-backend-ops or a bring-up of a new device backend
 * actually wants, at the cost of being far slower than the CPU.
 */
static int64_t cnuas_min_batch(void)
{
	static int64_t v = -1;

	if (v < 0) {
		const char *s = getenv("CNUAS_GGML_MIN_BATCH");
		char *end = NULL;
		long parsed = s ? strtol(s, &end, 10) : 0;

		/*
		 * A non-numeric or non-positive value is ignored rather than
		 * taken as zero: silently claiming every op because someone
		 * exported an empty string would turn a typo into an
		 * inference that runs a hundred times slower.
		 */
		v = (s && end != s && *end == '\0' && parsed > 0) ? parsed : 32;
	}
	return v;
}

struct ggml_backend_cnuas_context {
	cnuasblasHandle_t blas = nullptr;
	std::vector<float> work;   /* dequantise and transpose scratch */
};

/* ---------------------------------------------------------------- */
/* one-time runtime bring-up                                        */
/* ---------------------------------------------------------------- */

static bool         cnuas_ready = false;
static std::once_flag cnuas_once;

static void cnuas_bring_up(void)
{
	cnuasError_t err = cnuasInit(0);

	if (err != cnuasSuccess) {
		GGML_LOG_INFO("%s: cnuasInit failed (%s), backend unavailable\n",
		              __func__, cnuasGetErrorString(err));
		return;
	}

	int count = 0;

	if (cnuasGetDeviceCount(&count) != cnuasSuccess || count < 1) {
		GGML_LOG_INFO("%s: no CnuasGPU device present\n", __func__);
		return;
	}
	if (cnuasSetDevice(0) != cnuasSuccess) {
		GGML_LOG_INFO("%s: cnuasSetDevice(0) failed\n", __func__);
		return;
	}
	cnuas_ready = true;
}

static bool cnuas_available(void)
{
	std::call_once(cnuas_once, cnuas_bring_up);
	return cnuas_ready;
}

/* ---------------------------------------------------------------- */
/* the one real kernel                                              */
/* ---------------------------------------------------------------- */

/*
 * A single m by n by k product on the device. Everything above this is
 * layout bookkeeping; this is the only function that touches the
 * accelerator.
 *
 * B is k by n column major. A is k by m column major, and is passed to
 * cnuasblasSgemm with OP_T, which is the shape ggml already has in
 * memory; see the note at the call site. C comes back m by n.
 */
static bool cnuas_sgemm_device(cnuasblasHandle_t h,
                               int m, int n, int k,
                               const float *A, const float *B, float *C)
{
	cnuasDevicePtr_t dA = 0, dB = 0, dC = 0;
	const size_t bytes_a = (size_t)m * k * sizeof(float);
	const size_t bytes_b = (size_t)k * n * sizeof(float);
	const size_t bytes_c = (size_t)m * n * sizeof(float);
	const float alpha = 1.0f, beta = 0.0f;
	bool ok = false;

	if (cnuasMalloc(&dA, bytes_a) != cnuasSuccess)
		goto out;
	if (cnuasMalloc(&dB, bytes_b) != cnuasSuccess)
		goto out;
	if (cnuasMalloc(&dC, bytes_c) != cnuasSuccess)
		goto out;

	if (cnuasMemcpy((void *)dA, A, bytes_a,
	                cnuasMemcpyHostToDevice) != cnuasSuccess)
		goto out;
	if (cnuasMemcpy((void *)dB, B, bytes_b,
	                cnuasMemcpyHostToDevice) != cnuasSuccess)
		goto out;

	if (cnuasblasSgemm(h, CNUASBLAS_OP_T, CNUASBLAS_OP_N,
	                   m, n, k, &alpha, dA, k, dB, k, &beta,
	                   dC, m) != CNUASBLAS_STATUS_SUCCESS)
		goto out;

	if (cnuasMemcpy(C, (const void *)dC, bytes_c,
	                cnuasMemcpyDeviceToHost) != cnuasSuccess)
		goto out;

	ok = true;
out:
	/*
	 * Freed in reverse order of allocation. The v0.1 device allocator
	 * is a bump allocator that can only release the most recent block,
	 * so any other order leaks for the lifetime of the process, which
	 * over a long ollama session is a slow death rather than a bug you
	 * would notice in a unit test.
	 */
	if (dC)
		cnuasFree(dC);
	if (dB)
		cnuasFree(dB);
	if (dA)
		cnuasFree(dA);
	return ok;
}

static void ggml_backend_cnuas_mul_mat(ggml_backend_cnuas_context *ctx,
                                       struct ggml_tensor *dst)
{
	const struct ggml_tensor *src0 = dst->src[0];
	const struct ggml_tensor *src1 = dst->src[1];

	GGML_TENSOR_BINARY_OP_LOCALS

	const enum ggml_type type = src0->type;

	GGML_ASSERT(ne0 == ne01);
	GGML_ASSERT(ne1 == ne11);
	GGML_ASSERT(nb00 == ggml_type_size(type));
	GGML_ASSERT(nb10 == ggml_type_size(src1->type));
	GGML_ASSERT(nb0 == sizeof(float));

	const int64_t r2 = ne12 / ne02;
	const int64_t r3 = ne13 / ne03;

	const int64_t K = ne00;         /* reduction extent          */
	const int64_t M = ne01;         /* rows of the result        */
	const int64_t N = ne1;          /* columns of the result     */
	const int64_t ne_plane = M * K;

	/*
	 * One scratch plane, used only to dequantise src0 to fp32; an f32
	 * src0 is passed straight through and this is never touched. There
	 * used to be a second plane holding an explicit transpose of it,
	 * which cnuasblasSgemm's OP_T support has made unnecessary.
	 */
	const size_t need = (size_t)ne_plane;

	if (ctx->work.size() < need)
		ctx->work.resize(need);

	float *plane = ctx->work.data();

	for (int64_t i13 = 0; i13 < ne13; i13++) {
		for (int64_t i12 = 0; i12 < ne12; i12++) {
			const int64_t i03 = i13 / r3;
			const int64_t i02 = i12 / r2;

			const float *x = (const float *)((const char *)src0->data +
			                                 i02 * nb02 + i03 * nb03);
			const float *y = (const float *)((const char *)src1->data +
			                                 i12 * nb12 + i13 * nb13);
			float *d = (float *)((char *)dst->data + i12 * nb2 + i13 * nb3);

			if (type != GGML_TYPE_F32) {
				const auto *tt = ggml_get_type_traits(type);
				const char *q = (const char *)src0->data +
				                i02 * nb02 + i03 * nb03;

				for (int64_t i01 = 0; i01 < M; i01++)
					tt->to_float(q + i01 * nb01,
					             plane + i01 * K, K);
				x = plane;
			}

			/*
			 * x is M rows of K contiguous floats, which read as a
			 * column major K by M matrix. That is precisely the
			 * operand CNUASBLAS_OP_T describes, so it goes to the
			 * device exactly as ggml laid it out: no transpose, no
			 * second scratch plane, and one less full pass over the
			 * weights per call.
			 *
			 * y needs no transpose either: N rows of K contiguous
			 * floats is already a column major K by N matrix, which
			 * is what the second operand must be.
			 */
			if (!cnuas_sgemm_device(ctx->blas, (int)M, (int)N, (int)K,
			                        x, y, d))
				GGML_ABORT("ggml-cnuas: device sgemm failed");
		}
	}
}

/* ---------------------------------------------------------------- */
/* backend interface                                                */
/* ---------------------------------------------------------------- */

static const char *ggml_backend_cnuas_get_name(ggml_backend_t backend)
{
	return CNUAS_GGML_NAME;

	GGML_UNUSED(backend);
}

static void ggml_backend_cnuas_free(ggml_backend_t backend)
{
	ggml_backend_cnuas_context *ctx =
		(ggml_backend_cnuas_context *)backend->context;

	if (ctx->blas)
		cnuasblasDestroy(ctx->blas);
	delete ctx;
	delete backend;
}

static enum ggml_status
ggml_backend_cnuas_graph_compute(ggml_backend_t backend,
                                 struct ggml_cgraph *cgraph)
{
	ggml_backend_cnuas_context *ctx =
		(ggml_backend_cnuas_context *)backend->context;

	for (int i = 0; i < cgraph->n_nodes; i++) {
		struct ggml_tensor *node = cgraph->nodes[i];

		if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)
			continue;

		switch (node->op) {
		case GGML_OP_MUL_MAT:
			ggml_backend_cnuas_mul_mat(ctx, node);
			break;

		case GGML_OP_NONE:
		case GGML_OP_RESHAPE:
		case GGML_OP_VIEW:
		case GGML_OP_PERMUTE:
		case GGML_OP_TRANSPOSE:
			break;

		default:
			/*
			 * Reaching here means supports_op and this switch have
			 * drifted apart. Aborting is correct: the alternative is
			 * to leave dst holding whatever was in it and let a user
			 * mistake it for a model that has lost its mind.
			 */
			GGML_ABORT("ggml-cnuas: unsupported op %s\n",
			           ggml_op_desc(node));
		}
	}

	return GGML_STATUS_SUCCESS;
}

static struct ggml_backend_i cnuas_backend_i = {
	/* .get_name                = */ ggml_backend_cnuas_get_name,
	/* .free                    = */ ggml_backend_cnuas_free,
	/* .set_tensor_async        = */ NULL,
	/* .get_tensor_async        = */ NULL,
	/* .set_tensor_2d_async     = */ NULL,
	/* .get_tensor_2d_async     = */ NULL,
	/* .cpy_tensor_async        = */ NULL,
	/* .synchronize             = */ NULL,
	/* .graph_plan_create       = */ NULL,
	/* .graph_plan_free         = */ NULL,
	/* .graph_plan_update       = */ NULL,
	/* .graph_plan_compute      = */ NULL,
	/* .graph_compute           = */ ggml_backend_cnuas_graph_compute,
	/* .event_record            = */ NULL,
	/* .event_wait              = */ NULL,
	/* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_cnuas_guid(void)
{
	static ggml_guid guid = { 0xc7, 0x1a, 0x53, 0x0b, 0x9e, 0x44, 0x21, 0x6d,
	                          0xa0, 0x35, 0x8c, 0x12, 0xf6, 0x7d, 0x49, 0xbe };
	return &guid;
}

static ggml_backend_reg_t ggml_backend_cnuas_reg(void);

ggml_backend_t ggml_backend_cnuas_init(void)
{
	if (!cnuas_available())
		return NULL;

	ggml_backend_cnuas_context *ctx = new ggml_backend_cnuas_context;

	if (cnuasblasCreate(&ctx->blas) != CNUASBLAS_STATUS_SUCCESS) {
		GGML_LOG_INFO("%s: cnuasblasCreate failed\n", __func__);
		delete ctx;
		return NULL;
	}

	ggml_backend_t backend = new ggml_backend {
		/* .guid    = */ ggml_backend_cnuas_guid(),
		/* .iface   = */ cnuas_backend_i,
		/* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cnuas_reg(), 0),
		/* .context = */ ctx,
	};

	return backend;
}

/* ---------------------------------------------------------------- */
/* device interface                                                 */
/* ---------------------------------------------------------------- */

static const char *ggml_backend_cnuas_device_get_name(ggml_backend_dev_t dev)
{
	return CNUAS_GGML_NAME;

	GGML_UNUSED(dev);
}

static const char *
ggml_backend_cnuas_device_get_description(ggml_backend_dev_t dev)
{
	return "Cnuas software accelerator (CnuasBLAS on CnuasRT)";

	GGML_UNUSED(dev);
}

static void ggml_backend_cnuas_device_get_memory(ggml_backend_dev_t dev,
                                                 size_t *free, size_t *total)
{
	/*
	 * Reported as zero rather than as the device arena. ggml uses this
	 * to decide how much of a model to offload, and offloading weights
	 * here would be a lie: the tensors live in host memory and only
	 * visit the device for the duration of a multiply.
	 */
	*free = 0;
	*total = 0;

	GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type
ggml_backend_cnuas_device_get_type(ggml_backend_dev_t dev)
{
	return GGML_BACKEND_DEVICE_TYPE_ACCEL;

	GGML_UNUSED(dev);
}

/*
 * ggml_backend_dev_caps gained an mmap_support field without a bump to
 * GGML_BACKEND_API_VERSION, which is still 2 on both sides of the
 * change. That means the load-time version check cannot distinguish
 * them, so a brace initialiser written against one header silently
 * fails to compile against the other, and worse, a shared object built
 * against the newer header would be accepted by an older loader.
 *
 * Value-initialising and then assigning by name compiles against both
 * and leaves any field this code does not know about zeroed, which is
 * the safe default for a capability flag. mmap_support is set through a
 * detection helper rather than left at false, because losing it
 * silently would cost memory on every model load for no reason.
 */
template <typename T>
static auto cnuas_set_mmap_support(T &caps, int) -> decltype(caps.mmap_support, void())
{
	caps.mmap_support = true;
}

template <typename T>
static void cnuas_set_mmap_support(T &, long)
{
}

static void ggml_backend_cnuas_device_get_props(ggml_backend_dev_t dev,
                                                struct ggml_backend_dev_props *props)
{
	props->name        = ggml_backend_cnuas_device_get_name(dev);
	props->description = ggml_backend_cnuas_device_get_description(dev);
	props->type        = ggml_backend_cnuas_device_get_type(dev);
	ggml_backend_cnuas_device_get_memory(dev, &props->memory_free,
	                                     &props->memory_total);

	props->caps = {};
	props->caps.async                = false;
	props->caps.host_buffer          = false;
	props->caps.buffer_from_host_ptr = true;
	props->caps.events               = false;
	cnuas_set_mmap_support(props->caps, 0);
}

static ggml_backend_t
ggml_backend_cnuas_device_init_backend(ggml_backend_dev_t dev,
                                       const char *params)
{
	return ggml_backend_cnuas_init();

	GGML_UNUSED(dev);
	GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t
ggml_backend_cnuas_device_get_buffer_type(ggml_backend_dev_t dev)
{
	return ggml_backend_cpu_buffer_type();

	GGML_UNUSED(dev);
}

static ggml_backend_buffer_t
ggml_backend_cnuas_device_buffer_from_host_ptr(ggml_backend_dev_t dev,
                                               void *ptr, size_t size,
                                               size_t max_tensor_size)
{
	return ggml_backend_cpu_buffer_from_ptr(ptr, size);

	GGML_UNUSED(dev);
	GGML_UNUSED(max_tensor_size);
}

static bool
ggml_backend_cnuas_device_supports_op(ggml_backend_dev_t dev,
                                      const struct ggml_tensor *op)
{
	switch (op->op) {
	case GGML_OP_NONE:
	case GGML_OP_RESHAPE:
	case GGML_OP_VIEW:
	case GGML_OP_PERMUTE:
	case GGML_OP_TRANSPOSE:
		return true;

	case GGML_OP_MUL_MAT: {
		const struct ggml_tensor *src0 = op->src[0];
		const struct ggml_tensor *src1 = op->src[1];

		const int64_t ne10 = src1->ne[0];
		const int64_t ne0  = op->ne[0];
		const int64_t ne1  = op->ne[1];

		/*
		 * ne02 and ne03 must divide ne12 and ne13 for the broadcast
		 * indexing in mul_mat to be meaningful. ggml guarantees this
		 * for graphs it builds, but supports_op is also reached from
		 * test-backend-ops with shapes nobody would write by hand.
		 */
		if (src0->ne[2] == 0 || src0->ne[3] == 0)
			return false;
		if (src1->ne[2] % src0->ne[2] != 0)
			return false;
		if (src1->ne[3] % src0->ne[3] != 0)
			return false;

		const int64_t min_batch = cnuas_min_batch();

		return ggml_is_contiguous(src0) &&
		       ggml_is_contiguous(src1) &&
		       src1->type == GGML_TYPE_F32 &&
		       op->type == GGML_TYPE_F32 &&
		       ne0 >= min_batch &&
		       ne1 >= min_batch &&
		       ne10 >= min_batch &&
		       (src0->type == GGML_TYPE_F32 ||
		        ggml_get_type_traits(src0->type)->to_float != NULL);
	}

	default:
		return false;
	}

	GGML_UNUSED(dev);
}

static bool
ggml_backend_cnuas_device_supports_buft(ggml_backend_dev_t dev,
                                        ggml_backend_buffer_type_t buft)
{
	return ggml_backend_buft_is_host(buft);

	GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_cnuas_device_i = {
	/* .get_name             = */ ggml_backend_cnuas_device_get_name,
	/* .get_description      = */ ggml_backend_cnuas_device_get_description,
	/* .get_memory           = */ ggml_backend_cnuas_device_get_memory,
	/* .get_type             = */ ggml_backend_cnuas_device_get_type,
	/* .get_props            = */ ggml_backend_cnuas_device_get_props,
	/* .init_backend         = */ ggml_backend_cnuas_device_init_backend,
	/* .get_buffer_type      = */ ggml_backend_cnuas_device_get_buffer_type,
	/* .get_host_buffer_type = */ NULL,
	/* .buffer_from_host_ptr = */ ggml_backend_cnuas_device_buffer_from_host_ptr,
	/* .supports_op          = */ ggml_backend_cnuas_device_supports_op,
	/* .supports_buft        = */ ggml_backend_cnuas_device_supports_buft,
	/* .offload_op           = */ NULL,
	/* .event_new            = */ NULL,
	/* .event_free           = */ NULL,
	/* .event_synchronize    = */ NULL,
};

/* ---------------------------------------------------------------- */
/* registration                                                     */
/* ---------------------------------------------------------------- */

static const char *ggml_backend_cnuas_reg_get_name(ggml_backend_reg_t reg)
{
	return CNUAS_GGML_NAME;

	GGML_UNUSED(reg);
}

static size_t ggml_backend_cnuas_reg_get_device_count(ggml_backend_reg_t reg)
{
	/*
	 * Zero when the runtime is not usable. A registration that
	 * advertises a device it cannot init would make ggml select this
	 * backend on a machine with no CnuasGPU and fail at load time
	 * instead of quietly falling back to the CPU.
	 */
	return cnuas_available() ? 1 : 0;

	GGML_UNUSED(reg);
}

static ggml_backend_dev_t
ggml_backend_cnuas_reg_get_device(ggml_backend_reg_t reg, size_t index)
{
	GGML_ASSERT(index == 0);

	static ggml_backend_device dev = {
		/* .iface   = */ ggml_backend_cnuas_device_i,
		/* .reg     = */ reg,
		/* .context = */ nullptr,
	};

	return &dev;

	GGML_UNUSED(index);
}

static const struct ggml_backend_reg_i ggml_backend_cnuas_reg_i = {
	/* .get_name         = */ ggml_backend_cnuas_reg_get_name,
	/* .get_device_count = */ ggml_backend_cnuas_reg_get_device_count,
	/* .get_device       = */ ggml_backend_cnuas_reg_get_device,
	/* .get_proc_address = */ NULL,
};

static ggml_backend_reg_t ggml_backend_cnuas_reg(void)
{
	static struct ggml_backend_reg reg = {
		/* .api_version = */ GGML_BACKEND_API_VERSION,
		/* .iface       = */ ggml_backend_cnuas_reg_i,
		/* .context     = */ NULL,
	};

	return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cnuas_reg)
