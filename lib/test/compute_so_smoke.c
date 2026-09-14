/*
 * Phase 6.1 Stage B: per-backend shared-object smoke test.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Stage B builds each compute backend a second time into a standalone
 * libcnuasrt-${name}.so exporting its vtable as `cnuas_compute_backend`.
 * Phase 6.1c will make the loader dlopen() those; until then nothing in
 * the tree opens them, so without this test the artefacts could be built,
 * installed and shipped broken without anyone noticing.
 *
 * So this opens each one the way the 6.1c loader will and checks that:
 *
 *   - dlopen() succeeds and `cnuas_compute_backend` resolves.
 *   - The ABI version matches the header the caller was built against,
 *     which is the check that stops a stale .so from being trusted.
 *   - Identity, priority and advertised capabilities are self-consistent:
 *     a backend claiming a capability must supply the entry points for it.
 *   - probe() gates correctly, and for a backend that probes true the
 *     primitives produce the same answers as a double-precision reference
 *     when called *through the dlopen()'d vtable* rather than the
 *     statically linked copy.
 *
 * A backend whose probe() returns false on this CPU is loaded and
 * inspected but not executed: AVX-512 code on a host without AVX-512
 * would fault, and refusing to run it is the behaviour under test.
 *
 * No /dev/cnuasgpu* and no QEMU required; runs anywhere.
 */
#define _POSIX_C_SOURCE 200809L

#include "../compute/common/cnuas_compute_ops.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        g_fail = 1; \
    } \
} while (0)

static float frand(void)
{
	return ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
}

static int approx_eq(float a, float b, float rel, float abs_eps)
{
	float diff = fabsf(a - b);
	float m = fmaxf(fabsf(a), fabsf(b));
	return diff <= abs_eps || diff <= rel * m;
}

/* Every backend that advertises a capability must supply the calls that
 * implement it. A NULL here is what would turn a dispatch into a crash. */
static void check_caps_consistent(const struct cnuas_compute_ops *b)
{
	if (b->caps & CNUAS_CCAP_VEC_F32) {
		CHECK(b->vector_add_f32, "VEC_F32 advertised without vector_add_f32");
		CHECK(b->vector_scale_f32, "VEC_F32 advertised without vector_scale_f32");
	}
	if (b->caps & CNUAS_CCAP_REDUCE)
		CHECK(b->vector_dot_f32, "REDUCE advertised without vector_dot_f32");
	if (b->caps & CNUAS_CCAP_GEMM_F32)
		CHECK(b->sgemm, "GEMM_F32 advertised without sgemm");
	if (b->caps & CNUAS_CCAP_CNUASIR_EXEC)
		CHECK(b->execute_cnuasir, "CNUASIR_EXEC advertised without execute_cnuasir");
}

static void check_numerics(const struct cnuas_compute_ops *b)
{
	const size_t N = 1031;
	const int M = 37, K = 41, NN = 29;
	float *x = malloc(N * sizeof(float));
	float *y = malloc(N * sizeof(float));
	float *z = malloc(N * sizeof(float));
	float *A = malloc((size_t)M * K * sizeof(float));
	float *B = malloc((size_t)K * NN * sizeof(float));
	float *C = malloc((size_t)M * NN * sizeof(float));

	if (!x || !y || !z || !A || !B || !C) {
		CHECK(0, "allocation failed");
		goto out;
	}

	srand(1234);
	for (size_t i = 0; i < N; i++) { x[i] = frand(); y[i] = frand(); }
	for (int i = 0; i < M * K; i++) A[i] = frand();
	for (int i = 0; i < K * NN; i++) B[i] = frand();
	for (int i = 0; i < M * NN; i++) C[i] = 0.0f;

	CHECK(b->vector_add_f32(z, x, y, N) == cnuasSuccess, "vector_add_f32 failed");
	for (size_t i = 0; i < N; i++)
		if (!approx_eq(z[i], x[i] + y[i], 1e-5f, 1e-6f)) {
			CHECK(0, "vector_add_f32 wrong result");
			break;
		}

	CHECK(b->vector_scale_f32(z, x, 2.5f, N) == cnuasSuccess, "vector_scale_f32 failed");
	for (size_t i = 0; i < N; i++)
		if (!approx_eq(z[i], x[i] * 2.5f, 1e-5f, 1e-6f)) {
			CHECK(0, "vector_scale_f32 wrong result");
			break;
		}

	float dot = 0.0f;
	CHECK(b->vector_dot_f32(x, y, N, &dot) == cnuasSuccess, "vector_dot_f32 failed");
	double ref_dot = 0.0;
	for (size_t i = 0; i < N; i++)
		ref_dot += (double)x[i] * (double)y[i];
	CHECK(approx_eq(dot, (float)ref_dot, 1e-4f, 1e-5f), "vector_dot_f32 wrong result");

	CHECK(b->sgemm(M, NN, K, 1.0f, A, K, B, NN, 0.0f, C, NN) == cnuasSuccess,
	      "sgemm failed");
	for (int i = 0; i < M; i++) {
		for (int j = 0; j < NN; j++) {
			double acc = 0.0;
			for (int k = 0; k < K; k++)
				acc += (double)A[i * K + k] * (double)B[k * NN + j];
			if (!approx_eq(C[i * NN + j], (float)acc, 1e-4f, 1e-5f)) {
				CHECK(0, "sgemm wrong result");
				goto out;
			}
		}
	}

out:
	free(x); free(y); free(z); free(A); free(B); free(C);
}

static void check_one(const char *dir, const char *name)
{
	char path[512];
	snprintf(path, sizeof(path), "%s/libcnuasrt-%s.so", dir, name);

	printf("  %-34s ", path);
	fflush(stdout);

	void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (!h) {
		printf("dlopen failed: %s\n", dlerror());
		g_fail = 1;
		return;
	}

	dlerror();
	struct cnuas_compute_ops *b = dlsym(h, "cnuas_compute_backend");
	const char *err = dlerror();
	if (err || !b) {
		printf("cnuas_compute_backend not found: %s\n", err ? err : "(null)");
		g_fail = 1;
		dlclose(h);
		return;
	}

	CHECK(b->abi_major == CNUAS_COMPUTE_ABI_MAJOR, "ABI major mismatch");
	CHECK(b->abi_minor >= CNUAS_COMPUTE_ABI_MINOR, "ABI minor too old");
	CHECK(b->name && *b->name, "backend has no name");
	CHECK(b->version && *b->version, "backend has no version");
	CHECK(b->priority > 0, "backend priority must be positive");
	check_caps_consistent(b);

	int usable = (b->probe == NULL) || b->probe();

	printf("%-12s v%-6s prio %-3d caps 0x%llx  %s\n",
	       b->name, b->version, b->priority,
	       (unsigned long long)b->caps,
	       usable ? "usable" : "not usable on this CPU");

	if (usable) {
		if (b->init)
			CHECK(b->init() == cnuasSuccess, "init failed");
		check_numerics(b);
		if (b->shutdown)
			b->shutdown();
	}

	/*
	 * Deliberately not dlclose()d.
	 *
	 * The SIMD backends parallelise with OpenMP, and libgomp keeps its
	 * worker threads parked in a pool after a parallel region ends,
	 * with return addresses pointing into the backend's text. Unmapping
	 * that text while the pool is alive makes the next parallel region
	 * fault inside libgomp, some distance from the dlclose() that
	 * caused it.
	 *
	 * This is a constraint on the Phase 6.1c loader, not a quirk of the
	 * test: a backend is selected once per process, so there is no need
	 * to ever unload one, and the loader must not.
	 */
	(void)h;
}

int main(int argc, char **argv)
{
	/* Backends live beside the archive in the build tree; an installed
	 * tree puts them in ${libdir}/cnuas, which is the 6.1c search path.
	 * Allow an override so this can be pointed at either. */
	const char *dir = (argc > 1) ? argv[1] : getenv("CNUAS_BACKEND_DIR");
	char derived[4096];

	/* Derive the default from argv[0] rather than the caller's cwd.  A
	 * literal "../compute" only resolves when the test happens to be run
	 * from lib/test, which silently turns "backend missing" into a test
	 * failure for anyone running it from the repo root.  The loader
	 * itself has the same requirement and solves it with dladdr(). */
	if (!dir) {
		const char *slash = argv[0] ? strrchr(argv[0], '/') : NULL;
		if (slash) {
			int n = snprintf(derived, sizeof(derived),
					 "%.*s/../compute",
					 (int)(slash - argv[0]), argv[0]);
			if (n > 0 && (size_t)n < sizeof(derived))
				dir = derived;
		}
	}
	if (!dir)
		dir = "../compute";

	printf("compute backend shared objects in %s\n\n", dir);

	check_one(dir, "scalar");
#if defined(__x86_64__)
	check_one(dir, "avx2");
	check_one(dir, "avx512");
#endif
	/*
	 * The interpreter reports itself unusable unless it was asked for
	 * by name, so ordinarily only its vtable is checked here. Running
	 * this test with CNUAS_COMPUTE_BACKEND=cnuasir puts its kernels
	 * through the same numerical comparison as every other backend,
	 * which is the point of implementing them in CnuasIR rather than
	 * in C.
	 */
	check_one(dir, "cnuasir");

	printf("\n%s\n", g_fail ? "FAILED" : "OK");
	return g_fail ? 1 : 0;
}
