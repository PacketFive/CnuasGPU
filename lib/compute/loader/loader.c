/*
 * Cnuas compute-backend loader / dispatcher.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 *
 * Phase 6.1c: backends are separate shared objects, opened at runtime.
 *
 * libcnuasrt.so carries no SIMD of its own. Each backend lives in its own
 * libcnuasrt-${name}.so, built with only the ISA flags it needs, and this
 * loader opens the ones that exist, asks each whether it can run on this
 * CPU, and keeps the best answer. That is what lets one binary ship
 * AVX-512 without faulting on a machine that has never heard of it, and
 * what lets a new backend (FPGA, CnuasIR, SVE) be dropped into a directory
 * without relinking anything.
 *
 * The cnuas_compute_get() / cnuas_compute_reset() / cnuas_compute_active_name()
 * surface is unchanged from Phase 6.1.
 *
 * Search path, first directory that yields any backend wins:
 *
 *   1. $CNUAS_BACKEND_DIR                  explicit override
 *   2. <dir of this library>/             backends installed flat beside it
 *   3. <dir of this library>/cnuas/
 *   4. <dir of this library>/../compute/  the build tree, un-installed
 *   5. /usr/local/lib/cnuas/
 *   6. /usr/lib/cnuas/
 *
 * Directories are not merged. If a build tree and an installed copy are
 * both present, merging them would silently pair a backend from one with a
 * loader from the other, which is the kind of skew that produces a bug
 * report nobody can reproduce.
 *
 * Because this loader may itself be linked into a caller that also linked
 * libcnuas_compute.a, the built-in backends are picked up through weak
 * references and used only when no shared object could be found at all.
 * That keeps compute_backend_smoke - which deliberately links the archive -
 * working, and gives an installed system a last resort if its backend
 * directory has gone missing.
 *
 * Selection rules (matches CnuasGPU_Compute_Backends.md 4.2):
 *
 *   1. If CNUAS_COMPUTE_BACKEND is set, try that exact name. If found and
 *      its probe() returns nonzero (or is NULL), use it. Otherwise warn
 *      and fall through to auto-selection.
 *   2. Otherwise use the highest-priority backend whose probe() passes.
 *   3. "scalar" always probes true and has the lowest priority, so it is
 *      the universal fallback.
 *
 * Backends are never dlclose()d, on purpose. See section 4.5 of the design
 * document: the SIMD backends parallelise with OpenMP, and libgomp parks
 * worker threads whose return addresses point into the backend's text.
 * Unmapping it makes the next parallel region fault inside libgomp, a long
 * way from the call that caused it. Selection happens once per process, so
 * there is nothing to gain by unloading.
 *
 * Diagnostics:
 *   - CNUAS_COMPUTE_VERBOSE=1   log discovery and the selection decision.
 *   - CNUAS_COMPUTE_LIST=1      list what was found, with paths, and exit.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* dladdr */
#endif

#include "../common/cnuas_compute_ops.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Built-in backends, if the caller linked the static archive. Weak: when
 * only the loader is linked (the normal libcnuasrt.so case) these resolve
 * to NULL and the loader is purely dlopen-driven.
 */
extern struct cnuas_compute_ops cnuas_backend_scalar __attribute__((weak));
extern struct cnuas_compute_ops cnuas_backend_cnuasir __attribute__((weak));
#if defined(__x86_64__)
extern struct cnuas_compute_ops cnuas_backend_x86_avx2 __attribute__((weak));
extern struct cnuas_compute_ops cnuas_backend_x86_avx512 __attribute__((weak));
#endif

/*
 * Short names, matching the libcnuasrt-${name}.so artefacts. Only the names
 * plausible for this architecture are tried; opening a Neon backend on x86
 * would fail anyway, but not trying keeps the verbose log readable.
 */
static const char *const g_candidates[] = {
#if defined(__x86_64__)
	"avx512", "avx2",
#elif defined(__aarch64__)
	"sve", "neon",
#elif defined(__riscv)
	"rvv",
#endif
	"scalar",
	/*
	 * Last, and never selected on merit: the interpreter's probe()
	 * returns false unless it was asked for by name. It is listed so
	 * that CNUAS_COMPUTE_BACKEND=cnuasir and CNUAS_COMPUTE_LIST can
	 * find it, not so that it can win.
	 */
	"cnuasir",
	NULL
};

#define MAX_BACKENDS 16

struct entry {
	const struct cnuas_compute_ops *ops;
	char                           origin[PATH_MAX];
};

static struct entry     g_registry[MAX_BACKENDS];
static size_t           g_count;
static pthread_once_t   g_once = PTHREAD_ONCE_INIT;
static const struct cnuas_compute_ops *g_active;

static int env_truthy(const char *v)
{
	return v && *v && strcmp(v, "0") != 0 &&
	       strcasecmp(v, "false") != 0 &&
	       strcasecmp(v, "no") != 0;
}

static int verbose(void)
{
	return env_truthy(getenv("CNUAS_COMPUTE_VERBOSE"));
}

/* A backend from a different ABI major may have reordered the vtable, so
 * calling through it would be undefined rather than merely unsupported. */
static int abi_ok(const struct cnuas_compute_ops *b)
{
	return b && b->abi_major == CNUAS_COMPUTE_ABI_MAJOR && b->name;
}

static int can_use(const struct cnuas_compute_ops *b)
{
	if (!abi_ok(b))
		return 0;
	if (b->probe && !b->probe())
		return 0;
	return 1;
}

static void add(const struct cnuas_compute_ops *ops, const char *origin)
{
	if (!abi_ok(ops) || g_count >= MAX_BACKENDS)
		return;
	for (size_t i = 0; i < g_count; i++)
		if (strcmp(g_registry[i].ops->name, ops->name) == 0)
			return;   /* first one found wins */
	g_registry[g_count].ops = ops;
	snprintf(g_registry[g_count].origin,
	         sizeof(g_registry[g_count].origin), "%s", origin);
	g_count++;
}

/*
 * Directory holding the object this code was linked into: libcnuasrt.so
 * normally, or the executable when the archive was linked statically.
 * Resolved at runtime rather than baked in, because the build tree and an
 * installed tree put the backends in different places relative to it, and
 * dlopen() does not expand $ORIGIN the way an rpath does.
 */
static int self_dir(char *out, size_t len)
{
	Dl_info info;
	if (!dladdr((void *)(uintptr_t)&self_dir, &info) || !info.dli_fname)
		return 0;

	char buf[PATH_MAX];
	if (strlen(info.dli_fname) >= sizeof(buf))
		return 0;
	strcpy(buf, info.dli_fname);

	char *slash = strrchr(buf, '/');
	if (!slash)
		return 0;   /* a bare name means no directory to search from */
	*slash = '\0';

	size_t n = strlen(buf);
	if (n >= len)
		return 0;
	memcpy(out, buf, n + 1);
	return 1;
}

/* Returns the number of backends found in this directory. */
static size_t scan_dir(const char *dir)
{
	size_t found = 0;

	for (size_t i = 0; g_candidates[i]; i++) {
		/* Oversized so the compiler can see the concatenation fits;
		 * the length is still checked, because a caller-supplied
		 * CNUAS_BACKEND_DIR can be any length at all. */
		char path[PATH_MAX + 64];
		if ((size_t)snprintf(path, sizeof(path), "%s/libcnuasrt-%s.so",
		                     dir, g_candidates[i]) >= PATH_MAX)
			continue;

		void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
		if (!h) {
			if (verbose())
				fprintf(stderr, "cnuasrt: %s: %s\n",
				        path, dlerror());
			continue;
		}

		dlerror();
		struct cnuas_compute_ops *ops = dlsym(h, "cnuas_compute_backend");
		const char *err = dlerror();
		if (err || !ops) {
			fprintf(stderr,
			    "cnuasrt: %s has no cnuas_compute_backend symbol; "
			    "ignoring.\n", path);
			continue;   /* deliberately not dlclose()d; see above */
		}
		if (!abi_ok(ops)) {
			fprintf(stderr,
			    "cnuasrt: %s has ABI %u.%u, expected %u.x; "
			    "ignoring.\n", path, ops->abi_major,
			    ops->abi_minor, CNUAS_COMPUTE_ABI_MAJOR);
			continue;
		}

		add(ops, path);
		found++;
		if (verbose())
			fprintf(stderr, "cnuasrt: loaded %s from %s\n",
			        ops->name, path);
	}
	return found;
}

static void discover(void)
{
	/* Deliberately shorter than PATH_MAX: the suffixes appended below
	 * have to fit too, and a directory that long is a broken install
	 * rather than a case worth handling. */
	char self[PATH_MAX - 32];
	int have_self = self_dir(self, sizeof(self));

	char dirs[6][PATH_MAX];
	size_t n = 0;

	const char *override = getenv("CNUAS_BACKEND_DIR");
	if (override && *override)
		snprintf(dirs[n++], PATH_MAX, "%s", override);
	if (have_self) {
		snprintf(dirs[n++], PATH_MAX, "%s", self);
		snprintf(dirs[n++], PATH_MAX, "%s/cnuas", self);
		snprintf(dirs[n++], PATH_MAX, "%s/../compute", self);
	}
	snprintf(dirs[n++], PATH_MAX, "%s", "/usr/local/lib/cnuas");
	snprintf(dirs[n++], PATH_MAX, "%s", "/usr/lib/cnuas");

	for (size_t i = 0; i < n; i++) {
		if (verbose())
			fprintf(stderr, "cnuasrt: searching %s\n", dirs[i]);
		if (scan_dir(dirs[i]) > 0)
			return;
	}

	/* Nothing on disk. Fall back to whatever was linked in, if anything. */
	if (verbose())
		fprintf(stderr,
		    "cnuasrt: no backend shared objects found; "
		    "using built-ins if present.\n");
#if defined(__x86_64__)
	if (&cnuas_backend_x86_avx512)
		add(&cnuas_backend_x86_avx512, "(built-in)");
	if (&cnuas_backend_x86_avx2)
		add(&cnuas_backend_x86_avx2, "(built-in)");
#endif
	if (&cnuas_backend_scalar)
		add(&cnuas_backend_scalar, "(built-in)");
	if (&cnuas_backend_cnuasir)
		add(&cnuas_backend_cnuasir, "(built-in)");
}

static const struct cnuas_compute_ops *find_by_name(const char *name)
{
	for (size_t i = 0; i < g_count; i++)
		if (strcmp(g_registry[i].ops->name, name) == 0)
			return g_registry[i].ops;

	/*
	 * The artefacts are named by ISA ("avx2") while the backends name
	 * themselves by platform ("x86_avx2"). Accept either, so the name in
	 * the design document's override table and the name printed by
	 * CNUAS_COMPUTE_LIST both work in CNUAS_COMPUTE_BACKEND.
	 */
	for (size_t i = 0; i < g_count; i++) {
		const char *n = g_registry[i].ops->name;
		const char *underscore = strchr(n, '_');
		if (underscore && strcmp(underscore + 1, name) == 0)
			return g_registry[i].ops;
	}
	return NULL;
}

static void list_backends_and_exit(void)
{
	fprintf(stderr, "Cnuas compute backends:\n");
	if (!g_count)
		fprintf(stderr, "  (none found)\n");
	for (size_t i = 0; i < g_count; i++) {
		const struct cnuas_compute_ops *b = g_registry[i].ops;
		fprintf(stderr,
		    "  %-12s priority=%-3d caps=0x%016llx  usable=%s  (%s)\n"
		    "               from %s\n",
		    b->name, b->priority,
		    (unsigned long long)b->caps,
		    can_use(b) ? "yes" : "no",
		    b->version ? b->version : "?",
		    g_registry[i].origin);
	}
	exit(0);
}

static const struct cnuas_compute_ops *pick_highest_priority(void)
{
	const struct cnuas_compute_ops *best = NULL;
	for (size_t i = 0; i < g_count; i++) {
		const struct cnuas_compute_ops *b = g_registry[i].ops;
		if (!can_use(b))
			continue;
		if (!best || b->priority > best->priority)
			best = b;
	}
	return best;
}

static void select_backend(void)
{
	g_count = 0;
	discover();

	if (env_truthy(getenv("CNUAS_COMPUTE_LIST")))
		list_backends_and_exit();

	const char *want = getenv("CNUAS_COMPUTE_BACKEND");
	const struct cnuas_compute_ops *chosen = NULL;

	if (want && *want) {
		chosen = find_by_name(want);
		if (!chosen) {
			fprintf(stderr,
			    "cnuasrt: CNUAS_COMPUTE_BACKEND=%s not found; "
			    "falling back to auto.\n", want);
		} else if (!can_use(chosen)) {
			fprintf(stderr,
			    "cnuasrt: CNUAS_COMPUTE_BACKEND=%s not usable on "
			    "this CPU; falling back to auto.\n", want);
			chosen = NULL;
		}
	}

	if (!chosen)
		chosen = pick_highest_priority();

	if (!chosen) {
		fprintf(stderr,
		    "cnuasrt: no usable compute backend. Set CNUAS_BACKEND_DIR to "
		    "the directory holding libcnuasrt-*.so, or run with "
		    "CNUAS_COMPUTE_LIST=1 to see what was searched.\n");
		return;
	}

	if (chosen->init) {
		cnuasError_t e = chosen->init();
		if (e != cnuasSuccess) {
			fprintf(stderr,
			    "cnuasrt: backend '%s' init failed (%d); "
			    "trying scalar.\n", chosen->name, e);
			chosen = find_by_name("scalar");
			if (chosen && chosen->init &&
			    chosen->init() != cnuasSuccess)
				chosen = NULL;
		}
	}

	g_active = chosen;
	if (verbose() && chosen)
		fprintf(stderr,
		    "cnuasrt: active compute backend = %s (priority %d, "
		    "caps 0x%016llx)\n",
		    chosen->name, chosen->priority,
		    (unsigned long long)chosen->caps);
}

const struct cnuas_compute_ops *cnuas_compute_get(void)
{
	pthread_once(&g_once, select_backend);
	return g_active;
}

void cnuas_compute_reset(void)
{
	if (g_active && g_active->shutdown)
		g_active->shutdown();
	g_active = NULL;
	/*
	 * pthread_once cannot be reset portably, so re-run selection
	 * directly. Already-open backends stay mapped and are simply
	 * re-found: dlopen() on an already-open library bumps a refcount
	 * and returns the same handle.
	 */
	select_backend();
}

const char *cnuas_compute_active_name(void)
{
	const struct cnuas_compute_ops *b = cnuas_compute_get();
	return b ? b->name : NULL;
}
