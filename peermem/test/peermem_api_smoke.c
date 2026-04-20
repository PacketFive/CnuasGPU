/*
 * peermem_api_smoke - library ownership and error-path checks.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exercises cnuas-peermem without a device. The point is the parts of
 * the contract that are easy to get wrong and impossible to see from
 * a successful run: what happens on NULL, on a bad descriptor, on a
 * double close, and above all whether the library ever touches a
 * descriptor it does not own.
 *
 * The "does not own" property is checked concretely: we hand the
 * library a real pipe descriptor as the GPU fd, let every call fail,
 * and then prove the descriptor is still open.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../cnuas_peermem.h"

static int failures;

#define CHECK(cond, fmt, ...)                                            \
	do {                                                             \
		if (!(cond)) {                                           \
			fprintf(stderr, "FAIL %s:%d: " fmt "\n",         \
				__FILE__, __LINE__, ##__VA_ARGS__);      \
			failures++;                                      \
		}                                                        \
	} while (0)

/* fcntl(F_GETFD) succeeds only while the descriptor is open. */
static int fd_is_open(int fd)
{
	return fcntl(fd, F_GETFD) != -1;
}

static void test_build_info(void)
{
	const char *info = cnuas_peermem_build_info();

	CHECK(info != NULL, "build_info returned NULL");
	CHECK(info && info[0] != '\0', "build_info returned an empty string");

	/* have_dmabuf_mr implies have_verbs; the converse need not hold. */
	if (cnuas_peermem_have_dmabuf_mr())
		CHECK(cnuas_peermem_have_verbs(),
		      "have_dmabuf_mr without have_verbs");
}

static void test_null_safety(void)
{
	/* Accessors must be total functions. */
	CHECK(cnuas_peermem_fd(NULL) == -1, "fd(NULL) should be -1");
	CHECK(cnuas_peermem_offset(NULL) == 0, "offset(NULL) should be 0");
	CHECK(cnuas_peermem_size(NULL) == 0, "size(NULL) should be 0");
	CHECK(cnuas_peermem_flags(NULL) == 0, "flags(NULL) should be 0");

	/* Must not crash. */
	cnuas_peermem_close(NULL);

#ifdef CNUAS_PEERMEM_HAVE_VERBS
	CHECK(cnuas_peermem_mr(NULL) == NULL, "mr(NULL) should be NULL");
	CHECK(cnuas_peermem_lkey(NULL) == 0, "lkey(NULL) should be 0");
	CHECK(cnuas_peermem_rkey(NULL) == 0, "rkey(NULL) should be 0");
	CHECK(cnuas_peermem_register(NULL, NULL, 0, 0) == -EINVAL,
	      "register(NULL, NULL) should be -EINVAL");
	CHECK(cnuas_peermem_unregister(NULL) == -EINVAL,
	      "unregister(NULL) should be -EINVAL");
#endif
}

static void test_caps_errors(void)
{
	struct cnuas_peermem_caps caps;

	CHECK(cnuas_peermem_query_caps(0, NULL) == -EINVAL,
	      "query_caps with NULL out should be -EINVAL");
	CHECK(cnuas_peermem_query_caps(-1, &caps) == -EBADF,
	      "query_caps with a negative fd should be -EBADF");
}

static void test_export_argument_validation(void)
{
	cnuas_peermem_region *r = (void *)0x1;
	long page = sysconf(_SC_PAGESIZE);
	int fds[2];
	int rc;

	if (page <= 0)
		page = 4096;

	CHECK(cnuas_peermem_export(0, 0, page, 0, NULL) == -EINVAL,
	      "export with NULL out should be -EINVAL");

	/* On any failure *out must be cleared, so a caller that
	 * unconditionally closes it does not free a stack value. */
	rc = cnuas_peermem_export(-1, 0, page, 0, &r);
	CHECK(rc == -EBADF, "export with a negative fd should be -EBADF");
	CHECK(r == NULL, "export must clear *out on failure");

	/*
	 * A pipe is a perfectly good "wrong kind of fd". Every call
	 * below must fail, and none of them may close it -- that is
	 * the ownership rule, tested rather than asserted.
	 */
	if (pipe(fds) != 0) {
		fprintf(stderr, "FAIL: pipe() failed: %s\n", strerror(errno));
		failures++;
		return;
	}

	r = (void *)0x1;
	rc = cnuas_peermem_export(fds[0], 0, 0, 0, &r);
	CHECK(rc == -EINVAL, "zero size should be -EINVAL, got %d", rc);
	CHECK(r == NULL, "export must clear *out on zero size");

	r = (void *)0x1;
	rc = cnuas_peermem_export(fds[0], 1, page, 0, &r);
	CHECK(rc == -EINVAL, "unaligned offset should be -EINVAL, got %d", rc);

	r = (void *)0x1;
	rc = cnuas_peermem_export(fds[0], 0, page + 1, 0, &r);
	CHECK(rc == -EINVAL, "unaligned size should be -EINVAL, got %d", rc);

	r = (void *)0x1;
	rc = cnuas_peermem_export(fds[0], 0, page, 1u << 30, &r);
	CHECK(rc == -EINVAL, "unknown flag should be -EINVAL, got %d", rc);

	r = (void *)0x1;
	rc = cnuas_peermem_export(fds[0], 0xfffffffffffff000ull, page * 2, 0,
				  &r);
	CHECK(rc == -EOVERFLOW, "wrapping range should be -EOVERFLOW, got %d",
	      rc);

	/* A well-formed request against a pipe reaches the ioctl and
	 * gets rejected by the kernel, not by us. Any errno is fine;
	 * what matters is that it fails and leaks nothing. */
	r = (void *)0x1;
	rc = cnuas_peermem_export(fds[0], 0, page, CNUAS_PEERMEM_F_CLOEXEC,
				  &r);
	CHECK(rc < 0, "export against a pipe should fail, got %d", rc);
	CHECK(r == NULL, "export must clear *out when the ioctl fails");

	CHECK(fd_is_open(fds[0]),
	      "library closed the caller's fd -- it does not own it");
	CHECK(fd_is_open(fds[1]), "unrelated descriptor was disturbed");

	close(fds[0]);
	close(fds[1]);
}

static void test_errno_convention(void)
{
	struct cnuas_peermem_caps caps;

	/* Every failure sets errno to the positive value of the
	 * negative return, so callers may use either idiom. */
	errno = 0;
	CHECK(cnuas_peermem_query_caps(-1, &caps) == -EBADF, "expected -EBADF");
	CHECK(errno == EBADF, "errno should be EBADF, got %d", errno);

	errno = 0;
	CHECK(cnuas_peermem_export(0, 0, 4096, 0, NULL) == -EINVAL,
	      "expected -EINVAL");
	CHECK(errno == EINVAL, "errno should be EINVAL, got %d", errno);
}

int main(void)
{
	printf("%s\n", cnuas_peermem_build_info());

	test_build_info();
	test_null_safety();
	test_caps_errors();
	test_export_argument_validation();
	test_errno_convention();

	if (failures) {
		fprintf(stderr, "peermem_api_smoke: %d failure(s)\n", failures);
		return 1;
	}
	printf("peermem_api_smoke: OK\n");
	return 0;
}
