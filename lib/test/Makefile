CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11 -I../libcnuasrt
LDFLAGS ?= -L../libcnuasrt -L../libcnuasdev \
           -Wl,-rpath,'$$ORIGIN/../libcnuasrt' -Wl,-rpath,'$$ORIGIN/../libcnuasdev'
LIBS    := -lcnuasrt -lcnuasdev

all: cnuasrt_smoke multi_gpu_smoke compute_smoke sgemm_smoke compute_backend_smoke \
     cnuasrt_activation_smoke cnuasdev_host_smoke \
     compute_so_smoke cnuasir_object_smoke cnuasblas_smoke \
     cnuasblas_host_smoke cnuaslink_frame_smoke cnuasccl_smoke \
     cnuasccl_link_smoke \
     cnuasir_interp_smoke cnuasrt_module_smoke cnuasdev_arena_size_smoke \
     cnuasgpu_host_abi_smoke cnuasdev_hostdev_fake_smoke \
     cnuasgpu_host_device_smoke

cnuasrt_smoke: cnuasrt_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

# CnuasIR object header validator. Links only ../cnuasir/libcnuasir.a, with
# no runtime and no device, so it runs anywhere.
cnuasir_object_smoke: cnuasir_object_smoke.c ../cnuasir/libcnuasir.a
	$(CC) $(CFLAGS) -o $@ $< ../cnuasir/libcnuasir.a

# CnuasLink wire format. Compiles cnuaslink_frame.c directly rather than
# linking libcnuasdev, because the frame layer has no device dependency
# and pulling in the shared object would drag the ioctl paths in with it.
cnuaslink_frame_smoke: cnuaslink_frame_smoke.c ../libcnuasdev/cnuaslink_frame.c
	$(CC) $(CFLAGS) -o $@ $^

# CnuasCCL bootstrap and collectives. Compiles the library sources
# directly for the same reason as the frame test: neither needs a device,
# and payload moves over an injectable link transport supplied by the
# test itself. -lpthread because the test runs its ranks as real threads;
# a single threaded stand in would pass whether or not the allgather
# rendezvous.
cnuasccl_smoke: cnuasccl_smoke.c ../libcnuasccl/cnuasccl_bootstrap.c \
                ../libcnuasccl/cnuasccl_coll.c \
                ../libcnuasccl/cnuasccl_frame.c
	$(CC) $(CFLAGS) -o $@ $^ -lpthread -lm

# CnuasCCL payload transport over CnuasLink. Exercises the injectable
# link transport that carries the collective payload and refuses to
# fall back to the bootstrap channel. Runs entirely on the build host
# through a fake transport that captures every byte, so a build that
# accidentally sends payload over the bootstrap channel fails here
# rather than silently agreeing with itself.
cnuasccl_link_smoke: cnuasccl_link_smoke.c ../libcnuasccl/cnuasccl_bootstrap.c \
                     ../libcnuasccl/cnuasccl_coll.c \
                     ../libcnuasccl/cnuasccl_frame.c
	$(CC) $(CFLAGS) -o $@ $^ -lpthread -lm

# CnuasIR interpreter and the kernels the interpreting backend ships.
# Compiles the interpreter sources directly rather than dlopen()ing
# libcnuasrt-cnuasir.so, so that a failure is attributable to the
# interpreter and not to backend selection, which compute_so_smoke
# already covers. -lpthread for the kernels' one time construction.
cnuasir_interp_smoke: cnuasir_interp_smoke.c ../compute/cnuasir/interp.c \
                      ../compute/cnuasir/kernels.c ../cnuasir/cnuasir_object.c
	$(CC) $(CFLAGS) -o $@ $^ -lm -lpthread

# Kernel module and launch API. Links the runtime, but needs no device:
# every path it covers is one that returns before a device is touched.
cnuasrt_module_smoke: cnuasrt_module_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

# Host device backend, exercised directly rather than through the runtime
# so a failure is attributable to the backend. Needs no device by
# definition: it is the code that stands in for one.
cnuasdev_host_smoke: cnuasdev_host_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< -lcnuasdev

# Host character-device ABI: struct layout, ioctl numbers, flag values,
# the agreement between the kernel's flag space and libcnuasdev's, and
# the shared validators. Includes the driver headers directly and links
# nothing, so it runs on any build machine and cannot pass because of a
# stale library.
cnuasgpu_host_abi_smoke: cnuasgpu_host_abi_smoke.c \
                         ../../driver/cnuasgpu_host.h \
                         ../../driver/cnuasgpu.h \
                         ../libcnuasdev/cnuasdev.h
	$(CC) $(CFLAGS) -o $@ $<

# The library half of the host character-device path against a fake
# driver, through the syscall table in cnuasdev_priv.h. Compiles the
# library sources directly, for the same reason cnuaslink_frame_smoke
# does: a failure is then attributable to the code under test.
cnuasdev_hostdev_fake_smoke: cnuasdev_hostdev_fake_smoke.c \
                             ../libcnuasdev/cnuasdev.c \
                             ../libcnuasdev/cnuasdev_host.c \
                             ../libcnuasdev/cnuasdev_hostdev.c \
                             ../libcnuasdev/cnuasdev_priv.h \
                             ../../driver/cnuasgpu_host.h
	$(CC) $(CFLAGS) -o $@ cnuasdev_hostdev_fake_smoke.c \
	    ../libcnuasdev/cnuasdev.c ../libcnuasdev/cnuasdev_host.c \
	    ../libcnuasdev/cnuasdev_hostdev.c

# The same path against the real cnuasgpu_host.ko. Built everywhere, run
# only by `make check-device`; reports 77 when no node is present.
# -lpthread because two of its cases share one descriptor between threads,
# which is where the races that a single-threaded test cannot reach live.
cnuasgpu_host_device_smoke: cnuasgpu_host_device_smoke.c \
                            ../../driver/cnuasgpu_host.h
	$(CC) $(CFLAGS) -o $@ $< -lpthread

# Arena sizing and the 4 GiB offset boundary. Declares a very large arena
# but touches only a few pages, so it is as cheap as the small tests.
cnuasdev_arena_size_smoke: cnuasdev_arena_size_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< -lcnuasdev

cnuasrt_activation_smoke: cnuasrt_activation_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS) -lm

multi_gpu_smoke: multi_gpu_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

compute_smoke: compute_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS) -lm

sgemm_smoke: sgemm_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS) -lm

# CnuasBLAS. Needs both the BLAS shared object and the runtime it calls,
# and its own -I because the header lives beside the implementation.
cnuasblas_smoke: cnuasblas_smoke.c
	$(CC) $(CFLAGS) -I../libcnuasblas \
	    -L../libcnuasblas -Wl,-rpath,'$$ORIGIN/../libcnuasblas' \
	    $(LDFLAGS) -o $@ $< -lcnuasblas $(LIBS) -lm

# The same CnuasBLAS test, but with the runtime replaced by a host stub
# over the compute backends, so it needs no device and runs on any build
# machine. CnuasBLAS v0.1 has no kernels of its own, so this covers all
# of its logic; cnuasblas_smoke above additionally proves it against
# real device memory. --whole-archive for the same reason as
# compute_backend_smoke: the loader's references to the built-in
# backends are weak, and a weak undefined reference does not pull a
# member out of an archive.
cnuasblas_host_smoke: cnuasblas_smoke.c cnuasblas_host_stub.c \
                      ../libcnuasblas/cnuasblas.c ../compute/libcnuas_compute.a
	$(CC) $(CFLAGS) -I../libcnuasblas -I../compute/common -fopenmp -o $@ \
	    cnuasblas_smoke.c cnuasblas_host_stub.c ../libcnuasblas/cnuasblas.c \
	    -Wl,--whole-archive ../compute/libcnuas_compute.a -Wl,--no-whole-archive \
	    -lpthread -lm -lgomp -ldl

# Compute-backend ABI smoke test (Phase 6.1).
# Links directly against ../compute/libcnuas_compute.a, no libcnuasrt.
#
# --whole-archive is required, not cosmetic. Since 6.1c the loader refers
# to the built-in backends through weak undefined symbols, and a weak
# undefined reference does not pull a member out of an archive: without
# it the backend objects are simply never linked, the weak refs stay
# NULL, and the built-in fallback that this binary exists to exercise is
# silently absent.
compute_backend_smoke: compute_backend_smoke.c ../compute/libcnuas_compute.a
	$(CC) $(CFLAGS) -fopenmp -o $@ $< \
	    -Wl,--whole-archive ../compute/libcnuas_compute.a -Wl,--no-whole-archive \
	    -lpthread -lm -lgomp -ldl

# Full-domain activation evidence. Kept out of `all` and `check` because each
# backend evaluates five functions over all 2^32 binary32 inputs.
activation_exhaustive: activation_exhaustive.c ../compute/libcnuas_compute.a
	$(CC) $(CFLAGS) -DCNUAS_HAVE_AVX512 -fopenmp -o $@ $< \
	    -Wl,--whole-archive ../compute/libcnuas_compute.a -Wl,--no-whole-archive \
	    -lpthread -lm -lgomp -ldl

exhaustive: activation_exhaustive
	./activation_exhaustive $${CNUAS_EXHAUSTIVE_BACKEND:-avx2}

# Per-backend shared objects (Phase 6.1 Stage B). Opens the artefacts with
# dlopen() the way the 6.1c loader will, so it links against neither the
# archive nor libcnuasrt; -rdynamic is unnecessary and no rpath is wanted,
# because the point is to load them by explicit path.
compute_so_smoke: compute_so_smoke.c
	$(CC) $(CFLAGS) -o $@ $< -ldl -lm

# Tests needing neither a device nor a guest. Exit 77 is treated as a
# skip, which is how a test reports that its gate is absent rather than
# that it failed; nothing here should normally use it.
HOST_TESTS := compute_backend_smoke compute_so_smoke cnuasir_object_smoke \
              cnuasblas_host_smoke cnuaslink_frame_smoke cnuasccl_smoke \
              cnuasccl_link_smoke \
              cnuasir_interp_smoke cnuasrt_module_smoke \
              cnuasdev_host_smoke cnuasrt_activation_smoke \
              cnuasdev_arena_size_smoke cnuasgpu_host_abi_smoke \
              cnuasdev_hostdev_fake_smoke

# cnuasrt_activation_smoke resolves device pointers through libcnuasrt, so
# it needs a device. It sits in HOST_TESTS because the host device backend
# supplies one from process memory; see CnuasGPU_Device_Backends.md. If it
# starts reporting 77, that backend has stopped being selected rather than
# the activations having broken.

# Tests that need a device but not a real one: the host backend satisfies
# them, so they run here instead of only inside a guest. They are kept in
# their own group because they are the ones that would start skipping if
# the backend regressed, and CNUAS_DEVICE_BACKEND has to be set for them.
# multi_gpu_smoke stays out: it needs two devices and the host backend
# presents one, so it skips by design.
HOSTDEV_TESTS := cnuasrt_smoke compute_smoke sgemm_smoke cnuasblas_smoke

check: $(HOST_TESTS) $(HOSTDEV_TESTS)
	@fail=0; skip=0; \
	for t in $(HOST_TESTS); do \
	    printf '== %s\n' "$$t"; \
	    if ./$$t >/dev/null 2>&1; then \
	        echo "   PASS"; \
	    elif [ $$? -eq 77 ]; then \
	        echo "   SKIP"; skip=$$((skip+1)); \
	    else \
	        echo "   FAIL"; ./$$t 2>&1 | tail -20; fail=$$((fail+1)); \
	    fi; \
	done; \
	for t in $(HOSTDEV_TESTS); do \
	    printf '== %s (host device backend)\n' "$$t"; \
	    if CNUAS_DEVICE_BACKEND=host ./$$t >/dev/null 2>&1; then \
	        echo "   PASS"; \
	    elif [ $$? -eq 77 ]; then \
	        echo "   SKIP"; skip=$$((skip+1)); \
	    else \
	        echo "   FAIL"; CNUAS_DEVICE_BACKEND=host ./$$t 2>&1 | tail -20; \
	        fail=$$((fail+1)); \
	    fi; \
	done; \
	echo; echo "host tests: $$fail failure(s), $$skip skipped"; \
	[ $$fail -eq 0 ]

# Needs a loaded cnuasgpu_host.ko and an openable /dev/cnuasgpu_hostN.
# Reports 77 (skip) when the module is absent, which is the normal case
# on a build machine; scripts/run-hostdev-vm.sh runs it in a throwaway
# guest where the module can be loaded.
DEVICE_TESTS := cnuasgpu_host_device_smoke

check-device: $(DEVICE_TESTS)
	@fail=0; skip=0; \
	for t in $(DEVICE_TESTS); do \
	    printf '== %s\n' "$$t"; \
	    if ./$$t >/dev/null 2>&1; then \
	        echo "   PASS"; \
	    elif [ $$? -eq 77 ]; then \
	        echo "   SKIP"; skip=$$((skip+1)); \
	    else \
	        echo "   FAIL"; ./$$t 2>&1 | tail -30; fail=$$((fail+1)); \
	    fi; \
	done; \
	echo; echo "device tests: $$fail failure(s), $$skip skipped"; \
	[ $$fail -eq 0 ]

clean:
	rm -f cnuasrt_smoke multi_gpu_smoke compute_smoke sgemm_smoke compute_backend_smoke \
	      compute_so_smoke cnuasir_object_smoke cnuasblas_smoke \
	      cnuasblas_host_smoke cnuaslink_frame_smoke cnuasccl_smoke \
	      cnuasccl_link_smoke cnuasrt_activation_smoke \
	      cnuasdev_host_smoke cnuasdev_arena_size_smoke \
	      cnuasir_interp_smoke cnuasrt_module_smoke \
	      cnuasgpu_host_abi_smoke cnuasdev_hostdev_fake_smoke \
	      cnuasgpu_host_device_smoke activation_exhaustive

.PHONY: all check check-device exhaustive clean
