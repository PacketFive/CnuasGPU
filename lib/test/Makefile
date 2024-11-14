CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11 -I../libcnuasrt
LDFLAGS ?= -L../libcnuasrt -L../libcnuasdev \
           -Wl,-rpath,'$$ORIGIN/../libcnuasrt' -Wl,-rpath,'$$ORIGIN/../libcnuasdev'
LIBS    := -lcnuasrt -lcnuasdev

all: cnuasrt_smoke multi_gpu_smoke compute_smoke sgemm_smoke compute_backend_smoke \
     compute_so_smoke

cnuasrt_smoke: cnuasrt_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

multi_gpu_smoke: multi_gpu_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

compute_smoke: compute_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS) -lm

sgemm_smoke: sgemm_smoke.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS) -lm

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

# Per-backend shared objects (Phase 6.1 Stage B). Opens the artefacts with
# dlopen() the way the 6.1c loader will, so it links against neither the
# archive nor libcnuasrt; -rdynamic is unnecessary and no rpath is wanted,
# because the point is to load them by explicit path.
compute_so_smoke: compute_so_smoke.c
	$(CC) $(CFLAGS) -o $@ $< -ldl -lm

clean:
	rm -f cnuasrt_smoke multi_gpu_smoke compute_smoke sgemm_smoke compute_backend_smoke \
	      compute_so_smoke

.PHONY: all clean
