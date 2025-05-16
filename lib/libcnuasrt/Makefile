CC      ?= gcc
CFLAGS  ?= -O3 -g -Wall -Wextra -fPIC -std=gnu11 -pthread
LDFLAGS ?= -L../libcnuasdev -Wl,-rpath,'$$ORIGIN/../libcnuasdev'

# The compute-backend loader (Phase 6.1c). Only the loader: the backends
# themselves are separate libcnuasrt-${name}.so files that it dlopen()s at
# runtime, so libcnuasrt.so contains no SIMD and loads on any CPU. -ldl is
# for that dlopen; it is a no-op on glibc 2.34 and later, where libdl was
# folded into libc, and still required on older ones.
COMPUTE_AR := ../compute/libcnuas_loader.a

LIBS    := -lcnuasdev -lpthread -ldl

LIB_NAME    := libcnuasrt
SO_VERSION  := 0.2.0
SO_MAJOR    := 0
SO_NAME     := $(LIB_NAME).so.$(SO_MAJOR)
SO_REAL     := $(LIB_NAME).so.$(SO_VERSION)
SO_LINK     := $(LIB_NAME).so

PREFIX  ?= /usr/local
LIBDIR  ?= $(PREFIX)/lib
INCDIR  ?= $(PREFIX)/include/cnuas

SRCS := cnuasrt.c
OBJS := $(SRCS:.c=.o) cnuasir_object.o

all: $(SO_REAL) $(SO_NAME) $(SO_LINK)

$(SO_REAL): $(OBJS) $(COMPUTE_AR)
	$(CC) $(LDFLAGS) -shared -Wl,-soname,$(SO_NAME) -o $@ \
	    $(OBJS) -Wl,--whole-archive $(COMPUTE_AR) -Wl,--no-whole-archive \
	    $(LIBS)

# The backends are runtime dependencies, not link-time ones, so installing
# libcnuasrt without them leaves a loader with nothing to load.
install: install-backends
install-backends:
	$(MAKE) -C ../compute install DESTDIR=$(DESTDIR) PREFIX=$(PREFIX)

$(SO_NAME): $(SO_REAL)
	ln -sf $(SO_REAL) $@

$(SO_LINK): $(SO_NAME)
	ln -sf $(SO_NAME) $@

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

# The CnuasIR header parser. cnuasModuleLoad validates an object before
# it is ever launched, so the runtime needs the parser itself and cannot
# leave that to whichever backend happens to be selected.
cnuasir_object.o: ../cnuasir/cnuasir_object.c ../cnuasir/cnuasir.h
	$(CC) $(CFLAGS) -c -o $@ $<

install: all
	install -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCDIR)
	install -m 0644 $(SO_REAL) $(DESTDIR)$(LIBDIR)/
	ln -sf $(SO_REAL) $(DESTDIR)$(LIBDIR)/$(SO_NAME)
	ln -sf $(SO_NAME) $(DESTDIR)$(LIBDIR)/$(SO_LINK)
	install -m 0644 cnuasrt.h $(DESTDIR)$(INCDIR)/

clean:
	rm -f $(OBJS) $(SO_REAL) $(SO_NAME) $(SO_LINK)

.PHONY: all install install-backends clean
