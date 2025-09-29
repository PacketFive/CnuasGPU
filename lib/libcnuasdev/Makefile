CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -fPIC -std=gnu11
LDFLAGS ?=

LIB_NAME    := libcnuasdev
SO_VERSION  := 0.1.0
SO_MAJOR    := 0
SO_NAME     := $(LIB_NAME).so.$(SO_MAJOR)
SO_REAL     := $(LIB_NAME).so.$(SO_VERSION)
SO_LINK     := $(LIB_NAME).so

PREFIX  ?= /usr/local
LIBDIR  ?= $(PREFIX)/lib
INCDIR  ?= $(PREFIX)/include/cnuas

SRCS := cnuasdev.c cnuasdev_host.c cnuasdev_hostdev.c cnuasdev_link.c \
        cnuaslink_frame.c
OBJS := $(SRCS:.c=.o)

all: $(SO_REAL) $(SO_NAME) $(SO_LINK)

$(SO_REAL): $(OBJS)
	$(CC) $(LDFLAGS) -shared -Wl,-soname,$(SO_NAME) -o $@ $^

$(SO_NAME): $(SO_REAL)
	ln -sf $(SO_REAL) $@

$(SO_LINK): $(SO_NAME)
	ln -sf $(SO_NAME) $@

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

install: all
	install -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCDIR)
	install -m 0644 $(SO_REAL) $(DESTDIR)$(LIBDIR)/
	ln -sf $(SO_REAL) $(DESTDIR)$(LIBDIR)/$(SO_NAME)
	ln -sf $(SO_NAME) $(DESTDIR)$(LIBDIR)/$(SO_LINK)
	install -m 0644 cnuasdev.h cnuaslink_frame.h $(DESTDIR)$(INCDIR)/

clean:
	rm -f $(OBJS) $(SO_REAL) $(SO_NAME) $(SO_LINK)

.PHONY: all install clean
