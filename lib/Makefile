SUBDIRS := libcnuasdev compute libcnuasrt test

all: $(SUBDIRS)

libcnuasdev:
	$(MAKE) -C libcnuasdev

compute:
	$(MAKE) -C compute

libcnuasrt: libcnuasdev compute
	$(MAKE) -C libcnuasrt

test: libcnuasrt compute
	$(MAKE) -C test

clean:
	for d in $(SUBDIRS); do $(MAKE) -C $$d clean; done

install:
	$(MAKE) -C libcnuasdev install
	$(MAKE) -C libcnuasrt install

.PHONY: all clean install $(SUBDIRS)
