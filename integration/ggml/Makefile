# Build the CnuasGPU ggml backend out of tree.
#
# Out of tree on purpose: llama.cpp and Ollama load backends through
# GGML_BACKEND_PATH at run time, so nothing in either project has to be
# patched or forked for CnuasGPU to appear as an accelerator. The cost
# is that the ggml headers have to be pointed at by hand.
#
#   make LLAMA_CPP=/path/to/llama.cpp
#
# The resulting libggml-cnuas.so must be built against the same ggml
# that will load it. GGML_BACKEND_API_VERSION is compiled in, and a
# mismatch is refused at load time rather than crashing later, but the
# refusal is silent unless GGML_BACKEND_PATH logging is on.

LLAMA_CPP  ?= /tmp/llama.cpp
CNUASGPU   ?= ../..

GGML_INC   := -I$(LLAMA_CPP)/ggml/include -I$(LLAMA_CPP)/ggml/src
CNUAS_INC  := -I$(CNUASGPU)/lib/libcnuasrt -I$(CNUASGPU)/lib/libcnuasblas
GGML_LIBDIR := $(LLAMA_CPP)/build/bin
CNUAS_LIBS := -L$(CNUASGPU)/lib/libcnuasrt -L$(CNUASGPU)/lib/libcnuasblas \
              -lcnuasblas -lcnuasrt

CXXFLAGS ?= -O2 -g -Wall -Wextra -fPIC -std=c++17
LDFLAGS  ?= -shared

TARGET := libggml-cnuas.so

all: $(TARGET)

$(TARGET): ggml-cnuas.cpp
	$(CXX) $(CXXFLAGS) $(GGML_INC) $(CNUAS_INC) -DGGML_BACKEND_DL \
	    $(LDFLAGS) -o $@ $< \
	    -L$(GGML_LIBDIR) -lggml-base $(CNUAS_LIBS) \
	    -Wl,-rpath,$(abspath $(GGML_LIBDIR)) \
	    -Wl,-rpath,$(abspath $(CNUASGPU)/lib/libcnuasrt) \
	    -Wl,-rpath,$(abspath $(CNUASGPU)/lib/libcnuasblas)

clean:
	rm -f $(TARGET)

.PHONY: all clean
