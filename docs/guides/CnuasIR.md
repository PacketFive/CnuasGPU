# Guide: CnuasIR and host tools

CnuasIR objects contain a 24-byte header followed by little-endian 32-bit
RV64GCV-subset instructions. The normative C parser is
`lib/cnuasir/cnuasir.h`; the Python tools share one decoder and object-format
module under `tools/cnuasir/`.

## Delivered tools

```sh
python3 tools/cnuasir-pack.py --args 4 kernel.bin kernel.cnuasir
python3 tools/cnuasir-validate.py kernel.cnuasir
python3 tools/cnuasir-dis.py kernel.cnuasir
```

`cnuasir-pack.py` wraps a raw instruction stream and validates it by default.
`cnuasir-validate.py` checks both header and instruction subset.
`cnuasir-dis.py` prints the header and decoded instructions.

The C API is:

```c
enum cnuasir_status cnuasir_parse(const void *, size_t,
                                  struct cnuasir_header *);
const void *cnuasir_text(const void *, size_t);
const char *cnuasir_status_str(enum cnuasir_status);
```

## Compile, inspect, and execute the example

```sh
make -C examples check-cnuascc
make -C examples check-cnuasir
make -C examples check-cnuasrt
```

The pipeline compiles
[`examples/cnuascc/saxpy.cnuascc`](../../examples/cnuascc/saxpy.cnuascc),
validates/disassembles the object, parses it through
[`cnuasir_object_info.c`](../../examples/cnuasir_object_info.c), and launches
it through CnuasRT's CnuasIR backend.

## Validation

```sh
make -C tools check
make -C lib/test cnuasir_object_smoke cnuasir_interp_smoke
lib/test/cnuasir_object_smoke
lib/test/cnuasir_interp_smoke
```

A RISC-V GNU toolchain is optional. Tests use it as an encoding oracle when
present and skip only those cross-checks when absent.
