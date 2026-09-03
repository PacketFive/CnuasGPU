# Guide: CnuasSMI

`tools/cnuassmi/cnuassmi` reports devices through CnuasRT/CnuasDev. It works
with a real node, the host character device, or the portable host arena.

## Common commands

```sh
CNUAS_DEVICE_BACKEND=host tools/cnuassmi/cnuassmi
CNUAS_DEVICE_BACKEND=host tools/cnuassmi/cnuassmi --list-gpus
CNUAS_DEVICE_BACKEND=host tools/cnuassmi/cnuassmi \
  --query-gpu=index,name,memory.used,memory.total --format=csv
CNUAS_DEVICE_BACKEND=host tools/cnuassmi/cnuassmi \
  --query-gpu=index,memory.used --format=json
tools/cnuassmi/cnuassmi --help
```

Supported query fields are printed by `--help`; they include index, name,
GPU/geometry identifiers, memory totals, firmware/revision, and CnuasLink
state.

## Runnable example

```sh
make -C examples check-cnuassmi
./examples/cnuassmi_query.sh tools/cnuassmi/cnuassmi
```

The script forces the host backend unless the caller already selected another
one and emits JSON suitable for automation.

Some telemetry is read from sysfs for kernel devices. The host backend still
validates enumeration and machine-readable formatting, but cannot prove
kernel sysfs attributes or a live CnuasLink.
