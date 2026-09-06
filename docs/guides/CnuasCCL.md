# Guide: CnuasCCL

`libcnuasccl` version 0.2 provides caller-supplied bootstrap, communicator
membership, and host-buffer collectives.

## Delivered surface

- `cnuasccl_comm_init_rank` and `cnuasccl_comm_init_rank_ex`
- Rank/size, GPU↔rank lookup, ring-neighbour, and communicator-ID queries
- `cnuasccl_broadcast`, `cnuasccl_all_reduce`, `cnuasccl_all_gather`
- Eight integer/floating datatypes and SUM/PROD/MIN/MAX reductions
- `struct cnuasccl_link_transport` for CnuasLink payload send/receive

The bootstrap `allgather` is control-plane only. For more than one rank,
collective payload requires `_ex` with a transport. A communicator made with
the compatibility `cnuasccl_comm_init_rank` call returns
`CNUASCCL_STATUS_NOT_SUPPORTED` for multi-rank collectives.

There is no delivered `cnuasccl_link_transport_from_device()` helper. A live
application must adapt `cnuasdev_link_send`/`recv` to the three transport
callbacks or provide an equivalent transport.

## Minimal example

```sh
make -C examples check-cnuasccl
```

[`examples/cnuasccl_single_rank.c`](../../examples/cnuasccl_single_rank.c)
shows the bootstrap contract and a valid single-rank all-reduce. Single-rank
collectives copy locally and need no link transport.

## Multi-rank functional validation

```sh
make -C lib/test cnuasccl_smoke cnuasccl_link_smoke
lib/test/cnuasccl_smoke
lib/test/cnuasccl_link_smoke
```

The tests use real rank threads and an injectable fake link, so membership,
framing, chunking, demultiplexing, and payload collectives run without
hardware. A live CnuasLink run remains device/fabric-gated.
