# FutureTensor

FutureTensor is a fast distributed safetensors loader for SSD, NFS, memory, and RDMA.
It is published under the `futuretensor` distribution name and its
`tokenspeed-futuretensor` compatibility name; either installs the `futuretensor`
Python module.

## Requirements and support

| Area | Requirement / support |
| --- | --- |
| Python | 3.11 or later. |
| Linux | Linux only. Kernel 5.6 or later for `URING` (io_uring read); Linux 6.5 or later for page-cache detection (`cachestat`). `MMAP` works on older kernels. |
| NCCL / RCCL | NCCL 2.29 or later, or RCCL 2.29 or later, with host RMA and symmetric windows for multi-rank loading. Single-rank loads and CPU-only preload do not require NCCL or RCCL. |
| Hardware | NVIDIA GPUs with CUDA and AMD GPUs with ROCm/HIP. Mooncake RDMA needs RDMA-capable NICs; active InfiniBand ports are selected automatically. |
| Backends | `URING` reads local SSD/NVMe and NFS files with direct I/O via io_uring. `MMAP` reads memory files (tmpfs/ramfs) and page-cached files, and is the fallback when io_uring is unavailable. `MOONCAKE` reads preloaded weights from Mooncake Store over RDMA, with TCP also supported. |

## Design acknowledgements

FutureTensor's design draws in part on:

- **[InstantTensor](https://github.com/scitix/InstantTensor)** — distributed read-once loading over NCCL, rank-0 claim scheduling, and the host-staging to device-buffer pipeline with one-sided symmetric-window transfers.
- **[Seastar](https://github.com/scylladb/seastar)** — the reactor and future/promise programming model.

## Preload weights into Mooncake Store

Install FutureTensor and the `tokenspeed-mooncake` wheel used by TokenSpeed, or
`mooncake-transfer-engine`. Keep one master and one provider per host alive for
the allocation; chunks stay pinned until the Store is torn down.

```sh
python -m futuretensor.mooncake_store master --rpc-port 50051 --metrics-port 9090
python -m futuretensor.mooncake_store provider --master MASTER_IP:50051 --segment-gb 64 --buffer-mb 64
python -m futuretensor.mooncake ./model --master MASTER_IP:50051
```

The provider uses the local address routed to the master and active InfiniBand
devices; pass `--help` for overrides. Mount the same immutable checkpoint at the
same path on every host. For Hugging Face models, pass the local snapshot
directory.

For a sharded checkpoint, set `--workers W` for parallel workers on one host,
and `--nodes N --node-rank R --rendezvous-addr FIRST_HOST` on each host for a
multi-host preload. Rank 0 publishes the shared manifest after all workers
succeed. The manifest defaults to `$XDG_CACHE_HOME/futuretensor/mooncake`
(`~/.cache/futuretensor/mooncake`); use `--manifest` and
`FUTURETENSOR_MOONCAKE_MANIFEST` for a shared path. Readers check the original
files against the manifest and fail on missing or mismatched chunks.
`FUTURETENSOR_MOONCAKE_HOST` and `FUTURETENSOR_MOONCAKE_DEVICES` override the
default host and active InfiniBand device selection.

After preload, FutureTensor reads the checkpoint from the Store as one
distributed load. Each rank fetches only its assigned page-aligned ranges in up
to two concurrent batches sharing one registered host staging buffer; the
existing NCCL ring forwards tensors to other ranks that selected them. Local
loads use the same pipeline over `URING` or `MMAP` without Mooncake.
