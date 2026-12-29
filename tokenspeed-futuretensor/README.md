# FutureTensor

FutureTensor is a distributed safetensors loader for SSD, memory, and RDMA.

## Requirements and support

| Area | Requirement / support |
| --- | --- |
| Python | 3.11 or later. |
| Linux | Linux only. Kernel 5.6 or later for `URING` (io_uring read); Linux 6.5 or later for page-cache detection (`cachestat`). `MMAP` works on older kernels. |
| NCCL / RCCL | NCCL 2.29 or later, or RCCL 2.29 or later, with host RMA and symmetric windows for multi-rank loading. Single-rank loads and CPU-only preload do not require NCCL or RCCL. |
| Hardware | NVIDIA GPUs with CUDA and AMD GPUs with ROCm/HIP. Mooncake RDMA needs RDMA-capable NICs; active InfiniBand ports are selected automatically. |
| Backends | `URING` reads local SSD/NVMe files with direct I/O via io_uring. `MMAP` reads memory files (tmpfs/ramfs) and page-cached files, and is the fallback when io_uring is unavailable. `MOONCAKE` reads preloaded weights from Mooncake Store over RDMA, with TCP also supported. |

## Design acknowledgements

FutureTensor's design draws in part on:

- **[InstantTensor](https://github.com/scitix/InstantTensor)** — distributed read-once loading over NCCL, rank-0 claim scheduling, and the host-staging to device-buffer pipeline with one-sided symmetric-window transfers.
- **[Seastar](https://github.com/scylladb/seastar)** — the reactor and future/promise programming model.

## Preload weights into Mooncake Store

Install FutureTensor and the `tokenspeed-mooncake` wheel used by TokenSpeed.
Keep the master and one provider per host alive for the lifetime of the
allocation. Start them separately from the inference processes. Use a dedicated
Store with enough aggregate DRAM for the checkpoint plus allocator overhead.
Chunks stay pinned until the Store is torn down.

Start one master on a reachable host. Choose free ports for the allocation.

```sh
python -m futuretensor.mooncake_store master --rpc-port 50051 --metrics-port 9090
```

On each provider host, start one provider. The script uses the local address
routed to the master and selects active InfiniBand devices by default. Pass
`--host` or `--device-name` to override them, `--protocol tcp` for TCP, and
`--port` for the provider REST API (default 8080). This example contributes
64 GiB per provider with a 64 MiB local buffer.

```sh
python -m futuretensor.mooncake_store provider \
  --master MASTER_IP:50051 --segment-gb 64 --buffer-mb 64
```

Mount the same immutable checkpoint directory at the same path on each host.
Preload once after the providers are ready. The model directory can be
read-only.

```sh
python -m futuretensor.mooncake ./model --master MASTER_IP:50051
```

The preloader takes a local directory. For a Hugging Face model, preload
the downloaded snapshot directory and use that same directory when reading.

For a sharded checkpoint, use `torchrun` to hash and upload different shards
in parallel. Run the same command on each host with a distinct zero-based
`NODE_RANK` and a shared rendezvous address. Set `WORKERS` to the number
of preload processes per host.

```sh
torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node="$WORKERS" \
  --master-addr="$FIRST_HOST" --master-port=29500 \
  -m -- futuretensor.mooncake ./model --master MASTER_IP:50051
```

Each worker registers one shard at a time. Choose the worker count so the
largest concurrent shards fit in host memory alongside the Store. Rank 0
publishes the shared manifest only after all workers succeed. The Gloo
process group exchanges shard metadata. Mooncake transfers the weights.

The preloader publishes a manifest in the user's shared cache
(`$XDG_CACHE_HOME/futuretensor/mooncake`, defaulting to
`~/.cache/futuretensor/mooncake`) after all top-level safetensors shards
have been stored. Readers use the resolved checkpoint directory to find it.
The latest successful preload for a directory replaces its previous manifest.
If the cache is node-local, pass `--manifest` to the preloader and set
`FUTURETENSOR_MOONCAKE_MANIFEST` to the same shared file for readers.

Clients use the local address routed to the master and prefer active InfiniBand
devices. RDMA readers prefer the active ports on the GPU's NUMA node when
opening a connection. With no local match, or during CPU-only preload, all
active InfiniBand devices remain eligible. Override these defaults with `FUTURETENSOR_MOONCAKE_HOST` and
`FUTURETENSOR_MOONCAKE_DEVICES` when needed. Readers check the original files against the manifest. Missing
chunks or mismatched files fail the load. After losing a provider, recreate
the Store and preload again.

After preload, FutureTensor reads the checkpoint from the Store as one
distributed load. Each rank fetches only its assigned page-aligned ranges in up
to two concurrent batches sharing one registered host staging buffer, and the
existing NCCL ring forwards tensors to other ranks that selected them. Local
loads use the same pipeline over `URING` or `MMAP` without Mooncake.
