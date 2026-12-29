# FutureTensor

FutureTensor is a C++23 loader that streams existing safetensors checkpoints
to GPUs. Within a process group, one rank reads each shared byte range from
storage and forwards it to the other ranks that need it over NCCL or RCCL.
With Mooncake Store, you can preload a checkpoint into host memory and reuse
it across server restarts.

On 32 GB300 GPUs, TokenSpeed loaded 1.56 TB of Kimi K3.1 Pro MXFP4 weights in
**23.60 seconds from NFS** or **14.22 seconds from a warm Mooncake Store**.
Safetensors took 362.55 seconds on the same NFS mount. See the
[design and benchmark post](https://lightseek.org/blog/lightseek-futuretensor.html)
for the read schedule, GPU transfers and test configurations.

## Load a checkpoint

To load directly from local SSDs or NFS, start TokenSpeed with
`--load-format futuretensor`. The loader selects `io_uring` or `mmap` automatically.

```sh
ts serve ./model --load-format futuretensor
```

For repeated launches, [preload the weights into Mooncake Store](#preload-weights-into-mooncake-store)
once, then restart TokenSpeed while the Store stays running.

```sh
ts serve ./model --load-format mooncake
```

TokenSpeed shares reads across ranks at startup when they load the same full
primary checkpoint. Filtered, stage-specific and secondary loads run independently
on each rank, as do in-place reloads from disk.

### Use the Python loader directly

Install with `python -m pip install futuretensor`. The compatibility distribution
`tokenspeed-futuretensor` installs the same `futuretensor` module.

```python
from futuretensor import safe_open

with safe_open("model.safetensors", device=0) as weights:
    for name, tensor in weights.tensors():
        print(name, tensor.shape, tensor.dtype)
```

For a sharded checkpoint, pass a list of file paths. To share reads, pass an
initialized `torch.distributed` process group as `process_group` on every rank.
Use the same files on all ranks and set `device` to each rank's local GPU.
Each rank can pass a different list of glob patterns in `tensor_filter`.
The iterator yields tensors as they become ready, so their order can vary.

## Weight loading benchmark

The [TokenSpeed benchmark](https://github.com/lightseekorg/tokenspeed/tree/main/test/weight_loading_benchmark)
loaded the Kimi K3.1 Pro target model from 96 files on a GB300 NVL72 rack.
Each row represents one decode group. Both file loaders read from VAST NFS.
The warm Store served the same weights from host memory over InfiniBand.

| GPUs | Safetensors on NFS (s) | FutureTensor on NFS, `io_uring` (s) | FutureTensor on warm Mooncake, RDMA (s) |
| ---: | ---: | ---: | ---: |
| 8 | 275.45 | 50.54 | 46.05 |
| 16 | 267.29 | 23.86 | 12.91 |
| 24 | 279.97 | 23.15 | 13.87 |
| 32 | 362.55 | 23.60 | 14.22 |
| 48 | 368.32 | 24.10 | 15.51 |

Each time covers the slowest rank's `weights.target` span, including model
construction, reads, copies and postprocessing. It excludes Store preload,
CUDA graph capture and the rest of server startup. For each configuration,
we averaged the fastest two of three launches without clearing caches.
Only the 8-GPU runs shared the rack. Other clients could use NFS throughout.

**When does preloading pay off?** On 32 GPUs, a warm load was 25.49× faster
than Safetensors and saved 9.38 seconds over FutureTensor reading from NFS.
At that rate, it would take **17 loads** to recover the 154.5-second preload,
excluding Store setup. For fewer launches on this configuration, direct NFS
reads would cost less time overall.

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

Install FutureTensor and either `tokenspeed-mooncake` or `mooncake-transfer-engine`.
Start one master for the allocation and one provider per participating host.
Run them in separate processes and keep them alive across launches. Replace
`MASTER_IP` with the master's address and size the providers' combined capacity
to hold the checkpoint.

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
