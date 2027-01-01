# FutureTensor

FutureTensor is a C++23 loader that streams existing safetensors checkpoints
to GPUs and Ascend NPUs. Within a process group, one rank reads each shared
byte range from storage and forwards it to the other ranks that need it over
NCCL or RCCL on GPUs, or over CANN SHMEM on [Ascend NPUs](#ascend-npu).
With Mooncake Store, you can preload a checkpoint into host memory and reuse
it across server restarts.

![FutureTensor stages distributed reads from io_uring, mmap or Mooncake Store in host memory before transferring weights to GPUs](https://lightseek.org/blog/images/202612/lightseek-futuretensor-architecture.png)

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

### Ascend NPU

On Ascend 910B/A2 hardware, import `torch_npu` and pass an NPU device:
`torch.device("npu")` or `"npu:N"`.

```python
import torch
import torch_npu
from futuretensor import safe_open

with safe_open("model.safetensors", device="npu:0") as weights:
    for name, tensor in weights.tensors():
        print(name, tensor.shape, tensor.dtype)
```

Multi-rank loads share reads on NPUs as they do on GPUs: pass an initialized
`torch.distributed` process group on every rank. The transfers between ranks
use the host RMA of the CANN SHMEM library (ACLSHMEM, `libshmem.so`); HCCL
symmetric-window APIs are not used. Install the `cann-shmem` package
(`pip install cann-shmem`) into the same Python environment as `torch_npu`.

The ranks initialize ACLSHMEM together, once per process, and the loader
allocates its symmetric transfer buffer and signal words from the ACLSHMEM
heap. By default the heap holds the negotiated device buffer size plus the
signal words and a margin, rounded up to ACLSHMEM's 2 MiB heap alignment. Set
`FUTURETENSOR_SHMEM_HEAP_BYTES` to the same value on every rank for a larger
heap; a smaller value has no effect. A later load in the same process that
needs more than the initialized heap reports an error. Only one multi-rank
NPU load with transfers may be active per process; a second overlapping load
fails with an explicit error. After a failed or aborted multi-rank NPU load,
ACLSHMEM signal state can no longer be trusted; later FutureTensor multi-rank
NPU loads in that process report an error, so restart the process before
retrying.

## Weight loading benchmark

The [TokenSpeed benchmark](https://github.com/lightseekorg/tokenspeed/tree/main/test/weight_loading_benchmark)
compares Safetensors and FutureTensor reading weights from the same NFS mount.
It also measures FutureTensor loading the same weights from a warm Mooncake
Store over RDMA.

![FutureTensor loads weights faster than Safetensors on NFS, with the shortest load times from a warm Mooncake Store](https://lightseek.org/blog/images/202612/lightseek-futuretensor-benchmark.png)

The chart excludes the initial Mooncake Store preload. See the
[FutureTensor blog post](https://lightseek.org/blog/lightseek-futuretensor.html)
for the test setup and when preloading pays off across restarts.

## Requirements and support

| Area | Requirement / support |
| --- | --- |
| Python | 3.11 or later. |
| Linux | Linux only. Kernel 5.6 or later for `URING` (io_uring read); Linux 6.5 or later for page-cache detection (`cachestat`). `MMAP` works on older kernels. |
| NCCL / RCCL | NCCL 2.29 or later, or RCCL 2.29 or later, with host RMA and symmetric windows for multi-rank loading on GPUs. Single-rank loads and CPU-only preload do not require NCCL or RCCL. |
| Ascend NPU | CANN with a matching `torch_npu`. Multi-rank loading also needs the `cann-shmem` package (`libshmem.so`) in the same Python environment and a process group whose collectives run on every rank; ACLSHMEM provides the host RMA. |
| Hardware | NVIDIA GPUs with CUDA, AMD GPUs with ROCm/HIP, and Ascend NPUs on Ascend 910B/A2. Mooncake RDMA needs RDMA-capable NICs; active InfiniBand ports are selected automatically. |
| Backends | `URING` reads local SSD/NVMe and NFS files with direct I/O via io_uring. `MMAP` reads memory files (tmpfs/ramfs) and page-cached files, and is the fallback when io_uring is unavailable. `MOONCAKE` reads preloaded weights from Mooncake Store over RDMA, with TCP also supported. |

## Design acknowledgements

FutureTensor's design draws in part on:

- **[InstantTensor](https://github.com/scitix/InstantTensor)** — distributed read-once loading over NCCL, rank-0 claim scheduling, and the host-staging to device-buffer pipeline with one-sided symmetric-window transfers.
- **[Seastar](https://github.com/scylladb/seastar)** — the reactor and future/promise programming model.

## Preload weights into Mooncake Store

Install `futuretensor` and either `tokenspeed-mooncake` or `mooncake-transfer-engine`.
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
existing transfer path forwards tensors to other ranks that selected them.
Local loads use the same pipeline over `URING` or `MMAP` without Mooncake.
