# Troubleshoot Host memory allocation and registration

Use this guide when an engine stops at startup, or stalls while serving, because
of how its Host memory pools are allocated, pinned, or registered with a NIC.
Find the message you see, confirm the cause, then apply the fix. For what each
setting does, see
[Host memory allocation](../configuration/scheduler-memory.md#host-memory-allocation).

| Symptom | Section |
| --- | --- |
| `peer prefix sharing: registering N bytes at ADDRESS failed (-202)` | [RDMA registration fails](#rdma-registration-of-the-host-pool-fails) |
| `Not enough Host memory for the compact Host cache` or `cannot safely pin` | [The pools exceed the memory budget](#the-pools-exceed-the-host-memory-budget) |
| `cudaHostRegister failed on device` | [Chunked CUDA registration fails](#chunked-cuda-registration-fails) |
| `MADV_COLLAPSE left the rest in 4 KiB pages`, or multi-second stalls on ROCm | [Registered pages move on ROCm](#registered-pages-move-on-rocm) |
| `--host-pinned-memory gtt: the Host pools ... do not fit in the GTT pool` | [The pools do not fit in the GTT pool](#the-pools-do-not-fit-in-the-gtt-pool) |
| `--host-pinned-memory gtt takes GTT memory, which ...`, `--host-pinned-memory gtt takes GTT memory, but the PyTorch allocator configuration ...`, or `--host-pinned-memory register registers pinned memory, but ...` | [An explicit setting contradicts the option](#an-explicit-setting-contradicts-the-option) |
| `--host-pinned-memory gtt takes GTT memory, but no amdgpu device ...`, `--host-pinned-memory register needs a PyTorch allocator ...`, or `... chooses how ROCm page-locks Host memory` | [The option does not apply to this host](#the-option-does-not-apply-to-this-host) |

## RDMA registration of the Host pool fails

**Symptom:** With `--peer-prefix-port`, the engine stops at startup with
`peer prefix sharing: registering N bytes at ADDRESS failed (-202)`.

**Cause:** Each RDMA device registers the whole Host L2 pool and Device cache,
with one translation entry for every page of memory. A large pool of 4 KiB pages
can use up a NIC's entries, on virtual functions most of all. The status alone
does not prove this; confirm it in the kernel log, which then shows
`CREATE_MKEY` and `no resources`:

```bash
sudo dmesg | grep -E 'CREATE_MKEY|no resources'
```

**Fix:** Back the pool with 2 MiB pages.

1. Check that the host's policy for 2 MiB transparent huge pages is `always` or
   `madvise`, and that glibc is 2.35 or later:

   ```bash
   cat /sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled
   cat /sys/kernel/mm/transparent_hugepage/enabled
   getconf GNU_LIBC_VERSION
   ```

   The active policy is the one in brackets. The first file decides; the second,
   global one applies only when the first is missing or says `inherit`.

2. Set both variables before you start the engine:

   ```bash
   export PYTORCH_ALLOC_CONF="pinned_use_cuda_host_register:True,pinned_num_register_threads:8"
   export GLIBC_TUNABLES="glibc.malloc.hugetlb=1"
   ```

   Keep any options and tunables that you already set in the same values. PyTorch
   reads only the first of `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_HIP_ALLOC_CONF`,
   and `PYTORCH_ALLOC_CONF` that is defined. If one of the first two is already
   set, add the registration options to that variable instead. See
   [Pinned-memory registration](../configuration/scheduler-memory.md#pinned-memory-registration)
   for the allocator options.

3. Leave `--kvstore-host-register-chunk-size` at 0. The two settings act on the
   default Host L2 allocator only, and a positive size maps the pool past both of
   them. When you switch back to 0, also drop `--kvstore-host-register-serialize`:
   startup rejects serialization without a positive chunk size.

**Verify:** The engine starts without the error. While it runs, `AnonHugePages`
of each rank's worker process covers most of its Host L2 pool:

```bash
grep AnonHugePages /proc/PID/smaps_rollup
```

If the value is much smaller, first recheck the 2 MiB page policy and that the
worker's environment has both settings. If they are correct, the host probably had
too few free huge pages when the pool was allocated: free memory on the host and
restart the engine.

**Alternative:** Transparent huge pages are best effort, and `GLIBC_TUNABLES`
applies to the whole process. For guaranteed coverage, a device plugin can supply
the Host L2 pool from explicitly reserved HugeTLB pages through
`register_host_l2_allocator`. TokenSpeed ships no such allocator for CUDA. The
plugin owns the reservation, pinning, and NUMA placement; see the contract in
[Cache concepts](../design/cache-concepts.md).

## The pools exceed the Host memory budget

**Symptom:** Startup fails with `Not enough Host memory for the compact Host
cache` or, for chunked registration, `cannot safely pin ... while keeping ...
headroom`.

**Cause:** The Host L2 and retraction snapshot pools, including the snapshot
slot state, need more than this rank's share of the available Host memory. All
ranks on a node divide that memory, less `--kvstore-host-headroom-gib` per rank
(10 GiB by default), and a container or Slurm memory limit can make it smaller
than the host's free memory. The message names the source of the limit.

With chunked registration, a NUMA-bound pool or Host sleep adds a second limit,
which the message calls a `prefault budget`. It divides the free memory of the
NUMA node, host, or container among its ranks after a fixed reserve of 5% of
capacity, up to 4 GiB, instead of the per-rank headroom. The smaller limit
applies, so one NUMA node with little free memory can stop startup.

`cannot safely pin` comes from a later check, just before a pool is pinned, so it
can also appear when available memory drops after the pools were sized.

**Fix:** Free Host memory or raise the memory limit the message names. Otherwise,
reduce what the engine reserves:

- For `Not enough Host memory for the compact Host cache`:
  - Lower `--kvstore-size` if you set it. It is per rank, not per node. Lowering
    `--kvstore-ratio` does not help: a ratio-sized Host L2 already shrinks to the
    room left, so the error means that not even one block fits.
  - Shrink the snapshot pool with `--retraction-snapshot-host-gb`,
    `--retraction-snapshot-ratio`, or `--retraction-snapshot-max-requests`. See
    [Retraction snapshot pool](../configuration/runtime.md#retraction-snapshot-pool)
    for how they combine.
  - Lower `--kvstore-host-headroom-gib` if the host can spare the memory and the
    message does not name a `prefault budget`, which ignores this option. For a
    `prefault budget`, free memory on the NUMA node or host it names, raise the
    container limit it names, or shrink the pools as above.
- For `cannot safely pin`, lower the size or ratio of the Host L2 or snapshot
  pool. The headroom in this message is a separate fixed reserve that
  `--kvstore-host-headroom-gib` does not change.

**Verify:** The startup log line `Host pinned memory budget` shows the L2 and
snapshot reservations together within the rank share. This confirms the initial
sizing only, because the engine logs it before it allocates either pool. After
`cannot safely pin`, also check that each pool logs `Registered Host buffer` and
that startup completes.

## Chunked CUDA registration fails

**Symptom:** With a positive `--kvstore-host-register-chunk-size`, the log shows
`cudaHostRegister failed on device`.

**Cause:** The driver refused to pin a chunk. The engine retries statuses 2, 304,
and 999, which can be transient while the host reclaims memory, and then retries
with smaller chunks. A warning that ends in `retrying with` is therefore not
fatal. Startup stops on any other status, or when the smallest chunk fails too.

**Fix:** Compare `bytes` with `numa_available_bytes` in the message. If the node
is short of memory, lower the pool size. If ranks fail only when they register
concurrently, add `--kvstore-host-register-serialize`. See
[Host L2 registration chunks](../configuration/scheduler-memory.md#host-l2-registration-chunks).

**Verify:** Each pool logs `Registered Host buffer` with its final chunk size.

## Registered pages move on ROCm

**Symptom:** Forward passes stall for seconds at a time, or startup warns that
`MADV_COLLAPSE left the rest in 4 KiB pages`.

**Cause:** The kernel migrates pages of a registered buffer, through compaction
or NUMA balancing, and the driver suspends the process's GPU queues while it
revalidates the buffer. Under the default `--host-pinned-memory auto`, the
startup log says whether the Host pools fit in the GTT pool, whose pages never
move, or were registered.

**Fix:** Follow the compaction and NUMA balancing guidance in
[Pinned-memory registration](../configuration/scheduler-memory.md#pinned-memory-registration).
If the pools were registered because they do not fit in the GTT pool, shrink
them until they fit. An encode server's Host embedding cache or HTTP RVQ send
ring, HTTP RVQ receive pools, KV offloading's Host regions, the memory
saver (`--enable-memory-saver`, whose Host backups are allocated at a
release), offloaded PLE tables, a pinned reserve segment, or a GTT pool
smaller than the node's headroom also keeps `auto` registering every
buffer; choose `--host-pinned-memory gtt` if the GTT pool holds them. Peer
prefix sharing, a Mooncake L3 over RDMA and the Disk tier keep `auto`
registering too, since they need Host L2 pages the kernel can pin; under
`gtt`, their RDMA registration can fail at startup and the Disk tier copies
through bounce buffers. Check the NUMA balancing setting, which should be 0
when registration is on:

```bash
cat /proc/sys/kernel/numa_balancing
```

**Verify:** The check depends on how the buffers are pinned:

- With registration on Linux 6.1 or later, the startup log reports each pinned
  Host buffer's huge page coverage without the warning.
- With `hipHostMalloc`, including the GTT pool, the engine logs no coverage.
  Run the same workload again and confirm that the forward passes no longer
  stall.

## The pools do not fit in the GTT pool

**Symptom:** With `--host-pinned-memory gtt`, every rank stops at startup with
`--host-pinned-memory gtt: the Host pools of a node's N ranks (...) do not fit
in the GTT pool's ... free`.

**Cause:** The node's Host L2 and retraction snapshot pools, plus each rank's
`--kvstore-host-headroom-gib`, exceed the free capacity of the amdgpu GTT
pool, about half the node's memory. The ranks check before any allocates a
pool, as if every rank pinned as much as the largest one.

**Fix:** Shrink the Host L2 (`--kvstore-size` or `--kvstore-ratio`), the
snapshot pool (`--retraction-snapshot-host-gb` or
`--retraction-snapshot-ratio`) or the headroom until they fit, or choose
`--host-pinned-memory auto`, which registers the pools that do not fit. GTT
memory that another process held is freed lazily after it exits, so a GTT
pool can look full right after a previous engine stops:

```bash
cat /sys/class/drm/card*/device/mem_info_gtt_used
```

**Verify:** The startup log states that the Host pools fit in the GTT pool.

## An explicit setting contradicts the option

**Symptom:** The launcher stops with `--host-pinned-memory gtt takes GTT
memory, which HSA_USERPTR_FOR_PAGED_MEM=... turns off`, `--host-pinned-memory
gtt takes GTT memory, but the PyTorch allocator configuration registers pinned
memory`, or `--host-pinned-memory register registers pinned memory, but ...`.

**Cause:** An explicit environment setting asks for the other page-locking
method: `HSA_USERPTR_FOR_PAGED_MEM` set to anything but `0`, or a registration
switch set to `True`, under `gtt`; `HSA_USERPTR_FOR_PAGED_MEM=0` or a
registration switch set to `False` under `register`. The launcher refuses
rather than silently overriding either.

**Fix:** Remove the setting the message names, or choose the option value
that matches it. `--host-pinned-memory auto` keeps explicit settings as they
are.

**Verify:** The launcher logs where pinned Host memory comes from and startup
continues.

## The option does not apply to this host

**Symptom:** The launcher stops with `--host-pinned-memory gtt takes GTT
memory, but no amdgpu device under /sys/class/drm reports a readable GTT
pool`, `--host-pinned-memory register needs a PyTorch allocator that parses
pinned_use_hip_host_register:True`, or `--host-pinned-memory ... chooses how
ROCm page-locks Host memory`.

**Cause:** `gtt` needs the amdgpu GTT pool, and the process could not find
one or read its `mem_info_gtt_total`, `mem_info_gtt_used` or ttm
`pages_limit` counters. `register` needs a ROCm PyTorch build whose pinned
allocator registers memory. NVIDIA and NPU accept only `auto`.

**Fix:** Choose `--host-pinned-memory auto`, or the other ROCm value. If the
host has amdgpu GPUs, check that the container can read the counters:

```bash
cat /sys/class/drm/card*/device/mem_info_gtt_total
```

**Verify:** The launcher logs where pinned Host memory comes from and startup
continues.
