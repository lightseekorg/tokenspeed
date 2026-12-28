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
revalidates the buffer.

**Fix:** Follow the compaction and NUMA balancing guidance in
[Pinned-memory registration](../configuration/scheduler-memory.md#pinned-memory-registration).
Check the NUMA balancing setting, which should be 0 when registration is on:

```bash
cat /proc/sys/kernel/numa_balancing
```

**Verify:** The check depends on how the buffers are pinned:

- With registration on Linux 6.1 or later, the startup log reports each pinned
  Host buffer's huge page coverage without the warning.
- With `hipHostMalloc`, the engine logs no coverage. Run the same workload again
  and confirm that the forward passes no longer stall.
