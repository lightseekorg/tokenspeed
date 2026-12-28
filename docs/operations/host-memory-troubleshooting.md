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

1. Check that the host's transparent huge page policy is `always` or `madvise`,
   and that glibc is 2.35 or later:

   ```bash
   cat /sys/kernel/mm/transparent_hugepage/enabled
   getconf GNU_LIBC_VERSION
   ```

2. Set both variables before you start the engine:

   ```bash
   export PYTORCH_ALLOC_CONF="pinned_use_cuda_host_register:True,pinned_num_register_threads:8"
   export GLIBC_TUNABLES="glibc.malloc.hugetlb=1"
   ```

   Keep any options and tunables that you already set in the same values. See
   [Pinned-memory registration](../configuration/scheduler-memory.md#pinned-memory-registration)
   for the allocator options and the legacy variable name.

3. Leave `--kvstore-host-register-chunk-size` at 0. The two settings act on the
   default Host L2 allocator only, and a positive size maps the pool past both of
   them. When you switch back to 0, also drop `--kvstore-host-register-serialize`:
   startup rejects serialization without a positive chunk size.

**Verify:** The engine starts without the error. While it runs, `AnonHugePages`
of each rank's worker process covers most of its Host L2 pool:

```bash
grep AnonHugePages /proc/PID/smaps_rollup
```

If the value is much smaller, the host had too few free huge pages when the pool
was allocated. Free memory on the host and restart the engine.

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

**Cause:** The Host L2 and retraction snapshot pools need more than this rank's
share of the available Host memory. All ranks on a node divide that memory, and a
container or Slurm memory limit can make it smaller than the host's free memory.
The message names the source of the limit.

**Fix:** Lower `--kvstore-size` or `--kvstore-ratio`, or raise the memory limit
the message names. `--kvstore-size` is per rank, not per node.

**Verify:** The startup log line `Host pinned memory budget` shows the L2 and
snapshot reservations together within the rank share.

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

**Verify:** The startup log reports each pinned Host buffer's huge page coverage
without the warning.
