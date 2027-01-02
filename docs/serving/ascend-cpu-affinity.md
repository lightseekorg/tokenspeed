<a id="ascend-worker-cpu-affinity"></a>
# Configure Ascend worker CPU affinity

Use automatic CPU affinity to assign each local Ascend NPU worker an equal
number of physical cores and logical CPUs within one NUMA node. Each worker
receives all allowed SMT siblings of its assigned cores, and workers never
share a physical core within the same launch.

NPU affinity is enabled by default. TokenSpeed reserves at least 10% of the
allowed physical cores outside worker masks. Rounding or NUMA locality can
leave more cores unused. The reserve applies across the whole launcher cpuset.

## Prerequisites

Before you configure worker affinity, prepare the deployment environment:

- Install the TokenSpeed runtime, `tokenspeed-kernel`, and
  `tokenspeed-kernel-npu` from the same revision. Older NPU wheels do not
  contain this planner. The Ascend affinity planner and spawn helper can also
  be used directly from the standalone `tokenspeed-kernel-npu` package.
- For automatic placement, make the ACL and DCMI libraries and valid device
  mappings available to the launcher.
- Expose `/sys/devices/system/node/node*/cpulist` and
  `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` in the
  container.
- TokenSpeed partitions the CPUs allowed by `taskset` and the container cpuset.
  The cpuset can expose different numbers of CPUs per NUMA node or only one
  thread of some SMT cores.
- If you run independent launchers on the same host, assign them disjoint CPU
  sets as described in [Multiple engines on one
  host](#multiple-engines-on-one-host).

TokenSpeed derives CPU IDs from the effective scheduler mask, not
`cpu_count()` or a virtualized `cpu/online` file.

## Configure worker affinity

Configure the launcher environment before starting the server:

1. Unset PTA's `CPU_AFFINITY_CONF` so that PTA cannot override the worker masks
   planned by TokenSpeed:

   ```bash
   unset CPU_AFFINITY_CONF
   ```

   TokenSpeed rejects startup when this variable is nonempty and NPU
   affinity is enabled, including file-based placement.

2. Enable NPU affinity and set the CPU reserve percentage:

   ```bash
   export TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY=true
   export TOKENSPEED_NPU_CPU_RESERVE_PERCENT=10
   ```

   This example explicitly sets both defaults. Replace `10` with the global
   percentage of allowed physical cores to reserve, from `0` through `99`.

3. Launch TokenSpeed with your model and parallelism arguments. This example
   starts a single-host server with tensor parallelism:

   ```bash
   tokenspeed serve MODEL_PATH \
     --device npu \
     --tensor-parallel-size LOCAL_WORKER_COUNT
   ```

   Replace the following:

   - `MODEL_PATH`: the model ID or local checkpoint path.
   - `LOCAL_WORKER_COUNT`: the local tensor-parallel worker count.

   Add the other model and parallelism arguments that your deployment uses.
   Startup logs report each worker's NPU ordinal, NUMA node, and complete CPU
   mask. Continue with [Verify worker CPU affinity](#verification).

## Assign CPU ranges by visible NPU ID

Set `TOKENSPEED_NPU_CPU_TOPOLOGY_PATH` to a JSON file to supply exact worker
masks. The keys are the NPU IDs visible to this launcher after device
remapping. Include one entry for each NPU used by this launch. Values are
Linux logical CPU IDs, with commas separating inclusive ranges or single IDs.

For example, on a host with one thread per core, two workers sharing NUMA
node 3 can use 38 of the 48 allowed CPUs in `144-191` and leave 10 free.

```json
{
  "0": "144-162",
  "1": "163-181"
}
```

Save the file as `/etc/tokenspeed/npu-cpus.json` and set the path before launch.

```bash
export TOKENSPEED_NPU_CPU_TOPOLOGY_PATH=/etc/tokenspeed/npu-cpus.json
```

The launcher reads the file once and skips ACL/DCMI affinity discovery. Choose
the local CPUs for each NPU yourself. The launcher validates the masks against
its allowed CPUs and host NUMA and SMT topology. For example, if CPUs 0 and 32
are siblings, use `"0-3,32-35"` to include both threads of four such cores.
Include every visible sibling of each selected core, even in a restricted
cpuset. Each worker needs equal physical and logical CPU counts, exclusive
cores, and a single NUMA node. The reserve counts **physical cores** left
free, including their allowed siblings. The launcher applies verified masks
exactly as written.

An unreadable file, invalid map, or insufficient reserve fails startup before
any worker starts. If host NUMA or SMT information is missing, the launcher
cannot verify the map. It logs the file path and the missing information,
skips binding for all local workers, and keeps their inherited CPU masks.
Unset the path or leave it blank to return to automatic placement.

## Optional: Disable automatic worker affinity

To keep the inherited CPU mask or use PTA's `CPU_AFFINITY_CONF`, disable
worker affinity before launch. This disables both automatic and file-based
placement on Ascend.

```bash
export TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY=false
```

Ascend, NVIDIA, and ROCm share this switch, which defaults to `true`. Each platform
sets affinity before starting each scheduler or encode worker. NVIDIA uses the
visible GPU's NUMA-local CPU list, respecting the order in `CUDA_VISIBLE_DEVICES`.
A shutdown signal during NVIDIA locality discovery stops the headless launcher's
probe so it can release its bootstrap port. GPUs on the same node can share CPUs.
If the locality query fails for one visible device, its worker inherits the
launcher's CPU mask and the other
workers use their available GPU-local masks. When a taskset or container
cpuset already restricts the launcher, all NVIDIA workers inherit that mask.
Ascend partitions its allowed CPUs as described in
[CPU placement behavior](#cpu-placement-behavior). ROCm workers divide the
allowed CPUs that are local to their GPUs, also inside a taskset or container
cpuset: workers whose GPUs share a NUMA node get equal numbers of that node's
allowed physical cores, so core counts can differ between nodes. All ROCm
workers inherit the launcher's mask when a worker would get no local core or,
before rounding down to whole cores, less than half its fair share, or when a
GPU's local CPUs are unknown. The fair share is an even share of the allowed
CPUs, or of the GPU's local CPUs when that is less.

When upgrading, replace `TOKENSPEED_NPU_NUMA_AWARE_WORKER_AFFINITY` with
`TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY` in Ascend launch scripts. Ascend
honors the deprecated variable only when the shared switch is unset or blank.
The warning states which setting takes effect. If the two values differed,
set the shared switch separately for each launch. Set it to `false` when
using PTA binding.

<a id="placement-and-container-requirements"></a>
## CPU placement behavior

The launcher uses `tokenspeed-kernel` to plan all local workers together in
`tokenspeed-kernel-npu` before the native host and PTA create threads.

```text
Allowed CPUs (sched_getaffinity) + sysfs NUMA/SMT relationships
                          +
Explicit CPU lists OR driver locality (visible IDs -> ACL -> DCMI)
                          |
           equal, disjoint, single-NUMA worker masks
                          |
  narrow spawning thread -> start worker -> restore launcher mask
                          |
        worker and subsequently created threads inherit mask
```

The launcher looks up each rank's device ID and applies the corresponding mask
inside the existing process-start context. The worker, native host, and their
subsequently created threads inherit the assignment. ACL discovery runs in a
short-lived child process, which preserves visible-device mapping without
creating an NPU context in the launcher.

Automatic placement first maximizes the number of workers using only
device-local CPUs. When remote placement is unavoidable, the planner prefers
the lowest total NUMA distance if Linux exposes the distance matrix. If a
container exposes only NUMA node 0 but includes NPUs attached to node 1,
workers can still use disjoint cores on node 0. The launcher warns for each
worker placed outside its reported CPU affinity.

At that placement cost, the planner first assigns full-width cores while
trying to keep the same reserve percentage on those cores. It then adds
equal numbers of cores with fewer visible SMT threads. If those cores cannot
fill the worker budget, it can use more full-width cores while preserving
the global physical-core reserve.

For example, consider 90 full SMT2 cores and 20 single-thread groups on
one node, with 50 full SMT2 cores and 30 single-thread groups on another.
With four local workers on each node and an explicit 20% reserve, each
worker gets 12 full cores and five single-thread groups (17 physical cores,
29 logical CPUs). If all eight NPUs can use either node equally, the planner places
five workers on the first node and three on the second. Each worker gets
15 full cores and four single-thread groups (19 physical cores, 34 logical
CPUs). This leaves 38 of 190 physical cores free.

If host NUMA or SMT information is missing, the launcher warns and all local
workers inherit its CPU mask. Automatic placement also skips binding when
DCMI reports `NOT_SUPPORT` for any device or no equal partition fits.
An unsupported query leaves locality unknown. Use an explicit CPU map in
that case. A device whose reported CPU list covers the entire cpuset can
use any allowed node. Driver errors, inconsistent topology, and failures
applying a mask propagate to the caller.

Automatic affinity sets only CPU masks. It does not set NUMA memory policy or
exclude operating-system threads, interrupts, or other applications from
worker CPUs. A CPU bandwidth quota remains a separate limit; binding does not
increase it.

## Multiple engines on one host

Independent launchers, including prefill and decode roles, **must receive
disjoint CPU sets** from the deployment system. Device visibility alone does
not reserve host CPUs. TokenSpeed partitions each role's cpuset; it is not a
host-wide CPU allocator.

To configure multiple engines on one host, follow these steps:

1. Split whole physical cores between roles, keeping SMT siblings together.
2. Match each role's CPU budget to its worker count, and apply the same reserve
   percentage inside each role's cpuset.
3. Start each launcher with its assigned cpuset and the configuration in
   [Configure worker affinity](#configure-worker-affinity).

Each launcher partitions only its own allowed CPUs. Verify every role
separately.

<a id="verification"></a>
## Verify worker CPU affinity

After startup, verify both the planned masks and the masks inherited by worker
threads:

1. Check the startup logs for one entry per local worker. Each entry has the
   following form, with host-specific IDs and counts:

   ```text
   NPU 0: NUMA 0, 4 physical cores, 8 logical CPUs (0, 1, 2, 3, 4, 5, 6, 7); 2 physical cores remain outside this launch's worker masks
   ```

   Confirm that workers have equal physical-core and logical-CPU counts, each
   worker belongs to one NUMA node, and worker masks do not share a physical
   core.

2. Inspect the native control, forward, and runtime threads for a worker.
   Replace `WORKER_PID` with the worker's process ID:

   ```bash
   grep -H -E '^(Name|Cpus_allowed_list):' \
     /proc/WORKER_PID/task/*/status
   ```

   The output includes the name and `Cpus_allowed_list` value in every thread's
   `status` file. Compare these values with the complete CPU mask in that
   worker's startup log entry. The worker and threads created after the
   assignment must inherit the planned mask.

### Compare performance with affinity disabled

CPU affinity alone does not guarantee a performance improvement. To measure
its effect, follow these steps:

1. Compare cold starts with
   `TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY` set to `false` and `true`. Keep
   model weights, concurrency, request inputs, prefix-cache state, and runtime
   settings identical.
2. Warm every actual batch shape before measuring.
3. Compare throughput, TTFT, TPOT, and total elapsed time over repeated,
   alternating runs.

## Vendor references

- [CANN device-ID semantics](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta1/API/runtimeapi/aclcppdevg_03_2060.html)
- [DCMI physical-chip mapping](https://www.hiascend.com/doc_center/source/zh/HDK/2610/A3/A3DCMI/dcmia3_118.html)
- [A3 CPU-affinity support matrix](https://www.hiascend.com/doc_center/source/zh/HDK/2610/A3/A3DCMI/dcmia3_132.html)
