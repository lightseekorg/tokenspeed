# Ascend worker CPU affinity

TokenSpeed partitions the launcher's allowed CPUs among its local NPU workers.
Every worker receives the same number of physical cores and logical CPUs inside
one NUMA node, using **all allowed SMT siblings** of each assigned core. Workers
never share a physical core within the same launch. By default, at least 20% of
the allowed physical cores remain outside worker masks; rounding or NUMA locality
may leave more unused. The reserve is global, not 20% on every NUMA node.

```bash
export TOKENSPEED_NPU_NUMA_AWARE_WORKER_AFFINITY=true
export TOKENSPEED_NPU_CPU_RESERVE_PERCENT=20
# Launch TokenSpeed with your usual model and parallelism arguments.
```

NPU affinity is enabled by default. Set the NPU switch to `false` to keep the
inherited CPU mask or use PTA's `CPU_AFFINITY_CONF`. The existing
`TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY` switch controls NVIDIA binding. CUDA and ROCm
retain their existing affinity behavior and do not load the NPU backend.
Install the runtime, `tokenspeed-kernel` and `tokenspeed-kernel-npu` from the
same revision; older NPU wheels do not contain this planner.

## Placement and container requirements

The NPU implementation lives in `tokenspeed-kernel-npu`. The launcher accesses
it through `tokenspeed-kernel`, before the native host and PTA create threads:

```text
Allowed CPUs (sched_getaffinity) + sysfs NUMA/SMT relationships
                          +
Torch-visible NPU IDs -> ACL physical IDs -> DCMI card/chip CPU locality
                          |
           equal, disjoint, single-NUMA worker masks
                          |
  narrow spawning thread -> start worker -> restore launcher mask
                          |
        worker and subsequently created threads inherit mask
```

NVIDIA and Ascend both select worker CPUs by visible device ID. NVIDIA binds inside the
worker during distributed initialization using the device-local CPUs reported
by NVML. Ascend plans all local workers together. The launcher looks up each
rank's device ID and applies its mask inside the existing process-start context
so the native host and its threads inherit the assignment.

ACL discovery runs in a short-lived child, preserving visible-device mapping
without creating an NPU context in the launcher. Missing libraries, invalid
device mappings and incomplete topology fail startup with the missing detail.
Only DCMI's explicit `NOT_SUPPORT` response selects host-NUMA balancing, as on
fully connected A3 supernodes. 910B ARM/x86 use driver-reported locality; no
architecture-specific core counts or assumptions about SMT are needed.

Expose `/sys/devices/system/node/node*/cpulist` and
`/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` in the container.
CPU IDs come from the effective scheduler mask, not `cpu_count()` or a virtualized
`cpu/online` file. A restricted `taskset` or container cpuset is partitioned,
never expanded. Use a cpuset with equal SMT visibility per physical core to
satisfy equal CPU counts without splitting a core. A CPU bandwidth quota is a
separate limit: binding does not increase it.

Unset PTA's `CPU_AFFINITY_CONF` when automatic NPU affinity is enabled. Two
independent binders could override each other's thread masks. This feature sets
CPU affinity only; it does not set NUMA memory policy or exclude operating-system
threads, interrupts or other applications from worker CPUs.

## Multiple engines on one host

Independent launchers (including P/D roles) **must receive disjoint CPU sets**
from the deployment system. Device visibility alone does not reserve host CPUs.
Split whole physical cores, keeping SMT siblings together, then apply the same
reserve percentage inside each role's cpuset. Match the role CPU budgets to its
worker count. TokenSpeed partitions each role; it is not a host-wide CPU allocator.

## Verification

Startup logs report every worker's NPU ordinal, NUMA node and complete CPU mask.
Check `/proc/<pid>/task/<tid>/status` for the native control/forward and runtime
threads. Compare cold starts with binding disabled/enabled, then warm every
actual batch shape before measuring. Keep model weights, concurrency, request
inputs, prefix-cache state and runtime settings identical. Compare throughput,
TTFT, TPOT and total elapsed time over repeated alternating runs; affinity alone
does not guarantee a performance improvement.

References:

- [CANN device-ID semantics](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta1/API/runtimeapi/aclcppdevg_03_2060.html)
- [DCMI physical-chip mapping](https://www.hiascend.com/doc_center/source/zh/HDK/2610/A3/A3DCMI/dcmia3_118.html)
- [A3 CPU-affinity support matrix](https://www.hiascend.com/doc_center/source/zh/HDK/2610/A3/A3DCMI/dcmia3_132.html)
