# Ascend worker CPU affinity

TokenSpeed binds each worker's main thread to the CPU set reported for its NPU.
New threads inherit that mask. Existing PTA/HCCL threads are not rebound, and
this does not set a NUMA memory-allocation policy or reserve exclusive CPU cores.
Workers sharing the same NUMA domain may share CPUs, as in the NVIDIA path.

The existing switch controls this optimization and defaults to enabled:

```bash
export TOKENSPEED_NUMA_AWARE_WORKER_AFFINITY=true
# Launch TokenSpeed with your usual model and parallelism arguments.
```

Set it to `false` to disable automatic binding. An existing restricted CPU mask
(taskset, numactl or a container CPU set) is preserved. An explicit PTA
`CPU_AFFINITY_CONF` also takes precedence on NPU. The CUDA/ROCm behavior is
unchanged; no Ascend libraries are loaded by their platform detection paths.

## Device mapping and supported topology

```text
Torch-visible device ordinal
  -> ACL physical chip ID (including visibility/container remapping)
  -> DCMI card ID + chip ID
  -> DCMI CPU affinity ranges
  -> existing TokenSpeed worker-affinity entry point
```

| Configuration | CPU selection |
| --- | --- |
| 910B + x86 | Driver-reported ranges, including non-contiguous SMT siblings |
| 910B + ARM | Driver-reported ranges; no assumed socket/core count |
| 910C with CPU affinity support | Driver-reported ranges for the mapped chip; no card-to-chip arithmetic |
| 910C without CPU affinity support | Skip automatic binding; retain the existing CPU mask |

The driver must expose `libdcmi.so`, and CANN must expose `libascendcl.so` to the
worker. The lookup uses `aclrtGetPhyDevIdByUserDevId`, or its older equivalent
`aclrtGetPhyDevIdByLogicDevId`, plus `dcmi_get_card_id_device_id_from_phyid` and
`dcmi_get_affinity_cpu_info_by_device_id`. It runs after PTA initializes ACL;
TokenSpeed does not initialize/finalize a separate ACL session.

Some A3 SuperPoD products do not support the DCMI CPU-affinity query. Missing
libraries/APIs, unsupported queries and NPU affinity-setting errors log a
warning and leave the worker unbound. The implementation does not invent a
mapping or select CPUs from another NUMA node.

## Verification

Compare the startup binding log with `npu-smi info -t topo` and inspect the
worker's `Cpus_allowed_list` in `/proc/<pid>/status`. To inspect individual
threads, read `/proc/<pid>/task/<tid>/status`. Test visible-device reordering in
a fresh process; changing visibility after initializing ACL is unsupported.
Measure throughput and latency with the switch on and off before adopting a
performance conclusion for a particular machine/model.

References:

- [CANN device-ID semantics](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta1/API/runtimeapi/aclcppdevg_03_2060.html)
- [DCMI physical-chip mapping](https://www.hiascend.com/doc_center/source/zh/HDK/2610/A3/A3DCMI/dcmia3_118.html)
- [A3 CPU-affinity support matrix](https://www.hiascend.com/doc_center/source/zh/HDK/2610/A3/A3DCMI/dcmia3_132.html)
