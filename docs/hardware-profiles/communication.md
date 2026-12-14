# Communication capacity and Op bandwidth

Use [NCCL-tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
AlgBW and BusBW for effective collective bandwidth. Layer and Model can
aggregate compatible traffic over their own spans when ranks and capacities agree.
For one Op with matching route evidence, `scope_metrics` uses the full GPU
span, including gaps and fused compute, for all rates.

- `CommRefEff` divides BusBW by a matching normalized reference.
- `Est.CommBWUtil` uses the larger of modeled TX and remote RX rates divided
  by their respective directional peaks. Values above one carry a warning.
  IPC references alone cannot supply this metric.
- Missing, ambiguous, single-rank or failed evidence leaves utilization N/A.
  Profile snapshots include capacities and are checked offline against their SHA256.

## Known unmodeled communication

Add `comm_unavailable_reason: <reason>` to OpCost assumptions for known
communication without modeled traffic. Native labels show `Comm=N/A` with
the deduplicated reason. This creates no traffic or denominator and leaves
independent compute and HBM estimates intact.

## Capacity entry

Each entry requires these fields:

| Field | Meaning |
| --- | --- |
| `id` | Unique identifier in this selected hardware profile |
| `bytes_per_second` | Positive finite decimal byte/s, per rank, one direction |
| `bidirectional_bytes_per_second` | Optional symmetric endpoint total equal to twice the directional reference |
| `scope`, `direction`, `normalization` | `per_rank`, `one_direction`; normalization is `nccl_tests_bus_bytes` or `trtllm_mnnvl_oneshot_remote_payload` |
| `world_size` | Exact participating group size, at least two |
| `placement` | `single_node` or `multi_node` |
| `topology`, `transport`, `backend`, `algorithm`, `protocol` | Exact reviewed route tokens; no implicit wildcard or SKU fallback |
| `source_id`, `conversion_source_id`, `normalization_source_id` | IDs in the existing `sources` list |
| `published_value`, `published_unit`, `published_direction`, `published_scope` | Positive value; `byte/s` or `GB/s`; `one_direction` or `bidirectional_sum`; `per_rank` or `per_link` |
| `conversion_factor`, `conversion_reason` | 1 for one direction or 0.5 for a sourced symmetric bidirectional sum; reason explaining that conversion |
| `normalization_reason` | Explain why this directional bound matches the selected traffic model; equivalent BusBW reference efficiency is distinct from directional utilization |

`bytes_per_second` must equal `published_value * unit_scale *
conversion_factor`. For a `per_link` source, also multiply by the positive integer
`active_link_count`. Each rank must prove that count and match the configured
`required_link_rate_bytes_per_second` driver state. Such a source requires
`transport: nvlink` and a sourced `link_generation` such as `"4.0"`. Profiles
can select a documented raw `link_version` and `link_version_source_id`, or
specify `nvlink_board` as described below. The published per-link bandwidth
supplies the denominator.
Use the published directional rate for normalization and observed link rates
only to qualify the route.

## Required OpRecord host metadata

The backend records the route actually selected for this Op, using
`current_op_metadata()` within its existing outer semantic wrapper. Keep nested
record suppression: don't add a second cost record for internal communication.
All values below are JSON scalars or tuples of scalars; offline JSON lists are
accepted without changing ordered rank identity.

| `scalar_args` key | Required value |
| --- | --- |
| `comm_group` | Exact `CollectiveTraffic.group` identity, not just group size; the legacy `nccl:` identity prefix does not prove a transport |
| `comm_world_size`, `comm_ranks`, `comm_rank` | Actual group size, ordered global ranks, and this process's global rank |
| `comm_rank_hosts`, `comm_rank_device_uuids` | Ordered host identities and GPU UUIDs, aligned one-to-one with `comm_ranks`; devices must be distinct |
| `comm_scope`, `comm_direction`, `comm_normalization` | `per_rank`, `one_direction`, and the selected reviewed model; these define the analysis, not measured traffic |
| `comm_placement` | `single_node` or `multi_node`, checked against rank hosts |
| `comm_topology`, `comm_transport`, `comm_backend`, `comm_algorithm`, `comm_protocol` | Actual route tokens, matching exactly one capacity entry |
| `comm_transport_source`, `comm_topology_source`, `comm_placement_source`, `comm_route_source` | Nonempty references to immutable evidence from this run (content hash plus source/record locator recommended); a configured preference is not proof of selected transport |
| `comm_rank_active_link_counts`, `comm_rank_min_link_rate_bytes_per_second`, `comm_link_source` | Active count and minimum raw active-port rate (decimal byte/s) per ordered rank, with a hashed snapshot reference |
| `comm_rank_link_versions` | Raw driver values retained for audit and required by profiles that select a raw `link_version` |

Rebind dynamic observations per replay. Pass the resulting Op scalar arguments
as `communication_observation` with `scope_kind="op"`. An Op name, GPU SKU
or connected peers alone cannot establish the selected route.

## H800 evidence and remaining selection

See the [H800 SXM profile](nvidia-h800-sxm-80gb.yaml) for sources and exact
board predicates. Eight active NVLink 4 ports at 25 GB/s provide a directional
200 GB/s reference. The 26.562 GB/s status rate verifies link state only.
Keep raw NVML enums distinct from generation numbers. Use the exact ordered
ranks, PCI identities, topology, placement and route evidence for every rank.

## MNNVL one-shot directional payload model

For P ranks and S bytes of FP16/BF16 input, each rank multicasts S and
receives (P−1)S useful remote bytes. Exclude local replicas, flags, polling,
physical loopback, retransmissions and wire overhead. Retain per-direction
bytes, rates, capacities, ratios and bottleneck direction.

Require the actual CUDA symmetric allocator, peer pointers, multicast handle,
matching 16-byte aligned payload and pattern 0 (AR) or 1 (AR + residual +
RMSNorm). Save immutable `rank-N.mnnvl-allocation-SHA.json` receipts at
workspace creation or configured startup. No probing runs per replay.
See [CUDA symmetric memory](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemory.cu)
and [CUDA multicast](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html#multicast-support).

## MNNVL two-shot directional payload model

The reviewed kernel assigns token `t` to group-local rank `t % P`. Let `T`
be the number of tokens, `L` the bytes per token and `n_r` the number of
tokens owned by rank `r`. The kernel unicasts each input vector to its owner.
The owner reduces the inputs locally and stores one reduced vector through the
multicast mapping. Local owner stores and the owner's multicast replica do
not count as useful remote receive payload.

| Phase | TX payload at rank `r` | Remote RX payload at rank `r` |
| --- | --- | --- |
| Scatter | `(T-n_r)*L` | `(P-1)*n_r*L` |
| Reduced multicast | `n_r*L` | `(T-n_r)*L` |
| Total | `T*L` | `(T+(P-2)*n_r)*L` |

Two-shot is bound offline using the [capture inventory](../design/nsight-graph-analysis.md), verified
all-rank CUDA peer/multicast allocations and the exact owned eager kernel
activity. The kernel's pattern, dtype, group size and launch geometry must
agree with the recorded Op and input shape. An unmatched route, missing
native evidence or missing endpoint capacity leaves utilization N/A.

The `profiling` extra includes `PyYAML` and `nvidia-ml-py>=13.580.82` (`pynvml`).
Optional driver/NVML capabilities are probed once at configured startup. An
unsupported query or absent optional API records an unavailable reason and
leaves communication normalization N/A; it does not change execution backend.
Link state is sampled at startup. Recapture after a link change.
