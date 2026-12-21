# Op, layer and model profiling

Use Torch Profiler for eager inspection or Nsight Systems for native activity,
communication and CUDA Graph. Both use the same costs and per-rank hardware peaks.

## Collection

- Register an op with `profile=OpProfile(cost_rule="...")` or use
  `wrap_op_for_profiling` with a KernelSpec. Use `None` for metadata only.
  The outer op owns nested calls and must account for their combined work.
- Use `bind_layer` or `watch_module` for layer scopes and `layer_id=None`
  for the model. Use unique iteration IDs on a single thread. Sessions cannot
  nest. Stateful kernel classes cannot be profiled.
- Record touched arguments including in-place outputs. Dotted paths address
  stored fields, dictionaries or named tuples. Declare host values in
  `scalar_args` and record actual route decisions with `current_op_metadata()`.
- Use `integer_tensor_args` for contiguous 1D/2D int32 or int64 geometry
  (4096 elements by default, 8192 for routes). CPU values are immediate.
  Standalone NVTX stages GPU values in pinned memory (1 MiB default), synchronizes
  at window end if needed and raises on overflow. Serving uses the existing
  result event and records missing metadata on overflow.

## View a Torch trace

For an eager model with profiled ops, supply its cost registry and the hardware
profile for the recording device. Choose the actual H20 memory capacity (96 or
141 GB), H800 form factor (PCIe or SXM), or H200 SXM 141 GB in
`docs/hardware-profiles/`.

```python
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenspeed_kernel.op_profile import ProfileSession
from tokenspeed_kernel.profile_utilization import annotate_torch_trace
from tokenspeed_kernel.profile_utilization import HardwareProfile

hardware = HardwareProfile.from_file(
    "docs/hardware-profiles/nvidia-h20-141gb.yaml"
).validate_cuda_device(torch.device("cuda:0"))
session = ProfileSession(run_id="demo", model_id="model", rank=0, backend="torch")
# Single-rank decode with one query per request.
geometry = dict(logical_batch=batch_size, query_width=1, attention_tp_size=1, dcp_size=1)
with ExitStack() as stack, torch.profiler.profile() as prof:
    stack.enter_context(session.watch_module(model, layer_id=None, name="Model"))
    for i, layer in enumerate(model.layers):
        stack.enter_context(session.watch_module(layer, layer_id=i, name=f"Layer{i}"))
    with session.iteration(iter_id=0, metadata=geometry):
        model(*inputs)

prof.export_chrome_trace("raw.json")
trace = annotate_torch_trace(
    session.report(costs=costs), json.loads(Path("raw.json").read_text()), hardware
)
Path("annotated.json").write_text(json.dumps(trace, allow_nan=False))
```

Use the actual batch and parallel dimensions for each iteration. CUDA lengths
and routing IDs are copied asynchronously and resolved when building the report.
Open `annotated.json` in Perfetto. Op, Layer and Model tracks span the first
through last GPU activities correlated to launches in each CPU scope. Unmatched
scopes retain diagnostics in `tokenspeed.scopes` and get no synthetic GPU event.
The raw events remain intact.

Both Torch and Nsight labels compare ideal compute, estimated HBM and applicable
communication times over the same GPU interval. The largest fraction indicates
a likely limit. AI divides useful FLOPs by estimated HBM bytes. A logical IO
estimate cannot measure cache hits. Missing required peaks or traffic evidence
leave the corresponding comparison unavailable.

## Cost analysis

`CostRegistry` evaluates rules after collection. Each parent counts recorded
descendant ops once. Check coverage and missing reasons before using totals.
The GPU interval `T` includes gaps. CPU bookkeeping time and summed kernel
durations cannot substitute for this interval.

| Field | Definition |
| --- | --- |
| `useful_flops_per_second` | Useful work divided by T in seconds |
| `estimated_hbm_bytes_per_second` | Modeled HBM bytes divided by T |
| `mfu_total` | Sum of useful FLOPs divided by their respective engine peaks, divided by T |
| `estimated_mbu` | Estimated HBM bytes divided by peak bytes/s and T |
| `mfu_total_known` | Partial contribution when some positive work lacks a proven engine |

`logical_io_once` counts touched boundary reads and writes once per rule.
It excludes workspace, reloads, protocol bytes and untouched capacity.
Host-mapped reads are separate. Rates require timing but can be reported
without peaks. Ratios are uncapped. Zero-FLOP ops need no compute peak.
Do not average child ratios or multiply a rank's peak by the world size.

### Useful work conventions

| Rule | Work and IO assumptions |
| --- | --- |
| Dense, block/scaled FP8, NVFP4, MV/router and grouped GEMM | `2*M*N*K` per batch/group (using logical unpacked `K` for packed NVFP4). Include scales, alpha, bias and output dtype bytes. Activation quantization is separate. |
| FP8 token-group quantization | One FP32 rescale per input element. Count output and FP32 scales for groups of 128. Exclude temporary scale layouts. |
| RMSNorm | `4*N`, or `5*N` with residual add. Exclude per-row scalars and rsqrt. Count in-place writes. |
| Causal depthwise convolution | `2*T*C*W` across packed channels. Count W−1 live history elements per channel and sequence on read and write. An output-bank pad source of −1 only reads the index. |
| Gated delta recurrence | `T*H*(7*Dk*Dv+Dv)` equivalent FLOPs. Count state reads and writes only for valid slots. A negative source seeds zero and a negative destination suppresses storage. |
| NoPE prologue and cache copies | Zero model FLOPs. Count touched slices and indices, including repeated accesses. |
| Attention | `2*Hq*pairs*(Dqk+Dv)` per request for QK and PV. Use query heads for GQA. Exclude softmax and projections. |
| Attention state merge | `3*N` over values. Read both value/LSE pairs and write the merged pair. |
| Grouped experts | `6*A_local*d_group*I_useful` using local route instances. Count weights and scales by unique selected expert. |

Lower-right causal pairs for K ≥ Q equal `Q*K-Q*(Q-1)/2`. Flattened lengths
already include causality. Count FlashMLA latent rows once per request plus
touched page entries and lengths. Use real routed IDs, pre-padding intermediate
size and scale shapes for experts. Missing scales leave FLOPs known and MBU unknown.

## Communication bandwidth and FLOP conventions

For group size P and full array S bytes, AlgBW is S/T. BusBW multiplies it
by (P−1)/P for AllGather and ReduceScatter, twice that for AllReduce.
Use full gathered output for AllGather and full input for reductions. Sum
compatible buffers once over the parent span. Mixed groups remain unavailable.
See [communication capacity and Op bandwidth](#communication-capacity-and-op-bandwidth) for
directional capacity, including fused RMSNorm.

## Native Nsight timeline

Ensure `nvtx==0.2.17` is installed (included in CUDA installs or `tokenspeed-kernel[nvtx]`). Run the eager driver under
Nsight Systems 2026.5+ with `--trace=cuda,nvtx`. Use a fresh session with
`backend="nvtx"`. The timeline uses process/thread identity and a numeric
payload in the TokenSpeed domain. It records no CUDA Events for timing.

```python
with NvtxTimeline(
    session, costs=costs, hardware=hardware,
    stream=torch.cuda.current_stream(), max_scopes=128,
    output=metadata_path,
):
    with session.iteration(iter_id=0):
        result = layer(inputs)
```

After `nsys profile` finishes the report, run the single analysis command:

```bash
python -m tokenspeed_kernel.profile_nsys \
  --nsys /path/to/nsys --report timeline.nsys-rep \
  --metadata rank-0.metrics.json --output rank-0.nsight.json
```

The sidecar starts with `pending_nsight`. The CLI exports SQLite and the
official [GPU projection](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html#nvtx-gpu-proj-trace).
Read `device_analysis.scopes` for GPU timing. Keep the original capture
and metadata together. The native writer checks the capture SHA256.

Use the [offline writer](#native-report-annotations)
to add annotated lanes. Set `TOKENSPEED_TEST_NSYS` for GPU tests.

## Runtime collection (`torch.profiler` and Nsight Systems)

Set `TOKENSPEED_TIMELINE_CONFIG` to the path of a JSON file like this one.
Use the actual decoder ModuleList path for `layers`, select the hardware
profile for the current rank, and set `backend` explicitly to `"torch"`
(for `torch.profiler` timeline MFU/MBU annotations, requires `--enforce-eager`
and `activities=["CPU", "GPU"]`) or `"nvtx"` (for Nsight Systems eager or
CUDA Graph collection).

```json
{
  "run_id": "decode-01",
  "output_dir": "/tmp/decode-01",
  "hardware": "docs/hardware-profiles/nvidia-h20-96gb.yaml",
  "layers": "model.layers",
  "start_step": 1,
  "num_steps": 8,
  "max_scopes": 8192,
  "hbm_policy": "logical_io_once",
  "backend": "torch"
}
```

With `"backend": "torch"`, `Profiler.stop_profile()` automatically overlays
`Op`, `Layer`, and `Model` tracks with MFU, estimated MBU, arithmetic
intensity, and roofline labels onto the exported `.trace.json.gz` (in both
event names and structured `args`) and writes `rank-{rank}.torch-utilization.json`
for downstream RSI analysis.

For Nsight Systems (`"backend": "nvtx"`), omit `cuda_runtime_library` and
`cupti_library` for eager-only runs, or add them for CUDA Graph runs under
`nsys profile --trace=cuda,nvtx --cuda-graph-trace=node`:

```json
{
  "run_id": "decode-01",
  "output_dir": "/tmp/decode-01",
  "hardware": "docs/hardware-profiles/nvidia-h20-96gb.yaml",
  "layers": "model.layers",
  "start_step": 1,
  "num_steps": 8,
  "max_scopes": 8192,
  "hbm_policy": "logical_io_once",
  "backend": "nvtx",
  "cuda_runtime_library": "/path/to/libcudart.so",
  "cupti_library": "/path/to/libcupti.so"
}
```

The CUDA and CUPTI paths must resolve to the libraries in use. Keep full
process node tracing with `--capture-range=none` so capture and clone
relationships survive. Start the requested window with `Engine.start_profile`
after warmup. Use a new run ID and output directory for each window.

Graph capture records scope parents and node IDs once. Replay uses no
per-op Python hooks. The collector retains bounded integer snapshots until
the exact result event. Size each slot with `max_metadata_bytes` and set
`metadata_slots` for in-flight results. For example, 48 layers of 472×12
int32 route IDs alone require 1,087,488 bytes. Exhaustion records a drop.
`stop_profile()` flushes CPU-ready metadata. Check unresolved results,
`dropped_metadata` and `writer_error` before trusting coverage.

Keep rank configs, capture files, replay JSONL, metadata binaries, eager
sidecars and window manifests together. Use `device_ready_sequence` for
ready order. A late ForwardId binding can follow the result. See [offline CUDA graph replay analysis](#offline-cuda-graph-replay-analysis)
for the exact joins, per-replay cost reconstruction and coverage checks.

## Hardware profile selection and provenance

Choose a YAML file in `docs/hardware-profiles/` that matches the GPU SKU,
memory capacity, form factor and partition. MIG requires separately sourced
peaks. Legacy four-field files remain unverified. Install the profiling extra for YAML.
`HardwareProfile.from_selection` accepts a path or `TOKENSPEED_PROFILE_HARDWARE`.
Runtime requires the hardware field. Offline overrides must match the captured
contents and SHA256. Use documented dense engine peaks and decimal bandwidth.

## Selected leaf identity and versioned diagnostic costs

Pass the actual callable to `record_selected_kernel(name, solution, implementation=leaf)`.
A reviewed `@profile_engine_contract` identifies only that callable. Multiple leaves
require disjoint compute components summing to the useful work. Tensor dtype alone
cannot prove an engine. See [offline CUDA graph replay analysis](#offline-cuda-graph-replay-analysis).

## CPU validation

Run from the repository root in the project's Python environment. The shared
test configuration imports vendor modules, so a CPU-only run supplies an explicit
platform description before pytest loads it. This replaces device discovery;
the tensors and arithmetic still run on CPU.

```bash
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=tokenspeed-kernel/python python - <<'PY'
import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo

Platform.override(PlatformInfo(
    vendor="nvidia", arch_version=ArchVersion(9, 0),
    device_name="CPU test fixture", device_count=0,
    total_memory=0, memory_bandwidth=0, sm_count=0,
    max_threads_per_sm=0, max_shared_memory_per_sm=0,
))
status = pytest.main([
    "tokenspeed-kernel/test/test_profile_graph.py",
    "tokenspeed-kernel/test/test_profile_utilization.py", "-q",
])
assert not torch.cuda.is_initialized()
raise SystemExit(status)
PY
```

## Offline CUDA graph replay analysis

`tokenspeed_kernel.profile_nsys` consumes the runtime graph collector's actual
per-replay artifacts. It exports the completed Nsight report with the matching
`nsys` version and produces rank-local Model, Layer and Op metrics. Analysis
runs on CPU and does not initialize CUDA or import model execution.

```sh
python -m tokenspeed_kernel.profile_nsys \
  --nsys /path/to/nsys --report run.nsys-rep \
  --graph-replays run/rank-0.replays.jsonl \
  --graph-window run/rank-0.window.json \
  --hbm-policy logical_io_once \
  --cost-provider builtin --output graph-metrics.json
```

Use the same Nsight version as capture. Keep the original paths of the
capture files, binary payloads, replay index and window. The CPU analyzer
checks fingerprints, lengths, identity, slot generation, dtype and bounds,
then recomputes costs with each replay's lengths and route IDs. Include
speculative work even for rejected tokens.

Select `--cost-provider builtin` or name a trusted CPU-safe extension
`my_model.profiling:register_costs` taking `(registry, *, hbm_policy)`.
Only the user selects code to import. Python callers can pass a CostRegistry
to `finalize_graph_nsight` or `registry=None` for builtins. Keep all ranks'
config, communication and MNNVL allocation JSON alongside the window.
`provenance.sealed_communication_sources` records the verified inventory.
See [communication capacity and Op bandwidth](#communication-capacity-and-op-bandwidth).

### Attribution and metric coverage

- Match one NVTX range on the recorded process and thread to exactly one
  cudaGraphLaunch and its runtime correlation ID. Follow explicit same-process
  clone parents to captured CUPTI nodes. Reject cycles or conflicting parents.
- Only proven Empty, WaitEvent and EventRecord nodes (5/6/7) may lack activity.
  Capture caches node types once. Exclude observer copies. Eager uses native
  NVTX projection. Neither path infers ownership from temporal overlap.
- Charge descendants once by recorded ancestry. GPU span includes gaps.
  Duration sum and union are diagnostics. Work outside Model affects whole-graph
  coverage only. Missing nodes, costs or invalid timing invalidate affected scopes.
- Dropped steps leave valid steps usable but coverage partial. Unresolved
  results, writer failures or unexplained counts invalidate the window.
  For valid joins, unknown engine, memory or communication evidence affects
  the corresponding metric independently. Native verification requires coverage.

### Native report annotations

The offline writer requires the actual report target selected from the matching
`ImportNvtxt --cmd info -i REPORT` metadata. Supply its `Hw:Vm` ID explicitly;
there is no assumed target such as `0:0`.

```sh
python -m tokenspeed_kernel.profile_native_report \
  --report run.nsys-rep --metrics graph-metrics.json \
  --output annotated.nsys-rep --nsys /path/to/nsys \
  --import-nvtxt /path/to/ImportNvtxt --target-id HW:VM
```

Use a fresh output path. The writer adds synthetic lanes by rank and nesting
level, omits scopes without GPU intervals and retains N/A reasons.
The `.nvtxt` sidecar preserves labels and boundaries.

After importing, the writer exports both reports and verifies all original
CUPTI and graph-clone columns exactly. Original NVTX measurements retain their
complete non-`eventId` multiset and referenced `StringIds`. Only the export-local
integer-primary-key `NVTX_EVENTS.eventId` may change; equivalent duplicate rows
retain complete audited locator sets. Existing derived ranges and every added
label/timestamp must also match. A new `.verification.json` records the audit.
The source report and metadata are never overwritten.

## Communication capacity and Op bandwidth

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

### Known unmodeled communication

Add `comm_unavailable_reason: <reason>` to OpCost assumptions for known
communication without modeled traffic. Native labels show `Comm=N/A` with
the deduplicated reason. This creates no traffic or denominator and leaves
independent compute and HBM estimates intact.

### Capacity entry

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

### Required OpRecord host metadata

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

### H800 evidence and remaining selection

See the [H800 SXM profile](../hardware-profiles/nvidia-h800-sxm-80gb.yaml) for sources and exact
board predicates. Eight active NVLink 4 ports at 25 GB/s provide a directional
200 GB/s reference. The 26.562 GB/s status rate verifies link state only.
Keep raw NVML enums distinct from generation numbers. Use the exact ordered
ranks, PCI identities, topology, placement and route evidence for every rank.

### MNNVL one-shot directional payload model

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

### MNNVL two-shot directional payload model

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

Two-shot is bound offline using the [capture inventory](#offline-cuda-graph-replay-analysis), verified
all-rank CUDA peer/multicast allocations and the exact owned eager kernel
activity. The kernel's pattern, dtype, group size and launch geometry must
agree with the recorded Op and input shape. An unmatched route, missing
native evidence or missing endpoint capacity leaves utilization N/A.

The `profiling` extra includes `PyYAML` and `nvidia-ml-py>=13.580.82` (`pynvml`).
Optional driver/NVML capabilities are probed once at configured startup. An
unsupported query or absent optional API records an unavailable reason and
leaves communication normalization N/A; it does not change execution backend.
Link state is sampled at startup. Recapture after a link change.
