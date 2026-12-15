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
141 GB) or H800 form factor (PCIe or SXM) in `docs/hardware-profiles/`.

```python
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenspeed_kernel.op_profile import ProfileSession
from tokenspeed_kernel.profile_torch import annotate_torch_trace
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
| Dense and block FP8 GEMM | `2*M*N*K` per batch. Include FP32 block scales and BF16 output for FP8. Activation quantization is separate. |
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
See [communication evidence](../hardware-profiles/communication.md) for
directional capacity, including fused RMSNorm.

## Native Nsight timeline

Install `tokenspeed-kernel[nvtx]` (nvtx 0.2.17). Run the eager driver under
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

Use the [offline writer](nsight-graph-analysis.md#native-report-annotations)
to add annotated lanes. Set `TOKENSPEED_TEST_NSYS` for GPU tests.

## Runtime graph collection

Set `TOKENSPEED_TIMELINE_CONFIG` to the path of a JSON file like this one.
Use the actual decoder ModuleList path for `layers` and select the hardware
profile for the current rank.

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
  "cuda_runtime_library": "/path/to/libcudart.so",
  "cupti_library": "/path/to/libcupti.so"
}
```

Omit the two library paths for eager-only runs. For CUDA Graph, use
`nsys profile --trace=cuda,nvtx --cuda-graph-trace=node`.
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
ready order. A late ForwardId binding can follow the result. See [offline Graph analysis](nsight-graph-analysis.md)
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
cannot prove an engine. See [offline cost providers](nsight-graph-analysis.md).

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
