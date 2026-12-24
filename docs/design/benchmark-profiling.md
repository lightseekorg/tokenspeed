# Op, Layer, and Model Utilization Profiling

TokenSpeed supports opt-in op-, layer-, and model-level MFU, estimated MBU, and communication utilization profiling across two in-process backends that share the same analytical cost rules and per-rank hardware profiles:

| Backend | Mode | Output |
| --- | --- | --- |
| `torch` | Eager (`--enforce-eager`, `CPU`+`GPU`) | Annotated `.trace.json.gz` + `rank-N.torch-utilization.json` |
| `cupti` | In-process CUDA Graph + Eager (no external CLI) | Perfetto `rank-N.cupti.trace.json.gz` + `rank-N.cupti-utilization.json` |

## Collection & Op Registration

- Register ops with `profile=OpProfile(cost_rule="...")` or `@profile_function(...)`; built-in profiles and verified engine contracts apply automatically to built-in `tokenspeed_kernel` registrations only (plugin overrides remain unannotated unless they declare their own profile).
- Bind layer scopes with `session.watch_module(mod, layer_id=i, name=..., model_name=...)` (`layer_id=None` reserved for root `Model` scopes; `model_name` disambiguates Target vs. Draft layers sharing `layer_id=0..N-1`). Sessions cannot nest; stateful kernel classes are unsupported.
- Record host scalars in `scalar_args`, runtime route decisions via `current_op_metadata()`, and dynamic GPU int32/int64 geometry via `integer_tensor_args` or `record_integer_selection(...)` (staged asynchronously into bounded pinned memory without host sync, and tagged inside `observer_scope()` so profiler helper kernels/copies are classified as `observer_overhead` and excluded from model timing and uncovered-kernel accounting).

## Runtime Configuration (`TOKENSPEED_TIMELINE_CONFIG`)

Set `TOKENSPEED_TIMELINE_CONFIG` to a JSON file path before launching the engine:

```json
{
  "run_id": "decode-01",
  "output_dir": "/tmp/decode-01",
  "hardware": "docs/hardware-profiles/nvidia-h200-sxm-141gb.yaml",
  "layers": "model.layers",
  "start_step": 1,
  "num_steps": 8,
  "max_scopes": 8192,
  "max_metadata_bytes": 1048576,
  "metadata_slots": 8,
  "hbm_policy": "logical_io_once",
  "backend": "cupti"
}
```

- **`backend: "cupti"`**: Captures CUDA Graph node IDs and clone maps in-process via CUPTI Activity API, attributes both CUDA Graph replays and eager steps to Perfetto `Op`/`Layer`/`Model` tracks without launching `torch.profiler` Kineto (avoiding CUPTI subscriber conflicts).
- **`backend: "torch"`**: Requires `--enforce-eager` and `activities=["CPU", "GPU"]`. `Profiler.stop_profile()` overlays `Op`/`Layer`/`Model` MFU/MBU tracks onto the exported Chrome trace.

## Hardware Profiles (`docs/hardware-profiles/`)

Select the YAML matching the actual GPU SKU, memory capacity, and form factor (H800 PCIe/SXM 80 GB, H200 SXM 141 GB). Profiles are validated against the active CUDA device and MIG state (`tokenspeed-kernel[profiling]` installs `PyYAML` and `nvidia-ml-py`). Where a peak, engine contract, or traffic proof is absent, the corresponding metric is reported as unavailable with an explicit reason rather than inferred from storage dtype.

## Cost Rules & Metric Conventions

`CostRegistry` evaluates analytical rules post-collection; parent scopes aggregate recorded descendant ops once using explicit recorded ancestry (never timestamp overlap). GPU duration `T` is the wall-clock GPU span `[first_start, last_end]` including gaps (with non-overlapped `observer_overhead` excluded).

| Metric | Formula / Contract |
| --- | --- |
| `mfu_total` | `sum(useful_flops_c / peak_flops_c) / T` across verified engine contracts |
| `estimated_mbu` | `logical_io_once_bytes / (hbm_peak_bytes_per_s * T)` (excludes workspace/reloads/padding) |
| `AlgBW` / `BusBW` | `S / T`; BusBW scales by `(P-1)/P` (AG/RS) or `2*(P-1)/P` (AR) |
| `Est.CommBWUtil` | `max(TX_rate / peak, RX_rate / peak)` for verified directional models (e.g. MNNVL 1-shot/2-shot) |

Additional offline post-processing diagnostics (zero runtime overhead):
- **Hopper PDL & Multi-Stream Overlap**: Detects same-stream PDL overlap (`pdl_wait_ns`, `exclusive_gpu_duration_ns`, `exclusive_mfu`, `exclusive_mbu`) on ops and multi-stream `concurrent_overlap_ns` on Layer/Model scopes.
- **MoE Sub-Stage Breakdown**: Classifies `moe.experts` kernels into `gemm`, `quant`, `prefix_sum`, `activation`, `expand`, `finalize`, and `other`, reporting per-substage durations, `gemm_only_mfu`, `intermediate_hbm_bytes`, and `total_estimated_mbu`.
- **Multi-Engine Roofline**: For composite fused ops with multiple `compute_components`, emits `ideal_time_ns_by_resource`, `bottleneck_resource`, and `roofline_efficiency`.

Useful-work conventions:
- **Dense / FP8 / NVFP4 / MV / Grouped GEMM**: `2*M*N*K` (unpacked logical `K` for NVFP4); includes scales/bias/alpha IO.
- **Attention (FlashAttn, FlashMLA, DSA, MHA decode)**: `2*Hq*visible_pairs*(Dqk+Dv)` using exact causal/window/sink bounds; touched KV rows counted separately under `logical_io_once`.
- **Grouped MoE**: `6*A_local*d_group*I_useful` from actual local route IDs and unique selected experts.
- **RMSNorm / Conv1d / GDN / QKV split / Cache copy / Sampling**: exact active-row FLOP and boundary IO models; masked/padded rows excluded from useful work.

## Communication Evidence

Communication capacity matching gathers lightweight per-rank host, device UUID, NVML active NVLink port/version, and NVSwitch topology metadata once in memory at startup and tags each collective op with its selected backend, workspace, algorithm, and protocol (NCCL, Triton RSAG multimem, TRT-LLM IPC Lamport, and TRT-LLM MNNVL one-shot/two-shot). Missing, single-rank, or mismatched rank/link evidence leaves communication utilization `N/A` while preserving independent compute and HBM metrics.
