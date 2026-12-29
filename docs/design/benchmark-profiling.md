# Op, Layer, and Model Utilization Profiling

TokenSpeed supports opt-in op-, layer-, and model-level MFU, estimated MBU, and communication utilization profiling through one unified in-process `TimelineBackend` path (in-process CUPTI Activity on NVIDIA CUDA covering both CUDA Graph and eager execution, with external plugin registration for other accelerators such as Ascend NPU).

## Collection & Op Registration

- Register ops with `profile=OpProfile(cost_rule="...")` or `@profile_function(...)`; built-in profiles and verified engine contracts apply automatically to built-in `tokenspeed_kernel` registrations only (plugin overrides remain unannotated unless they declare their own profile).
- Bind layer scopes with `session.watch_module(mod, layer_id=i, name=..., model_name=...)` (`layer_id=None` reserved for root `Model` scopes; `model_name` disambiguates Target vs. Draft layers sharing `layer_id=0..N-1`).
- Record host scalars in `scalar_args`, runtime route decisions via `current_op_metadata()`, and dynamic GPU int32/int64 geometry via `integer_tensor_args` or `record_integer_selection(...)` (tagged inside `observer_scope()` so profiler helper work is excluded from model timing and uncovered-kernel accounting).

## Runtime Usage (`--enable-utilization-profiler` + `/start_profile`)

Launch the server (e.g. a single canary replica) with `--enable-utilization-profiler`:

```bash
python -m tokenspeed.launch_server ... --enable-utilization-profiler
# Optional overrides:
#   --utilization-hardware-profile docs/hardware-profiles/nvidia-h200-sxm-141gb.yaml
#   --utilization-profiler-ranks 0
#   --utilization-capture-graph-snapshots   # opt-in full in-graph integer snapshots
```

- At startup, TokenSpeed auto-matches the active GPU against `docs/hardware-profiles/`, captures static CUDA Graph node ownership with **zero in-graph observer GPU nodes and zero snapshot VRAM by default**, and immediately calls `cuptiUnsubscribe()` so idle serving runs unchanged.
- Trigger collection on demand via `/start_profile` with `activities: ["UTILIZATION"]` (passing `output_dir`, `profile_id`, `start_step`, and `num_steps` per window), and finish with `/stop_profile` (or automatically after `num_steps`). Exports run asynchronously on a background thread using atomic temp-file replacement to `rank-N.<profile_id>.cupti.{trace.json.gz,utilization.json}`.
- Because `cuptiUnsubscribe()` releases the process subscriber slot after graph capture, separate `/start_profile` windows alternate cleanly between `activities: ["UTILIZATION"]` (CUPTI) and `activities: ["CPU", "GPU"]` (native `torch.profiler`) without restarting the server.

## Hardware Profiles (`docs/hardware-profiles/`)

Built-in YAML profiles cover H800 PCIe/SXM 80 GB and H200 SXM 141 GB and are validated against the active CUDA device and MIG state (`tokenspeed-kernel[profiling]` installs `PyYAML` and `nvidia-ml-py`). Where a peak, engine contract, or traffic proof is absent, the corresponding metric is reported as unavailable with an explicit reason rather than inferred from storage dtype.

## Cost Rules & Metric Conventions

`CostRegistry` evaluates analytical rules post-collection; parent scopes aggregate recorded descendant ops once using explicit recorded ancestry (never timestamp overlap). GPU duration `T` is the wall-clock GPU span `[first_start, last_end]` including gaps (with non-overlapped `observer_overhead` excluded).

| Metric | Formula / Contract |
| --- | --- |
| `mfu_total` | `sum(useful_flops_c / peak_flops_c) / T` across verified engine contracts |
| `estimated_mbu` | `logical_io_once_bytes / (hbm_peak_bytes_per_s * T)` (excludes workspace/reloads/padding) |
| `AlgBW` / `BusBW` | `S / T`; BusBW scales by `(P-1)/P` (AllToAll/AG/RS) or `2*(P-1)/P` (AR) |
| `Est.CommBWUtil` | `max(TX_rate / peak, RX_rate / peak)` for verified directional models (e.g. MNNVL 1-shot/2-shot, Lamport A2A) |

Additional offline post-processing diagnostics (zero runtime overhead):
- **Hopper PDL & Multi-Stream Overlap**: Detects same-stream PDL overlap (`pdl_wait_ns`, `exclusive_gpu_duration_ns`, `exclusive_mfu`, `exclusive_mbu`) on ops and multi-stream `concurrent_overlap_ns` on Layer/Model scopes.
- **MoE Sub-Stage Breakdown**: Classifies `moe.experts` kernels into `gemm`, `quant`, `prefix_sum`, `activation`, `expand`, `finalize`, and `other`, reporting per-substage durations, `gemm_only_mfu`, `intermediate_hbm_bytes`, and `total_estimated_mbu`.
- **Multi-Engine Roofline**: For composite fused ops with multiple `compute_components`, emits `ideal_time_ns_by_resource`, `bottleneck_resource`, and `roofline_efficiency`.

Useful-work conventions:
- **Dense / FP8 / NVFP4 / MV / Grouped GEMM**: `2*M*N*K` (unpacked logical `K` for NVFP4); includes scales/bias/alpha IO.
- **Attention (`mha_varlen`, `mla_decode`, `flashmla_decode`, `dsa`)**: QK and PV matmul FLOPs over actual visible KV tokens; excludes softmax/scaling/padding.
- **Conv / Linear Attention / Norms / Activations**: Exact useful elementwise or recurrence FLOPs mapped to verified SIMT or Tensor Core peaks.
