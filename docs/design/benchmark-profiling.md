# Op, Layer, and Model Utilization Profiling

TokenSpeed supports opt-in op-, layer-, and model-level MFU, estimated MBU, and communication utilization profiling across three backends that share the same analytical cost rules and per-rank hardware profiles:

| Backend | Mode | Output |
| --- | --- | --- |
| `torch` | Eager (`--enforce-eager`, `CPU`+`GPU`) | Annotated `.trace.json.gz` + `rank-N.torch-utilization.json` |
| `cupti` | In-process CUDA Graph + Eager (no external CLI) | Perfetto `rank-N.cupti.trace.json.gz` + `rank-N.cupti-utilization.json` |
| `nvtx` | Nsight Systems 2026.5+ (`--trace=cuda,nvtx --cuda-graph-trace=node`) | Replay/eager sidecars analyzed offline via `profile_nsys` / `profile_native_report` |

## Collection & Op Registration

- Register ops with `profile=OpProfile(cost_rule="...")` or `@profile_function(...)`; built-in profiles and verified engine contracts apply automatically to built-in `tokenspeed_kernel` registrations only (plugin overrides remain unannotated unless they declare their own profile).
- Bind layer scopes with `session.watch_module(mod, layer_id=i, name=...)` (`layer_id=None` reserved for the root `Model` scope). Sessions cannot nest; stateful kernel classes are unsupported.
- Record host scalars in `scalar_args`, runtime route decisions via `current_op_metadata()`, and dynamic GPU int32/int64 geometry via `integer_tensor_args` or `record_integer_selection(...)` (staged asynchronously into bounded pinned memory without host sync).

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
- **`backend: "nvtx"`**: Emits TokenSpeed NVTX ranges (`nvtx==0.2.17`, installed via `tokenspeed-kernel[nvtx]`). For CUDA Graph runs, also supply `cuda_runtime_library` and `cupti_library` and capture under `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=none`.

## Hardware Profiles (`docs/hardware-profiles/`)

Select the YAML matching the actual GPU SKU, memory capacity, and form factor (H20 96/141 GB, H800 PCIe/SXM 80 GB, H200 SXM 141 GB). Profiles are validated against the active CUDA device and MIG state (`tokenspeed-kernel[profiling]` installs `PyYAML` and `nvidia-ml-py`). Where a peak, engine contract, or traffic proof is absent, the corresponding metric is reported as unavailable with an explicit reason rather than inferred from storage dtype.

## Cost Rules & Metric Conventions

`CostRegistry` evaluates analytical rules post-collection; parent scopes aggregate recorded descendant ops once using explicit recorded ancestry (never timestamp overlap). GPU duration `T` is the wall-clock GPU span `[first_start, last_end]` including gaps.

| Metric | Formula / Contract |
| --- | --- |
| `mfu_total` | `sum(useful_flops_c / peak_flops_c) / T` across verified engine contracts |
| `estimated_mbu` | `logical_io_once_bytes / (hbm_peak_bytes_per_s * T)` (excludes workspace/reloads/padding) |
| `AlgBW` / `BusBW` | `S / T`; BusBW scales by `(P-1)/P` (AG/RS) or `2*(P-1)/P` (AR) |
| `Est.CommBWUtil` | `max(TX_rate / peak, RX_rate / peak)` for verified directional models (e.g. MNNVL 1-shot/2-shot) |

Useful-work conventions:
- **Dense / FP8 / NVFP4 / MV / Grouped GEMM**: `2*M*N*K` (unpacked logical `K` for NVFP4); includes scales/bias/alpha IO.
- **Attention (FlashAttn, FlashMLA, DSA, MHA decode)**: `2*Hq*visible_pairs*(Dqk+Dv)` using exact causal/window/sink bounds; touched KV rows counted separately under `logical_io_once`.
- **Grouped MoE**: `6*A_local*d_group*I_useful` from actual local route IDs and unique selected experts.
- **RMSNorm / Conv1d / GDN / QKV split / Cache copy / Sampling**: exact active-row FLOP and boundary IO models; masked/padded rows excluded from useful work.

## Offline Nsight Systems Analysis (`backend: "nvtx"`)

Export and analyze an Nsight Systems report on CPU (no CUDA init required):

```bash
# Eager timeline
python -m tokenspeed_kernel.profile_nsys \
  --nsys /path/to/nsys --report timeline.nsys-rep \
  --metadata rank-0.metrics.json --output rank-0.nsight.json

# CUDA Graph replays
python -m tokenspeed_kernel.profile_nsys \
  --nsys /path/to/nsys --report run.nsys-rep \
  --graph-replays run/rank-0.replays.jsonl \
  --graph-window run/rank-0.window.json \
  --hbm-policy logical_io_once --cost-provider builtin \
  --output graph-metrics.json

# Optional native .nsys-rep synthetic lane annotation
python -m tokenspeed_kernel.profile_native_report \
  --report run.nsys-rep --metrics graph-metrics.json \
  --output annotated.nsys-rep --nsys /path/to/nsys \
  --import-nvtxt /path/to/ImportNvtxt --target-id HW:VM
```

## Communication Evidence

Communication capacity matching requires exact per-rank host, device UUID, topology, transport, backend, algorithm, protocol, and active NVLink port evidence (`rank-N.communication.json` and `rank-N.mnnvl-allocation-<sha>.json`) sealed against the run's SHA-256 inventory. Missing, single-rank, or mismatched evidence leaves communication utilization `N/A` while preserving independent compute and HBM metrics.
