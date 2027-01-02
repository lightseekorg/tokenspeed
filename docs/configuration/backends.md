# Backend selection

Use this reference to select attention, mixture-of-experts (MoE), communication,
and sampling kernels.

Set backend choices explicitly in production. Explicit selections keep
production behavior stable and make benchmark comparisons and regressions
easier to interpret. `auto` is useful for bring-up.

## Backend parameters

The following table lists the backend selection parameters and their purposes:

| Parameter | Purpose |
| --- | --- |
| `--attention-backend` | Attention kernel backend. Common values include `mha`, `fa3`, `fa4`, `triton`, `flashinfer`, `trtllm_mla`, and `tokenspeed_mla`. Names are checked against the backend registry at startup, after plugins load, so an installed plugin's backends are accepted too. On SM103 (B300/GB300), `fa4` ranks below every other attention kernel: naming it here or in `--drafter-attention-backend` selects it, and the default selection is unchanged. |
| `--drafter-attention-backend` | Attention backend for the speculative decoding drafter model; accepts the same names as `--attention-backend`. |
| `--enable-qsa-prefill-bf16-scratch` / `--disable-qsa-prefill-bf16-scratch` | On unified workers with FP8 E4M3 KV, eligible pure target prefills of 2048 to `--chunked-prefill-size` rows automatically read the cache directly on SM107. This requires BF16 queries, 16 or 24 query heads and two KV heads per rank, head dimension 256 and at most 512 selected four-token blocks per query. Grouped reduction can change rounding. Bitwise mode, batch-invariant collectives and an ordinary sparse-attention kernel override prevent automatic selection. Disable to keep ordinary prefill. Explicit enable also opts other supported SM100–SM107 layouts into a BF16 KV copy for one context plus one chunk, used when the context fits and spans at most 128 cache tokens per query row. Decode, verify, drafts and mixed batches keep their usual path. Disaggregated serving defaults to ordinary prefill. To opt in, enable on both workers. Decode reserves no scratch. |
| `--enable-ple-hot-cache` | Cache rows from offloaded PLE tables in GPU memory. Off by default. Requires a Qwen4-Exp target with PLE layers and PLE offloading. Unsupported targets and cache geometry fail at startup. See [Cache PLE table rows in HBM](../recipes/qwen3-8-flash-next.md#cache-ple-table-rows-in-hbm) for eligible formats, lookup sizes, and memory usage. |
| `--moe-backend` | MoE backend. |
| `--moe-cutlass-fused-finalize` / `--no-moe-cutlass-fused-finalize` | GEMM2 atomic expert combine for unquantized FP16/BF16 MoE on `flashinfer_cutlass`, and NVFP4 SiTU and MXFP4 ClampedRelu2 MoE on `flashinfer_cutedsl`, for both target and draft models. On by default and forced off by `--numerics rl-bitwise`. The fused reduction order is nondeterministic. |
| `--moe-mxfp4-fp8-activation` | Opt-in: run MXFP4 routed experts with FP8 activations. On Hopper this is the FlashInfer cutlass W4A8 MoE (faster than the default W4A16 kernel, a few percent of extra error on expert outputs). Applies to every MXFP4 expert layer, target and draft; startup fails where the selected MoE backend has no FP8-activation kernel for a layer, when a model's routed experts are not MXFP4, when the model pins another activation precision (Kimi-K3 on Hopper Marlin), or when the layer's SwiGLU is unclamped (the W4A8 FC2 scale relies on the clamp). |
| `--draft-moe-backend` | MoE backend for the speculative decoding draft model. |
| `--all2all-backend` | MoE all-to-all backend. |
| `--deepep-mode` | DeepEP mode: `auto`, `normal`, or `low_latency`. `auto` uses `low_latency` for decode batches and `normal` for prefill batches. `normal` reads its per-expert receive counts on the host, so it forces eager execution and disables CUDA graphs. |
| `--sampling-backend` | `flashinfer` (default on NVIDIA), `deepinfer` (default on Ascend), `greedy` (default on AMD), `triton`, or `sonic`. See [Sampling backends](#sampling-backends) for capabilities and migration. |
| `--disable-deepseek-v41-token-blacklist` | Allow DeepSeek V4.1 to generate BOS, PAD, and image control/placeholder token IDs `0, 2, 129262..129264`; these are masked by default. |

**Upgrading with FP8 QSA.** If you omit the flag on an eligible unified worker,
automatic direct reads reserve `chunked-prefill-size × local query heads × 512`
bytes for BF16 output, reducing the KV pool. The new prefill policy changes the
L3 and peer cache identity. Old prefixes cannot be reused, and workers with
different policies cannot share prefixes during a rolling upgrade. Use
`--disable-qsa-prefill-bf16-scratch` to keep the previous path and cache identity.

## Sampling backends

Platform defaults when `--sampling-backend` is omitted: `flashinfer` on NVIDIA,
`deepinfer` on Ascend NPU, and `greedy` on AMD.

- `flashinfer` (default on NVIDIA): temperature, top-k, and top-p on
  FlashInfer's batch stream (Philox keyed by batch row, per-slot CPU coin
  generators for verification). Supports fused small-K sampling/verification,
  chain/sparse-q/block/synthetic verification, packed dense verification for
  adaptive DFlash, recursive tree verification, non-adaptive sampled DSpark,
  and `--dp-sampling`. Silently ignores min-p, penalties, and logit bias;
  finite top-k must be below 128. Because draws depend on co-batch, `flashinfer`
  is not accepted under `--numerics rl-bitwise`.
- `deepinfer` (default on Ascend, opt-in on NVIDIA and AMD): per-request
  (seed, position) random streams for ordinary sampling, fixed-width dense
  chains, and adaptive DeepSeek V4.1 DSpark verification, with temperature,
  top-k, top-p, min-p, frequency/presence/repetition penalties, logit bias, and
  grammar masks. Top-k has no backend-specific cap; values above the vocabulary
  size select the whole vocabulary. Required for `--numerics rl-bitwise`
  (alongside `greedy`). Uses full vocabulary rows and slot-indexed count and
  bias tables, so budget their memory before increasing the request pool.

Other built-in backends:

| Backend | Scope |
| --- | --- |
| `greedy` | Default on AMD. Argmax and exact-match chain or tree verification. Request sampling filters and penalties do not apply. With a vocabulary-parallel head, it can gather only shard winners unless diagnostics need complete rows. |
| `triton` | Temperature, top-k and top-p sampling, dense or sparse chain verification, and recursive tree verification. Does not apply min-p, penalties or logit bias. Finite top-k must be below 128. Supports adaptive DFlash and experimental block verification. |
| `sonic` | NVIDIA fused sampling and chain verification with filters, penalties, bias and grammar. Unfiltered requests sample the whole vocabulary; filtered requests select among the top 128 candidates. BF16 candidates are ranked at BF16 resolution. Vocabulary-parallel heads gather shard candidates where possible. Uses slot-indexed count and bias tables; see CLI help for their memory cost. |

DeepInfer does not support trees, sparse selector verification, DP sampling,
synthetic acceptance or `--speculative-greedy-drafts`. Use `flashinfer`,
`greedy` or `triton` for trees, `flashinfer`, `triton` or `deepinfer` (dense
proposals) for adaptive DFlash, `flashinfer` or `triton` for experimental block
verification, and `flashinfer` (or a DP-capable plugin backend) for
`--dp-sampling`. Adaptive DeepSeek V4.1 DSpark accepts `deepinfer`, `greedy`,
or `sonic`. Unsupported combinations fail at startup; no alternate sampler is
selected automatically. Runtime plugins can register additional sampling
backends.

### Migrating sampling configurations

The built-in `flashinfer_full`, `triton_full` and `ascend_full` sampling
backends have been removed. Replace them in CLI, YAML, Python settings and
deployment templates with `deepinfer` (which provides min-p, penalties, logit
bias, and per-request streams). On Ascend NPU, omitting `--sampling-backend`
now selects `deepinfer` directly, and the `ascend_full`-only HF override
`npu_sampling_top_p_top_k_cap` is no longer read because DeepInfer has no
backend-specific top-k cap.

`flashinfer` remains the NVIDIA default and keeps its batch stream, fused
small-K kernels, block/synthetic/packed/tree verification, and `--dp-sampling`;
its `per-request` stream, `rl-bitwise` support, and sampled adaptive V4.1
DSpark path have been removed in favor of `deepinfer`. The `--sampling-stream`
CLI flag remains accepted for compatibility and is ignored (each backend owns
its own stream: `flashinfer` uses its batch stream; `deepinfer` and draft
proposals use per-request streams). Workloads using `--numerics rl-bitwise` or
needing batch-invariant sampling must select `--sampling-backend deepinfer` (or
`greedy`).

For native DeepSeek V4.1 DSpark with full sampling, pass
`--sampling-backend deepinfer` explicitly on NVIDIA and AMD (it is the default
on Ascend), or select `sonic` on NVIDIA or `greedy` for argmax. On Ascend,
model and attention support for packed queries is required in addition to the
DSpark sampler. The [adaptive DFlash framework](../design/npu-adaptive-verify.md)
has separate requirements.

Upgrade Prefill and Decode together with matching backend and numerical
settings. Changing samplers changes random streams and may change fixed-seed
outputs; recheck correctness and performance for the deployed configuration.
These removals apply only to the `*_full` sampling backends: `flashinfer`
sampling, FlashInfer attention, MoE and other compute backends keep their
existing names.

## Qwen cache layout

Qwen decoders use FlatKV by default. Each pipeline stage packs its target and
draft K/V and model state into a shared plane. Dense MXFP8 uses a separate
interleaved scale plane with the same atom page IDs.

Set `TOKENSPEED_QWEN_FLAT_KV=0` before startup to select the plane-based layout
for Qwen3, Qwen3.5, Qwen3.8, and Qwen4-Exp decoders.
Use the same setting on prefill and decode workers in a P/D deployment.
L3 identity follows the selected layout.

## LongCat-Flash MoE requirements

LongCat-Flash computes top-k routing in the model to handle its zero experts.
Its MoE layers require a backend that accepts precomputed expert IDs and weights,
and request `swiglu` for their gated SiLU activation. These requirements apply to
both unquantized and block-FP8 expert layers, including when selecting
`--moe-backend flashinfer_trtllm` on Blackwell.

A LongCat layer runs two dense MLPs and one MoE off the same attention output.
Its rows follow the dense comm pattern. When the MoE pattern differs
(attention TP equal to the dense TP but not to the MoE TP x EP width, as under
attention DP with `--enable-expert-parallel`), the layer re-gathers the MoE
output into the dense layout. TokenSpeed rejects `--enable-allreduce-fusion`
for that layout.

## Data-parallel sampling

`--dp-sampling` is supported by `flashinfer` (and DP-capable plugin sampling
backends); other built-in sampling backends fail during `ServerArgs` validation.
When `--dp-sampling` is enabled, the logits processor owns the per-forward
logits layout decision and carries the resulting plan to the sampling backend
with the logits output.

## Triton top-p sampling

On `triton`, a batch whose requests set only `top_p` samples
each request from its exact top-p nucleus. A top-p-only request batched with
top-k or greedy requests instead takes up to eight whole-vocabulary draws and
then the argmax. At low `top_p` it over-draws the argmax, and a seeded request
can draw different tokens than it does in a batch of top-p-only requests.
