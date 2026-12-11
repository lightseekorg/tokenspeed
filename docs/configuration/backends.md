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
| `--qsa-backend` | PPU sparse attention for both target and draft. The default `auto` selects by input layout. Set `fa3` to use SAIL FlashAttention or `tilelang` to require TileLang. The QSA indexer and Top-K have independent settings. |
| `--enable-qsa-prefill-bf16-scratch` / `--disable-qsa-prefill-bf16-scratch` | On unified workers with FP8 E4M3 KV, eligible pure target prefills of 2048 to `--chunked-prefill-size` rows automatically read the cache directly on SM107. This requires BF16 queries, 16 or 24 query heads and two KV heads per rank, head dimension 256 and at most 512 selected four-token blocks per query. Grouped reduction can change rounding. Bitwise mode, batch-invariant collectives and an ordinary sparse-attention kernel override prevent automatic selection. Disable to keep ordinary prefill. Explicit enable also opts other supported SM100–SM107 layouts into a BF16 KV copy for one context plus one chunk, used when the context fits and spans at most 128 cache tokens per query row. Decode, verify, drafts and mixed batches keep their usual path. Disaggregated serving defaults to ordinary prefill. To opt in, enable on both workers. Decode reserves no scratch. |
| `--enable-ple-hot-cache` | Cache rows from offloaded PLE tables in GPU memory. Off by default. Requires a Qwen4-Exp target with PLE layers and PLE offloading. Unsupported targets and cache geometry fail at startup. See [Cache PLE table rows in HBM](../recipes/qwen3-8-flash-next.md#cache-ple-table-rows-in-hbm) for eligible formats, lookup sizes, and memory usage. |
| `--moe-backend` | MoE backend. |
| `--moe-cutlass-fused-finalize` / `--no-moe-cutlass-fused-finalize` | GEMM2 atomic expert combine for unquantized FP16/BF16 MoE on `flashinfer_cutlass`, and NVFP4 SiTU and MXFP4 ClampedRelu2 MoE on `flashinfer_cutedsl`, for both target and draft models. On by default and forced off by `--numerics rl-bitwise`. The fused reduction order is nondeterministic. |
| `--moe-mxfp4-fp8-activation` | Opt-in: run MXFP4 routed experts with FP8 activations. On Hopper this is the FlashInfer cutlass W4A8 MoE (faster than the default W4A16 kernel, a few percent of extra error on expert outputs). Applies to every MXFP4 expert layer, target and draft; startup fails where the selected MoE backend has no FP8-activation kernel for a layer, when a model's routed experts are not MXFP4, when the model pins another activation precision (Kimi-K3 on Hopper Marlin), or when the layer's SwiGLU is unclamped (the W4A8 FC2 scale relies on the clamp). |
| `--draft-moe-backend` | MoE backend for the speculative decoding draft model. |
| `--all2all-backend` | MoE all-to-all backend. |
| `--deepep-mode` | DeepEP mode: `auto`, `normal`, or `low_latency`. `auto` uses `low_latency` for decode batches and `normal` for prefill batches. `normal` reads its per-expert receive counts on the host, so it forces eager execution and disables CUDA graphs. |
| `--sampling-backend` | Sampling backend: `greedy` (argmax; under TP with a vocab-parallel LM head and a grammar backend each rank selects its vocabulary shard's best token and only those are gathered, unless output logprobs, cumulative probabilities or NaN detection need whole rows), `flashinfer`, `flashinfer_full`, `triton`, `triton_full`, `ascend_full`, or `sonic` (vendored [sonic-sampler](https://github.com/tachyontrails/sonic-sampler) kernels: one fused Triton pipeline per step; a request with no `top_k`, `top_p`, or `min_p` samples its whole vocabulary (each vocabulary block keeps its best logit plus the request's Gumbel noise), the others select among the top-128 candidates; bf16 logits ranked at bf16 resolution, fp32 logits sampled exactly; under TP with a vocab-parallel LM head each rank selects its vocabulary shard's top-128 and only those are gathered, instead of whole logit rows; kernel configs from a table measured on Blackwell, no startup tuning; see the `--sampling-backend` help for its memory cost). |
| `--disable-deepseek-v41-token-blacklist` | Allow DeepSeek V4.1 to generate BOS, PAD, and image control/placeholder token IDs `0, 2, 129262..129264`; these are masked by default. |

**Upgrading with FP8 QSA.** If you omit the flag on an eligible unified worker,
automatic direct reads reserve `chunked-prefill-size × local query heads × 512`
bytes for BF16 output, reducing the KV pool. The new prefill policy changes the
L3 and peer cache identity. Old prefixes cannot be reused, and workers with
different policies cannot share prefixes during a rolling upgrade. Use
`--disable-qsa-prefill-bf16-scratch` to keep the previous path and cache identity.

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

When `--dp-sampling` is enabled, the logits processor owns the per-forward
logits layout decision and carries the resulting plan to the sampling backend
with the logits output.
