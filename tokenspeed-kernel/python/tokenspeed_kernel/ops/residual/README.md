# Depth attention residuals

The depth mix weighs completed depth sources and the current candidate independently for each token and FP32 pseudo-query.
Scores use weightless RMS-normalized keys and pseudo-queries scaled by `hidden_size**-0.5`.
Values can remain raw or use the same normalization.

`attention.residual_sum` sums sources in FP32 and stores the original dtype once.
`attention.residual_weighted_sum` mixes `[tokens, S, width]` sources with fixed weights, adding the FP32 products in source order.
These operations do not mutate their inputs.

The mix runs in two steps, on the split kernels Kimi-K3 uses for its `attn_res_fwd` decode path (`activation/triton.py`).
`attention.attention_residual_partials` sweeps the completed sources once per (token, query) and keeps an online-softmax maximum, sum and weighted FP32 accumulator.
`attention.attention_residual_combine` folds the current candidate into those statistics and finishes the mixture.
Its candidate is the FP32 sum of up to three rows, mixed unrounded; with `candidate_out` the sum rounds once to that tensor, as `residual_sum` would, and the rounded value is mixed.
It can apply the following RMSNorm before the single output store; otherwise the mixture is FP32.
The FP32 association differs from a two-pass softmax, within the FP32 tolerances of the tests.
The K3 calls keep their own contract: raw values, one query, and a BF16-rounded mix.
Under PDL, the combine of `attnres_combine_queries` triggers its dependents before its own wait.

The runtime `AttentionResidualState` retains sources within one forward only.
Completed blocks live in one `[blocks, tokens, hidden]` buffer: the embedding at boundary layer zero, then each block's partial sum.
The partial sum of the current block stays as pending terms; the next attention-side mix rounds and stores it.
Every mix of a block set reads the same blocks, so small forwards sweep each set once for all of its queries.
Larger forwards mix each query in one launch, `attention.attention_residual_mix`: one program per (token, query) runs the sweep and the candidate fold and keeps the statistics in registers instead of FP32 scratch, over exact power-of-two column tiles (4096 + 512 for 4608).
It computes the same equations with another FP32 summation order.
With a token range and a destination it mixes only those rows: a sequence-parallel rank (`ResidualShare` in the runtime state) mixes its share of the tokens into a multicast buffer, and after a barrier every rank holds the whole mix.
This state does not add a per-request cache group.
A looped stack runs a core of its layers several times per forward: the state records where the core starts (`loop_entry`), copies out the blocks each pass wrote (`loop_bank`), and restarts the next pass from the recorded entry (`rewind_loop`), reusing the entry's stored partial and its block-set statistics.
The `attention_mixtures` and `mlp_mixture` methods return the FP32 mixtures before their norms, for inputs that are changed before they are normalized.

`attention.message_gate` gates a message into a row per channel, `(1 - tanh(forget)) * x + tanh(gain) * message`, in FP32 with every operation rounded separately (no FMA contraction), from `[tokens, 2 * width]` gain-then-forget logits.
A looped Inkling2 core uses it for the messages its later passes read from the previous pass.

Token counts are runtime scalars of the kernels.
Source count, hidden width, query count, and normalization policy are model properties.
CPU tests cover equations, boundary transitions, and rounding against an FP64 host reference.
Shared GPU tests compare the kernels with the CPU equations.

## Gated residual decode

On SM107 the fused CuTe mixer covers up to 448 token rows for
(4, 2560, 320) and 576 for (4, 2048, 256). Both use split-K 16 at 17–64
rows and stream larger batches when the 64-row tiles fit one resident
round. At width 2048, rows 65–96 keep the faster generic 16-row tile.

For (4, 2560, 320) with injection, 96-row tiles beat split-K at 288 and
320 rows in all five paired decode runs on a 212-CTA stream. Use them
for 257–320 rows when 64-row tiles need a second round and 96-row tiles
cover the whole range in one. The measurements used four resident workers
and a five-tile split-K grid. Three workers cover only 288 rows, and at
321 rows split-K needs six tiles. Without injection, 64-row tiles already
cover 320 rows on that stream.

Beyond the automatic limits, eager and graph execution both use
GEMM/Triton with or without injection.
Diagnostic overrides support up to 1,024 rows.

Warmup prepares eligible plans and workspaces on the execution stream
before graph capture. Rows remain dynamic at launch; plans are shared
by CTA tactic, full/tail tile and scheduling-round bucket.

## Gated residual prefill

On SM100/SM103/SM107, the BF16 gated residual prefill kernel fuses a sublayer's injection
into the four residual branches with the following mixer. The first projection
keeps branch sums and reciprocal RMS values in FP32. The up projection applies
the gate and reduces across branches without writing a full normalized
activation to global memory. A following fused site can consume the FP32 gate
directly. Other consumers receive ordinary BF16 injection logits.

Select it explicitly with the kernel override
`TOKENSPEED_KERNEL_OVERRIDE_RESIDUAL_GATED_RESIDUAL_PREFILL=cute_dsl_gated_residual_prefill`
at server startup. On SM100/SM103/SM107 the kernel supports four branches, ranks 256 and 320, and
hidden widths of at least 128 in multiples of 64. Eager prefill and mixed
prefill/decode use fusion from 3,072 local rows. Widths of at least 2,048
that are divisible by 512 can split K four ways and use fusion from 1,536
local rows. A prefill graph selects by padded bucket size at capture. Pure
decode uses the standard mixer.

With tensor parallelism, the MLP mixer consumes the rows returned by the
attention all-reduce or reduce-scatter. An intervening all-gather or PLE
keeps injection and the next attention mixer separate. Each rank packs weights
only for eligible boundaries. Each uses about 4.5 MiB at hidden width 2,048 and
rank 256 (Qwen4-35B-A3B), or 6.9 MiB at width 2,560 and rank 320.
The fused reduction changes BF16 rounding and
can change greedy tokens. Exact-numerics execution retains the standard mixer.

## Packed mHC combination matrix

The packed boundary produces a normalized input, two mixing vectors and a
four-by-four combination matrix. Only the next post needs the matrix.
`prepare_mhc_decode_ffn` packs the FFN weight and selects the schedule at
warmup. With an auxiliary coefficient stream and PDL enabled, the boundary
performs the first column normalization and the stream completes the remaining
steps in place alongside the FFN. This applies to every positive iteration
count. The layer joins the stream before returning. Otherwise the boundary
runs all iterations inline. Both kernels share the same FP32 Sinkhorn loop
in `thirdparty/cute_dsl/mhc_boundary.py`. The continuation keeps no device
tensors.

## Portable mHC post and pre-norm (hc=4)

`triton_mhc_post` (`_mhc_post_hc4_triton_kernel`) widens its hidden tile to
`min(2048, max(256, next_power_of_2(hidden_size)))` with four warps, reducing
CTA scheduling and repeated `post`/`comb` coefficient loads while preserving
the exact FP32 FMA accumulation order. `_mhc_pre_layer_norm_hc4_kernel` and
`triton_mhc_apply_pre_fp8_group32` (`_mhc_pre_layer_norm_fp8_group32_hc4_kernel`)
run a single pass with four warps up to `hidden_size = 8192` (avoiding a
second read of the four residual streams) and fall back to two tiled
`block_d = 1024` passes for wider hidden sizes to bound register pressure.
`triton_mhc_apply_pre_fp8_group32` emits group-32 UE8M0 scales in either
`"canonical"` uint8 `[T, H / 32]` or `"packed"` MN-major int32 `[T, H / 128]`
(`stride=(1, (T + 3) // 4 * 4)`) for DeepGEMM `fp8_projection`, keeping
`scale_stride` as a runtime argument (`do_not_specialize`) so varying batch
sizes compile once. All kernels compute row base offsets in `int64` so token
batches spanning more than `2**31` elements never wrap.

## Engram gate

`normalized_dot_gate` uses a shared Triton kernel on NVIDIA, AMD and Ascend.
Each program owns one `(token, stream)` pair across a 1-D `(tokens * hc,)`
grid (with `int64` base offsets) and runs a two-pass tiled sweep over the
hidden dimension (`block_d` up to 1,024 with eight warps for wide rows) to
avoid register spills. Parallelizing across hyper-connection streams multiplies
SM occupancy by `hc` at low batch sizes while keeping consecutive programs for
the same token adjacent in L2 to reuse the shared value vector and mask: pass
one accumulates the normalized query–key dot product, signed square root, and
sigmoid gate in FP32 while streaming keys with `evict_first`, and pass two
writes the gated update with `evict_first`. On Ascend NPU, launches exceeding
65,535 programs chunk along flattened token rows.

On an NVIDIA GB300 (`hc=4`, `dim=5120`, cold L2 under CUDA graph replay),
`(tokens * hc,)` is never slower than `(tokens,)` across all tested batch
sizes: 19.2 to 11.0&nbsp;microseconds at `tokens=1..32`, 19.2 to
13.1&nbsp;microseconds at `tokens=64..128`, 25.4 to 25.4&nbsp;microseconds at
`tokens=512`, 43.8 to 39.7&nbsp;microseconds at `tokens=1,024`, and 480.1 to
447.3&nbsp;microseconds at `tokens=16,384`.

`mhc_post_normalized_dot_gate` (`triton_mhc_post_normalized_dot_gate`) fuses an
unreduced `hc=4` mHC post-mapping with Engram's normalized dot-product gate on
NVIDIA and AMD GPUs. At `tokens >= 3 * multi_processor_count` (or single-chunk
hidden widths), it runs one two-pass tiled kernel
(`_mhc_post_normalized_dot_gate_hc4_kernel`, `block_d` up to 1,024 with two
warps and scalar gate accumulators to keep vectorized loads and limit register
pressure): pass one forms the BF16-rounded post-mapped streams on the fly using
the exact FP32 FMA order of `_mhc_post_hc4_triton_kernel`, requesting
`evict_last` on the input residual and previous output to encourage cache reuse
while streaming keys with `evict_first`; pass two reloads those tiles with
`evict_first` to recompute the post-mapped tile, applies the shared value once,
and writes the updated streams without materializing the intermediate
post-mapped residual in HBM. False mask rows complete in a single pass writing
only the post-mapped streams.

Below `3 * multi_processor_count` tokens on multi-chunk hidden widths, it
dispatches a PDL-chained 2-stage pair (`_mhc_post_engram_stage1_hc4_kernel` and
`_mhc_post_engram_stage2_hc4_kernel`) across `(tokens * chunks,)` programs to
raise SM occupancy while accumulating ephemeral `partials[row, 0..chunks-1]`
in exact `0..chunks-1` order for bit-exact parity with the single-CTA kernel.
Startup warmup precompiles both regimes via `tokenspeed_kernel.warmup` so
crossing the threshold never compiles during serving. On an NVIDIA GB300
(152 SMs, threshold 456, `dim=5120`, cold L2 under CUDA graph replay), the
2-stage path cuts latency from 33.9 to 17.5&nbsp;microseconds at `tokens=1..8`,
31.8 to 17.5&nbsp;microseconds at `tokens=32..128`, and 35.9 to
29.8&nbsp;microseconds at `tokens=384`, crossing over to single-CTA at
`tokens=512` (35.9 vs. 38.0&nbsp;microseconds).

A false token mask exits early without loading keys, weights, or values. An
optional `out` buffer must either alias `residual` at the exact same address
for an in-place update (skipping the residual copy on masked rows as well) or
be memory-disjoint from all inputs; `DeepseekV41Model._run_layer` uses
`mhc_post_normalized_dot_gate` for unreduced `hc=4` CUDA `V41HCPost` inputs and
keeps the in-place `out` path for other backends. Tiling the FP32 variance and
dot-product sums across `block_d` changes the FP32 reduction order relative to
a single full-width reduction while preserving tight FP32/BF16 accuracy. Startup
warmup precompiles both out-of-place and in-place `normalized_dot_gate`
specializations.

On Ascend 950, a V4.1 layer with Engram materializes the four-stream BF16
residual with TileKernels mHC post before the lookup and gate. After the gate,
DeepGEMM prenorm and TileKernels produce the pre, post and Sinkhorn mix
coefficients. The layer input uses the preceding sublayer's pre coefficients.
Its weighted sum rounds to BF16 before RMSNorm. An FP8 projection consumes
the normalized activation and group-32 UE8M0 scales from the norm kernel.

## Hyper-connection combine with a deferred MoE finalize

`gated_residual_finalize_combine_norm` injects a MoE block's output into the
hyper-connection streams and normalizes them for the next mixer, taking the
block output in its deferred form: a `DeferredMoEOutput`
(`ops/activation/deferred_moe.py`) with the routed experts' per-route BF16
rows (token order, or a row map) and their FP32 weights, plus the shared
expert's output and its sigmoid gate. `moe_finalize_deferred` takes the same
type. The result is bitwise `moe_finalize_gate_add` followed by
`gated_residual_combine_norm`.

`triton_hyperconnection_finalize_combine_norm` (gfx950) does both in one
launch: each program finalizes its token's output row with the finalize
kernel's code, then combines and normalizes one, two, or four branches with
the combine-norm kernel's code (`moe_finalize_gate_add_columns` and
`gated_residual_combine_norm_store`). Both separate kernels reduce a row with
four warps up to 2,048 columns, so one launch reproduces both reductions there;
wider rows and other platforms run the two kernels. Every program repeats its
token's finalize, so programs take more branches as the rows grow (one up to
255 rows, two up to 2,047, four beyond; three compiled variants, warmed at
startup). On MI350X at H2048, HC4, and top-8 (cold-cache graph replay) the
launch is 1.5 us to 1.9 us faster than the two at 8 rows to 64 rows. It is
0.9 us faster at 128 rows and breaks even at 256 rows. It is 8% to 25% faster
at 1,024 rows to 4,096 rows. Each call does the work of one finalize launch and
one combine-norm launch.

## Wide residual

Wide residual ops (`wide_residual_init`, `wide_residual_read`,
`wide_residual_write`, `wide_residual_write_read`, `wide_residual_readout`)
maintain `num_streams` parallel residual streams packed along the last axis as
`[..., num_streams * hidden_size]` (typically BF16 streams with FP32 internal
math).

- `wide_residual_init` repeats `[..., hidden_size]` token embeddings across all
  `num_streams` streams.
- `wide_residual_write` updates each stream in FP32 with
  `(1 - max_forget * sigmoid(-retention_logit_s)) * X_s + 2 * sigmoid(write_logit_s) * U`,
  optionally adding `extra_update` to `U` in FP32 (for shortcut-MoE
  routed + shared outputs), and rounds back to `streams.dtype`.
- `wide_residual_read` and `wide_residual_readout` form
  `sum_s sigmoid(read_logit_s) * X_s` in FP32. When RMSNorm is applied, the mix
  rounds to `norm_weight.dtype` before the FP32 variance reduction, and the
  output is stored in `norm_weight.dtype`. With `norm_weight.dtype ==
  streams.dtype` this matches unfused `RMSNorm(read(X))`; with mixed dtypes
  (e.g. BF16 streams, FP32 weight) the fused read rounds and returns in the
  weight dtype, while the unfused read would round to the stream dtype first.
- `wide_residual_write_read` fuses one write (with optional `extra_update`) and
  one or two reads (each with optional RMSNorm) in a single launch, reading the
  newly written rounded streams.

All row offsets are computed in `int64` before adding tile offsets. Row counts
only set the launch grid; `eps` and `max_forget` are runtime scalars
(`do_not_specialize`), and row strides are specialized only on their
16-alignment, which keeps row bases vectorizable. Varying batch sizes never
trigger Triton recompilation.

## Gated loop boundary

`gated_blend_rmsnorm` closes one pass of a gated layer loop.
It adds the residual, blends the sum with the rows that the pass started from, `entry + sigmoid(logits) * (sum - entry)`, and applies the next layer's input RMSNorm.
Without `entry` it only adds and normalizes, for the first pass.
Every step rounds to BF16 as the separate tensor ops do, so the results have the same bits.
It returns the blend twice, because a layer may update its residual in place while the next pass still needs its entry.
AMD GPUs run one Triton launch, whose row sum follows `layernorm`'s `rmsnorm`; other devices run the separate ops.

## mHC stream mean

`mhc_stream_mean` averages the parallel mHC residual streams `[rows, streams,
hidden_size]` in FP32 and rounds back to the input dtype. For four-stream BF16
residuals with contiguous hidden rows on NVIDIA and AMD GPUs,
`triton_mhc_stream_mean` replaces PyTorch's generic reduction kernel with one
unrolled four-load Triton pass (`(v0 + v1 + v2 + v3) * 0.25` in FP32, matching
`residual.mean(dim=1)` bit-for-bit).

Row and stream offsets are computed in `int64` before adding tile offsets. Row
count stays a runtime argument while pointers and strides keep Triton's
16-alignment specialization for vectorized loads and stores, compiling a single
specialization across varying batch sizes and 16-aligned strided views. On
GB300 at `hidden_size = 5120`, the Triton launch takes 10.1&nbsp;microseconds
versus 22.8&nbsp;microseconds at 1,152 rows and 465.6&nbsp;microseconds versus
1,329&nbsp;microseconds at 65,536 rows. Other dtypes, other stream counts, and
views with a non-unit hidden stride select `torch_mhc_stream_mean` on GPUs and
NPUs, while tensors on any other device are averaged with `residual.mean(dim=1)`
without going through kernel selection.

## Column block add

`column_block_add_` adds `source` into `target` in place, where `target` is a
column block of a wider tensor (`wide[:, start : start + width]`) and `source`
any `[rows, width]` tensor with unit column stride. PyTorch's `target += source`
runs such a strided view through its generic elementwise kernel, one element per
load; `triton_column_block_add` loads 16-byte vectors and computes the same FP32
sum with one rounding to the target dtype, so the result has PyTorch's bits.

Row offsets are `int64`; the row count is a runtime argument (no specialization),
so one compile serves every batch size, while 16-aligned pointers and row strides
keep vectorized accesses. At Kimi K3's 896-column block of 7168 on a 212-SM GPU,
inside a CUDA graph, it takes 1.1 µs instead of 2.0 µs at 256 rows and 3.0 µs
instead of 13.4 µs at 8192 rows. The Triton kernel serves NVIDIA and AMD GPUs;
`torch_column_block_add` serves NPUs, and tensors off the GPU take
`target += source` without kernel selection unless the call passes `override`
or `solution`.

## Blackwell CuTe DSL mHC boundary

On SM100/SM103/SM107, `prepare_mhc_decode_weight` packs a four-stream (`hc=4`)
mHC mixer and warms the CuTe DSL `MhcBoundaryKernel`
(`thirdparty/cute_dsl/mhc_boundary.py`) for `try_mhc_decode_boundary` (BF16
output) and `try_mhc_decode_boundary_quantize_fp8` (group-32 FP8 output).
Unlike the canonical-weight `try_mhc_shifted_post_pre_norm` and
`try_mhc_shifted_post_pre_norm_quantize_fp8` entry points, these wrappers
require the packed `int32` mixer and select only kernels declaring the
`packed_decode_boundary` feature.

The wrappers accept any positive row count: batches up to 336 rows run in a
single wave of 16-CTA clusters, while larger batches launch a multi-wave grid
with one cluster per tile to avoid persistent-loop register spills.
`try_mhc_decode_boundary_quantize_fp8` supports coalesced group-32 FP8
quantization (`quantize_mode="packed"`), direct MegaMoE routed/shared UTCCP
scale staging (`quantize_mode="mega_moe"` with `y_fp8_out`, `y_routed_sf_out`,
`y_shared_sf_out`, and `shared_sf_block_m`), and `store_y_bf16=False` when
downstream FP8 consumers do not read the BF16 normalized input.

The DeepSeek V4.1 model applies its own decode cutoffs on top of the kernel's
multi-wave support: it uses single-wave packed CuTe up to 336 rows for FP8
attention and FFN and up to 16 rows for BF16 attention. Above 336 rows, FFN
boundaries switch to DeepGEMM's `MegaMHC`; FP8 attention with stream overlap
uses local HC for 337–384 rows and switches to `MegaMHC` from 385 rows. On
SM100-family GPUs whose installed DeepGEMM build accepts `y_bf16=None`,
`try_mhc_shifted_post_pre_norm_quantize_fp8` also accepts `store_y_bf16=False`,
passing `y_bf16=None` to `deep_gemm.mega_mhc` to skip allocating and writing
the unused BF16 normalized input on FP8-only attention boundaries during both
prefill and decode (and warming both `store_y_bf16` variants at startup).
Global row offsets are widened to `int64`, and the CuTe compile cache keys only
on static shape, output-mode, and layout invariants.
