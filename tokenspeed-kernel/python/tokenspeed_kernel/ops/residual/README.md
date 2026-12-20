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

On SM107, the (4, 2560, 320) geometry selects the fused CuTe mixer
through 448 token rows. Paired measurements regressed from 449 through
512 rows with injection, so larger calls retain GEMM/Triton. Other
geometries retain their limits. Selection uses actual token
rows, independently of eager/graph execution or injection rows.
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

## Engram gate

`normalized_dot_gate` uses a shared Triton kernel on NVIDIA, AMD and Ascend.
Each program computes one normalized query–key dot product in FP32, applies
the signed square root and sigmoid, and adds the gated value to its BF16
residual stream. A false token mask sets the gate to zero.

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
## Fused mHC post+pre-norm and stream mean

`mhc_post_pre_norm` fuses the four-stream mHC post-mapping with the consumer's
pre-mix weighted sum, BF16 rounding, and RMSNorm in one Triton launch while
leaving coefficient computation (`v41_hc_mixes`) free to overlap on an auxiliary
stream. Hidden sizes up to 5,120 keep the rounded BF16 pre-mix tiles in
registers across the variance reduction instead of spilling and reloading
through `x_out`; wider hidden sizes fall back to the two-pass tiled kernel. On
NVIDIA GPUs, the register-resident kernel uses 96 registers per thread
(spill-free, 5 CTAs/SM) whenever the CTA wave count matches 80 registers per
thread (6 CTAs/SM), and drops to 80 only in token-count bands where 6 CTAs/SM
saves a wave; both variants precompile during startup warmup.

`mhc_post_pre_norm_fp8_swizzled` extends the same pass with group-32 E4M3
quantization and 1D `F8_128x4` `uint8` UE8M0 scales (including tail-row zero
padding when `tokens % 128 != 0`) for prepacked block-scaled GEMMs. Token
counts remain dynamic so the precompiled variants serve every batch size.

`mhc_stream_mean` computes the mean across the stream axis `-2` of contiguous
`[..., HC, H]` residuals in FP32 with one vectorized Triton launch over column
tiles, preserving BF16 rounding for power-of-two stream counts.
