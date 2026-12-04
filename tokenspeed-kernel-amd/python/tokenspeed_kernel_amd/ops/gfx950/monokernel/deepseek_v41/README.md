# DeepSeek V4.1 Flash decode monokernels

These kernels run the FFN half of one DeepSeek V4.1 Flash (`deepseek_v41`)
decoder layer as one persistent launch per rank of a TP group (attention TP
= MoE TP, MoE EP 1), for 1 to 48 token rows of a decode step. They use the
building blocks in [`../README.md`](../README.md). That file also gives the
launch contract and the rules for writing a stage.

## Kernels

| Kernel | Layer part |
|---|---|
| `gluon_deepseek_v41_ffn_gfx950` | From the attention's unreduced `wo_b` output to the MoE output, all-reduced. |

`layer.py` holds the kernel, its plan (`ffn_plan`) and its launcher
`launch_gluon_deepseek_v41_ffn_gfx950`.
`tokenspeed_kernel/ops/model/deepseek_v41/monokernel/` registers it as
`prepare_deepseek_v41_ffn` and `deepseek_v41_ffn_decode`.

### Contract

- The launch reads this rank's BF16 attention partial `[rows, H]`, the BF16
  residual streams `[rows, 4, H]` entering the layer and the attention
  sublayer's FP32 mixes (post `[rows, 4]`, comb `[rows, 4, 4]` indexed
  `[input stream, output stream]`, pre `[rows, 4]`).
- It writes the regular layer's boundary: the streams after the attention
  sublayer's post, the FFN sublayer's mixes and the MoE output, all-reduced.
  The next layer's regular seam consumes them as its residual, input pre-mix
  and pending post.
- A launch with the next layer's boundary (`ffn_plan(..., tail=True)`, when
  no Engram write or stage end comes between the layers) writes that
  boundary instead of the MoE output: the streams after the FFN sublayer's
  post, the next layer's attention mixes, its attention input (normed, BF16)
  and that input's group-32 E4M3 codes and UE8M0 scales. The next layer
  starts at its attention projections.
- The launch keeps no per-request state, so a verify block is rows like
  any other: every plan has `chain` 1, and a graph's padding rows are
  harmless.
- The mailbox tag is `step * 64 + layer + 1`; the peer regions' copy is the
  launch's parity, which alternates from launch to launch (every layer of a
  forward launches, an even count).

### Serving

`python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` is the runtime
seam. With `--decode-monokernel`, every decoder layer of a decode step of
`k * tokens_per_request <= 12` rows runs its attention sublayer with the
regular code (its output left unreduced) and its FFN half as the launch.
Other forwards run the regular layers: past 12 rows (2 requests' DSpark
verify blocks) the regular path's sorted MoE streams each expert once, and
the launch's routed experts, which stream a weight copy for each row's pick,
fall behind. Startup packs every layer and fails
naming each layer it cannot pack.

## Stages

One launch has 256 CTAs of 8 warps. The stages, in plan order:

| Stage | Module | Tasks | Work |
|---|---|---|---|
| `aput` | `seam.py` | 160 | This rank's partial of 32 columns as plain words to every rank, a flag a task. |
| `seam` | `seam.py` | 160 | The ranks' partials folded in rank order; the attention post (`mhc_post`'s FMA order); the FFN input's collapse `y` (rounded to BF16, as `mhc_apply_pre`); partial sums of `y^2`, the 24 mixes and the streams' squares. |
| `nrm` | `moe_input.py` | 1 a row | The FFN norm's scale. |
| `xq` | `moe_input.py` | 40 | The MoE input `bf16(y rs w)` as BF16, MXFP4 and group-32 E4M3, as words under a flag a task. |
| `router` | `router.py` | 240 | 16 experts over a 512-wide K slice: one BF16 MFMA chain from zero (the regular split-K router's partial). |
| `shu` | `shared.py` | 180 at TP4, 360 at TP2 (two rounds) | 32 of the shared expert's gate / up columns over one of the regular MXFP8 GEMM's 5 K splits. |
| `topk` | `router.py` | 1 a row | The slices summed in order, sqrt-softplus scores, top 6 with the bias, renormalized x 1.5. |
| `sha` | `shared.py` | 18 | The splits summed in order, SwiGLU (limit 10), group-32 E4M3. |
| `up` | `experts.py` | rows x 6 x 18 (x 9 past one row) | A route's 64 interleaved gate / up columns at one row: the regular stage 1's MXFP4 chain over K, SwiGLU and MXFP4 quantization. Past one row, 128 columns of one of the launch's distinct experts, for every row that picked it (one MFMA row a pick, the same chain); the tasks past the last distinct expert do nothing. |
| `shd` | `shared.py` | 160 | The shared expert's down projection of 32 columns. |
| `down` | `experts.py` | rows x 80 | 64 output columns of a row: the 6 routes' chains, each rounded to BF16 and weighted, in route order (the regular slot-parallel stage 2), plus the shared expert's output; the partial to every rank. |
| `red` | `experts.py` | 80 | The ranks' MoE partials folded in rank order: the launch's output. |
| `mix` | `seam.py` | 1 a row | The FFN sublayer's mixes (sigmoid, softmax, 20 Sinkhorn steps). Last: only an output. |

A launch with the next layer's boundary runs `mix` after `topk` (it also
publishes the mixes) and replaces `red` with:

| Stage | Module | Tasks | Work |
|---|---|---|---|
| `join` | `seam.py` | 160 | `seam` on the MoE partials: the fold, the FFN sublayer's post on its seam task's `res'`, the next attention input's collapse and its partial sums with the next layer's mixes. |
| `xa` | `moe_input.py` | 40 | Its own norm scale from the join's partials; the next attention input as BF16 and group-32 E4M3. |
| `amix` | `seam.py` | 1 a row | `mix` on the join's partials: the next layer's attention mixes. |

## Placement

The plan order and the bases follow the stage timeline (`layer.BASES`):

- The shared expert's projection (`shu`) streams while the router and top-k
  run, on CTAs 211 .. 134; `topk` sits on CTAs with no `shu` task before
  it, since every routed weight load waits for the routes.
- The routed experts come before the shared down projection, which waits on
  `sha`: a CTA would otherwise hold its `up` tasks behind it.
- Each task issues its weight loads before its polls, stages its activation
  rows in LDS with one round trip past the caches (each byte loaded once),
  and streams its weights a fixed depth ahead of its MFMA chains
  (`UP_DEPTH`, `DOWN_DEPTH`).
- The mixes (an output only) run last; with the next layer's boundary they
  run while the CTAs wait on the routes, and a `join` task runs on its
  `seam` task's CTA, which wrote the `res'` it reads.

## Numerics

The attention fold, the post, the collapse, the router partials, the top-k,
the routed experts and the MoE fold equal the regular kernels bit for bit.
The shared expert follows the regular MXFP8 GEMM's chains bit for bit; its
SiLU is the same math as `silu_and_mul_quantize_fp8_group32`, not its
libdevice call, so a rare intermediate code can differ. The FFN norm's sum
of squares adds in another order than `mhc_apply_pre`'s, and the mixes'
projection sums FP32 products instead of split BF16 MFMAs, both within the
FP32 rounding.

## Tests

Tests are in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/`:

| Test | Covers |
|---|---|
| `test_deepseek_v41_seam_gfx950.py` | The seam across four ranks against the regular fold and mHC kernels. |
| `test_deepseek_v41_route_gfx950.py` | The MoE input's encodings, the router and the top-k against the regular kernels. |
| `test_deepseek_v41_shared_gfx950.py` | The shared expert against the regular MXFP8 GEMM and SiLU quantizer. |
| `test_deepseek_v41_ffn_gfx950.py` | The whole launch across four ranks against the regular path's kernels. |
