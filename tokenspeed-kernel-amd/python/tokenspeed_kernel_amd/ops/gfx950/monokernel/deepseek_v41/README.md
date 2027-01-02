# DeepSeek V4.1 Flash decode monokernels

These kernels run one DeepSeek V4.1 Flash (`deepseek_v41`) decoder layer on
each rank of a TP group, with attention TP equal to MoE TP and MoE EP1. A
decode step can contain 1 to 48 token rows. The FFN half runs as one persistent
launch. For most layers, the whole layer runs as two launches: an attention
front, followed by an FFN launch that starts from the rotated query and also
runs the attention core and output projections.

The kernels use the building blocks in [`../README.md`](../README.md). That
document also describes the launch contract and the rules for writing a stage.

## Kernels

| Kernel | Layer part |
| --- | --- |
| `gluon_deepseek_v41_ffn_gfx950` | From the attention's unreduced `wo_b` output to the MoE output, all-reduced. With `proj`, from the attention output (`wo_a` and `wo_b` first); with `core_widths` as well, from the rotated query (the attention core first). |
| `gluon_deepseek_v41_front_gfx950` | From the attention input's group-32 E4M3 codes to the rotated query and the step's SWA rows. It exchanges nothing with other ranks. |

`layer.py` holds the kernels, their plans (`ffn_plan`, `front_plan`) and
their launchers (`launch_gluon_deepseek_v41_ffn_gfx950`,
`launch_gluon_deepseek_v41_front_gfx950`).
`tokenspeed_kernel/ops/model/deepseek_v41/monokernel/` registers them as
`prepare_deepseek_v41_ffn`, `deepseek_v41_ffn_decode` and
`deepseek_v41_front_decode`.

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
- A launch from the attention output (`ffn_plan(..., proj=True)`) reads
  the BF16 attention output `[rows, heads, 512]` instead of the partial and
  runs `wo_a` and `wo_b` first. A launch from the rotated query
  (`core_widths`, the window's and the top-k's widths) also reads the
  layer's SWA cache, the window's slots and lengths, the source layer's
  global cache, the top-k slots and lengths, the sink, the positions and
  the inverse RoPE table, and runs the attention core first.
- The front reads the attention input's E4M3 codes and scales (the previous
  launch's boundary) and the positions; it writes the rotated query, the
  normed q latent's codes and exponents, and the rows' SWA records at their
  slots in the layer's SWA cache.
- Every FFN plan lays the mailbox out alike, with or without the core and
  projections, so consecutive launches share the buffer. The fronts share
  one scratch of their own.
- The launch keeps no per-request state, so a verify block is rows like
  any other: every plan has `chain` 1, and a graph's padding rows are
  harmless.
- The mailbox tag is `step * 64 + layer + 1`; the peer regions' copy is the
  launch's parity, which alternates from launch to launch (every layer of a
  forward launches, an even count).

### Serving

`python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` is the runtime
seam. With `--decode-monokernel`, every decoder layer of a decode step of at
most 48 rows (`k * tokens_per_request`), 32 rows at TP2 or 12 rows at TP4, runs as two
launches when it has a BF16 `wo_a` and runs without KV parallelism; all 40
layers qualify. The front launch runs first, followed by the FFN launch from
the rotated query.

A layer entered from the previous launch's boundary takes its input from that
boundary. The first layer and layers after an Engram write or stage end compute
the input with the regular mHC entry. A KV source's front also writes its
compressed rows: the compressor, index key, and both cache packs. An index
source's front also projects its indexer query and selects its top-k rows,
including scoring, radix selection, candidate-source block selection, and
global slots. The backend records these as the layer's selection through
`fused_compressor_write` and `fused_index_selection`.

The attention backend passes the core its operands through
`decode_core_inputs`: the window's slots, global cache, and layer's top-k
selection. A Reuse layer takes its selection from its index source; a
window-only layer has no global rows. Other layers run their attention
sublayer with the regular code, leaving its output unreduced, and run their
FFN half as the launch.

Other forwards use the regular layers, including forwards past 48 rows (8
requests' DSpark verify blocks), past 32 rows at TP2 (the limit at which
`woa` still runs one round), or past 12 rows at TP4 (where the regular path
is faster from 3 requests on). Startup packs every layer and fails with an error
that names each layer it cannot pack.

## Stages

One launch has 256 CTAs of 8 warps. The stages, in plan order:

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `aput` | `seam.py` | 160 | This rank's partial of 32 columns to every rank: up to 8 rows as tagged pairs, past them as plain words under a flag a task. |
| `seam` | `seam.py` | 160 | The ranks' partials folded in rank order; the attention post (`mhc_post`'s FMA order); the FFN input's collapse `y` (rounded to BF16, as `mhc_apply_pre`; up to 16 rows also as tagged pairs for the router); partial sums of `y^2`, the 24 mixes and the streams' squares. |
| `nrm` | `moe_input.py` | 1 a row | The FFN norm's scale. |
| `router` | `router.py` | 60 up to 16 rows, else 240 | The gate times `bf16(y w)` from the seam's `y` (the norm scale applies in `topk`): up to 16 rows 32 experts over a 1024-wide K slice, the K split over the waves; past them 16 experts over a 512-wide slice, one BF16 MFMA chain from zero. |
| `xq` | `moe_input.py` | 40 | The MoE input `bf16(y rs w)` as BF16 (no stage reads it: the kernel tests check the norm through it), MXFP4 and group-32 E4M3, as words under a flag a task. |
| `shu` | `shared.py` | 180 at TP4, 360 at TP2 (two rounds) | 32 of the shared expert's gate / up columns over one of the regular MXFP8 GEMM's 5 K splits. |
| `topk` | `router.py` | 1 a row | The slices summed in order times nrm's scale, sqrt-softplus scores, top 6 with the bias, renormalized x 1.5. |
| `sha` | `shared.py` | 18 | The splits summed in order, SwiGLU (limit 10), group-32 E4M3. |
| `up` | `experts.py` | rows x 6 x 18 (x 9 past one row) | A route's 64 interleaved gate / up columns at one row: the regular stage 1's MXFP4 chain over K, SwiGLU and MXFP4 quantization. Past one row, 128 columns of one of the launch's distinct experts, for every row that picked it (one MFMA row a pick, the same chain); the tasks past the last distinct expert do nothing. |
| `shd` | `shared.py` | 80 | The shared expert's down projection of 64 columns, this rank's partial to every rank. |
| `down` | `experts.py` | rows x 80 (x 40 past one row) | 64 output columns of a row (128 past one row): the 6 routes' chains, each rounded to BF16 and weighted, in route order (the regular slot-parallel stage 2); the routed partial to every rank. |
| `red` | `experts.py` | 80 | Each rank's routed and shared partials added and rounded, folded in rank order: the launch's output. |
| `mix` | `seam.py` | 1 a row | The FFN sublayer's mixes (sigmoid, softmax, 20 Sinkhorn steps). Last: only an output. |

A launch from the rotated query starts with the attention core and the
output projections in place of `aput`:

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `att` | `core.py` | rows x 10 | One 64-key tile of a row's keys (the window's 2, then the top-k's 8), every head: the tile's softmax from an empty state (max, sum, unnormalized `P V`). |
| `atc` | `core.py` | rows x heads / 16 x 8 | 16 heads and 64 dims of a row: the tiles' states merged with the sink, normalized and, in dims 448.., rotated back. |
| `woa` | `head.py` | groups x 32 (64 at TP4), x 16-row tiles | 32 of a group's `wo_a` columns of a 16-row tile: the grouped GEMM's 4 K splits on four warp groups, added in split order, rounded to BF16, group-32 E4M3 in its epilogue. |
| `wob` | `head.py` | 160 up to 8 rows, else 80, x 16-row tiles | 32 (past 8 rows 64) `wo_b` columns of a 16-row tile, rounded to BF16, to every rank's `apart` as `aput` puts the partial. |

A launch with the next layer's boundary runs `mix` after `topk` (it also
publishes the mixes) and replaces `red` with:

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `join` | `seam.py` | 160 | `seam` on the MoE partials: the fold, the FFN sublayer's post on its seam task's `res'`, the next attention input's collapse and its partial sums with the next layer's mixes (also to global memory, for the next front's `fmx`). |
| `xa` | `moe_input.py` | 40 | Its own norm scale from the join's partials; the next attention input as BF16 and group-32 E4M3. |

A launch before an Engram layer writes the Engram, then the next layer's
attention entry, in place of `xa` (`join` stores the streams written
through):

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `egt` | `engram.py` | rows x 24 | A row's hash column: its table row from the rank that owns it (rank 0 for an id past the table: zeros), dequantized to BF16, group-32 E4M3, to every rank. |
| `ewk` | `engram.py` | 200 at TP4 | 32 of this rank's quarter of `wkv`'s columns for every row (the K halves one after the other), rounded to BF16, to every rank. |
| `egg` | `engram.py` | rows x 4 | A stream's normalized-dot gate and the gated value added to it. |
| `ent`, `exa`, `emx` | `entry.py` | 160, 40, 1 a row | The entry on the Engram's streams with the FFN sublayer's pre mix. |

The front's stages, in plan order (`layer.FRONT_BASES`):

| Stage | Module | Tasks | Work |
| --- | --- | --- | --- |
| `fmx` | `seam.py` | 1 a row (after a launch's join) | `mix` on the join's partials: the layer's attention mixes. |
| `ent` | `entry.py` | 160 (a front from the streams) | `seam`'s collapse without a fold or post: the input `y` with the incoming pre mix, its partial sums with the layer's mixes. |
| `exa` | `entry.py` | 40 (a front from the streams) | `xa` on `ent`'s partials: the attention input as BF16 and group-32 E4M3, written through. |
| `emx` | `entry.py` | 1 a row (a front from the streams) | `mix` on `ent`'s partials: the attention sublayer's mixes. |
| `qkv` | `front.py` | 140 | 64 of `wq_a_wkv`'s `[q \| kv]` columns over one of the regular GEMM's 5 K splits, as FP32 partials. |
| `qn` | `front.py` | 1 a row | The q columns' splits added in order (the BF16 GEMM output), the q norm and its group-32 E4M3 codes (the `wq_b` input, also an output). |
| `kv` | `front.py` | 1 a row | The kv columns' splits added in order, the kv norm, the RoPE of dims 448.. and the group-32 E4M3 SWA record at the row's slot. |
| `wqb` | `front.py` | heads x 16 (256 at TP4, two rounds at TP2) | 32 query columns, rounded to BF16, then the RoPE of each head's dims 448... |
| `iqw` | `front.py` | 32 (an index source) | A head's `weights_proj` column of every row, rounded to BF16, scaled and rounded again: the scorer's FP32 head weight. |
| `iqb` | `front.py` | 128 (an index source) | 32 columns of the indexer's `wq_b` (a quarter head), rounded to BF16, the RoPE of the head's dims 64.., then their MXFP4 group as the scorer packs it. |
| `cpj` | `compress.py` | 32 (ratio 2) or 16 (a KV source) | 32 columns of the compressor's BF16 projection, four K splits added in order. |
| `cwr` | `compress.py` | 1 a row (a KV source) | The row's latent (the gated pool of its pair and its norm at ratio 2, the norm at 1), its RoPE'd global row and its index key (`wk`, the key norm, the RoPE), packed into the caches at its slot. |
| `ctl` | `compress.py` | 1 a row (ratio 2) | The row's projection into the compressor tail, after every row's pool. |
| `isc` | `index.py` | rows / group x S | Every S-th 512-key chunk of a group's scored keys (a request's rows of a Full source share the keys): the head weights' sum of the ReLU of the MXFP4 products, to the logits. |
| `isl` | `index.py` | rows x C (a Full or the candidate source) | The top 512 of a C-th of a row's logits (the radix select), and a full chunk's least pick. |
| `ibm`, `ibs` | `index.py` | rows x C, 1 a row (the candidate source) | The 8-row blocks' maxima, then the row's best blocks: the Reindex sources' candidates. |
| `imr` | `index.py` | 1 a row | The top 512 of the chunks' picks at or above their least full-chunk pick (a Reindex source: of its candidates' scores), position-sorted, and their global slots. |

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
- From the rotated query, `att` starts at CTA 0, `atc` at 128 and `woa` at
  192, so the `woa` tasks' weights load while the core runs; `wob` starts at
  32, off the `woa` CTAs.
- In the front, `qkv` runs on CTAs 0 .. 139 and the norms past them, so
  they and the `wqb` weights (issued past a CTA's `qkv` task) start at
  once. An index source's `iqw` runs on CTAs 64 .. 95 before their `wqb`
  task (it reads only the input), and `iqb` on CTAs 128 .. 255 after it.

## Numerics

The attention fold, the post, the collapse, the router partials, the top-k,
the routed experts and the MoE fold equal the regular kernels bit for bit.
The MXFP8 projections (`shu`, `shd`, `wob`, the front's `qkv` and `wqb`)
run one scaled E4M3 MFMA a 128-value K step (the group exponents applied by
the MFMA) on a rank-3 split-K layout (each wave 16 columns of one K split)
and add the splits in order at the end, so their sums match the regular
GEMM's within its rounding, not bit for bit; a rare E4M3 code downstream (the shared expert's SiLU output) sits one
step off. The shared expert's SiLU is the same math as
`silu_and_mul_quantize_fp8_group32`, not its libdevice call. `woa`'s codes
equal the regular grouped GEMM's. The attention core equals the regular
selected attention where the regular kernel also splits a row into one
64-key tile a split (up to 24 rows), and matches it within the selected
attention test's tolerance past that. The front's norms sum in another order
than the regular norms. The FFN norm's sum
of squares adds in another order than `mhc_apply_pre`'s, and the mixes'
projection sums FP32 products instead of split BF16 MFMAs, both within the
FP32 rounding.

## Tests

Tests are in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/`:

| Test | Covers |
| --- | --- |
| `test_deepseek_v41_seam_gfx950.py` | The seam across four ranks against the regular fold and mHC kernels. |
| `test_deepseek_v41_route_gfx950.py` | The MoE input's encodings, the router and the top-k against the regular kernels. |
| `test_deepseek_v41_shared_gfx950.py` | The shared expert against the regular MXFP8 GEMM and SiLU quantizer. |
| `test_deepseek_v41_front_gfx950.py` | The front against the regular GEMMs, norms and `rope_pad_query_swa_scatter` (TP4 and TP2). |
| `test_deepseek_v41_core_gfx950.py` | The attention core against `selected_attention_rope` (TP4 and TP2). |
| `test_deepseek_v41_head_gfx950.py` | `woa` and `wob` against `grouped_bf16_projection_quantize_fp8` and the regular MXFP8 GEMM (TP4 and TP2). |
| `test_deepseek_v41_ffn_gfx950.py` | The whole launch across four ranks against the regular path's kernels. |
