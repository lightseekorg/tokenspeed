# GLM Loop decode plans on gfx950

With `--decode-monokernel`, decode and MTP verification of 1 to 16 token rows
run these launches (see [Serving](#serving)):

| Launch | Module | Work |
|---|---|---|
| Attention front | `attn_layer.py` | QKV, norms, MLA prologue, index query |
| Repeat attention | `repeat_attn.py`, `repeat_value.py` | History and loop window |
| MoE FFN | `moe_ffn.py` | Router, routed and shared experts, rank sum |
| Draft MoE | `draft_moe.py` | Routed and shared experts, rank sum |

`routed_up.py`, `routed_mlp.py` and `moe_mlp.py` hold stages of the two MoE
launches. They have no launch of their own. The plans follow the
[monokernel design](../../../../../../../docs/design/monokernel.md).

The projections read the regular row-major E4M3 weights and UE8M0 scales in
place. Mailbox regions of codes hold tagged words of four bytes in column
order, the code bytes first and the scale bytes next. The attention front
transposes each 4 × 4 block of its input scales: the scale of group `i` is byte
`i // 16 * 16 + i % 4 * 4 + i // 4 % 4`. One word then holds the scales that one
lane needs for four K128 MFMAs.

## Repeat visit attention

After the front, two plain launches replace the attention launches of a repeat
visit for 3 to 16 decode rows. `repeat_attn.py` attends the history splits and
the loop window as programs of one launch. `repeat_value.py` merges the splits
and the window, projects the values and quantizes them for the output
projection.

Both repeat the regular kernels bit for bit. The window output uses a division
and the split partials use a reciprocal, as the regular cores do. The split
merge rounds the products of splits 1 to 3 before it adds them, and fuses the
others. Below three rows the library's value product rounds in another order,
so one and two rows keep the regular launches.

## Routed up with input quantization

The `routed_up` stage takes one rank's unquantized BF16 FFN input, the eight
distinct expert ids and FP32 weights per token from top-k, and the regular
interleaved w13 bank and scales. It uses the regular projection's 512 CTAs of
four waves.

* Each CTA builds the expert histogram and scans the nonempty bins.
  One expert fits a single 16-row tile. In ascending expert order each
  gets eight 64-column tiles, distributed round-robin over the grid.
  After issuing the first weight loads, the CTA compacts the expert's
  picks in token order. CTA zero writes counts. The first column tile
  writes the valid prefix of each expert's route list.
* The depth-two ring streams K in 24 consecutive blocks of 256. The
  activation slots receive BF16 hidden rows. The CTA quantizes groups of
  32 and replaces them in LDS with their BF16 decodes before the regular
  BF16 weight upcast and K32 MFMAs. This repeats quantization locally
  so no task waits for the globally visible input copy.
* Each tile stores 32 adjacent gate/up pairs rounded to BF16. It uses
  those rounded values for FP32 SwiGLU and route weighting, rounds to
  BF16 again, and writes one group of intermediate codes, scale and
  BF16 decodes per route. The highest 24 CTAs per token also materialize
  the quantized input once, one 256-column chunk each, after their tiles.

The stage writes nine contiguous outputs. The input copies are in token
order. Gate/up and intermediate results are in token then pick order.
Only `routes[e, :counts[e]]` is defined. The regular down projection can
consume the route metadata and decoded intermediate directly.

## Routed MLP

The `down` and `fold` stages take the regular E4M3 `w2` bank and its group-32
`w2_scale`. They write BF16 `down[8 * tokens, 6144]` in original pick order and
BF16 `fold[tokens, 6144]`.

* Each up tile publishes its 32 decoded intermediate columns under a
  flag for its live expert and column group. A CTA starts its first down
  weight copy in the free ring slot before consuming its last up block.
  CTAs without up work start the copy after scanning the expert counts.
* Each live expert has 96 down tiles of 16 routes by 64 columns, each
  spanning K=256. The grid divides this expert-major sequence into
  contiguous chunks that differ by at most one tile. Low CTA ids may
  execute a second up tile, so they take the final experts in reverse
  chunk order. On entering an expert the CTA waits for its eight flags
  and copies its decoded rows into activation slot zero once. Three
  weight slots let the next two tiles load during the current tile's
  eight BF16 K32 MFMAs. The up projection still uses two slots.
* A CTA writes the BF16 rows of each down tile through the caches.
  At the end of each expert's part of the chunk it releases the stores
  once and raises one flag per column tile for that expert. A chunk
  has at most 24 tiles, so it spans at most two experts and needs at
  most two releases.
* CTAs 416 through 511 have the shortest down chunks and
  the fewest up tiles. Each folds one column tile after its chunk,
  waiting for all live experts and summing picks 0 through 7 in FP32
  from positive zero before rounding once to BF16.

Run the 512 four-wave CTAs together, two per CU, on an exclusive GPU.
Every CTA finishes up before polling for down and finishes down before
polling for fold. Both handoffs use write-through stores, a CTA release
before publishing flags and cache-bypassing loads after the poll.
Reuse `MoeFfnBuffers` on one stream. All waves read the CTA's counter
before it advances inside the launch. Replay needs no scratch clear.
The optional trace records the last expert's readiness for a chunk
that spans two experts. The optional stuck buffer uses the framework
record layout.

## MoE MLP

The `shared_up`, `shared_reduce` and `shared_down` stages compute the shared
expert. The `fold` stage also adds the rank-local sum. Pass the shared E4M3
weights as `shared_w13` (256 gate rows followed by 256 up rows) and
`shared_w2`, with their canonical group-32 UE8M0 scales. The stages write the
shared input codes and scales, gate/up, SiLU product, down input codes and
scales, down projection and BF16 `partial`.

* After routed up and the input copy, CTAs 448–511 each process one
  64-column tile and one of eight K splits. They quantize hidden rows
  locally and reuse the activation ring for E4M3, leaving the prefetched
  routed down weights intact. Each split accumulates six scaled K128
  MFMAs in FP32. Only column tile zero writes `suq` and `suq_scales`.
* CTAs 504–511 wait on the eight `su_part` flags of their column tile.
  Each starts with split zero, adds splits 1 through 7 in order, rounds
  to BF16 and publishes `su` under one `su_ready` flag.
* CTAs 416–511 load shared down weights before waiting for all eight
  gate/up tiles. Each computes the SiLU product, rounds it to BF16,
  quantizes it and accumulates two scaled K128 MFMAs. Tile zero writes
  `silu`, `sdq` and `sdq_scales`. Each CTA writes its BF16 `sd` tile and
  keeps it through its routed down chunk. That CTA folds the same
  columns, adds the rounded fold and shared down values in FP32 and
  rounds once to BF16 for `partial`.

Use the same 512-CTA residency and stream ordering as the routed MLP. The extra
handoffs use the same write-through, release and poll protocol.
`MoeFfnBuffers` also owns the FP32 split tiles. All live entries are
overwritten on each launch, so no scratch reset is needed.

## MoE FFN

`moe_ffn_plan` joins the stages above with the router and top-k for 1 to 16
tokens. Pass `hidden`, BF16 `router_weight[256, 6144]`, FP32 `router_bias[256]`
and the expert weights and scales to `launch_gluon_glm_loop_moe_ffn_gfx950`.
The launcher requires `renormalize=True` and `routed_scaling_factor=2.5`. Reuse
`MoeFfnBuffers` on one stream with the same residency as the routed MLP.

* CTAs 0–255 each load one expert's complete gate row and all hidden
  rows. Lane l owns K positions 24l through 24l+23 in ascending order.
  Each FP32 chain starts at positive zero. BF16 products in the model's
  range are exact in FP32, so each FMA rounds just the sum. The fixed
  reduction adds six levels within a wave and two across the four waves.
  `ROUTER_FP32_DEPTH = 24 + 6 + 2 = 32` counts each FMA once. The
  reduction order can differ from the regular BLAS projection.
* Each router task publishes one tagged FP32 pair per token in
  `logits`. CTAs 448–511 run shared up before polling. Neither producer
  waits for another CTA. Every CTA loads the correction bias and polls
  the logit pairs, then selects eight experts per row by descending
  biased sigmoid score with lower expert id first on ties.
* For the same logits, weights follow the regular top-k order. Sum the
  eight unbiased scores with the wave tree and replace a zero sum with
  one. For one token, divide each score by the sum then multiply by 2.5.
  For multiple tokens, multiply each score by the quotient of 2.5 and
  the sum. CTA zero stores FP32 `logits`, INT32 `ids` and FP32 `gamma`.
  Every CTA uses its own LDS copies of ids and weights for the routed
  projection. The other 19 outputs come from the stages above.

## MoE FFN top-k handoff

The FFN now issues the router loads before the step counter read. The
router order stays fixed at `ROUTER_FP32_DEPTH = 24 + 6 + 2 = 32`.
Starting at CTA 256, each top-k task handles four rows, one per wave.
Each wave polls only its row of logits, selects eight experts and
stores that row of `logits`, `ids` and `gamma`.

Each wave publishes eight interleaved id and gamma pairs in `choice`,
with a tag on each value. After their producer tasks, all CTAs poll
these 16 values per row. This avoids repeated polls of 256 logits and
repeated selection on every CTA. The `routed_up` START stamp marks the
end of the choice poll. READY follows the route table calculation.

## Attention front

The kind S attention front runs QKV-A, Q/K RMSNorm, Q-B, and the MLA
prologue in one launch. It returns BF16 query rows with 512 absorbed and
64 rotated values per head. It writes the latent and rotated values to
the regular BF16 MLA cache. The caller passes the physical write slots,
the RoPE table, and the MRoPE axis indices.

Use `attn_layer.attn_front_plan` for one to 16 rows. Allocate one
`AttnFrontBuffers` per stream. The caller owns the cache. The launch
reuses the query and scratch and advances a step counter in each CTA.

QKV-A and Q-B use the regular 16 × 32 × 128 scaled MFMA tile and two
contiguous K splits. They publish FP32 partials and flags, and their
consumers add both partials before conversion to BF16. The RMSNorm
reductions use the regular per-thread layouts. Absorption uses the
regular K128 followed by K64 BF16 dot and publishes the BF16 result.

The three projection stages use separate CTAs and issue their weight loads
before polling. In kind S, CTAs without input quantization or Q/K norm
tasks wait 4096 clocks at entry. This gives the code and scale stores
time to reach memory before the weight streams compete with them.
Each projection issues its weight scales before its weights and packs
them into words while the weights arrive.
The largest projection holds the first 16 weight tiles in LDS and the
last eight in registers. The launch requires 256 compute
units with two resident CTAs each on the benchmark GPU.

Kind I also writes the index query and index key cache. Pass the regular
FP32 index head weights at every row count. Pass the regular BF16 WK
projection result for one row and the WK weight for multiple rows.
The launcher returns the head weights by reference.

The index Q projection uses one contiguous K split. The multi-row WK
projection uses eight contiguous splits and sums them in order. The
index key follows the regular Welford LayerNorm, BF16 rounding, RoPE
and Hadamard. Each index page stores 64 keys before its 64 FP32 scales.

The first 64 index Q tasks share their CTAs with absorption. Those
CTAs issue both weight loads before the first poll. The other weight
tasks use separate CTAs. One input quantization CTA per row leaves
space for the index projections on the 512-CTA grid.

### Kind Ib

Kind `Ib` takes the same inputs as kind I except for `index_head_weights`.
Always pass the merged BF16 `index_wk` weight [160, 6144]. Its last 32
rows supply the head projection. The launch returns FP32 head weights
in `AttnFrontBuffers.index_head_weights` for the index score.

CTAs 480–511 each read one weight row at launch for all token rows.
For one token, CTAs 420–451 each compute four key values. The two
groups publish all 160 merged WK values after one BF16 rounding.
The key stage reads the first 128 values from the tagged mailbox.
Multiple tokens use the same eight WK splits as kind I.

Both GEMVs use 24 consecutive FP32 FMAs per lane, six wave additions
and two additions across waves. Thus `INDEX_WEIGHTS_FP32_DEPTH = 32`
and `MERGED_WK_FP32_DEPTH = 32`. This fixed order can differ from
the regular BLAS reduction order.

## Serving

With `--decode-monokernel`, the GLM Loop target runs these launches for
decode and MTP verification with 1–16 token rows.

- Each ordinary visit runs one attention front. Kind Ib writes both
  caches and supplies the index query and head weights to regular top-k.
  Kind S reuses the selection. Both pass the absorbed query to regular
  sparse attention.
- Repeat visits also run the front, as kind S with the first visit's
  weights and their own cache. For 3 to 16 token rows the two launches of
  [Repeat visit attention](#repeat-visit-attention) then attend and merge
  the history and the window. One and two rows use regular attention.
- Each MoE visit, including repeats, runs one FFN launch. It returns
  the BF16 rank partial to the regular collective.

Startup checks every TP8 EP1 shard and binds the weights in place.
Visits on the same stream share buffers per launch kind and row count.
Dense FFNs and all other forward shapes keep their regular code.

The MTP draft layer runs the regular router and top-k, then one `draft_moe`
launch for the routed and shared experts. The router stage of `moe_ffn` sums in
another order than the BLAS library, so it could change the draft's bits. For
the same reason, its first pass (2 to 16 rows) runs the regular index head
weights and front kind `I`, not `Ib`. The later passes reuse the first pass's
top-k and run kind `S`.
