# MoE ops

This reference covers mixture-of-experts (MoE) operations and their
backend-specific contracts.

## Squared-ReLU expert routes

`relu2_moe_routes` applies two expert projections to BF16 activations. It
rounds the up projection to BF16 before squaring its positive part. Weights
may be BF16 or packed E2M1 with an E8M0 scale per 32 input values. The
Triton kernel decodes packed weights tile by tile. The output has one row per
selected route, with zero-filled rows for experts owned by other EP ranks.

Ergo uses `expert_norm_combine` to apply each expert's FP32 RMSNorm scale
to its complete down projection. Normalized rows round to BF16 before the
weighted FP32 sum. With TP, the runtime first reduces the FP32 partial
projections across the TP/EP group. With pure EP, it reduces the per-token
weighted sum.

## Original block-scaled expert rows

The shared Triton route table stores route IDs and expert counts as signed
32-bit integers. The routing launch rejects more than `2**31 - 1` routes.
The legacy Triton BF16 and block-FP8 projections and combine use 64-bit
row bases for token and route buffers.

`block_scaled_moe_routes` consumes original NVFP4 or MXFP8 weights and returns
BF16 `[tokens, top_k, hidden]` rows, gamma already applied inside each expert.
`block_scaled_moe_routes_plan` fixes the implementation for a layer's formats
and widths, and loaders pass every expert weight and scale tensor they load
through `block_scaled_moe_routes_process_tensor`, which rewrites it in place
into the layout that implementation reads (a no-op for the Triton solutions).
With `zero_remote_routes`, remote expert rows contain zero; without it they are
left unwritten. With `fold_slots` the op returns BF16 `[tokens, 1, hidden]`
instead: each token's local route rows summed in FP32 slot order from +0.0 and
rounded once, remote routes adding nothing. Inkling2 folds this way and the EP
all-reduce then adds the ranks' BF16 sums, an all-reduce of `[tokens, hidden]`
rather than of every route row.

NVFP4 quantizes each input row with outer denominator 1536. Each 16-value
group chooses between FP8 E4M3 scales targeting E2M1 maxima of six and four,
using a fixed FP32 pairwise MAE sum; ties retain six. FP4 ties round to even.
Decoded BF16 tiles make NVFP4 products exact; they accumulate in FP32, then
`(input_amax * weight_amax) * reciprocal_rn(1536 * stored_denominator)`
applies before the BF16 output store. The loader owns the stored denominator;
it is not an activation calibration scale or a hardcoded kernel constant. On
Blackwell (`triton_scaled_dot_block_scaled_moe_routes`, SM100–SM103)
`tl.dot_scaled` consumes the payloads and scales directly, so only the
accumulation order inside a tile differs. Every tile shape sums an element's
K blocks alike, so a token's rows do not depend on the batch.

`flashinfer_trtllm_block_scaled_moe_routes` (SM103, widths in whole
256-column K tiles) runs both projections on TRT-LLM-gen batched GEMMs, the
MMA kind and K order of the scaled dot, and matches its rows bit for bit. The
routing quantizer's rows are laid out per expert in GEMM token tiles
(`_tile_routes`, which also writes the GEMM's dynamic-batch metadata and each
row's FP32 output scale), the SwiGLU quantizer reads and writes those rows
through a route-to-row map, and `_gather_route_rows` restores route rows, or
with `fold_slots` the fold reads the tiled rows through the same map. The
token tile is the mean routes per expert rounded up to a power of two, so the
global expert count is an argument; configs that split K are never chosen.
Tile and scale layout are runtime kernel arguments: a new batch size compiles
nothing. The TRT-LLM-gen GEMMs read their tile metadata and stream their
weights before their PDL wait; they wait before reading the activation rows.
So under PDL the decode-sized routing quantizer quantizes its token's chunk
before it waits, stores the tile metadata first and then releases the first
GEMM, which streams weights while the rows are stored; the SwiGLU quantizer
releases the second GEMM right after its wait, the metadata being older. The
early quantization reads `x` before the top-k finishes, which holds for the
router's input: the router waits before it releases its successors.

MXFP8 quantizes input groups of 32 with UE8M0 ceiling scales. Code zero means
`2^-127`, and 255 denotes NaN. Checkpoint scales are already rowwise and must
not be expanded again from a conceptual block descriptor. Normal-range
FP8 times power-of-two values decode exactly into BF16 tiles; extreme
subnormal/overflow cases require separate native scaled-dot validation.

The first projection stores interleaved BF16 gate/up rows. Capped SwiGLU
loads them in FP32, computes sigmoid on the original gate, applies separate
tanh caps, multiplies gamma last and rounds to BF16. On NVIDIA the sigmoid
and tanh are the checkpoint reference kernels' PTX approximations,
`rcp.approx.ftz(1 + ex2.approx.ftz(-log2(e) * gate))` and `tanh.approx.f32`;
the torch oracle evaluates them exactly. The second projection's
quantizer reads that BF16 value, for local routes only. Neither
dropping these BF16 roundings nor moving gamma to the epilogue preserves this
contract. Prefill- and decode-sized launches split this quantizer differently;
NVFP4 row maxima do not depend on grouping, so both give the same bits.

Under PDL, `block_scaled_topk` and the routing quantizer trigger their
dependents before their own wait: their successors read only constant
operands before waiting. The second expert projection maps its routes and
prefetches its weight rows before its wait, and the SwiGLU quantizer before
it loads its routes' expert ids before its own; both are older than the
first expert projection, which waits first. The one-launch quantizer waits
first too; the two launches of the decode-sized NVFP4 quantizer trigger
first, so the second projection prefetches across both.

On gfx950, `gluon_mxfp8_precomputed_moe_apply` runs `moe_apply` for E4M3
experts with UE8M0 [1, 32] scales through these routes. The plan must specify
the `fp8` weight dtype and the `(1, 32)` scale block. The preprocessor
interleaves each expert's gate and up rows with their scale rows. It selects
`gluon_block_scaled_moe_routes_gfx950` on gfx950 and the `torch` oracle on
CPU. The apply takes precomputed top-k and returns the folded `[tokens,
hidden]` partial of the rank's EP expert range and MoE TP intermediate shard.
With `defer_topk_reduce` it returns the weighted route rows in token order, zero
for masked slots and for other ranks' experts, and the caller computes their
FP32 slot sum. The caller reduces the partial over the
MoE TP-EP group. The hidden width and each
intermediate shard width must be multiples of 32. On gfx950, use
`--moe-backend auto` or `--moe-backend gluon` for this apply kernel.
Both projections round their outputs to BF16 before the next operation. The
apply kernel lacks qualification for
`batch_invariant`.

The explicit `torch` route solution supplies a CPU numerical oracle. The
portable `triton` route solution reuses the common route grouping. It is
available through `block_scaled_moe_routes_plan`. Different FP32 reduction
associations remain observable near cancellation and must be checked against
native operator and model references before qualification.

On Ascend, the public module remains importable so model discovery can run,
but GPU block-scaled implementations are not imported. Planning block-scaled
MoE routes on NPU raises `NotImplementedError`, including for an explicit
`torch` solution; the CPU oracle is not an NPU fallback.

Expert selection scores `sigmoid(logit) + bias` with `torch.sigmoid`'s
`expf` and correctly rounded divide, so near-tied experts rank as in the
reference. The router projection keeps the FP32 accumulator: `skinny_mm` for
decode-size rows on NVIDIA, the GEMM facade's FP32 output otherwise.

## Ascend 950 MegaMoE inputs

The Ascend MXFP4 MegaMoE plan exposes its communication buffer through
`input_buffers(rows, max_rows)` after warmup. The views contain, in order,
FP8 activations, packed row-major scales for groups of 32 channels, int64
expert IDs, and FP32 routing weights. They are valid for the current layer
until the next producer reuses the buffer.

During V4.1 prefill and decode, Mega-mHC writes both the BF16 router input and the
quantized expert input. The latter goes directly into the activation and
scale views. For ordinary learned routing, pass the weight and ID views to
`moe_topk` as `out=(weights, ids)`. MegaGate fills them in the same order
and with the same routing values as its allocating path. Replica dispatch
can still remap the expert IDs before MegaMoE stages them.

On all-decode steps the Ascend plan selects low-latency MegaMoE for up to
4096 source rows per rank. Its native metadata holds 16 blocks of 256 rows.
Larger batches use the regular kernel. A direct call requesting low latency
above this bound raises before submitting collective work.

For a synthetic V4.1 prefill benchmark, set
`TOKENSPEED_DSV41_PREFILL_RANDOM_MEGA_GATE=1`. Leave
`TOKENSPEED_MOE_ROUTING_SIMULATION` unset. The producer passes a Boolean
live-row mask and the EP rank to MegaGate. The native random sampler writes
distinct expert IDs and raw FP32 random weights into the same output views.
Padding receives ID `-1` and weight zero. Use learned routing for accuracy.

For text decode, fused learned routing reads the graph-refreshed request
indices to mask filler rows. Under static replica placement, MegaGate maps
each selected logical expert to this EP rank's preselected physical copy
while writing the ID buffer. Load recording consumes these physical IDs.
The mask and the one-replica counts are shared across the layers of each stage.

For a native random decode benchmark, set
`TOKENSPEED_DSV41_DECODE_RANDOM_MEGA_GATE=1` and leave
`TOKENSPEED_MOE_ROUTING_SIMULATION` unset. The `uniform` simulated
logits and native random routing generate different routes. With static
replicas the native random gate emits logical IDs; a device kernel maps
them in place before MegaMoE reads the buffer. With V4.1 DSpark the decode
flag applies to target verification and draft proposal layers. Draft rows
share their request's validity, determined by its cached anchor slot.

## Deferred route outputs

`bf16_moe_routes` returns individual, unweighted expert outputs. Deferred MXFP4
execution also returns a map from each original route to its output row, with
`-1` for remote experts. Gluon Petit returns no map: its combine returns every
route of each local token as `[tokens, topk, hidden]` in `topk` order. Consumers
normalize each route before weighting and summation. Combining routes before
normalization changes the operation.

`triton_bf16_routes_moe_apply` and `gluon_bf16_routes_moe_apply` serve
`bf16_moe_routes` as `moe.apply` kernels to layers that always finalize the
routes themselves (`moe_plan(requires_deferred_finalize=True)`). They return the
routes in token order without a map; rows of other ranks' experts are zero.
They cannot finalize and declare `supports_finalize={False}`; every plan that
does not require a deferred finalize asks for `supports_finalize`, so finalizing
layers never select them.

`gather_moe_routes` restores token/route order from a deferred output map and
zeros absent routes. A kernel declaring `deferred_output_is_token_order` writes
each route it owns to row `token * topk + slot`; with EP > 1 the other rows are
stale, so `gather_moe_routes` still zeros them.

`moe_finalize_add_shared` finalizes the routes of a kernel declaring
`deferred_finalize_is_slot_sum`: one FMA per route in FP32 slot order, one BF16
rounding, then an optional shared-expert row added and rounded again. Every
provider computes the same bits. The portable Triton kernel takes a row map or
token order; on gfx950 token-order routes up to 8192 columns and top-8 take
`gluon_moe_finalize_add_shared_gfx950` (`DeferredMoECombine.finalize`, which
runs when the fused all-reduce after the block does not serve the group).

The solution modules register these operations. Shared Triton helpers live in
`_triton/`, and the CuTe DSL routed reduction lives in `_cute_dsl/`. They use
the same registry and public dispatchers as the other MoE operations.

## Expert placement dispatch

With redundant experts (`--ep-num-redundant-experts R`), a logical expert has
several physical replicas across the EP ranks, and routing must emit physical
ids. Under replicated-input EP, every rank runs the same routing over the same
all-gathered tokens, so the replica choice has to be a pure function of the
token row and the route rank for exactly one rank to own each (token, expert)
pair: `replicas[logical, (row + rank) % count]`.

`ExpertDispatch` holds one layer's tables (`replicas [num_logical, X]` int32,
`-1` padded to a fixed width; `num_replicas [num_logical]` int32). The runtime
keeps them as views of the placement's device tables so an in-place
rebalance reaches captured graphs without reallocating.

`dispatch_topk_ids(topk_ids, dispatch)` is the production implementation of
the replica choice: two gathers and a modulo over `[tokens, top_k]`, in
tensor ops, graph-capturable. Every id must be a real expert in
`[0, num_logical)`; the runtime masks zero experts and padded slots around
the call and counts the mapped ids into its load counters afterwards.

With online EPLB, V4.1 MegaMoE stages logical top-k IDs directly into its
symmetric buffer. The input staging kernel hashes the local token row to a
replica and increments its physical slot counter for live recording rows.
When staging activations for fewer than 64 rows, the first hidden-dimension
tile also handles routing. For 64 or more rows, a dedicated column of CTAs
handles routing so replica lookups can overlap FP8 quantization. Short
sampling windows use a device flag, and CUDA graph replay reads the current
replica tables and row mask at stable addresses.

`block_scaled_topk` takes the layer's `ExpertDispatch` and makes the same
choice inside its own launch: the tables are constant within a forward, so it
reads each expert's first replica and replica count before its PDL wait and
loads only a later replica after selection. The table width stays a runtime
argument.

## Mixed MoE TP and EP

Without an all-to-all every rank of the MoE TP x EP group holds every token.
The rank at EP coordinate `e` and MoE TP coordinate `t` runs the routes to its
contiguous experts `[e * E_local, (e + 1) * E_local)` on its `t`-th shard of
their intermediate size, and the caller's TP x EP all-reduce sums the EP and
TP partials together. An apply kernel can declare `supports_mixed_tp_ep={True}`
when its partial depends on nothing else: it drops routes outside the expert
range itself and reads the per-partition intermediate size from the local
weights. FlashInfer CUTLASS takes both coordinates through its parallelism
config and adds the FC2 bias on TP rank 0 only. `MoELayer` refuses MoE TP > 1
with EP > 1 on a kernel that does not declare it.

It declares it only once a TP2 x EP2 shard sum has matched one unsharded
layer on GPU (`test/runtime/test_moe_mixed_tp_ep.py`). These kernels declare
it: FlashInfer TRT-LLM MXFP4 SiTU, NVFP4 (SiLU and SiTU) and FP8 block-scale,
FlashInfer CUTLASS BF16, Triton BF16 routes, and Marlin MXFP4. Triton MXFP4
adds its FC2 bias on every TP rank, so it does not declare it. The all-to-all
kernels (DeepEP, Gluon Petit) and MegaMoE own the EP exchange, and the gfx950
Gluon EP kernels are tuned for fixed EP sizes at MoE TP 1, so none of them
declares it.

## FlashInfer adapters

### Opt-in SM107 CuTe FC1 with native FC2

Select `solution="flashinfer_cutedsl"` for standard, unclamped SwiGLU on SM107.
Automatic selection keeps the native TRT-LLM kernels. For Qwen's logits path,
FlashInfer's native router selects the experts and produces BF16 weights and
a token permutation. Callers supplying int32 top-k IDs and FP32 or BF16 weights use
`moe_sort`, or pass the metadata their fused small-batch router already filled.
Each route supplies the source token indices or expanded slot indices directly
to the same gather-GEMM. Both paths support local EP experts, direct BF16
output, and deferred output for a caller that combines shared experts.

The CuTe FC1 epilogue applies SwiGLU to the shuffled gate/up accumulators and
writes NVFP4 codes with R128c4 block scales. The standalone TRT-LLM grouped
GEMM consumes these buffers, the native shuffled FC2 weights, and the checkpoint's
per-expert FC2 alpha. Its plan caches the native config index and scratch size.
FC1 and FC2 working tensors belong to the current invocation or CUDA graph.
Only the optional fused small-batch router keeps layer-owned metadata in the
memory-saver region, for up to four token counts. Warm the kernels before graph
capture. Route values can change on replay.

The hidden width must be a multiple of 256 and the intermediate width per
partition a multiple of 128. FC1 uses one input scale. It dequantizes both
projections with the gate scale and folds the up/gate scale ratio into the
output quantizer. Within each layer, `(up_scale / gate_scale) / fc2_input_scale`
must have the same positive, finite FP32 value across all local experts with a
nonzero gate scale. Equal gate/up scales and a common FC2 input scale satisfy
this condition. The native weight packer also requires equal gate/up scales
when the model supplies explicit SwiGLU parameters.
The provider also accepts linear NVFP4 activation codes and scales produced
alongside BF16 router input. LoRA, clamped SwiGLU, and all-to-all EP require
other providers.

For SM107 layers that route from BF16 logits, `--moe-backend flashinfer_hybrid`
uses native TRT-LLM below 1,024 input rows and CuTe FC1 with native grouped
FC2 at or above 1,024. Both paths share one set of shuffled expert weights and
support deferred finalize. The cutoff uses the rows presented to the layer,
including padding in a captured CUDA graph. It was measured with 512 experts
and top-10 routing. The crossover can vary with the expert load. Both paths
honor the layer's `SigmoidRenorm` normalization setting. This provider has
the same weight and activation requirements as the CuTe logits path above.
For MTP models with FP8 draft experts, select `--draft-moe-backend flashinfer_trtllm`.

For single-rank service on a two-domain SM107, `--moe-backend flashinfer_dual_domain`
places the two expert ranges on their respective memory domains. It requires
FlashInfer locality-domain streams and CUDA driver bindings with locality-domain
allocation support. The fused router accepts BF16 top-10 logits for 512 local
NVFP4 experts (hidden size 2560, expert intermediate size 640) with standard
SwiGLU. For 33–512 rows with deferred finalization it routes once and runs FC1
and FC2 on both domain streams. Their output uses the usual slot-order reduction.
Other row counts use the hybrid kernels on the same contiguous weight matrices.
Weight release and resume preserve their virtual addresses.

### TRT-LLM MXFP4 activation

FlashInfer TRT-LLM MXFP4 defaults to standard SwiGLU (`silu(gate) * up`)
when the layer supplies no activation parameters. Explicit SwiGLU and SiTU
parameters come from the model.

The SiTU kernel (`flashinfer_trtllm_mxfp4_situ_moe_apply`) serves SM100
through SM107: on SM107 FlashInfer builds `fused_moe_trtllm_sm107`, whose
MXFP8 x MXFP4 SiTU cubins cover the same tile configurations as SM100's. The
SwiGLU kernels (`flashinfer_trtllm_mxfp4_moe_apply` and its FP16 variant) also
serve SM100 through SM107, from the same SM107 build.

With precomputed routes, the SiTU kernel plans the routes beside the MXFP8
quantize of its input (`triton_mxfp8_quantize_routing`), and FlashInfer runs
only the expert GEMMs from that routing slot
(`trtllm_fp4_block_scale_routed_moe(routing_metadata=...)`). The slot holds
what FlashInfer's routing kernel would write, with each expert's routes in
token order; the expert outputs and their combination do not depend on that
order. A row that picks one expert several times, as the argmax top-k does for
a row of NaN logits, takes one permuted row per pick, as in FlashInfer's
routing. A biased-sigmoid top-k given `num_token_non_padded` (a device row
count) gives the rows past it ids -1 and weights 0, so a padded decode graph's
filler rows take no permuted row. Up to 32,768 routes (2,048 rows at top-16) are
planned this way, while
autotuning, larger batches, and calls FlashInfer serves with no routing tile
keep FlashInfer's routing. FlashInfer's own slot allocator stops at top-8 and
512 experts, so the adapter sizes the slot itself. Under PDL the launch waits
for its predecessor first and releases the expert GEMMs only once every
program's stores are visible, since they read the tile metadata before their
own wait. The plan programs come first in the launch's grid, so they run
beside the quantize programs. Up to 16,384 routes each plan program counts all
routes itself in 8,192-route histogram passes, two at 1,024 rows at top-16.
Past 16,384 routes a count launch first histograms each 2,048-route slice
once; each plan program sums those slice counts and histograms only its own
slice's routes before its tokens. On SM107, for a Kimi K3 TP8 expert call (896
experts, top-16, 3,584-wide latent) under graph replay, quantizing and planning
take 3.8, 6.2 and 9.8 us at 512, 1,024 and 2,048 rows, the last with its count
launch, against 11.0, 13.7 and 20.5 us of FlashInfer's quantize and routing
kernels. Its quantize programs alone take 4.9 us at 2,048 rows, against 3.2 us
for FlashInfer's standalone quantize, since they run at the register count of
the plan they share a kernel with.

The SiTU kernel also takes its MXFP8 input prequantized: E4M3 rows of the
padded width and their linear E8M0 scale bytes, from the plan's
`quantize_input` (`MoELayer.input_quantizer`), which quantizes as the kernel
would. An expert-parallel all-to-all then moves that pair, half the BF16
bytes, and each row is quantized once by its sender instead of once per
receiver. The quantization is row-local, so the experts read the same bytes in
any row order; with planned routes the launch only plans them.

### Opt-in SM90 block-FP8 grouped MoE

`prepare_sm90_fp8_moe(mode=...)` prepares a callable before warmup and graph
capture. Choose `default` for upstream FlashInfer, `expected_m` for the per-call
hint backport, or `optimized` to also enable expert-tile prefix sums and direct
tile-to-expert lookup. Both private modes accept independent pipeline stage
caps for FC1 and FC2.
`moe_plan` selection stays unchanged.

```python
from tokenspeed_kernel.ops.moe import prepare_sm90_fp8_moe

expert_apply = prepare_sm90_fp8_moe(
    mode="optimized", max_num_stages_fc1=4, max_num_stages_fc2=-1
)
# Each omitted stage bound defaults to -1 and keeps upstream selection.
# Pass the usual FlashInfer CUTLASS MoE arguments plus:
# expert_apply(..., expected_m=expected_tokens_per_expert)
```

Private modes apply `sm90_moe.patch` to a cached source copy of FlashInfer
0.7.8 and compile isolated modules, operators, and tuning caches. They require
matching upstream sources, JIT enabled, and both CUDA toolkit and runtime
12.8 or newer. Initialization reports unsupported sources or build settings.
Private cold JIT compilations bind their include path to that versioned source
tree. FlashInfer shares one mutable include-directory store across native
modules, so the private modules use their own: a module loaded later must not
redirect private kernel compilation, and a private module must not redirect the
installed module's cold compilation to patched headers.
The installed FlashInfer package is unchanged. To switch settings, prepare a
new callable, warm it up, and recapture graphs.

`expected_m` is a positive uint32 hint for both expert GEMMs in one call;
omitting it preserves the native estimate. For complete local expert groups,
use `max(1, ceil(local_rows * top_k / local_experts))`; replicated-input EP
must account for remote routes using the global expert count. Routing,
workspace bounds, and the runner's stored estimate are unchanged.

`max_num_stages_fc1` and `max_num_stages_fc2` independently bound the two
expert GEMMs. Each defaults to `-1`, preserving upstream stage selection for
that GEMM. A positive value only excludes candidates above its limit, in
both regular and SwapAB layouts. Tile selection, stage candidates, and
shared-memory checks follow upstream logic. Bounds must be at least four,
the backend's minimum candidate depth; zero is invalid. Different bound
pairs use isolated module, operator, tuning, and kernel caches.

Prefix/lookup scheduling supports SM90 DeepSeek block-FP8 SwapAB grouped GEMMs.
The prefix scan handles expert counts independent of block and warp size and
refreshes metadata on every replay. A bounded lookup covers the first tiles,
then falls back to prefix binary search. Configurations whose scheduler
metadata would exceed the shared-memory budget retain the upstream scheduler.
Regression tests compare eager and graph outputs with upstream at
`atol=rtol=0`. Performance depends on shape and routing; the mean hint alone
can regress on concentrated routes, so benchmark the intended settings.

Both private modes also change how the SwapAB grouped GEMM moves data, without
changing its accumulation order. When a weight-scale row is a multiple of 16
bytes, the TMA thread prefetches each tile's weight scales with the tile's first
pipeline stage, so the math warps no longer load scales and synchronize at every
tile boundary. Weight loads carry an L2 evict-first hint: weights are read once
per call, and evicting them first keeps the GEMM from evicting, and writing
back, data that earlier kernels left in L2, which would otherwise fill the
pipeline gaps the prefetch removes. With prefix/lookup scheduling, each block
reads the expert offsets once into shared memory while its barriers are set up,
and fills the lookup table per expert instead of searching per tile.

### Fused SM90 gated FC1

The private `optimized` mode fuses eligible block-FP8 SwiGLU calls with
hidden size 512, intermediate size 1024, at most 256 input rows, and an
`expected_m` value that is positive and less than 32. Bias, LoRA, AWQ,
min-latency mode, and a separate FC2 FP8 quantization scale retain their
paths. The supported paired tile has 128 output channels per half and
at most 32 token rows; other shapes retain the execution path.

A paired tile computes matching gate/up blocks and applies SwiGLU and 1x128
FP8 quantization before writing its output. Both BF16 rounding points
are preserved: after FC1 accumulation and after SwiGLU. FC2 consumes the dense
FP8 buffer and padded scales directly. Its BF16 output uses separate workspace,
and the input descriptor is bounded by the current invocation's capacity.

With `enable_pdl=True`, only the fused FC1 and its FC2 launch as programmatic
dependents; other grouped GEMMs stay stream-ordered, as upstream. The matching
eight-stage FC2 can load its first weight tile and weight scales into shared
memory before waiting for FC1. FC1 triggers dependents only after its own
dependency wait and writes neither routing metadata nor weights; activation
and activation-scale reads remain after the dependency wait.
`enable_pdl=False` keeps all grouped launches ordered and disables this
first-tile prefetch.

Prepare and warm the callable before graph capture. Fusion and prefetch variants
have distinct content-keyed kernel caches, and route metadata is refreshed on
replay. Performance depends on routing; benchmark the intended workload.

### Fused NVFP4 quantization and routing

The SM107 routing frontend also has a two-domain entry for two equal expert
ranges. It computes global top-k and activation quantization once. Each
FlashInfer body receives tile counts, local expert IDs, and permuted token rows
for its range. Both bodies share the inverse map into a joined FC2 output.
The caller supplies the second body's starting row so unused workspace at
the end of the first body is handled correctly. This kernel entry can be
exercised independently of service dispatch and weight placement.

On SM107, `TOKENSPEED_FUSED_NVFP4_ROUTING=1` lets the FlashInfer TRT-LLM
NVFP4 backend combine three operations in one CUDA launch. It selects the
top 10 experts from BF16 logits and normalizes their weights with softmax,
quantizes the 2,560-wide BF16 activation to NVFP4, and builds the expert
tile maps for the first GEMM. The expert GEMMs use the tile and tactic
selected for the original logits path. The caller can still combine the
routed output with the shared expert in its usual finalize step.

The frontend supports 512 local experts and a 640-wide intermediate. It runs
from 128 token rows up to the 512 rows its single routing cluster can
represent. Larger batches use the native FlashInfer path. FlashInfer also
handles quantization and routing when 4over6 is enabled or FP4 quantization
fast math is disabled, so FC1 receives activations packed with the requested recipe.

The setting defaults to off. Enable it before starting the process. It takes
effect with deferred finalize and PDL after FlashInfer has tuned the logits
path and the shape has warmed up. CuTe DSL reuses the compiled frontend for
row counts with the same launch geometry. The host caches workspace shapes
and dtypes. Eager calls and CUDA graphs own their device buffers.

### NVFP4 routing-map padding

The pinned FlashInfer version (0.7.8) initializes unused rows inside active
expert tiles of `permuted_idx_to_token_idx` to `-1` in its routing producers.
This prevents unnecessary activation loads in the first GEMM without a separate
fill-kernel launch. Routing refreshes live mappings and tile padding on every
invocation, including CUDA graph replay and both logits and precomputed top-k
entry points. Allocation slack beyond the active tiles and the launcher's extra
guard entry are not part of this initialization contract.

`thirdparty/flashinfer/trtllm_moe.py` uses the upstream native module while
retaining the private runner for the small-batch tactic policy described
later. Warmup must finish before graph capture.

Prepared routing gates PDL with the caller's `enable_pdl` and FlashInfer's public
`utils.device_support_pdl` check, matching the upstream fused entry points.

Regression coverage includes live and padded mapping entries, local expert
partitions, PDL on/off, changing routing within one captured shape, graph replay
after workspace corruption, untouched allocation slack/guard, and output
equality with the upstream operator.
Expert-partition tests retain the loader's global activation input scales while
sharding expert weights, and select SiTU through FlashInfer's activation enum.

### BF16 intermediate sizes that are multiples of 64

FlashInfer's BF16 TRT-LLM launcher (`Bf16MoeLauncher::check_moe`) rejects an
intermediate size per partition that is not a multiple of 128. Its BF16 cubins
need only 64 for gated activations: GEMM1's rows, twice the intermediate size,
are tiled by 128, and GEMM2 reads its K, the intermediate size, in 128-byte
blocks of 64 elements. Non-gated activations still need 128.

`thirdparty/flashinfer/trtllm_bf16_moe.py` builds a private copy of the
installed launcher in which only that check requires 64 for gated and 128 for
non-gated activations. It uses a source-keyed JIT
module, private operator names, and cloned entry points, and refuses a launcher
whose check it does not find exactly once. The BF16 TRT-LLM SiLU/SwiGLU
kernels declare `ispp_alignment` 64 when the adapter applies to the installed
FlashInfer and FlashInfer's JIT can compile the private module, and 128
otherwise, with a warning that names the reason. The ReLU2 kernels in that file
keep 128. The private module is not in FlashInfer's AOT jit-cache, and ninja
rebuilds a module left in the JIT workspace whenever the build changes, so this
needs `FLASHINFER_DISABLE_JIT` unset and FlashInfer's nvcc (`FLASHINFER_NVCC`,
else `bin/nvcc` under its CUDA home). The adapter decides this once per
process at import, without compiling, so kernel selection and layer padding
agree. Only sizes that are not multiples of 128 run on the private launcher;
the first such layer JIT-compiles the whole private TRT-LLM MoE module during
warmup. Other sizes keep FlashInfer's stock module. These layers keep
FlashInfer's BF16 routing behavior.

### FP32 correction bias for in-kernel DeepSeekV3 routing

FlashInfer's grouped DeepSeekV3 router (`routingMainKernel` in
`trtllm_fused_moe_routing_deepseek.cu`, used when `n_group > 1`) casts the
correction bias to the BF16 output type before adding it to the FP32 sigmoid
score, and its tanh-form sigmoid returns 0 for strongly negative logits.
Reference routers such as DeepSeek-V3's add the bias in FP32, and so do
TokenSpeed's top-k routers. A model opts in per layer with
`routing_config["fp32_correction_bias"] = True`; nothing enables it by default.

`moe_plan(fp32_correction_bias=True)` keeps a kernel that routes from logits
only if its `_tokenspeed_fp32_correction_bias` hook returns True, and otherwise
plans precomputed top-k. Only the BF16 SiLU/SwiGLU TRT-LLM kernel that routes
from logits has the hook; the BF16 ReLU2 kernels do not. That hook builds,
when the plan is made, a copy of FlashInfer's TRT-LLM MoE module whose routing
source carries the edit of flashinfer-ai/flashinfer#5557 (FP32 bias,
`1 / (1 + exp(-x))` sigmoid), together with the 64-aligned launcher described
earlier when that applies, under private operator names. Each edit must be
found exactly
once in its stock form or in #5557's form; any other source, or a failed
build, logs a warning and the layer plans precomputed top-k. A FlashInfer
build whose routing already has both edits is used as is.

### Qwen3.8 decode tactic

For Qwen3.8's 2,560-hidden, 640-intermediate, 512-expert NVFP4 MoE with
TP4/EP4 and top-k 10, the private runner restricts inputs of at most 32 tokens
to FlashInfer's valid tile-32 tactics. If the native launcher does not offer
tile 32 for a profile, all native tactics remain available. Other models and
larger TP4 token counts use the full tuner. Only the matching shape gets a separate
tuning-cache key, so a previously cached tile-8 choice cannot bypass this
policy without forcing unrelated shapes to retune. If FlashInfer removes
either tuning hook, changes the cache-key builder signature, or moves runner
construction outside the cloned entry points, the adapter raises an error.
When FlashInfer splits its module factory and runner-namespace builder, both
are rebound so the operator closures keep the same private tactic policy.

The cache-key builder derives the policy tag from the target profile.
During autotuning, this is the profile that `p.get_opt_shapes()` selects; during
serving it is the bucket matched to the request. FlashInfer passes caller
tensors when checking a profile, but synthesized tensors when storing its
winner, so the cache-key builder must not compute token-dependent tags from
those tensors. A scoped hook on FlashInfer's shared cache-key builder adjusts
only the private runner's keys. Other runners, cache persistence, and
measurement remain unchanged. Different token profiles continue to store
independent winners.

The policy targets CUDA-graph latency across routing, shared experts, and MoE
GEMMs. On the measured BS1 MTP3 graph, FlashInfer 0.7's isolated-kernel tuner
selected tile 8, leaving an idle interval before routing. This policy keeps
tile 32 available for that shape while retaining upstream routing and GEMM
implementations.

With TP1 (all 512 experts local), the policy covers the 128- to 512-token
buckets instead (65 to 512 rows: 17 to 128 requests with four MTP rows each).
It keys on the token bucket, so TP1 prefill and extend batches of 65 to 512
tokens get tile 32 as well. FlashInfer tunes on balanced routes, about 2.5 to
10 tokens per expert there, and usually picks tiles of 8 or 16 tokens. Decode
routes are skewed: on routes captured from a real-text prefill, a batch of 32
requests x 4 rows reaches only about 161 of the 512 experts per layer, and a
few experts take most of the rows. On SM107 with FlashInfer 0.7.5 and those
routes (routing, FC1 and FC2 in a CUDA graph with PDL), the tuner's pick vs
the tile-32 pick it makes under this policy, us per MoE call:

| Rows | Default tuner | Tile 32 |
| --- | --- | --- |
| 128 | 60.16 | 54.26 |
| 256 | 67.55 | 63.68 |
| 512 | 84.80 | 75.71 |

On balanced routes tile 32 costs 1.3 to 2.5% per MoE call at 33 to 256 rows.
The 64-token bucket (33 to 64 rows) keeps the full tuner: tile 32 saved 3% per
call on the captured routes but nothing in serving at 9 to 16 requests, and
tile 8 wins at 33 rows. At 8 to 32 rows the tuner's tile-8 and tile-16 picks are
as fast or faster, and from the next bucket (768) the tuner already picks tile
32, so other buckets keep the full tuner.

### Kimi-K3 decode tactic

The MXFP4 precomputed top-k path launches through the same private entry
point, so its tuning gets the private runner's policies. For Kimi-K3's TP8
experts (896 experts of 3,584 hidden and 384 intermediate, top-k 16), the
runner restricts the 256- and 512-token buckets (129 to 512 decode rows) to
tile 32. FlashInfer tunes on balanced routes, about 9 tokens per expert at
512 rows, where tiles 8 and 16 win. In decode a few experts take 40% to 50% of
the rows, and tiles of 8 or 16 tokens re-read their weights for every tile. Over
16 serving routings per size on GB300, tile 32 takes 171.5 us at 256 rows
(tile 8: 218.5 us) and 222.9 us at 512 rows (tile 16: 249.8 us); outputs are
bitwise identical across tiles. Prefill chunks in these buckets see the same
skew: rows drawn independently from serving routings put up to 120 of 256 rows
on a single expert, and tile 32 takes 157.4 us at 256 rows (tile 16: 164.7 us, tile
8: 205.0 us) and 209.0 us at 512 rows (tile 16: 235.9 us). The 128-token bucket
measured no faster with tile 32 in serving, and tile 64 leads from 768 rows, so
other buckets keep the full tuner.

On SM107 the 128- and 256-token buckets (65-256 decode rows) keep tile 16
instead; the 512-token bucket keeps tile 32. The following table compares
decode-step latency for Kimi-K3.1 Pro at TP8 on two nodes of four SM107 GPUs.
The runs used DSpark with an 8-token verify window, synthetic acceptance 2.32,
greedy sampling, and a 6k-token context. The baseline is tile 8 at 128 tokens
(the tuner's pick) and tile 32 at 256 tokens. Each policy ran two server
sessions that share every other tuned tactic:

| Requests | Decode rows | Baseline (milliseconds per step) | Tile 16 (milliseconds per step) | Change |
|---|---|---|---|---|
| 16 | 128 | 25.15 | 24.78 | &minus;1.45% |
| 24 | 192 | 29.81 | 29.59 | &minus;0.75% |
| 32 | 256 | 35.95 | 35.63 | &minus;0.89% |

Other architectures keep the preceding policy, since the GB300 routings favored
tile 32 at 256 rows.

### MXFP4 SiTU down projection

**Why.** At TP8, Kimi-K3's down projection has K = 384. A trtllm-gen FC2 work
tile (128 hidden rows of one route tile) holds two 256-wide K stages, the
second half empty, so per-tile costs dominate: the FC2 streams its weights at
62-73% of HBM bandwidth, where the FC1 (K = 3,584) reaches 92-97%.

**When.** With a precomputed routing slot (up to 32,768 routes: decode batches,
and prefill or extend chunks of up to 2,048 tokens at top-16) and deferred
finalize, `flashinfer_trtllm_mxfp4_situ_moe_apply` runs the tuned tactic's
trtllm-gen FC1 alone (`thirdparty/flashinfer/trtllm_mxfp4_situ_fc1.cu`) and the
FC2 through the `("moe", "mxfp4_down")` op, if the platform has a kernel whose
traits match the tactic's FC2: route tile, input `block_scale_layout`, MMA K
and K slices, and the layer's hidden and intermediate sizes.

**How.** `cute_dsl_mxfp4_down` requires a tcgen05 GPU, route tiles of 8-64
rows, R8c4 input scales, an FC2 config that keeps K in one CTA, and hidden and
intermediate sizes that are multiples of 128. It walks (route tile, 128-row
hidden tile) units in persistent CTAs through one TMA ring of 128-wide K
stages, so each unit's weights stream while the previous units finish. The
startup warm-up compiles every variant a layer can select (each route tile of
up to 32 rows and MMA K that some trtllm-gen FC2 config of the device maps to)
by launching it on zero route tiles, so the serving path uses the precompiled
kernels.

**Numerics.** It reads the trtllm-gen layouts as they are (shuffled W2,
R128c4 weight scales, R8c4 FC1 scales, the routing slot's tile tables) and
issues the block-scaled MMAs of the native FC2 config's K (K64 on packed E2M1
where the config does, as on SM107; K32 on byte-container E2M1 otherwise), in
K order into FP32 with one BF16 rounding, so its rows equal the trtllm-gen
FC2's bit for bit.

**Fallback.** 64-row route tiles, where the down kernel takes 19-20% longer
than the fused FC2 at 512 to 2,048 rows, split-K FC2 configs, larger route tiles (R128c4 scales), layers
with biases or a clamp limit, untuned shapes and calls without a routing slot
keep the fused FlashInfer call. Where a registered down kernel fits the layer
but the tuned tactic still keeps the fused FC2 (no tactic, another route tile,
or an FC2 config no kernel reproduces, as a new FlashInfer cubin set could
give), one warning per shape names the reason; a GPU test checks that Kimi-K3
TP8's decode widths on SM107 take the down kernel.

### NVFP4 squared ReLU

Nemotron-H experts use a non-gated `relu(x)**2` activation. GEMM1 holds only
the up projection, so `w13` is `[E, I, H]` rather than `[E, 2I, H]`. The weight
preprocessor skips the gate/up half swap and permutes with
`is_gated_act_gemm=False`. FlashInfer tiles non-gated GEMM1 rows by 128, so
the kernels declare an `ispp_alignment` of 128 instead of 64.

The kernel applies `output1_scale_gate_scalar` to the GEMM1 accumulator before
squaring and `output1_scale_scalar` after. Squaring is not linear, so the
GEMM1 dequant `a13 * w13_scale_2` must go in the first scale and the second
scale carries only the GEMM2-input requant `1 / a2`. This is the SiTU recipe.
The SwiGLU recipe folds the up-half dequant into the second scale, which would
be wrong here. The kernel test checks non-unit input scales against a
dequantized reference, and checks in-kernel sigmoid-plus-bias routing with 512
experts and top-22.

### Packed FP8 expert intermediate

The matrix-based routed-expert path converts the clamped gate/up result into
E4M3 inputs for the down projection, with one FP32 scale per 128 activations.
It preserves BF16 intermediate rounding and clipping before conversion.
Unsplit projections
fuse conversion into the activation producer; split projections combine their
partial results before the nonlinear activation and conversion. Only FP8 values
and scales are materialized. The first BF16 input conversion still uses the
shared quantizer rather than an upstream model operation.

### Unquantized CUTLASS MoE workspace

`flashinfer_cutlass_unquant_moe_apply` hands `cutlass_fused_moe` one
persistent scratch buffer per device (`cutlass_unquant_moe_workspace`),
sized through `cutlass_fused_moe_workspace_size`, zero-filled when it is
allocated or grown, and reused across layers and calls. Left to allocate its
own scratch per call, the SM90 chain read bytes it never wrote: for some
(EP rank, routing) combinations the rank's routed output was NaN for finite
inputs, reproducibly for that call, while the identical call with any
caller-provided buffer matched the FP32 reference. Stream ordering serializes
consecutive MoE layers through their activations, so one buffer per device
is never in use by two calls at once; a model that overlapped two MoE calls on
separate streams would need one buffer per stream. PDL stays off in this
chain for the race described in the BF16 CUTLASS section of `flashinfer.py`.

FP16/BF16 unquantized CUTLASS plans default to fused finalize. Fusing
the top-k expert reduction into the GEMM2 epilogue uses floating-point
atomics and does not preserve the reduction order across calls. The plan's
`cutlass_fused_finalize` value is passed explicitly to both the workspace
size query and the MoE call. Set it to `False` for a separate reduction.
Choose the value before warmup and CUDA graph capture; changing it after
capture does not update recorded kernels. This controls
one reduction, rather than the complete deployment's determinism contract.

### FP8 per-channel TRT-LLM experts

The FP8 per-channel TRT-LLM section of `flashinfer.py` runs `fp8_channel`
experts (compressed-tensors FP8 dynamic W8A8: one FP32 scale per weight row,
activations quantized per token) on FlashInfer's
`trtllm_fp8_per_channel_scale_moe`. The kernel reads the per-row scales in the
weights' own resident row order, so the weight preprocessor moves every scale
with its row: the `[gate | up]` to `[up | gate]` swap, the gated-activation
interleave, and the epilogue-tile shuffle. Its per-expert output scalars stay 1.
Each rank pads its own intermediate partition to a multiple of 64 with zero rows
and columns whose scales are 1, so a rank's channels do not move and the padding
adds exactly zero, also to the per-route FC2-input quantization. Partitions that
are a multiple of 64 need no padding: on GB200 the kernel output for a multiple
of 64 is bit-identical to the same experts padded to the next multiple of 128.
The FC2 input is quantized per routed row by TRT-LLM's `perTokenQuantization`
(scale `max(amax / 448, 1 / (448 * 512))`, codes `x * min(448 / amax, 448 *
512)` in FP32, rounded to BF16 and then to E4M3, `amax` over the BF16 row). The
cubins need `usePerTokenSfA` and `usePerTokenSfB`; they are not among the BF16
and NVFP4 MoE cubins, so an offline cache must hold them.

The kernel takes precomputed routes only as BF16 weights packed with the
expert ids. With FP32 route weights the routed kernel stops before its
finalize and `moe_finalize_fuse_shared` combines the per-route outputs with the
FP32 weights, accumulating in FP32 and rounding once to BF16.

## FlashInfer CuTe DSL NVFP4 SiTU

`flashinfer_cutedsl_nvfp4_situ_routed_moe_apply` runs Kimi-K3 NVFP4 SiTU
experts on FlashInfer's CuTe DSL fused MoE (`--moe-backend
flashinfer_cutedsl`); `auto` keeps the TRT-LLM-Gen kernel. The preprocessor
converts the checkpoint layout: W13 rows `[gate | up]` become `[up | gate]`
interleaved in 64-row groups, and the linear E4M3 block scales are swizzled
per expert. The scale storage stays expert-major and the kernels read it
through an MMA-layout view, so DWDP streams these experts like the TRT-LLM
layout. FC1 alpha is `a13 * w13_scale_2` and FC2 alpha `a2 * w2_scale_2`. The
kernel quantizes the GEMM2 input with one global scale (`1 / a2`), so the
preprocessor rejects checkpoints whose per-expert `a2` differ (Kimi-K3-NVFP4
ships 1.0 everywhere).

Expert parallelism uses global routing IDs and computes only the local
expert shard; the caller owns dispatch and combines the ranks' partial outputs.
EP1 execution also supports DWDP's full-expert views over sharded weight storage.

The apply uses one fixed tactic (256-row routing tiles, 2-CTA clusters) and
always finalizes. `plan["cutlass_fused_finalize"]` (on by default, off under
`--no-moe-cutlass-fused-finalize` and `--numerics rl-bitwise`) picks FlashInfer's
fused finalize, which adds routes into BF16 rows with atomics in arrival order,
so repeated calls differ in the last bits, or the separate finalize, which sums
each row's routes in FP32 in slot order and repeats bit for bit. On GB300 at K3 prefill shapes
(896 experts, top-16, uniform routing) the routed MoE layer is 5-6% faster than
TRT-LLM-Gen at 16K rows and 11% faster at 24K rows beside a peer weight copy.

## CuTe DSL MXFP4 SiTU

With MXFP4 expert weights, `--moe-backend flashinfer_cutedsl` selects the
in-repo TensorRT-LLM grouped-GEMM port (`thirdparty/cute_dsl/mxfp4_grouped_moe.py`,
launched from `_cute_dsl/mxfp4_moe.py`), not FlashInfer's NVFP4 kernel. AUTO
continues to select TRT-LLM-Gen. Both GEMMs use native MXFP8 activations x MXFP4
weights, E8M0 scales per 32 values and FP32 accumulators; TMA unpacks FP4 into
byte containers in shared memory for the MXF8F6F4 instruction. The preprocessor
converts W13 `[gate | up]` rows into interleaved group-32 `[up | gate]` rows
for the fused FC1 epilogue and puts each expert's block scales in the MMA atom
layout, independently per expert so the peer-weight store can stream them.

One invocation runs these kernels, all with invocation-owned scratch:

1. `_quantize_and_count_routes` quantizes each token to MXFP8 once and counts
   its routes in eight sharded counters, which avoid contended atomics.
2. `sort_routes` scans the shards into padded per-expert offsets, then scatters
   source-token gather indices and inverse output indices. Padding rows hold -1.
3. `_expand_fc1` expands the quantized inputs and their
   scales to the padded route rows.
4. FC1 grouped GEMM fuses SiTU and E8M0 requantization into its epilogue,
   storing MXFP8 directly: no global FP32 intermediate.
5. FC2 grouped GEMM with swapped operands writes one BF16 row per route.
6. `_finalize` sums the weighted routes in FP32 slot order and stores BF16,
   which keeps TRT-LLM-Gen's rounding boundaries.

Both projections use adaptive tiles for every token count, with one persistent
kernel launch per projection. GPU counts select a 64-row tile for up to
64 routes and a 128-row tile for up to 128. Larger experts compare the padding
of 192- and 256-row tiles. When the wide MMA would use overlapping accumulator
columns, the 192-row tile is preferred with up to 64 additional padded rows.

Each expert's routes are spread across its tiles, with the live MMA width
rounded up to 16 rows. The tile tables carry the expert and live width. Both
GEMMs derive input rows from the region base and the tile index. Each cluster
processes the nonempty capacities using the same shared arena. Before a later
pass can reuse that storage, the cluster finishes the current pass and each
CTA invalidates its shared-memory pipeline and TMEM deallocation barriers.
TMEM pointer retrieval, epilogue, and scheduler synchronization use
`barrier_cta_sync` with explicit participating thread counts because only their
assigned warps reach these barriers. This non-aligned primitive is supported in
CUTLASS 4.8.0 and 4.9.0.

The route counts are read on each CUDA Graph replay.
FC1's expansion skips activation writes for padded dynamic rows and
still initializes their scales. Each live MMA column reads its own input row.
The adaptive MMA loop elects one issuing lane for all instructions in an
operand stage.

FC2's 256-row geometry stores 64 route rows per epilogue subtile. Its first
TMEM load reads the overlapping accumulator columns, releasing them to MMA
before conversion and the first TMA store. The 192-row geometry retains
32-row subtiles when masking padding to avoid extra tail work. Shared-memory
sizing reserves the one output buffer FC2 actually uses, preserving A/B
pipeline depth with the wider subtile. Per-route BF16 rounding is unchanged.
When a store subtile is at least as wide as the minimum native MMA width,
the scheduler's native width also identifies its occupied store subtiles;
the epilogue reuses that metadata instead of probing the route map again.
Native-width probes treat rows beyond source storage as padding. Finer store
subtiles retain their padding probes.

Model dimensions, SiTU constants and the tile geometries specialize
compilation; token, padded-row and expert counts stay runtime arguments, so
changing token or route counts reuses the compiled functions.
Compilation caches retain no tensors.

The plan requires 128-aligned hidden and per-rank intermediate sizes, all
experts local (expert TP is supported), and precomputed top-k with BF16 route
weights. An expert ID of `-1` masks the slot. Only live slots enter the grouped
GEMMs. The kernel always finalizes the weighted sum, returning a zero BF16
row for a fully masked token.

GPU regressions compare BF16 outputs bit for bit with the TRT-LLM-Gen cubins:
random and skewed routing, every tile geometry, repeated expert ids, CUDA
graphs with changing inputs, JIT reuse, offsets above 2^31 and repeated memory
release/resume.

The routed-layer measurements use identical inputs and checkpoint weights for
both backends. TRT-LLM-Gen is autotuned at each token count, with PDL disabled
for both backends. Timing covers input quantization, routing of preselected
experts, FC1, SiTU/requantization, FC2 and finalization. Router/top-k, shared
experts and collectives are outside the measured layer.

Results use H=3584, 896 experts, top-16 and uniform random routing, with
medians of 32 alternating rounds of CUDA-graph replays and bit-identical outputs.
These qualify the listed shapes only; other token counts and routing
distributions need separate measurements.

| GPU | Intermediate | Tokens | CuTe DSL (ms) | TRT-LLM-Gen (ms) | Latency reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| B300 | 3072 | 8192 | 5.3032 | 5.9963 | 11.56% |
| B300 | 3072 | 16384 | 10.1984 | 11.2407 | 9.27% |
| B300 | 3072 | 24576 | 12.9676 | 13.8292 | 6.23% |
| GB300 | 256 (TP8 shard) | 8192 | 0.6916 | 0.7237 | 4.43% |
| GB300 | 2048 | 8192 | 3.0259 | 3.3533 | 9.76% |
| GB300 | 256 (TP8 shard) | 16384 | 1.2331 | 1.3084 | 5.75% |
| GB300 | 2048 | 16384 | 5.8947 | 6.3542 | 7.23% |
| GB300 | 256 (TP8 shard) | 24576 | 1.6385 | 1.7339 | 5.50% |
| GB300 | 2048 | 24576 | 7.1892 | 7.9832 | 9.95% |

## FlashInfer Cake MXFP4 SiTU

`flashinfer_cake_mxfp4_situ_routed_moe_apply` runs Kimi-K3 MXFP4 SiTU experts on
FlashInfer's Cake dense grouped-GEMM kernels (`--moe-backend flashinfer_cake`);
`auto` keeps the TRT-LLM-Gen kernel. Both take MXFP8 activations on MXFP4
weights. Cake is the faster of the two on prefill-sized batches (one K3.1 MoE
layer of 24,576 rows on one GB300 GPU holding all 896 experts: 9.8 ms against
11.4 ms) and the slower one at a couple of thousand rows, so it is meant for
prefill ranks.

- SM103 (B300/GB300) only: FlashInfer builds the Cake kernels for `sm_103a`,
  which SM100 cannot load, so the plan is not selected elsewhere.
- Routing is precomputed top-k; the kernel always finalizes.
- One rank holds every expert it routes to (`supports_ep` is false); DWDP prefill
  ranks qualify, and the preprocessor returns expert-major weights for the
  peer-weight store.
- The dense chain serves 1025..7168 rows and 8192 rows upward. Other counts are
  padded up to the next served count with rows whose output is dropped.
- Each call takes its scratch from the CUDA caching allocator (1.8 GiB at 24,576
  rows) and keeps nothing afterwards.
- The chain rounds every expert's output to BF16 and adds the top-k of them in
  BF16 in no fixed order, where TRT-LLM-Gen sums in FP32 and rounds once. The
  result differs from TRT-LLM-Gen by about one BF16 ulp per element and is not
  bit-reproducible between runs.

## FP8 per-channel experts

Per-channel FP8 experts store weights in FP8 E4M3 with FP32 scales per output
channel and quantize activations per token. FP32 routing weights remain FP32
during combination. Native FP8 matrix arithmetic uses FP32 accumulators but
need not match sequential FP32 arithmetic.

On SM90 the Triton kernel stays at 32 rows per tile. A 64-row FP8 tile lowers
to wgmma, whose accumulator is coarser than FP32, and misses the FP64 reference
by 5e-3 to 7e-3. The smaller tiles stay within 5e-4 but give up wgmma's
throughput: from 2048 tokens, and on wide experts at every size above 512, they
run slower than 64-row tiles would.

## Shared MoE precision policies

The unquantized Triton MoE normally keeps GEMM1 accumulators in FP32 through
SiLU and combines route outputs with FP32 weights without intermediate rounding.
Callers retain that behavior.

An execution plan with `precision_policy="bf16_route_accum_fp32"` and an explicit
positive finite `output_scale` requests these distinct boundaries:

1. Round each GEMM1 gate/up projection to BF16; compute SiLU and multiplication
   in FP32, then store the intermediate in BF16.
2. Accumulate GEMM2 in FP32 and store each expert output in BF16.
3. Multiply each expert output by its unscaled FP32 route weight, then round
   each weighted route to BF16.
4. Sum those routes in ascending expert-ID order in FP32, multiply by
   `output_scale` in FP32, and only then store the final BF16 output.

The result is rank-local: any tensor-parallel reduction is owned by the caller
and occurs after this final BF16 boundary. Scaling an already-finalized BF16
sum, or scaling routing weights before the per-route rounding, is not equivalent.
Routing must independently implement the caller's selection and normalization
contract. The expert kernel does not renormalize or rescale route weights.

The runtime's `MoELayer` accepts this policy through `routing_config`
keys `precision_policy` and `output_scale`. It requires unquantized BF16 SiLU,
precomputed FP32 top-k weights, unit `routed_scaling_factor`, no expert bias, and
no expert-parallel/all-to-all mode. Automatic backend selection chooses the
shared Triton BF16 implementation. An explicitly requested unsupported backend
fails closed; CUTLASS is not declared equivalent to these rounding boundaries.
No new scheduling or model execution path is introduced.

This correctness-first policy sorts the small selected-expert list before the
dispatch. It is not a performance claim; check its numerics and graph
replay before using its results as an optimization baseline.

## Vendor precision policy

`precision_policy="bf16_vendor_fp32_route"` runs FlashInfer's TRT-LLM BF16
experts (`--moe-backend flashinfer_trtllm`) with the DeepSeekV3 correction bias
added in FP32. It is a different arithmetic contract, not an equivalent of
`bf16_route_accum_fp32`:

| Step | `bf16_route_accum_fp32` | `bf16_vendor_fp32_route` |
| --- | --- | --- |
| Route weights | Unscaled FP32 | Routed scale applied, rounded to BF16 for the kernel |
| GEMM1 gate/up | Rounded to BF16 | Not rounded |
| Weighted route | Each route rounded to BF16 | Not rounded |
| Combine | Ascending expert ID, FP32, times `output_scale` | Vendor slot order, FP32 |
| Output scale | `output_scale` | Must be 1 |

`MoELayer` accepts it for BF16 unquantized SiLU experts with DeepSeekV3
routing, without expert bias, all-to-all, `--moe-combine-order slot`, or an
output scale. The policy asks `moe_plan` for `fp32_correction_bias`: the plan
routes inside the kernel (`flashinfer_trtllm_unquant_moe_apply`) when the
kernel's hook builds FlashInfer's routing with the FP32 bias
(`thirdparty/flashinfer/trtllm_bf16_moe.py`), and otherwise plans precomputed
top-k (`flashinfer_trtllm_unquant_routed_moe_apply`), where the caller's
router adds the bias in FP32. Under expert parallelism, the layer plans
precomputed top-k. In the kernel, `routing_config["routed_scaling_factor"]`
is applied to the BF16 route weights; on precomputed routes the caller folds
it into the FP32 route weights (Beam: in its route epilogue). The intermediate size per partition must be a
multiple of the kernels' `TRTLLM_UNQUANT_ISPP_ALIGNMENT` (64 where FlashInfer's
launcher is relaxed, else 128); the policy refuses a size the layer would pad.
The kernel finalizes its output itself; deferred finalize is refused.

The two routings are not byte-identical: the kernel computes
`fl32(fl32(s * scale) / fl32(sum + 1e-20))` with its fast-math division, the
precomputed path `fl32(fl32(s / fl32(sum + 1e-20)) * scale)`
(Beam's route epilogue with the routed scale, the bytes of TopK's fold). An IEEE
CPU emulation of the two orders on Beam's routing shape differs in about 5 of
10^6 BF16 weights. A
model whose ranks must agree on one routing checks the plan's
`support_routing` across its MoE group.

## Beam's grouped route

`beam_route_weights` (`python/tokenspeed/runtime/models/beam.py`) routes each
token with a grouped sigmoid: the FP32 sigmoid of the router logits plus the
correction bias, the sum of the top two scores in each of 8 groups, the top 4
groups, the top 8 experts of the kept groups, their unbiased scores renormalized
(sum plus `1e-20`) and multiplied by the routed scale.

- `grouped_route.torch_grouped_route` is those statements in PyTorch (any device).
- `_triton/router_select.triton_router_route_lanepar` runs them in one launch,
  one row per program on one warp, byte for byte: the FP32 sigmoid with Torch's
  CUDA recipe (libdevice `exp`, inline `add.rn.f32` / `div.rn.f32`, no FTZ), the
  grouped selection with Torch's radix keys, fill order, and trimmed bitonic
  network (`_triton/grouped_select.py`; the tie permutation is the pinned
  Torch's), and the epilogue with the sum in Torch's CUDA K8 order
  `((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7))` (`_triton/route_epilogue.py`). Its host
  guard `router_route_rejection` admits Beam's routing shape only (256 experts,
  8 groups, top 2 per group, 4 groups, top 8, contiguous FP32 CUDA tensors, at
  least one row, a scale that rounds to a finite zero or normal FP32). It
  launches as a programmatic dependent where `pdl_enabled()`.

Beam calls the Triton kernel on NVIDIA SM90 and newer where the guard admits the
call and the Torch statements otherwise. The GPU tests
(`test/nvidia/ops/moe/test_router_select_cuda.py`) pin Torch's FP32 sigmoid and
K8 sum order first (a mismatch fails, never skips), then compare the two byte for
byte on random rows, tie, edge, and NaN corpora and in CUDA-graph replay.

## Routing weight storage and deferred finalize

`moe_plan` records the selected expert kernel's `topk_weights_dtype`. DeepSeek V4
and Kimi K3 routing store their weights in that dtype after FP32 scoring,
normalization, and scaling. Kimi K3 uses BF16 for TRT-LLM SiTU and FP32 for
MegaMoE and Gluon Petit. Automatic selection of the sigmoid-bias top-k kernel
follows the requested dtype; caller-supplied FP32 buffers keep the FP32 values
of a BF16 request. A pinned solution or override selects by the buffers'
storage instead. Under attention DP, Kimi K3's expert-parallel all-to-all
carries FP32 weights: where the selected router writes caller buffers
(`sigmoid_bias_topk_writes_output_buffers`), the top-k stores its BF16 request
in FP32 buffers, otherwise its weights are cast for the exchange; either way
they are rounded to BF16 once after it.

On NVIDIA, the DeepSeek V4 MoE defers finalization for BF16 activations
whenever the selected kernel supports it (TRT-LLM MXFP4 SwiGLU, Triton MXFP4,
and the other deferred-capable kernels). The kernel returns expert rows and row
indices, and `moe_finalize_fuse_shared` combines them with the precomputed
route weights and the shared expert output in FP32, trimming to the original
hidden width. Some kernels (Triton MXFP4) return no weights; `MoELayer` then
returns the precomputed route weights it passed in. FP16 inputs, ROCm builds
without the fused finalizer, and kernels without deferred finalize keep the
kernel's own finalized output.

Qwen3.5-style shared experts with a sigmoid gate fold the routed finalize into
the gate add (`moe_finalize_gate_add`, portable Triton) when the selected
kernel declares `deferred_finalize_is_slot_sum`: its own finalize is the FP32
top-k slot-order sum, one FMA per route, rounded to BF16 once, so the fold is
bit-identical to the kernel's finalize followed by the gate add. The TRT-LLM
NVFP4 kernels and the gfx950 A4W4 kernel declare it; the A4W4 kernel defers
with token-order rows (zero for experts outside `[0, E)`) and no row map,
which `moe_finalize_gate_add` takes as `None`. A caller can hold the fold's
operands as one `DeferredMoEOutput` (`ops/activation/deferred_moe.py`).
Without post-MoE communication, a model whose next operation is a
hyper-connection combine-norm passes it on unfinalized, and
`residual.gated_residual_finalize_combine_norm` runs the same finalize inside
that launch (see `ops/residual/README.md`).

## Kimi-K3 router

On NVIDIA SM90 and newer, FP32 requests from 2,560 tokens use a vendored CUDA
top-16 router over 896 experts. It consumes contiguous FP32 logits and bias and
writes normalized FP32 weights (scale 1) and INT32 IDs into caller-owned buffers.
Automatic routing of a BF16 request keeps the Triton routers, whose routes are
in another slot order, even with FP32 buffers; `solution="cuda"` with FP32
buffers still takes this router.
The routing-only kernel has no expert-plan workspace or 8,192-token limit.
Other contracts retain their routers.

On gfx950, `kimi3_sigmoid_bias_topk_sorted` also sorts routes by expert for
the A8W4 SiTU decode, in one launch for up to 512 rows. Independent programs
in that launch can carry the shared experts' BF16 down projection.
Both sorts return the same IDs and FP32 weights as
`kimi3_sigmoid_bias_topk` and the same stable block-16 expert order as
`gluon_moe_sorting` with `deterministic_order=True`. Each route's slot is
the expert's first padded slot plus the number of earlier rows selecting
that expert.

With the TP8 projection (768 inputs, 7168 outputs), block size 16 and
17–256 rows, `_gluon/kimi3_routing.py` exchanges atomic words. IDs start
at one in this exchange, so zero means a word has yet to arrive. Through
128 rows each word holds two or three expert IDs. Each workgroup builds
expert masks in LDS, computes offsets and places its own row.

At 129–256 rows, a helper per 16 rows builds the masks and places those
rows. Each word then holds an ID and its FP32 weight as one 64-bit pair.
The helpers reuse the general sort's scratch if it is naturally aligned.
Once every helper has read the pairs, the last clears them for reuse.
The dispatch limits producers to the device's CU count. Separate workgroups
project up to 128 rows onto 64 columns with four wavefronts, accumulating
three slices of 256 input columns in FP32.

When the TP8 Iris gather feeds this packed sort, the gather writes one
absolute maximum for each BF16 latent row into the inactive rendezvous
bank, leaving the current bank and epoch unchanged. The next in-gather
rendezvous clears that bank before advancing the epoch. A workgroup per
row in the sort reduces these nonnegative FP32 maxima, computes the
tensor-wide scale and writes the FP8 latent. Stream order makes every maximum
available before the sort starts. This removes the inter-row wait in the
gather while retaining the same per-tensor quantization. In this mode
each publisher handles 256 latent columns or 512 shared SiTU columns.

The general path in `_triton/kimi3_sigmoid_topk.py` sets each row's bits
in global expert masks and increments an arrival counter. Through 32 rows,
each row places its own routes after all rows arrive. From 33 rows, a
sorting program per 512 routes follows the row programs in the grid, waits
for the counter and places its share of the routes.

Every launch leaves the caller-owned scratch ready for the next launch on
the same stream, including graph replay. The last sorting program clears
the general sort's masks and counters. Both self-sorting paths and the
latent gather alternate between two 896-word banks. Each launch clears the
previous bank and its counter while it uses the other bank.

## Kimi-K3 front projections

`try_latent_moe_input_projections` runs a registered fused implementation or
returns `None` before any projection. This lets the runtime retain the
separate projections and their stream scheduling for unsupported inputs.
`latent_moe_input_projections` keeps its portable composition when no fused
implementation is available. The generic packed Triton kernel
(`triton_latent_input_packed`) is registered on AMD only: on NVIDIA the
separate vendor GEMM projections are faster, so below the fused front's row
bound no fused kernel matches and the runtime keeps the separate path.

`cuda_latent_input` is the vendored FlashInfer/Cake fused front
(`thirdparty/cuda/kimi3_latent_front.py` and `csrc/kimi3_latent_front/`): one
persistent launch produces the FP32 router logits, the BF16 latent input and
the BF16 SiTU-activated shared-expert input. It is registered on SM100 and
SM103, with launch planning based on the device's SM count,
for 2048 BF16 rows or more (no upper bound: the plan scales with the row
count), Kimi-K3's replicated router/latent weights, full shared-expert weights,
and SiTU clamps 4 and 25. Attention-DP uses it only
without shared-expert TP; EP routing/quantization and the shared down projection
keep their owners. Smaller shapes and shared-expert TP retain their
paths.

`try_latent_moe_route_projections` serves callers whose shared experts read
other rows than the router, as under attention DP with TP: the shared experts
project the replica's rows, the router and the routed latent this rank's slice.
The router and routed weights are consecutive rows of one tensor (packed at
construction), and `torch_mm_latent_route_input` (NVIDIA) projects them with one FP32-out
cuBLAS GEMM, then one Triton pass (`_triton/route_split.py`) writes the
contiguous FP32 logits and rounds the latent once. It serves past
`BF16_GEMM_MAX_M` rows, where the router and the latent leave their own small-M
kernels. With weights cold in L2 the packed path took 12.8-17.4 us at 48-224 rows
and 13.8 us at 256, against 14.3-21.4 and 23.8 us for the separate projections,
and tied them from 1536 rows up (a 212-SM GPU, CUDA graphs). Kimi-K3 takes it in
decode forwards only: at prefill widths it only ties, and its FP32 rows of every
token would stay in the startup allocator cache.

The programs are JIT-built through FlashInfer's toolchain like the Kimi-K3
router and do not depend on the FlashInfer package shipping its experimental
kernel sources (release wheels omit them). Prepare/warm up before graph capture;
no persistent activation tensors are cached per layer by this adapter.

## Kimi-K3 shared-expert reduction

With attention DP and TP, decode graphs start the shared-expert reduce-scatter
after EP combine and overlap it with routed normalization and up projection.
Startup warmup prepares both the standalone projection and the fused projection
with residual addition used by eager forwards. Graphs whose stream-fork
branches stay on the capturing stream (HIP) cannot overlap the reduction, so
they keep the fused projection.

## Kimi-K3 MXFP4 MegaMoE

`flashinfer_mxfp4_situ_mega_moe_apply` (`solution="mega_moe"`) runs FlashInfer's
Kimi K3 MegaMoE: the expert kernel dispatches routed rows to their owners and
runs both MXFP4 expert GEMMs with SiTU on MXFP8 activations. A final top-k
reduction combines the returned expert outputs.

The preprocessor rewrites the checkpoint's packed experts in place into the
kernel's layout (gate/up rows interleaved in 16-row groups, block scales
swizzled), so the layer keeps one copy of its weights. Weights are launch
arguments: MoE layers with matching dimensions and activation in an EP group
share one set of workspaces (`thirdparty/flashinfer/kimi_mega_moe.py`).

A workspace's token capacity is a compile-time parameter; the live row count
is not. Both MegaMoE runners use the runtime's startup tuning capacity.
`MoELayer.input_buffers` prepares shared storage in the CPU-backed workspace
region during warmup. MXFP4 compiles power-of-two capacities from 64 to that
bound over shared storage, with fixed region and counter offsets across variants.
The 64- and 128-token buckets signal each input as soon as it is ready.
They use 64-row expert tiles when the average number of routes per expert
at capacity (`capacity * top_k * ep_size / num_experts`) is at most 32.
Larger buckets keep FlashInfer's default tactics.
Each variant is warmed before capture. The router writes IDs and scores directly
into the selected capacity's buffers, and the quantizer writes MXFP8 values
and scales there. Only unused route rows need masking; there is no routing-copy
kernel on this path. All EP ranks use the same per-step capacity.

The kernel is sized for every SM of the device. Above 128 rows per rank its
router spans several CTAs and deadlocks across ranks when another kernel holds
SMs during the launch, so the caller must not overlap it with work on another
stream. Both MXFP4 and NVFP4 MegaMoE join shared-expert work immediately before
launch. Kimi stages MXFP8 or NVFP4 activations and clears unused expert
IDs before the join, overlapping this work with the shared expert. The
shared-expert TP reduction can overlap routed normalization and projection
afterward.

The kernel takes BF16 rows, int32 expert ids and FP32 route weights, and
returns a view of the workspace that is valid until its next launch.

## NVFP4 MegaMoE for Qwen3.5

The `mega_moe` NVFP4 adapter supports gated SiLU (`silu(gate) * up`) and
Kimi K3 SiTU. Gated SiLU selects the kernel epilogue with both SiTU
parameters set to `None`. BF16 inputs are quantized and staged with routing
directly into the symmetric workspace in one kernel, including masking unused
capacity rows. BF16 staging rejects routing tensors whose row counts differ
from the live activation count before launching the staging kernel.
Prequantized packed E2M1 inputs with linear E4M3 block scales
remain supported for callers. `get_runner` requires an explicit
`prequantized=True` for packed NVFP4 inputs (including direct workspace writes),
or `prequantized=False` for fused BF16 quantization and staging.
Input format is part of the runner's
tuning key, and calibrated input scales stay runtime tensors across graph replay;
weights are converted once to interleaved gate/up rows and blocked scales.
Gate/up global weight scales must match. The adapter targets
SM100/SM103 and requires MoE TP=1.

Qwen3.5 uses precomputed Qwen top-k and a separate, fully replicated shared
expert with its original sigmoid gate. Select
`--moe-backend mega_moe --all2all-backend none` with NVFP4 routed weights,
MoE TP=1 and EP>1. Attention rows must already be scattered before the MoE,
for example DP4/TP2/EP8 or DP8/TP1/EP8. Layouts with attention TP equal to
MoE TP*EP (including TP8/EP8) are rejected before weights are constructed.
The common communication manager handles input and final normalization and
row gathering; the model needs no additional all-reduce bypass or row slicing.

`Qwen3_5MoeSparseMoeBlock` checks MegaMoE options during construction: EPLB, redundant experts, nontrivial placement
and external all-to-all backends are unsupported. The NVFP4 weight adapter
checks MoE TP=1. Weight dtype, activation and
hardware compatibility are checked by the common MoE kernel planner.

All ranks, including empty token owners, must enter the expert call with the
same capacity. Runner warmup and autotuning reserve the workspace
before graph capture; returned outputs alias that workspace. Shared experts
run independently on the auxiliary stream during CUDA graph capture
and replay, overlapping routed experts; the streams join before applying the
shared sigmoid gate and gathering rows. Warmup retains serialized execution
so kernel tuning and compilation finish before capture.

Run the kernel regression on Blackwell, for example:

```bash
PYTHONPATH="tokenspeed-kernel/test:$PYTHONPATH" torchrun --standalone --nproc-per-node=2 \
  tokenspeed-kernel/test/nvidia/ops/moe/test_trtllm_mega_moe.py \
  --activation silu --input-format bf16 --intermediate-size 192 --capacity 8 --tokens 5
```

Repeat with `--input-format nvfp4` to cover prequantized inputs, and with
`--autotune` for tactic coverage. The test compares a dequantized
reference, uneven/idle ranks, graph replay and alternating capacities.

`test_trtllm_mega_moe_input_stage.py` separately checks byte-exact packed data
and scales against FlashInfer quantization, INT32/INT64 route inputs and outputs,
zero-token owners, changing live counts and alternating captured graphs on the
same workspace, with a compile guard across changing live counts.
The stager converts route IDs and scores to their destination buffer dtypes
and keys compiled specializations by all input and output dtypes; current
MegaMoE workspaces store INT32 IDs.

Qwen3.5 follows K3's empty-owner path: gate, top-k, quantization and shared
expert work are skipped when there are no local tokens, but the rank still
participates in the collective MegaMoE call. Nonempty ranks use normal tuning;
the model does not disable GEMM tuning for uneven batches.

MegaMoE reserves scratch for all candidate tactics before CUDA graph capture,
whether tactic autotuning is enabled or disabled. With tuning disabled,
`forward()` selects the original capacity-based default; enabling
`MEGAMOE_TACTIC_AUTOTUNE=1` searches the candidates. The candidate set excludes
FC2 write-back tactics. Token capacity and persistent addresses do not change,
and launches with an unreserved tactic or capacity are rejected.

The full-capacity workspace configuration reserves the configured maximum
per-rank token capacity before capture, including the prefill ceiling (8192 in
the capacity test) and the MTP verification batch (64 requests times 4 tokens).
This follows the serving-capacity allocation policy of vLLM's MegaMoE buffer;
the CuTe kernel retains its own layouts and alignment. Each forward executes
one collective with no 128-token chunk loop. All layers and captured capacities
continue to share stable workspace addresses. Kimi K3 writes packed activations
and routes directly into views of this full-capacity symmetric allocation.

## DeepSeek V4 MegaMoE shared expert (`deep_gemm.py`)

DeepGEMM also runs MXFP8 routed experts with E4M3 weights and 1x32 UE8M0
scales. The two formats reuse the same staging kernel and weight-scale
layout, with separate symmetric workspaces keyed by their MMA type.

DeepGEMM's MXFP4 MegaMoE can run one MXFP8 shared expert of the routed
experts' intermediate size inside the same launch. The MoE plan exposes this
as `fuse_shared_expert`; `MoELayer.fuse_shared_expert` hands over the shared
expert's E4M3 weights and UE8M0 scale bytes once the routed weights are
processed. They are re-laid out in place like a routed expert (gate/up rows
interleaved by eight, scales packed four per int32 and UTCCP-transposed), and
the routed output then includes the shared expert. The input staging kernel
also writes the activation scales the shared expert reads: MN-major, with rows
grouped by the BLOCK_M MegaMoE picks for the token count. The shared expert's
SwiGLU uses the routed experts' clamp.

## gfx950 A4W4 shared expert (`gluon.py`)

`gluon_mxfp4_a4w4_moe_apply_gfx950` exposes `fuse_shared_expert` too:
`MoEBlock` (with `MoEBlockFusion.SHARED_EXPERT_IN_ROUTED`) hands over an MXFP4
shared expert of the routed experts' intermediate size (a multiple of 128)
before the dense projections process their weights, and then drops the
shared expert, so the projections never prepare a copy of their own. The
packed weights are re-laid out in place into the dense MXFP4 GEMMs'
MFMA-tile order, which the routed kernels read directly, and the scales get
single-expert N16 banks on the layer's backend state, which then holds the
shared expert's only copy. Every token then routes to it as one more expert,
and the combine adds its BF16 output to the BF16 routed sum, so the shared
expert's three dense kernels, its second stream and the residual addition
leave the decode step. DeepSeek-V3 and GLM-5.3-Flash blocks enable it; their
MXFP4 checkpoints' shared experts have the routed experts' intermediate size
(GLM-5.3-Flash: 512 values a rank at TP4, 256 at TP8) and SwiGLU clamp. The
kernel also takes a destination for its combine (`supports_out`): a block
with no separate shared expert to add hands it its own, such as the
producer-direct memory a following all-reduce reads in place, instead of
copying the routed output there.

The shared expert takes part in the deferred finalize too: with
`do_finalize=False` the per-route outputs gain one row per token after the
`tokens * top_k` routed rows, holding the shared expert's output, and the
finalize adds it to the rounded routed sum (`moe_finalize_add_shared`'s
arithmetic). With `MoEBlockFusion.COMBINE_IN_ALLREDUCE`, a DeepSeek-V3
decoder layer whose MoE output is all-reduced inside the next layer's input
norm (or the final norm) returns those deferred outputs instead
(`MoEBlock.forward_deferred_combine`, which needs a kernel declaring
`deferred_finalize_is_slot_sum` with token-order rows), and
`communication.moe_combine_allreduce_residual_rmsnorm` finalizes them as it
reads the partial, bitwise the kernel's own combine. Where no such fused
kernel serves the group, the communication manager runs
`moe_finalize_add_shared` first.

The A4W4 kernel can also take its routing from a fused router launch
(`MoEBlockFusion.ROUTER_TOPK`): the plan's `prepare_routing` hands the
router (`moe_topk(prepared_routing=...)`) the buffers the kernel's prep
launch would fill, MXFP4 tokens and the expert grouping, and the experts then
skip that launch (`routing_prepared`).

## DeepSeek V4 MegaMoE filler rows (`deep_gemm.py`)

Every MegaMoE launch, warmup included, passes the staging kernel the shared
int32 `(live, padded)` request pair from `mega_moe_live_requests`. Staging
writes codes and scales for every row, but each row at or past
`num_tokens * live // padded` gets expert id -1 and weight 0. MegaMoE's
dispatch and combine skip negative ids, so such a row's output is zero, or
the fused shared expert's output alone. The share is right only when each
rank stages its attention-DP group's whole padded batch, not a TP shard of
it. The pair is (1, 1), which routes every row, except during a padded
decode-graph replay under attention TP 1 or attention TP equal to the MoE
TP x EP size, the layouts that give whole batches (the padding contract in
`docs/design/unified_path.md`). Under other layouts, such as Qwen3.5's
DP4/TP2/EP8, it stays (1, 1). The kernel reads the counts at launch, so new
values do not recompile it.

## Gluon Petit MegaMoE filler rows (`gluon.py`)

Every Petit launch reads its device's int32 `(live, padded)` pair from
`gluon_petit_live_requests`, a pointer argument of Stage 1 and the combine.
Stage 1 counts and sends, and the combine writes, only the first
`num_tokens * live // padded` rows (a 64-bit product), so a row past that
share reaches no expert on any rank. The combine leaves those output rows
unwritten; a captured Petit call zeroes them in the graph
(`zero_padded_rows`, one program a row that reads the pair when it runs), so
a filler row's routed output is zero, as with DeepGEMM. The workspace build
creates the pair eagerly; a first request inside a CUDA graph capture
raises, since the pair's (1, 1) fill would only run on replay. Eager calls
run at (1, 1), which routes every row.

The runtime takes either backend's pair from `moe_live_requests`
(`tokenspeed.runtime.layers.moe.utils`) and writes it in two places, each
before its replay and (1, 1) after: the decode runner around a padded decode
replay, under the whole-batch layouts above, and the prefill graph around
each stage of a narrowed attention-DP prefill replay, as token counts.

## DeepSeek V4 MegaMoE direct staging (`deep_gemm.py`)

With a fused shared expert, `moe_prepare_mega_moe_staging_buffers` returns the
symmetric-buffer views of a launch (`MegaMoEStagingBuffers`): the FP8 codes,
the routed experts' scales, the shared expert's scales laid out for the
launch's BLOCK_M, and the routing weights and ids. Producers can write their
outputs there instead of staging them: the shifted mHC join's FP8 quantize
(`try_mhc_shifted_post_pre_norm_quantize_fp8(y_fp8_out=..., y_routed_sf_out=...,
y_shared_sf_out=..., shared_sf_block_m=...)`, when the installed DeepGEMM
`mega_mhc` takes these targets) and the fused router (`moe_topk(..., out=...)`
with `deep_gemm_bf16_mega_gate`). The apply then takes `x_quantized` and stages
only the routing (`stage_mega_moe_routing_inputs`, the staging kernel without
its activation tiles), or nothing with `routing_staged=True`. Across unplaced, static
placement, and online EPLB forwards, `deep_gemm_bf16_mega_gate` accepts
`expert_dispatch=(dispatch, ep_rank)` (physical replica mapping) and
`token_mask` (live-row masking for padded CUDA-graph replays) and writes
directly into `out`, skipping `stage_mega_moe_routing_inputs`. Under online
EPLB, load recording then runs via `record_expert_load` (skipped on host when
the sampling window is closed on uncaptured forwards, and gated on device by
`recording_enabled` inside captured graphs). When a capture does not supply
`token_mask` (for example prefill graphs or small decode batches), routing
stays unstaged so `stage_mega_moe_routing_inputs` masks padded filler rows via
`mega_moe_live_requests`. Warmup compiles the routing-only staging at every
tile size and compiles logical, `expert_dispatch`, and `token_mask` variants
of `deep_gemm_bf16_mega_gate`.

A plan can advertise `routed_fp8_input_buffers` to let the producer write
quantized activations directly to the expert buffers. Plans that omit the
capability use ordinary activation inputs. Passing `routing_staged=True`
requires a plan that supports staging.

## Fused BF16 sqrt-softplus router (`deep_gemm_bf16_mega_gate`)

`moe_topk(None, ..., "sqrt_softplus", "topk", hidden_states=..., gate_weight=...)`
selects `deep_gemm_bf16_mega_gate` (`Priority.SPECIALIZED`) on SM100-family GPUs
for contiguous BF16 inputs with `hidden % 256 == 0`, up to 512 experts in
multiples of four, `top_k <= 32` and normalized weights. One DeepGEMM launch
computes the router GEMM, selects with the correction bias (or `image_bias` on
the rows `image_token_mask` marks), and normalizes and scales the unbiased
`sqrt(softplus(logit))` scores. It writes FP32 weights and INT64 ids, into
`out` when given. When `expert_dispatch=(dispatch, ep_rank)` is supplied
(feature `expert_dispatch`), it maps each selected logical expert `e` for token
`t` to `dispatch.replicas[e, (ep_rank + t * 23333) % dispatch.num_replicas[e]]`
directly inside the launch; otherwise it emits logical ids for downstream
placement mapping. When `token_mask` is supplied (feature `token_mask`), rows
marked False receive expert ID `-1` and weight `0.0` directly inside the
launch.

DeepGEMM caches one zeroed barrier per CUDA stream at the stream's first
launch. That launch runs inside the runtime's persistent workspace region
(`tokenspeed_kernel.workspace.persistent_workspace_region`), so the barrier
keeps its address and zeros across a memory release, and a capture on a stream
without an uncaptured launch first raises. Token counts are passed unpadded:
DeepGEMM specializes only on the configuration its heuristic picks for a count,
so warmup compiles one representative count per configuration
(`mega_gate_warmup_token_counts`) across `[MEGA_GATE_MIN_TOKENS,
MEGA_GATE_MAX_TOKENS]` (`48..65536`). Batches outside that span take the
unfused router (`tokens_min` and `tokens_max` traits), avoiding a decode CG
regression on tiny token counts.

## Masked expert load recording (`record_expert_load`)

`record_expert_load(topk_ids, live_rows, physical_load, *,
recording_enabled=None, override, solution)` accumulates non-negative physical
expert IDs on active (`live_rows[row]`) rows into `physical_load` in one
portable Triton launch (`triton_record_expert_load`), with a PyTorch path for
CPU tensors. Tile
dimensions stay fixed (`32 x 8`), while row counts, `top_k`, physical slot
count, strides, and base pointer alignments use `do_not_specialize` /
`do_not_specialize_on_alignment` and `int64` offsets so varying serving shapes
and sliced layer counters trigger zero recompilations. Passing a 1-element
boolean device toggle (scalar `()` or `(1,)`) for `recording_enabled`
specializes only on toggle presence, allowing the window to turn on and off
inside captured graphs without recompiling.

## Kimi-K3 TP8 decode chain (`_cute_dsl/k3_decode.py`)

On Blackwell with one TP8 group shared by attention and MoE, a decode forward
(speculative verify included) of at most 64 token rows (`MAX_ROWS`, the rows the
mailboxes hold) that a captured decode graph runs takes every MoE layer through
one chain of vendored CuTe DSL kernels (`thirdparty/cute_dsl/k3_decode`). When
bound, before capture, the chain compiles one variant per row count of the
decode graphs (requests times the verify width), so the graph ladder is the row
bucketing: the chain adds no padding, and a padded graph's filler rows take no
expert (step 3).
The kernels hand rows to each other through Lamport mailboxes in multicast
symmetric memory instead of NCCL collectives:

1. One GEMM computes this rank's 112 router logits and 448 latent-down rows
   and multicasts both to every rank.
2. One kernel takes the top-16 experts (sigmoid plus correction bias,
   renormalized, scaled) and gathers the full latent row. It reads the logits
   from their mailbox as they land, without waiting for the GEMM to complete,
   and every thread of a row's CTA ranks the candidates, at every row count.
   A NaN logit (a padded graph row's) counts as a zero sigmoid, so the row
   ranks by bias instead of tying all 896 experts.
3. Persistent MXFP4 experts compute this rank's intermediate slice of the
   chosen experts and combine them into a weighted latent partial. They group
   only the routes of the leading live rows. The model passes the live-row
   count as a device tensor, and the decode refresh rewrites it before each
   replay, so a padded graph's filler rows take no expert and publish a zero
   partial.
4. One tail kernel all-reduces the partials, applies the latent RMSNorm, runs
   this rank's up-projection rows, adds the shared expert (run on a side
   stream), and multicasts the output row.
5. A ring kernel adds that row to the residual.

Activations enter the experts as MXFP8, as in the TRT-LLM MoE. The routed SiTU
uses the approximate `tanh`; the shared expert's is exact. A mailbox reader
re-arms what it read, so the chain needs no separate reset and replays in a
CUDA graph. Every rank must run the same batches, since each mailbox is shared
by the group. Other row counts and every non-decode forward keep the TRT-LLM
MoE.

The routing kernel lets the experts launch as it starts at 1-2, 5-8, 16, and 64
rows. At 32 rows the experts also wait for the shared expert's gate/up half, so
the release stays at the routing kernel's end. At 5-8 rows the shared expert
runs on a highest-priority side stream that the tail never waits for: the tail
polls the shared rows from their mailbox. Those tails keep their release after
the output multicast: a release at entry lets kernels in that can
hold the SMs the side stream still needs. The forward rejoins that side stream once
at its end (`KimiK3DecodeMoE.join`), since a CUDA graph capture fails while a
forked stream is not joined. Above 8 rows the shared expert's down rows run
beside the routed experts on every SM the experts' grid leaves, and on at least
the tuned split count, which then caps that grid. These only reorder work; the
outputs are the same bit for bit.

Up to 8 rows a decode step is bound by HBM bandwidth, which the attention core
and the all-reduces leave idle, so the chain prefetches weights into L2
(`_cute_dsl/k3_decode_prefetch.py` has the row counts and caps). A side stream
prefetches the MoE front's packed weight after the o-projection exit; the
o-projection shard and the MoE layer's front, shared-expert and up-projection
weights after the attention input projection; and, once the routed
experts launch, the next layer's attention weights up to a cap. A KDA layer
skips the attention prefetch where its verify window and the o-projection
producer it launches leave SMs free for the whole prefetch: the producer then
loads its own weights beside the window, and the prefetch would only take HBM
bandwidth from those loads. At 4-7 rows the
routed experts instead prefetch the up-projection shard and the next attention's
weights themselves, once their last weight load is issued. The forward rejoins
the prefetch stream at its end as well. The prefetch tables hold weight
addresses, so the weights must not move after binding. Prefetching changes no
result.

Three places decide where the chain runs. The Kimi-K3 MoE execution plan
allows it for one tensor-parallel group shared by attention and MoE on
Blackwell TRT-LLM. `supports()` in `_cute_dsl/k3_decode_support.py` (no
`cutlass` import, so any platform can ask) declares what the kernels serve: TP8
MXFP4 experts behind an ungrouped sigmoid top-16 router over 896 experts, a
linear SiTU cap, a BF16 router, PDL enabled, and no batch-invariant reduction.
The model then binds it where both hold for every MoE layer, the node decodes
(not a prefill-only disaggregated role), the group has multicast, and some
decode graph runs at most 64 rows. Under speculative decoding the
shared expert uses the splits tuned for verify steps. Each MoE layer keeps a contiguous copy
of its router rows and latent-down shard (about 7.7 MiB per layer at TP8)
beside the mailboxes and scratch.

When every decoder layer's attention also qualifies, the model runs the whole
decode step through the chain (`KimiK3DecodeAttention`). The model checks that
the attention has no attention-side parallel communication, no FP8 o-projection
input, and an output gate on MLA; `attention_supports()` in
`_cute_dsl/k3_decode_support.py` checks the projections the kernels serve
(BF16, this model's TP8 KDA, MLA and Kimi-K3.1 DSA input projections, and a
1536-wide o-projection shard). Each layer then does the following:

1. Add the previous feed-forward output to the residual prefix and mix it
   with the block snapshots (AttnRes), reading a MoE layer's output row
   straight from the tail's ring.
2. Run the packed input projection as a split-K GEMM with per-batch tactics:
   a warp split-K (many small CTAs whose four compute warps
   each sum a quarter of K, reduced in shared memory) while its activation
   re-reads, one per output tile, stay within half its weight bytes (up to 8
   rows for KDA's 16-row tiles, 16 for MLA's and DSA's 32-row tiles), else a
   cluster split-K (each CTA of a cluster sums a K slice, reduced over
   distributed shared memory) where that splits K; where its grid cannot split
   K, the warp split-K keeps up to 16 rows. A weight that is not contiguous
   and 32-byte aligned, or
   strided or misaligned activations or outputs, take the cluster split-K at
   every row count. Both multiply BF16, accumulate in FP32, and round the
   output once to BF16; only the order in which they sum the K partials
   differs, so their outputs can differ by one BF16 rounding step. Both
   compile when the layer is bound, before graph capture.
   The cluster split-K's tactic follows from the shape and the SM count
   (`split_tactic`): 64-row weight tiles, one token tile, the deepest K split
   in {4, 2, 1} whose grid fits the SMs (2 for every K3 shard on 212 SMs,
   about 200 CTAs for KDA) and the deepest pipeline.
   Kimi-K3.1 DSA layers reuse the BF16 input projection shared by prefill
   and decode. At TP8, `pack_input_projection` returns 3,808 rows per rank
   in `[q_a | kv_a | gate | wk | weights_proj]` order. The parameters are
   views of the packed weight, so in-place reloads update it directly.
3. Run the attention core as usual, through the attention's `o_proj_input`
   (Kimi-K3.1's DSA layers select their indexer's top-k there, as in their
   `forward`, with the index keys and head weights read from the packed
   projection instead of the indexer's own GEMM; only the order in which
   those 160 columns sum their K partials differs).
4. Multiply by this rank's o-projection shard and multicast the partial;
   a consumer kernel sums the partials, updates the prefix, and applies the
   post-attention AttnRes. Above 32 rows each rank sums its column share and
   multicasts it back (two-shot) instead of reading every rank's partial.

A closing AttnRes reads the last MoE row and applies the final norm. A layer's
output exists as the residual prefix once the next entry (or the closing
AttnRes) has added its feed-forward row, so drafter captures are taken there.


## Qwen4 MXFP4 MegaMoE

Qwen4 MXFP4 checkpoints can use `--moe-backend mega_moe` (or its
`deep_gemm_mega_moe` alias) with the `tokenspeed-deepgemm` package.
No SGLang fork is needed: this is the FP8-activation / MXFP4-weight
kernel, not W4A4. Standard SiLU and standard SwiGLU select the same fused
expert arithmetic. The checkpoint loader preserves packed E2M1 bytes and
per-32 UE8M0 scales and shards routed experts across EP ranks.

Use MoE TP=1, EP>1, attention DP and `--all2all-backend none`, for example
DP4/TP2/EP8. Qwen computes top-k on each rank's scattered rows; DeepGEMM stages
FP8 activations and routes, then owns dispatch, both expert GEMMs and combine.
The routed output is complete and must not be all-reduced again. Shared
experts remain independent, with replicated weights over scattered token
rows, followed by Qwen's sigmoid-gated addition. Attention communication and
its fusion remain unchanged.

The persistent per-rank token capacity covers chunked prefill (or the
unchunked prefill bound), prefill graphs, and the maximum decode batch times
the speculative verification width. It does not depend on the first batch.
Unchunked prefill requires an explicit positive `--max-model-len` and
reserves for `max_prefill_tokens + max_model_len`. Chunked prefill bounds the
workspace and startup work for long contexts.
Post-quantization warmup reserves the planned workspace and compiles tiles up
to its per-rank token capacity before capture. Matching layers reuse the
backend's workspace and warmup cache.
Set `TOKENSPEED_DISABLE_MEGA_MOE_WARMUP=1` to defer this work to the first
forward. An empty owner still enters the collective with zero-row inputs and
output, using DeepGEMM's native empty-rank support.

Qwen4 NextN can also load MXFP4 routed experts when the checkpoint leaves its
attention and shared expert in BF16. For a draft with packed MXFP4 weights, use
`--speculative-draft-model-quantization mxfp4`.

`test/runtime/test_qwen4_mxfp4_mega_moe.py` checks model planning, EP checkpoint
loading, capacity bounds, and (under torch.distributed.run) independent shared
expert execution. The Blackwell numerical and graph regression can
also exercise uneven/empty owners over multiple GPUs:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m pytest -q \
  tokenspeed-kernel/test/nvidia/ops/moe/test_deep_gemm_mxfp4_mega_moe.py
```


## Router projection with NVFP4 input

`try_router_gemm_nvfp4` produces BF16 router logits and the packed E2M1 / linear
E4M3 input accepted by NVFP4 MoE. Its scalar is the consumer's quantization-domain
global scale. Routing, top-k and expert evaluation remain with the caller.
Automatic SM107 selection covers the measured M1/M4, H2560/E512, aligned BF16/PDL
case; other inputs retain separate projection and quantization. The Qwen caller
also retains serial preparation for prefill, other topologies and padded expert
widths. The CUDA producer keeps four FP32 K partials, reduces them in order, and
rounds logits once to BF16. Compile/cache keys contain model dimensions only;
row count stays runtime, with M1 and capacity-8 kernels built together before
capture. The native tile is a temporary CUDA implementation preserving the
validated arithmetic; no AOT files or task-specific loader are needed.

## Small-batch SwiGLU routing on NVIDIA

For small SwiGLU MXFP4 calls with precomputed routes and deferred finalization,
the MXFP8 quantizer generates the routing metadata for eligible inputs.
It accepts up to 32 contiguous unpadded BF16 rows with group-32 channels.
FlashInfer still selects the tile with its own autotuner. BF16-only activations,
calls that need padding and autotuning retain the existing producer.
After tactic selection, startup looks up the serving tile for each small
row count and warms the routing kernel even when the startup batch exceeds
32 rows. This step runs no expert GEMMs and retains no GPU buffers.

## AMD NVFP4 checkpoint experts

The in-tree `gluon` provider on gfx950 reads canonical concatenated NVFP4
checkpoint weights and converts them to row-major MXFP8 group32 weights once
at load time, preserving independent gate/up decode scales and BF16 rounding.
It accepts BF16 activations, precomputed FP32 route weights, EP1, and
generalized clamped SwiGLU with finite alpha/beta and a positive finite limit.
Hidden and TP-local intermediate dimensions must be divisible by 32.

Gluon sorts routes on-device and performs gate/up and down projections with
native scaled MFMAs. The gate/up stage fuses activation and rounds to BF16
before MXFP8 activation quantization. Down projections and route-slot-order
combination accumulate in FP32; only the final result rounds to BF16.
Invalid expert IDs contribute zero; repeated IDs keep separate route slots.
TokenSpeed owns TP reduction. Deferred finalization, PDL and expert-parallel
execution are rejected. The aligner requires fewer than 2^24 tokens, at most
256 route slots per token, and a padded route count below 2^31.

Prepare weights inside the caller's CPU-backed weights region. The provider
retains no auxiliary device bank and requires no external expert library.

## FlashInfer CuTe DSL and Triton MXFP4 ClampedRelu2 (`flashinfer_cutedsl.py`, `_triton/relu2.py`)

NemoChonk Flash and Nano routed experts are non-gated packed MXFP4 (`w1`, `w2`)
with tanh-clamped squared ReLU (`relu(L * tanh(x / L)) ** 2`, `L = 16.0`) and
precomputed FP32 top-k routing (in `"logit"` bias space for Flash and `"score"`
bias space for Nano).

- On SM100/SM103, `flashinfer_cutedsl_mxfp4_clamped_relu2_routed_moe_apply`
  (`solution="flashinfer_cutedsl"`, `Priority.SPECIALIZED`) quantizes BF16 latent
  inputs to MXFP8 (`mxfp8_quantize`, linear E8M0 scales) and runs FlashInfer's
  `cute_dsl_fused_moe` with `quant_mode="w4a8"`, `ActivationType.ClampedRelu2`,
  `swap_ab=True`, and `local_expert_offset` for EP. Its weight preprocessor
  swizzles linear E8M0 scales into expert-major 128x4 MMA tile storage read via
  `convert_sf_to_mma_layout(..., sf_vec_size=32)`, and stores all persistent
  tensors (`cutedsl_w*_alpha`, `cutedsl_clamped_relu2_limit`) as parameters so
  they live in the memory-saver `weights` region. Tactics are bucketed by mean
  routes per expert (`tile_size` 16/32/64/128). The atomic fused finalize
  is not run-to-run reproducible; `plan["cutlass_fused_finalize"] = False`
  always takes the deterministic non-fused finalize, and SM103 takes it above
  1024 tokens regardless. `_tokenspeed_warmup` compiles every reachable `(tactic,
  use_fused_finalize)` combination up to `max_num_tokens`.
- On SM90, AMD, and as a GPU reference (`solution="triton"`,
  `Priority.PORTABLE`), `triton_mxfp4_clamped_relu2_moe_apply` extends
  `_triton/relu2.py` with the tanh clamp (rounding the clamped activation to
  BF16 before `relu` and square, as the checkpoint's MoE does) and a slot-order FP32 route combine.

## Biased sigmoid top-k bias space

`moe_topk(..., score_function="sigmoid", bias_space=...)`,
`_moe_sigmoid_bias_topk`, and `minimax_biased_grouped_topk` accept an explicit
`bias_space` (`"score"` for `sigmoid(logits) + bias`, or `"logit"` for
`logits + bias`). Weights are always the unbiased `sigmoid(logits)` at the
selected ids. Kernels supporting `"logit"` declare the `logit_bias_space`
feature so kernels that implement only `"score"` are excluded automatically.

## Router logit partials

`moe_topk(..., score_function="sigmoid")`, `select_experts` and `TopK` also
take `RouterLogitPartials` (from `tokenspeed_kernel.ops.gemm`): contiguous FP32
`[slices, tokens, experts]` partial sums of the router logits over K slices.
Kernels declaring the `logit_partials` feature, the Triton minimax and packed
K3 top-k, add a row's partials in slice order as they load it: the same FP32
additions as `partials[0] + partials[1] + ...`, so ids and weights equal those
of the summed logits bit for bit. The slice count is a runtime argument, so
no row count compiles a new variant. Routes that read whole logits (softmax,
grouped or sink routing, expert-id maps, in-kernel routing) refuse partials,
and `select_experts` returns no `router_logits` for them. Callers check
`sigmoid_bias_topk_takes_logit_partials()` before projecting partials: an
override that pins a kernel without the feature keeps the whole logits.
