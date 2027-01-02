# Attention prologue

Everything between a layer's projections and its core attention is one
operation: optional per-head QK RMSNorm or relative attention's head steps
(with an optional short convolution of the K/V rows), RoPE (full, partial, or
multimodal), quantization, and the KV cache write. Models describe which steps apply to a
`PagedAttention` layer. They never apply its per-head norm, rotate, quantize, or
write its new K/V rows themselves. An MLA model still normalizes its latent
and projects its absorbed query before the prologue; a GLM DSA decode round
or prefill chunk may fold that absorption into the Triton solution's write
(`attention.mla_absorb_prologue`; see the [prologue solutions](#solutions)
section on this page). DeepSeek V4.1
attention is not a `PagedAttention` layer and keeps its own fused steps over
its own cache groups.

On Blackwell, V4.1 fused decode can write the sliding-window KV rows
during Q-latent normalization and FP8 quantization. When an index source
can run its indexer on an auxiliary stream, the main stream writes those
rows after Q projection so the write overlaps the indexer. Both paths
hand FlashMLA an unrotated query and reuse the completed cache write.

For absorbed NoPE attention with a tensorwise FP8 cache, the absorption GEMM
can write the query prefix directly from FP32 accumulation to FP8. The same
MLA prologue entry completes its activation-dtype tail and writes latent KV
directly in one row-parallel launch, without an intermediate key tensor.
DSA decode can complete the same tail and KV write in its fused index-K
write/query-packing launch, leaving the prepared FP8 prefix untouched.
When the decode top-k `StreamFork` has an auxiliary stream, DSA decode instead
keeps the MLA prologue on the main stream to overlap with the forked top-k
rather than folding it into the index-K write.

Kimi-K3.1 DSA projects the index key and head weights together with BF16
QKV-a and the gate in prefill and decode. With projection TP, each shard
computes its share of the combined projection and the existing all-to-all
restores local token rows. The cache writes read views of that result.

## One entry per attention shape

`tokenspeed_kernel.ops.attention.prologue` exposes two operations, dispatched
through `select_kernel` like any other kernel family, and a helper built on the
first:

* `gqa_prologue(q, k, v, *, norm, rotary, cache, query_dtype, return_kv,
  solution, override)` for multi-head and grouped-query attention;
* `mla_prologue(query, q_pe, latent_cache, *, expanded, rotary,
  cache, solution, override)` for multi-head latent attention; `cache=None`
  rotates without storing and returns the latent for `latent_store(latent,
  *, kv_lora_rank, cache)`, so a caller can gather rows between the two
  (query context parallelism);
* `qk_norm_rope(q, k, *, head_dim, norm, rotary)` for keys that are not
  attention K/V but take the norm step (MiniMax-M3's indexer): the GQA kernels
  with no cache write. Indexers that only rotate call `embedding.rope`.

Head geometry comes from the cache descriptor and the input shapes, and the
storage format from the cache's rows and planes. No argument restates either.
Typed holders carry each optional step: `HeadNorm` or `RelativeHeadNorm`
(with `KVShortConv`, its `ConvStream`s and `ConvBatch`),
`Rotary` (with `MRope`),
`HeadKVCache` (with `MXFP8Scales`), `LatentKVCache` (with
`PerTokenHeadPlanes` or `PackedMXFP8Rows`), and `MLAExpandedKV`.

In the runtime, a layer states its steps once: `PagedAttention(...,
rotary_emb=..., qk_norm=...)`, with `None` for a step the layer skips.
When looking up the RoPE rows takes launches of its own and every layer rotates
by the same ones, the model gathers them once a forward and hands them down as
the layers' `positions`, so `as_rotary` launches nothing. GLM-5.4 does this for
its T/H/W positions (`GlmLoopRopeRows`).
`PagedAttention.forward` runs a GQA layer's prologue before core attention.
After core attention, `PagedAttention.attend(..., rmsnorm_output_gate=
RMSNormOutputGate(gate, eps))` returns `weightless_rmsnorm_gated_sigmoid` of the
output; the holder is frozen so a prefill graph's eager break does not pin the
gate. A decode whose
backend `gates_decode_output` applies it in the kernel store that writes the
output; every other forward runs the separate op after. Both give the same
bits, so the choice is a parameter of the one path.
When a projection or collective has already applied the same head-step numerics,
`PagedAttention.store_prepared` uses `gqa_prologue` with no norm or rotary step.
Relative attention (Inkling 2) takes per-call head steps, so its layer states
no norm or RoPE and calls `PagedAttention.relative_prologue(q, k, v, ctx,
RelativeHeadNorm(...))`: the query and key heads L2-clipped (the query and
relative heads times an optional per-row scale), the value heads
RMS-normalized, and the clipped relative heads projected to the per-distance
logits `attend` takes as `rel_logits`, which the prologue returns in
`GQAPrologueOutput.rel_logits` along with the query. With
`RelativeHeadNorm.kv_conv` the layer passes its K and V projections
instead, and the prologue first applies Inkling's short causal convolution to
them: each stream's taps over the request's recent rows, read from the conv
ring (decode) or the input checkpoint (extend). Like the KV write, the
convolution's state writes belong to the prologue: the raw rows go to the
ring and a chunk-end window to the live checkpoint block, as
`inkling_ring_sconv` writes them. The model only registers the streams with
the backend and passes their ring and checkpoint views; the cache subsystem
owns those buffers.
The prologue still owns slot selection and KV conversion/writes; the returned
query/key rows need no additional copy in the Triton solution unless the
backend asks for an FP8 query.
Flows that dispatch core attention themselves call `PagedAttention.prologue`
(GQA) or `PagedAttention.latent_prologue` (MLA). Passing `k = v = None` means
that `prologue`/`latent_prologue` call has prepared the inputs and written
the cache. A decode forward
carries exactly one row per write slot. `prologue` rejects any other count. A
native cache is bf16 (`--kv-cache-dtype auto`). An fp16 model's rows round to
it at the store, as the pool converted them on write, and its activations stay
fp16.

## QSA index overlap

The Qwen QSA target can prepare its sparse selection alongside the main
attention projections and prologue. The layer projects index Q/K on the main
stream, then forks the indexer's existing cache-write/selection tail onto its
auxiliary stream. Main computes Q/K/V and calls `PagedAttention.prologue` once.
It joins the selection before core attention consumes either result, passing
`k = v = None` to preserve the prepared-query contract. Output gating and
projection use the same path as serial attention.

The current latency policy covers up to 128 target requests on TP1 and one
request on other TP sizes, with four verify rows per request. Prefill and mixed
rounds, draft narrowing, layerwise load-backs, FP8 attention projections and
prefill graph breaks retain serial ordering. A layer without an auxiliary
stream is serial too. Index geometry is derived from the
indexer, not a fixed model width or TP topology. Eager forwards record the
cross-stream temporary lifetimes; graph capture records fork/join dependencies
and keeps graph-pool storage. There is no new persistent request or cache state.

The model owns the batch/shape performance policy and disables the fork at
construction for FP8 projections. `QSAIndexer.can_overlap` owns the execution
constraints: a complete target verify batch, no live-row graph break, and no
layerwise load-back. The model does not inspect indexer backend internals.

## Accepted inputs

The entries validate each request once, from metadata only, and raise
`ValueError` when it breaks one of these rules:

* the inputs are fp16 or bf16 and share one dtype and one row count (q, k, and
  v; or query, `q_pe`, and the latent), except a prepared FP8 NoPE query keeps
  `q_pe` and the latent in the activation dtype. A native cache holds rows of that
  dtype, or bf16 rows for fp16 inputs (the fused solutions round them once from
  fp32; the composite casts its fp16 result, as the pool did);
* GQA query heads are dense and `head_dim` wide in 2-D or 3-D rows, keys and
  values are dense 2-D rows of the cache heads, and the key and value caches
  are rows of packed heads of one geometry and dtype;
* MLA inputs are dense in their channels: the query `[T, H, ·]`, `q_pe`
  `[T, H, rope]`, and the latent `[T, kv_lora_rank + rope]`; an absorbed
  query's non-RoPE part is `kv_lora_rank` wide, expanded keys are as wide as
  the query's non-RoPE part and values `[T, H, ·]`, both in the query dtype,
  a dense cache row is `[slots, 1, kv_lora_rank + rope]`, and per-token-head
  planes are `[slots, 1, kv_lora_rank]`, `[slots, 1, 1]` fp32, and
  `[slots, 1, rope]` with one row count; `q_pe` is the query's RoPE channels
  themselves or shares no element with the query (the entry checks the first
  case's layout, not the second);
* no activation or cache tensor holds two elements at one address: each
  stride spans the dimensions with smaller strides (a size-1 dimension may
  carry any stride), since a solution may write any of them; activations start
  their rows and heads on 16-byte boundaries, which the CUDA kernels read in
  vectors;
* the runtime supplies write slots as a dense 1-D int64 vector with at most one slot per
  token, and an MLA write mask, when given, is a dense bool vector over those
  slots (per-token-head planes take none);
* positions are `num_tokens` dense int32 or int64 entries, or, for GQA, T/H/W
  rows whose M-RoPE sections are non-negative and split the rotary pairs; MLA
  takes no M-RoPE sections;
* the cos/sin table is a contiguous 2-D fp32 tensor of even width, at most
  `head_dim` for GQA and equal to the RoPE channels for MLA;
* MLA RoPE is 64, 128, 256, or 512 channels wide, or absent;
* norm weights are dense `[head_dim]` vectors;
* relative heads are `[num_tokens, num_q_heads, rel_dim]` rows of packed heads
  in the query dtype, the relative projection a contiguous `[rel_dim, extent]`
  weight in that dtype, and a query output scale a dense fp32 `[num_tokens]`
  vector;
* a K/V convolution's streams take `[kv_channels, W >= 2]` taps in the query
  dtype, `[slots, R >= W, kv_channels]` ring views and `[pages, W - 1,
  kv_channels]` checkpoint fields, both channel-dense, and optional floating
  `[num_tokens, heads, W]` coefficients; the K and V streams share one
  layout; its batch holds a sequence index of at least `num_tokens` rows and
  an input and a live block per request, and a decode batch uniform chunks
  of at most `R - (W - 1)` rows;
* MXFP8 caches hold 128-wide FP8 heads, their scale pages span a positive
  multiple of 128 tokens, and their scale planes are dense e8m0 starting and
  ending on a 4-byte boundary, with one scale per 32 channels of every row.
* FP4 caches hold uint8 rows of a 16-divisible head dim. Each head uses
  `head_dim // 2` payload bytes and `head_dim // 16` E4M3 scale bytes. A
  FlatKV head stores the scale bytes after the payload. A plane-based cache
  supplies dense uint8 scale tensors over the same slots.

A solution's own limits raise from the solution once it is selected. The one
in-tree case is the composite MLA store's `kv_lora_rank` rule in the
[solution coverage tables](#solutions) on this page. Every kernel a solution
launches forms its row and
head offsets in 64 bits. The general `fp8_quantize` the composite quantizes
expanded values with keeps the baseline's 32-bit row offsets (2^31 elements
per activation).

## Numerics

In the fused solutions the steps compute in fp32. Outputs normally round once.
For FP4 caches the Triton prologue preserves activation rounding after Q/K
normalization and RoPE before packing the cache or casting the query.
On gfx950, native FP16 cache and query outputs use direct FP16 rounding for
rotation and, when requested, pre-rotation normalization, matching the standalone
RoPE and `qk_rmsnorm` kernels at halfway cases. This correction is verified on
gfx950; the standalone rounding behavior on gfx12 has not been verified.
Relative head steps are `rel_mha_head_norms`'
numerics: each clipped or normalized head rounds once, the relative logits are
the matmul of the stored clipped heads, and the cache rows are the rounded
key and value heads. A K/V convolution is `inkling_ring_sconv`'s: taps
accumulate in fp32 in its tap order, the residual row adds before the output
scale, and each convolved row rounds once to the row dtype before its head
step. A norm's weight arrives raw with an fp32
offset, so Gemma's `1 + w` never rounds to the activation dtype, except under
Ascend's norm, which forms it in the weight dtype as before. M-RoPE selects
each rotation pair's position row and then applies the ordinary rotation, so
text tokens get exactly the bytes of plain RoPE.

The `composite` solution chains the step kernels and rounds between them, as
models did before the prologue existed. It is the portable path: every GQA
layer on Ascend, and elsewhere the shapes the fused kernels do not cover, MXFP8
caches among them. On AMD and NVIDIA, without a norm and with a native cache of
the activation dtype, it too rounds once. Ascend's rotation rounds the cos/sin
table to the activation dtype first. A backend that attends the returned rows
instead of the cache (a prefill with no cached prefix) and casts them to an FP8
cache's dtype itself rounds them twice, as it did before, while the cache holds
them rounded once.

A model whose normalized Q/K must round to the activation dtype before rotation
passes `HeadNorm(round_before_rope=True)` as `PagedAttention.qk_norm`. Only a
solution with the `materialized_qk_norm` feature serves it: the composite one,
through its separate normalization step, and the Triton one, which sums each
head's statistic in the per-head norm kernel's order and rounds the normalized
heads before rotating, so the two produce the same bytes. An override naming
another fails rather than drop that rounding point. Norm-module pairs keep their current
selection, and models still never normalize heads themselves.

With bitwise numerics, the regular Triton kernel keeps its decode tile for
fused QK norm that rounds after rotation. Materialized and FP4 norms already
use a fixed reduction order.

Solutions that round once produce the same bytes wherever two serve a request.
Tests compare them byte for byte. The CUDA and Triton `embedding.rope`
kernels, `embedding.rope_mla`, and the Triton prologue kernels rotate a pair as
`fma(x1, cos, -x2 * sin)` and `fma(x2, cos, x1 * sin)`, the CUDA kernel's
association. The CUDA kernels (the fused RoPE write, and the composite's
rotation wherever `embedding.rope` or `rope_mla` selects one) differ in two
ways: they canonicalize NaN payloads and flush subnormal inputs, products and
results to zero, which the Triton kernels keep. A flush moves a result by less
than c * 2^-125 for a table whose entries are at most c (at least one: one for
plain RoPE, YaRN's mscale otherwise) in magnitude and hold no subnormals, or by
one unit in the last place of its output format when the flushed term carried
the exact value across a rounding boundary. A kernel that would round
differently declares traits that exclude those cases instead of being admitted
with a tolerance. A kernel may overwrite its inputs.

Where a fused solution covers only part of a shape's range (a token-head
bound or absorbed attention only), a row's bytes can depend on its batch.
Crossing to the CUDA RoPE kernel changes the flushed subnormals and NaN
payloads: MLA layers between `triton` and the composite, on NVIDIA. Crossing to a
composite that rounds between steps (any composite writing fp16 rows into a
bf16 cache) adds that rounding. Both sides are at least as precise as the
step-by-step path. On AMD the one-launch MLA write has no token-head bound (it
measured faster than the composite at every size, prefill chunks included), so
an absorbed MLA layer's rows never cross there.

## Who writes the KV cache

The prologue writes every paged attention layer's KV. Backends never do. Paged
callers pass `save_kv_cache=False`. The router asserts it. The flag remains
for PD layerwise record timing and for state backends.

One exception: draft models that inject the target's context KV (DFlash,
DFlash2, and the Kimi-K3 and DeepSeek-V4.1 DSpark drafters) write those rows
directly, since they are target hidden states projected into the draft cache,
not a layer's attention inputs. Sparse-attention indexers' keys are not
attention K/V either. `test/runtime/test_paged_attention_prologue.py` lists
these writers and fails on any other model or drafter call of the step
kernels and modules it names.

Write slots come from `forward_write_locations(layer, mode)`. That is
`write_locations(layer, mode)`, except for a draft's first step over a MIXED
round, which carries every row whether it dispatches as MIXED or as decode:
the round's extend span, then the decode window. A forward asks for one slot
per row it carries through `padded_write_locations(layer, mode, rows)`: the
extend span, then a MIXED round's decode rows, then the dummy slot 0 for the
padding. Per-mode callers, such as MLA models that split a MIXED round, keep
using `write_locations`. A split draft's K/V writer
(`PagedAttention.write_kv_at`) runs the prologue's head steps over an extend's
rows and writes to slots its caller stages: the extend's padded write
locations, tile by tile, and slot 0 for a padded row.

Sparse KV offloading keeps `write_locations` as the authoritative-history
accessor. Before the latent write, the caller supplies selection and positions
to `prepare_sparse_kv_access`. The router's `forward_write_locations` and
`padded_write_locations` then expose the prepared hot
slots to the prologue. Index-K continues to address history directly.

A pool describes its destination with `kv_write_target(layer_id, slots,
write_mask)`: buffers, scale planes, and whether the write sanitizes. Pools do
not override the prologue's write.

Under KV parallelism the slots a backend publishes are virtual.
Before asking the pool, `PagedAttention` resolves them through the backend's
`cache_placement` (`resolve_cache_slots`), which yields this rank's local
slots and an ownership mask. Rows another rank owns, and padding rows, resolve
to slot 0 with a False mask, and every latent store skips them. Head caches
are never sharded, so their pools take no mask. Without a placement the slots
pass through and the mask is None.

Index-K and latent KV writes at the same versioned slots and placement
share one translation per forward on CUDA and ROCm. Resolve it on the main
stream before the writers fork. Each draft window invalidates the previous
translation, and graph replay recomputes it from the refreshed slots.

Under query context parallelism a rank computes only its shard of the extend
rows but may own pages of rows another rank computed, so the write gathers
before it stores: `latent_prologue(..., key_rows=QueryShardGather(plan,
group))` runs `mla_prologue(cache=None)` over the local rows — the composite's
rotation with no store, returning the rotated latent — all-gathers that
latent over the query group with the plan's per-rank row counts, puts the
gathered rows in span order (`plan.to_span_order`; every rank holds the
span's slots), and stores it through the
same `resolve_cache_slots` target with `latent_store`, the composite's store
step on its own. Rotation and store round once each way, so the stored rows
and the query are byte-equal to the fused one-launch write of both the
composite and the production Triton kernel, masked rows included
(`test_the_storeless_prologue_and_latent_store_write_the_fused_bytes` in
`tokenspeed-kernel/test/ops/attention/test_attention_prologue.py`).
The gather sits inside the prologue wrapper, so it adds no writer to the
preceding list. The model gathers a sparse indexer's keys the same way before
their quantization and masked write. A rank whose shard is empty skips the
rotation but still joins the gather and stores its owned rows.
Page ownership stays a property of the cache placement, independent of
which rank computed a row. The expanded (non-absorbed) prologue cannot take
a shard -- its per-head keys are not gatherable and its slots would be the
shard's rows at the span's head -- and refuses one.

## Graphs and the KV write

The write locations a prologue reads are refresh-in-place buffers, so graph
capture covers the whole prologue wherever it covers the forward: the decode
CUDA graph records the router's published decode window, and the prefill
breakable graph records the router's persistent extend span,
`GroupTableStacks.extend_locs` (sized by the largest prefill-graph bucket). A
graph-padded forward asks for one slot per row it carries
(`AttentionBackend.padded_write_locations`). The rows past the real tokens land
in the dummy slot 0, which the span keeps in its tail and which page-table
holes already use. A MIXED round's decode rows
follow the span in that buffer (`GroupTableStacks.append_decode_rows`), so
every row of the forward has its slot. A forward wider than the buffer never
replays a graph, so it gets a fresh padded tensor containing both the extend and decode
rows.
Padding costs only the masked programs of the tile past the real tokens. Core
attention stays the eager break (`PagedAttention.attend`). A model that overlaps
work on an auxiliary stream runs `prologue` inside its fork scope and calls
`attend` after the join, so the norm and the store hide under the branch:
Inkling's QK norm sat there before the refactor, and moving it after the join
cost 1.7 µs per layer of decode.

An MLA model splits its rows into prefill and decode halves from live metadata
inside its attention break (`_attn`). Outside a decode round the captured
segment runs the expanded prefill prologue over every row the forward carries
(`DeepseekV3AttentionMLA._prefill_prologue_before_break`: the `kv_b_proj`
up-projection, the rotated per-head query, keys and values, and the latent
store at the padded span), so the break holds attention only, as for GQA. The
prefill half attends the leading rows of that output. A MIXED round's decode
half assembles its absorbed query in the break and rewrites its own rows,
which the captured pass already stored at their slots, through the DECODE
window. A decode round keeps its one-launch absorbed prologue in the break.
The expanded prologue returns fresh tensors and leaves `q` and the latent as
given, which the decode half relies on. The gluon backend's absorbed cached
extend rebuilds its query in the break from those untouched inputs and skips
the store. Its captured expanded pass is spent. The backends' own breaks nest
inside these and pass through, and remain for callers that reach a backend
directly. Prefill graphs capture the target model and replay a round with
draft narrowing eagerly, so draft layers need no break. A narrowed draft
step writes every row itself and skips the pre-break prologue. A split draft
(a `SplitExtendDraft`: the MTP heads of Qwen3.5 and Qwen4-Exp, see
[unified_path.md](unified_path.md#drafter-prefill-graphs)) stores every row's
K/V of an extend round through `write_kv_at` from the drafter's K/V writer
graph, with no break, and step 0 then runs from each request's last row as a
decode step.

## Formats and scales

KV caches run at unit scale unless the checkpoint gives a GQA layer per-tensor
KV-cache scales. The startup loader takes every scale other than one out of the
weight stream and hands them to the model's `load_kv_cache_scales`, which puts
each on its layer's `PagedAttention` (`load_kv_cache_scale`); a model without
that method refuses them. Weight updates drop scale tensors, rejecting one
other than one, so a loaded scale never changes. `require_unit_kv_scale_file`
rejects a `--quantization-param-path` scale other than one.

An FP8 cache of a scaled layer holds `K / k_scale` and `V / v_scale` saturated
to e4m3's range: the layer passes `FP8TensorScales` as the write target's
`scales` (format `fp8_per_tensor`, which the Triton solution writes). Every
reader must apply them, so the layer refuses a backend whose
`reads_fp8_kv_scales` is false. The MHA leaf reads through kernels that declare
the `scaled-fp8` cache signature: trtllm-gen folds `k_scale` into the logit
scale and `v_scale` into the output's. A cache of another dtype ignores the
scales. MLA caches run at unit scale.

An MLA layer reads its query in the activation dtype, except that an FP8
latent cache gets an FP8 query, and FP8 expanded keys and values, whichever MLA
backend serves the layer. A per-token-head cache keeps the activation dtype.
A GQA layer's query dtype is the reader's choice, since readers of one FP8
cache differ: the backend's `query_dtype` names it per layer and forward
mode, and the prologue returns the query in it (the Triton solution rounds
once from fp32, the composite converts its result), so no separate cast runs
before attention. The MHA backend asks for unscaled FP8 in decode over an FP8
cache; a fresh prefill attends the activation-dtype key and value rows the
prologue returns, so extend keeps the activation dtype.

MXFP8 is a GQA format for 128-wide key and value heads. FP8 per-token-head is
an MLA format.

FP4 is a GQA format for Qwen4-Exp QSA attention (`--kv-cache-dtype nvfp4`):
uint8 payloads pack two E2M1 channels per byte (even channel in the low
nibble), with one E4M3 scale byte per 16 channels and no global scale. In
FlatKV, both K and V scales are token-major. In the plane-based layout,
K scales are token-major and V scales interleave four consecutive tokens
per head. Per block the scale is `clamp(amax / 6, 2^-9, 448)`
rounded to E4M3; a block whose amax is not finite stores scale byte 127 (E4M3
NaN) while its payload quantizes against 448. Channels divide by the stored
scale with IEEE division and round to E2M1 with ties to even. QSA shares the
Triton E2M1 codec with DeepSeek V4.1. The pool's `kv_write_target` supplies
the K/V rows and includes `FP4BlockScales` when scales use separate planes.
The Triton prologue looks up RoPE positions, transforms Q/K, and packs and
writes FP4 K/V in one launch. The composite uses the same quantization in its
cache store. PrimTS and portable Triton decode the stored bytes during prefill, decode and verify,
so quantization error is part of the attention numerics. FP4 writes to padding
slot 0 are masked to keep the null page finite for grouped reads. The prologue
derives the logical head width from the format so norm and RoPE keep their
full-width contract. Checkpoint per-tensor KV scales are incompatible with FP4 KV.

For aligned 256-channel Q/K with RMSNorm on Blackwell, batches above 256
rows use a warp per token-head row. The warp reproduces the reference RMSNorm
reduction across four 64-channel groups in registers, then applies RoPE and
packs K/V with the native E2M1x2 conversion. Both FP4 scale layouts share the
same byte contract and padding rules.

The QSA indexer keeps raw keys in BF16. Compressed keys default to BF16
independently of the KV format. Two mutually exclusive experimental FlatKV options
store a single E4M3 index after normalization and RoPE.

* `TOKENSPEED_QWEN4_EXP_QSA_FP8_INDEX=1` applies to both target and draft.
* `TOKENSPEED_QWEN4_EXP_QSA_TARGET_FP8_INDEX=1` applies only to the target.
  The draft index stays in BF16.
  Without a draft, both options give the same layout.

Both options can change block selection. They require BF16 projections on
NVIDIA SM90+ and are incompatible with bitwise numerics and monokernel decode.

Ascend native DSA exposes BF16 KV cache storage in the runtime (`AttnConfig`
continues to reject `kv_cache_dtype=torch.int8`). At the QCP prefill transport
layer, `AscendQCPPrefillWorkspaceLayout` and `AscendQCPPrefillTransport` also
accept 672-byte DAV_2201 C8 packed INT8 physical rows (`int8[..., 672]`: 512
int8 latent channels, 64 BF16 RoPE channels, four FP32 per-128-channel scales
and 16 alignment bytes) for model plugins whose cache recipe overrides the
latent KV plane layout while keeping the base runtime config in BF16.

## MLA shapes

Absorbed attention reads the latent cache. Its query's non-RoPE part is
`kv_lora_rank` wide, and the prologue returns only the query. Under attention
head TP (`--attn-head-tp-size`) the heads-to-tokens exchange runs before the
prologue, so the query, the latent, and the positions still arrive with one
row count -- this rank's own rows -- and every head. The RoPE part travels
inside the query and is the query's own RoPE channels when it arrives. Over
the query shards of a prefill engine the same holds for the shard's rows.
The write is the query shard's (the span's slots, the rotated latent gathered
over the shard group before the owner-masked store).

Non-absorbed prefill attends per-head keys up-projected from the latent. It
passes `MLAExpandedKV(k_nope, value)`, and the prologue returns per-head keys
and values in the returned query's dtype.

## Solutions

`("attention", "gqa_prologue")`: per-head QK RMSNorm, RoPE (NEOX or GPT-J,
full or partial, or multimodal M-RoPE sections), then the K/V store into a
native, FP8, MXFP8, or FP4 cache; every step but the write is optional.
The following table compares the GQA prologue solutions by kernel and coverage:

**Table 1. GQA prologue solutions**

| Solution | Kernel | Covers |
| --- | --- | --- |
| `triton` | one launch over tiles of one head, with RoPE lookup and KV packing in the kernel | AMD and NVIDIA, native, FP8 or FP4 caches. FP4 supports inline and separate scales. |
| `triton` (`triton_relative_gqa_prologue`) | relative head steps and the K/V store in `rel_mha_head_norms`' launch, whose K and V programs first convolve their rows over a decode batch; past 128 tokens the clipped relative heads go through one GEMM | relative head steps, no RoPE, native caches of the activation dtype, K/V convolutions of decode batches |
| `composite` | `qk_rmsnorm`, `embedding.rope`, then the cache store; or `inkling_ring_sconv` per K/V stream, `rel_mha_head_norms`, then the cache store | everything. Rounds between steps. Serves Ascend, MXFP8 GQA, and K/V convolutions of extend batches. |

The tiled Triton kernel beats the CUDA `embedding.rope` with its fused K/V
store at every size measured (1 to 8192 tokens, 64 to 512 wide heads), so no
CUDA GQA solution remains. Without a norm the two solutions agree byte for byte
on a native cache, since both round once.

A packed FP8 decode projection may fold the GQA prologue into its own
launches, through its own operator:
`("attention", "fp8_projection_prologue")` takes the FP8 rows and the packed
`Q | K | V | gate` weight, and its prologue launch sums the GEMM's split-K
parts itself, so the projection's own sum costs no launch. It returns the query
and the gate and writes K/V with the bits of the FP8 projection followed by
`gqa_prologue`. A model takes it where `fp8_projection_prologue_folds` finds a
kernel, with the head steps, cache target and query dtype its attention layer
states (`PagedAttention.prologue_request`), and otherwise runs the two
operators. An override of `gqa_prologue` also selects the two operators, since
the folded launch would bypass the kernel it names.

`("attention", "mla_prologue")`: RoPE of the query and latent key parts,
FP8 quantization of the query for an FP8 cache, and the latent write into a
native, FP8, or per-token-head FP8 cache; expanded (non-absorbed) prefill also
returns per-head keys and values. The following table compares the MLA prologue
solutions by kernel and coverage:

**Table 2. MLA prologue solutions**

| Solution | Kernel | Covers |
| --- | --- | --- |
| `triton` | one launch that also assembles the query | absorbed, dense cache, full write; on NVIDIA up to 32768 token-heads (past that the composite is faster), on AMD any size (faster at every size measured) |
| `composite` | `embedding.rope` or `embedding.rope_mla`, then the latent store | everything on AMD and NVIDIA; Ascend BF16 native absorbed and expanded writes; its latent store needs `kv_lora_rank` a multiple of 256 below 512 written rows and a power of two above (every in-tree MLA model uses 512); the only solution of the store-less form (`cache=None`, trait `store=False`), whose returned latent `latent_store(latent, kv_lora_rank=, cache=)` writes into a native cache |

A GLM DSA decode round or prefill chunk
(`GlmDsaSparseAttentionMixin._absorbing_prologue`) runs the `triton` MLA
solution's write with the query absorption written straight into the
attention query, through its own operator, `("attention",
"mla_absorb_prologue")` (`mla_absorb_prologue` in the MLA family). Like the
preceding prologue operators, it is one registered operator whose solutions
the registry selects by the row count and the absorption's shape
(`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/README.md`
lists them).

Every solution writes the RoPE part and the latent rows as the `triton`
solution's bytes, so the prologue's write contract holds, and none writes a
BF16 absorbed query and reads it back. The absorbed part sums each output in
K order, which a GEMM library need not do, so a row may differ from the
standalone `bmm`'s by one BF16 step before the FP8 store;
bitwise numerics (an `absorption_kernel_plan`) keep the two launches. The
model takes the operator wherever the `triton` MLA prologue solution is
selected and `mla_absorb_prologue_folds` finds a kernel for the rows, and
otherwise hands the rows to the ordinary absorption and prologue. A prefill
chunk that writes fewer latent rows than it runs (`cache_num_tokens`) keeps
the ordinary path.

<a id="adding-a-fused-kernel"></a>
## Add a fused kernel

Register it under `("attention", "gqa_prologue")` or
`("attention", "mla_prologue")` with traits that cover exactly the cases where
it rounds like the solutions it competes with. Add a test that compares it
with them byte for byte over those cases, and one that shows it declines the
rest. A trait the kernel does not declare admits every value, so declare each
behavioral trait (`has_norm`, `relative_norm`, `kv_conv`, `mrope`, `return_kv`,
`expanded`, and the rest)
the kernel does not implement for every value. An `override` naming a kernel
this platform cannot run, or whose traits exclude the request, raises.

## Ascend integration

Numerical variants can reuse Prefill storage and communication independently
of the native numerical backend.
`AscendDSAAttention._prepare_lora_scales` isolates native norm-weight folding
from checkpoint projection preparation. A variant that scales after the BF16
norm output overrides that step and supplies its own numerical forward.
`AscendQCPPrefill` prepares batch metadata once, then supplies each layer's
cache to the shared history/current exchange and cache-write runtime.
Additional fixed scratch belongs to the backend, is shared across its layers,
and must be reserved by the cache recipe before allocation.
Prefill transport and Index-K scatter are data-only entry points; they do not
load the native fused Indexer/SFA library when a variant selects different
arithmetic.

Shared Ascend DSA and MLA components own attention execution. Models supply
configuration and checkpoint weights; kernel selection and weight preparation
belong to the `attention` family in `tokenspeed-kernel`. Weight preparation
preserves coefficients and dtype.

DSA's indexer uses the normalized Q latent before the main attention's Q-LoRA
scale. Prefill and fused Decode with 16/32 Indexer heads scale the BF16 main
Q projection result. Indexer64 is unsupported.
The shared Q norm and indexer query projection remain unscaled. Indexer score
projections retain FP32 and include `index_head_dim**-0.5 * index_n_heads**-0.5`;
the 16-head fused path applies this factor after projection, while 32-head
paths fold it into FP32 weights. These rounding boundaries do not establish
cross-provider bitwise equality.

Native prologues follow the preceding normalization, rotation, and cache-write
contracts. Owner-sharded transport may commit prepared KV rows on the prologue's
behalf; router-provided slots, ownership masks and cache sanitization remain
authoritative. Distributed execution preserves each request's causal visibility.

DSA Prefill uses token-local queries with all heads, gathers KV and Indexer-K,
and returns complete output rows without Q/TopK/output/LSE exchanges. MLA
Prefill keeps its head partition: it gathers normalized Q latents, projects
local heads, consumes gathered KV history and current rows, and retains the
existing output reduction. Historical KV and Indexer-K gather directly into
their respective attention planes. When an index plane is present, current rows
share a 16-bit-word BF16 packet (128 index words followed by the physical KV
row's 16-bit words); single-plane KV exchanges send contiguous physical KV rows
directly. One kernel unpacks both planes, fills partial history pages and writes
owner caches. Gathering, uneven collectives and cache commit preserve every bit
of the physical row, including BF16 NaN payloads as well as packed INT8 codes,
scales, RoPE and padding bytes.

At each attention layer the backend gathers history, then gathers and commits
current rows before index selection. The cache recipe reserves one persistent
Torch workspace with attention planes, send space and current-row receive space.
Layers reuse this storage in execution-stream order. The executor synchronizes
before handing off the workspace or releasing its owner.
The Decode model runtime shares the fused prologue
producer buffers across sequential layers and selects projection computations
through the attention registry. The DSA module constructs its checkpoint
projections and absorbed attention directly; it does not construct then discard
a dense MLA projection or retain unused fused-norm children.
These byte-preserving gathers do not establish cross-provider bitwise equality
for attention arithmetic or reductions.

Prefill KV transport borrows an isolated accelerator process group from the
runtime process-group manager. All world ranks create the cache-owner groups
in the same order when publishing the cache pool, before any forward or
decode graph capture. A forward never creates a process group; an idle DP
rank still participates in startup. The backend retains its shared workspace
across layers, while the process-group manager retains the communicator.

### Ascend DSA execution ownership

DSA Prefill prepares its batch metadata and reusable transport in
`attention/ascend_qcp_prefill.py`. The DSA backend's `forward_extend` performs
history/current KV preparation, Indexer selection and SFA in order. Each layer
gathers its history at the attention entry and commits current KV/Index-K before
selection. The next layer reuses the same buffers.

`attention/backends/paged/ascend_dsa_local_decode.py` owns TP1/KVP1 Decode,
including single-token and multi-token causal metadata. It has no DCP metadata
or communicator. The
TP/KVP attention, fused projections and communication registration live together
in `attention/backends/paged/ascend_dsa_tp_kvp_decode.py`. Native resource
release remains explicit after graph teardown; PyTorch buffers follow owner
lifetime and are reused across layers.

Token-local Prefill uses complete projections for each rank's query rows.
A Prefill-only replica loads these weights directly. A unified replica with
head-sharded Decode keeps the local Decode weights and gathers the Prefill views
after each weight load. It gathers Q-B, KC and VC along the head dimension
and O along its input dimension. Later loads refresh the same buffers for graph
replay. A Decode-only replica needs only the local weights.

The built-in KVP1 Decode backend consumes all query heads and requires TP1
projections. A model whose KVP1 backend consumes local query heads can set
`supports_local_decode_head_shards = True` to shard Q-B, KV-B and O across
attention TP ranks holding the same query rows. Each rank keeps a full copy
of the KV cache, and the attention TP group reduces the partial O outputs once.

NoPE native DSA Decode writes the prepared latent directly with `latent_store`;
its Q is already complete. Prefill defers the owner-local KV write to the shared
transport after gathering current rows. Ranks with no query rows participate in
that transport before skipping Indexer/SFA. The model derives the contiguous
query span from the batch token count and KVP rank, using the same `scatter_count`
as the backend; it does not search the backend tree during forward.

An Ascend model plugin opts into QCP Prefill by reserving memory in its cache recipe using `AscendQCPPrefillWorkspaceLayout`,
the same layout used for allocation. The recipe's optional `pool_options` passes
directly to the backend's Prefill preallocation hook. Cache pools expose cache
planes without carrying platform-specific workspace configuration.
History capacity also limits scheduler KV admission, and the shared workspace
is allocated once per backend rather than once per layer.

`AscendQCPPrefill.prepare_batch_metadata` partitions current queries, plans the
history gather, and builds the attention page table, Q/K boundaries and per-query
causal metadata. `prepare_qcp_prefill_gather_metadata` only prepares addresses
and counts; it does not read KV or issue collectives. Native and bitwise NPU
paths use the same device metadata builder; the CPU branch is its reference.
`prepare_layer_kv` then supplies the current layer's KV/Index-K cache and
projections to `AscendQCPPrefillTransport` in `tokenspeed_kernel_npu.ops.qcp_prefill`.

The workspace has three storage groups: `_attention_kv`/`_attention_index`
(`attention_plane_rows`) hold final attention inputs and receive history
directly; `_gather_send` (`gather_send_rows`) is reused for history and current
sends; `_current_receive` (`current_receive_rows`) holds gathered current rows
before they are unpacked. `current_rank_stride` is the aligned distance between
producers' current regions in the attention planes, distinct from send capacity.
`AscendQCPPrefillWorkspaceLayout.kv_row_bytes` declares the physical KV row
width: `1152` bytes for native BF16 `[..., 576]` rows (576 16-bit words) or
`672` bytes for DAV_2201 C8 packed INT8 `[..., 672]` rows (336 16-bit words).
`AscendQCPPrefillTransport` derives the matching geometry from `kv_cache.dtype`
via `kv_geometry`, checks it against `layout.kv_row_bytes`, exposes typed KV
plane views over the single BF16 backing buffer, and passes `.view(torch.bfloat16)`
to `torch_npu.distributed.all_gather_into_tensor_uneven` so uneven HCCL
all-gathers transport 672-byte INT8 rows as 336-word BF16 views without extra
copies or bit loss.

## Packed MXFP8 latent rows

A pool with group-32 compressed MLA rows returns `LatentKVCache` containing
`PackedMXFP8Rows`. Each uint8 record stores all latent and rotated RoPE
channels as e4m3fn payload, followed by one UE8M0 scale per 32 channels and
zero padding to a 16-byte boundary. The channel count must be divisible by
32. The scale is the power-of-two ceiling of `max(amax(abs(group)), 1e-4) / 448`.
The query remains in the activation dtype; rotation rounds to that dtype
before cache quantization. The composite prologue owns the masked scatter,
including padding, with no intermediate packed tensor or persistent allocation.
`latent_store` accepts the same descriptor after a caller gathers rotated rows.
Every slot must be a valid cache address, including masked rows, as for other
`LatentKVCache` layouts. Only the write mask skips a row; invalid slots are not
silently dropped.
Native, plain FP8 and per-token-head cache paths are unchanged.

### Packed MXFP8 rows under query context parallelism

DSA prefill QCP can shard either native BF16 latent rows or packed MXFP8
rows (`uint8` storage with `kv_cache_mxfp8` enabled and no additional cache
quantization). The prologue writes only rows owned by the local KV shard;
QCP history exchange transports the full physical row, including group-32
scale bytes and 16-byte alignment padding. Workspace sizing and receive
views use that stored width, not the logical latent channel count. For 576
channels this is 608 bytes. Query/attention geometry continues to use logical
channels, and the existing QCP/KVP and prefill-role constraints still apply.

`packed_mxfp8_row_bytes` in the kernel prologue package owns this record
layout. Store validation, MLA/DSA cell budgeting, ordinary cache fields and
MXFP8 QCP history workspaces share it (Ascend's `AscendQCPPrefillWorkspaceLayout`
and `AscendQCPPrefillTransport` are separate and accept only 1152-byte BF16 and
672-byte C8 INT8 physical rows). Runtime backends call the physical width
`kv_row_elements`; logical attention geometry keeps `kv_cache_dim`.

The generic MLA/DSA CLI builder does not select packed MXFP8. An enabling
model integration must explicitly supply `uint8` storage with
`kv_cache_mxfp8=True` and packed-row read/write operations. The shared recipe
and capacity planner now handle that configuration; this is not a new
implicit dtype conversion or a generic packed attention implementation.

Packed MLA/DSA rows carry scale bytes inline, so their cache block span needs
only the kernel page alignment. The 128-token MXFP8 scale tile applies only
to MHA-shaped caches with interleaved scale planes, including a draft's planes.
Built-in latent pool factories reject packed uint8 rows at construction:
those pools read native channels. An integration must register a packed-aware
pool factory with the corresponding read/write operations.

## DeepSeek V4.1 attention

### V4.1 fused attention

On supported Blackwell configurations, V4.1 prepares the query and grouped
output projection weights in FlashMLA order. The query projection
returns the fused attention layout without applying RoPE. Selected attention
then applies Q RoPE, the existing softmax and sink, inverse output RoPE, and
per-32 FP8 quantization; the matching output projection consumes those codes
and packed scales directly. The latent query norm remains before its projection.
DSpark decode uses the same contract over its BF16 window workspace.

At a global KV source with an index stream, fused decode starts the
compressor and cache write as soon as the hidden states are ready. The
caller stream projects QKV, normalizes the query latent and computes the
joint main and index queries. The index stream waits for that result before
using its slice. The caller writes the sliding window without waiting for
the global KV write. Only a joint query produced on the index stream needs
a checkpoint. Attention reads both caches after the streams join.
Layers that reuse another layer's global KV have no write to move forward.

The native epilogue requires eight query heads per output group. Unsupported
head or projection geometry and distributed partial attention retain the regular
path. Prefill uses one fused call per workspace batch. Mixed prefill and
decode copy FlashMLA's results into disjoint rows of one buffer. Its allocator
sets the FP8 layout and each caller supplies one destination row per query.
The output projection reads the entire batch or graph bucket.
Skipped prefill rows stay zero. Slices retain the parent stride of the packed
scales. Operator QCP exchanges BF16 heads, and model query shards rotate Q
at their source positions. Both use the regular path. Under model QCP,
DSpark still decodes replicated window rows and can use fused attention.

Fused layers permute `wq_b.weight` and `wo_a.weight` in place when
loading a raw checkpoint. Joint Q uses the same storage for its main and
indexer rows. Rank-sharded state stores the runtime order directly. Rebuild
older shards from the original checkpoint when changing projection layouts.

In a breakable prefill graph, eager attention fills a bucket-sized FP8 buffer
and clears its padding, or the entire buffer on an idle rank. The next segment
replays `wo_a` and `wo_b`. For the candidate source's row layout, see
[Prefill graphs around a row narrowing](unified_path.md#prefill-graphs-around-a-row-narrowing).

Attention-front FP8 projection warmup visits every layer and deduplicates by
device and weight shape. The initial window-only layers have no indexer, and
canonical Q weights remain active when fused attention is unavailable, so
neither the first layer nor the fused Q copy alone covers every projection.

A head cache may retain explicit ``[pages, rows, heads, dim]`` axes when its
K and V fields share a plane. Prologue and context scatters resolve a token
slot as ``page * page_stride + row * row_stride``; flattening these pages
would discard the gap occupied by the other field. Dense row caches keep
their existing three-dimensional views.

### Staged prefill

On the replicated-head FP8 path, both stages refresh live positions and SWA
write slots at fixed addresses. The encoder also refreshes global write slots
and compressor coordinates. Padding has no cache slots, but projecting a padded
bucket can change the rounding of the compressor's FP32 reduction. The old SWA
prefix can outgrow the token bucket, so a device descriptor supplies the current
slot and workspace addresses. During capture the eager breaks upload it, and
the prefill plan metadata they build, synchronously from pageable memory to
avoid a pinned-allocator event query in the next graph segment. Replay uploads
them asynchronously from pinned memory.

Encoder layers snapshot the old SWA prefix before current writes can reuse
its slots. CED decoder prefill starts its SWA window at the first retained
row and uses only current rows. Decode rows, including the decode suffix of
a mixed batch, read the updated cache. Decoder graphs share a BF16 workspace
for current rows. On weight resume, the memory saver restores the persistent
`attention_state` buffers at their captured addresses.

When a pure eager prefill selects its whole history, index sources skip the
index Q and head-weight projections. Graph warmup and capture include both
projections so the same bucket can score a longer history on replay.
