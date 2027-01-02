# Deep sparse attention kernels

The DSA operators separate sparse-history selection from attention:

- `dsa_prefill_topk` scores each query's `[row_start, row_end)` range and
  returns zero-based positions within that request, padded with `-1`, plus
  a live length. `prefill_topk_to_global_slots` looks up each position in
  the request's page table or at `row_start + position` in the flat slot map.
- `dsa_decode_topk` produces padded global KV slots and a live length.
- `dsa_prefill` and `dsa_decode` consume those selected slots and read the
  latent KV cache.
- `dsa_plan` selects a decode scorer and prepares its optional GPU schedule.
  The layers of one forward share the result.

The DeepGEMM prefill fallback sizes query chunks from the longest visible
history, rather than the concatenated KV workspace. Its logits budget
is per scoring tile; DeepGEMM additionally pads its row and column dimensions.
The fused scoring/top-k selector uses that same query-tile capacity when
comparing the two implementations.

AMD CDNA4/gfx950 and CDNA5/gfx1250 provide Gluon implementations for full
selected attention. The gfx1250 implementation supports BF16, E4M3, and E5M2
queries; dense or packed KV rows; page size 64; latent ranks 128 and 512; and
optional 64-wide RoPE. A zero RoPE width selects the same kernel path with the
RoPE storage, gathers, and score term compiled out.

GLM-5.3-Flash uses the zero-RoPE specialization with
`qk_nope_head_dim=256`, `kv_lora_rank=512`, and 16 local heads at TP4. Its
KPool selection has a configured width of 2048 and can append three tail
positions, so both prefill and decode accept padded slot widths 2048 through
2051. The live `topk_lens` value determines how many entries participate in
the online softmax; unused entries remain `-1`.

Portable Triton implementations remain the fallback for trait combinations
without a matching native registration.

## Kimi-K3.1-Pro selective prefill

On SM100/103, `--enable-prefill-throwaway` selects the Kimi H32 prefill
scorer for unsharded or gathered keys. If every row has at most 2,048
candidates, the model returns them directly. KVP keeps the distributed
scorer when gathering would exceed the workspace after owner padding.
Row-sharded KVP also checks the history-to-query ratio before gathering
and caps the workspace at 128K tokens. Above
1,048,576 packed keys, the scorer stores indices separately from the
score prefix. A plan covers up to 8,388,608 keys. Larger batches split at
request boundaries so that each top-k still sees the full causal history.
Within a forward, each stream caches plans by tile shape, key capacity
and sampling bound. Sequential groups share key and candidate storage.
Growing a buffer invalidates plans bound to its previous address.
For aligned MXFP4 batches, the scorer packs longer causal runs first
when this lowers the sum of the longest scan lengths across query tiles.
It scatters the selected indices back to the original rows. Each launch
passes the live query count. The recovery grid is bounded by the number
of query blocks that fit in scratch at launch. This lets larger pools reuse
the first wide-index plan compiled at startup.
H32 MMA consumes groups of eight query rows. Only live results reach
the caller, as request-relative positions with `-1` padding.

CuTe DSL is the default. Set `TOKENSPEED_THROWAWAY_PRIMSTS=1` to use
PrimsTS for the following prepared shapes. Other tiles use CuTe DSL.

| Index Q/K | Logits | Tile rows | KV capacity |
| --- | --- | --- | --- |
| FP8 | FP32 | 1,024 | 64K through 256K |
| MXFP4 | BF16 | 1,024 | 128K or above 256K |
| MXFP4 | BF16 | Above 1,024 | All supported capacities |

The [vendored prefill kernels](../../../thirdparty/flashinfer/throwaway_topk/_vendor/NOTICE)
include the sampler, filter, selector and exact recovery stages. Both
backends compile these stages from local sources with CuTe DSL. They do
not require FlashInfer's experimental selective top-k implementation.
Other operators retain their existing FlashInfer dependencies.

Aligned slices bind directly. For packed MXFP4 batches, the CPU mirror
of visible lengths identifies causal runs. If a request boundary falls
inside an eight-row group, the filter can end up scanning both histories.
The plan aligns the runs, groups longer scans together, and scatters
the results back in query order. Above 64K keys, mapped MXFP4 runs
schedule eight-row groups from the longest scan to the shortest. The
rows within each group stay in causal order. The filter checks the first
block of each unrolled span for a partial start, so an unaligned request
can still use the fast loop. The plan reuses a tile-sized output buffer.
Empty padding rows never write to the caller. The original GPU bounds
determine visibility even when the CPU lengths hide a boundary.

The row map is reused for the same view of the host lengths within a
forward. It adds at most 12.5% padding.
Recovery diagnostics preserve the input order for request accounting.
Without a CPU mirror, or when first binding inside graph capture, the
operator keeps contiguous tiles.

Both MXFP4 backends share the filter bodies for loading tiles, computing
scores and publishing candidates. CuTeDSL assigns these operations to warps
directly. PrimsTS schedules the same operations as tasks. The schedule is
fixed at compile time.

Both backends use the same MXFP4 sampling and storage limits. Aligned K
pages are gathered in 32-bit words. Tiles with at least 1,024 queries
share K across eight queries. Through 64K keys the sampler takes one
key per 64 positions with rank sigma 4.25. The minimum is 128 samples
for tiles of at most 2,048 queries or capacities up to 8K, and 512
otherwise. Above 64K through 256K the sampler takes 1,024 keys per row.
Rank sigma increases from 4.5 to 5 above 128K to limit underfilled rows.
Longer histories use 2,048 samples and rank sigma 5.
For MXFP4 tiles with at least 1,024 rows and more than 64K keys, the
sampler gathers keys asynchronously and tracks extrema while reducing
the sampled scores.
The selector can copy a full cache of candidates in 128-bit transfers
when every bank has reserved enough space. It only scores valid entries.
In the compact sampled path, a row with up to 128 more visible keys than
top-k retains every key. This avoids expensive recovery when the sampler
drops even a few candidates. Other underfilled or overflowing rows go
through exact recovery.

MXFP4 with BF16 logits uses up to 8,192 rows through 64K keys. For longer
contexts, a wave has one group of eight queries per SM, bounded by the
candidate budget. A tile holds two waves through 256K keys and one wave
above that. For packed pools larger than 512K, two waves can also cover
histories up to 512K each. This reduces launch overhead while keeping the
larger sample for histories above 256K. The packed plan uses the longest
visible history when CPU lengths are available and there are at least
1,024 queries. Addressing and recovery storage cover the full pool.
Startup prepares both wave counts and the smaller power-of-two tiles.
Candidate records use four bytes through 64K and eight bytes above it.
Sampled rows target a 256 MiB arena including row headers. At 8K keys,
storing every candidate for 8K queries also needs 256 KiB of headers.
FP8 with FP32 logits uses at most 1,024 query rows at every key capacity.
At 1,024 rows the candidate factor is 8, so even 16,384 candidates per
row plus headers fit in 129 MiB.
The plan borrows frozen stream-local scratch when the arena fits and
reacquires the same address before each reuse. Capture, a different stream
or insufficient capacity requires a private arena.

For diagnostics, set `TOKENSPEED_THROWAWAY_TOPK_CAPTURE_DIR` and create
an empty `collect` file there after startup. Each layer counts recovery
rows per request across tiles and TP or KVP row shards. Four or more rows trigger
a dump of that request’s Q/K, scales, weights and causal bounds. Keep
diagnostics disabled for performance measurements.

## Kimi-K3.1-Pro selective decode

On SM100/103, add the following options to a Kimi-K3.1-Pro DSpark
launch with unsharded index keys (KVP1). The decode flag defaults to off
and operates independently of selective prefill.

```sh
--speculative-algorithm DSPARK --speculative-num-steps 5 \
--speculative-num-draft-tokens 6 --speculative-eagle-topk 1 \
--dsa-index-k-format mxfp4 --indexer-logits-dtype bfloat16 \
--dsa-slot-order selection --enable-decode-throwaway
```

The `cuda_throwaway` solution handles six causal queries per request,
32 index heads of width 128, 64-token pages and top-2048. Other query
widths use the ordinary decode path. The implementation is local to
TokenSpeed and uses the FlashInfer JIT build utility and CUTLASS headers.

The plan balances 256-key tiles across SMs once per forward. The scorer
reuses each key for all six rows. Row `j` sees `max(0, length - 5 + j)`
keys. Rows of at most 2048 keys pass through directly. A page table
covering at most 2048 keys skips the scoring launch. Up to 8192 keys,
the selector finds the cutoff with two radix passes. When a two-block
cluster handles a request of at most 8192 keys, its blocks select adjacent
rows independently to avoid cross-block synchronization.
For longer rows, a cluster samples BF16 logits to estimate a threshold.
Each thread compares four BF16 pairs directly against the
threshold and retains both scores of a pair if either qualifies.
Clusters with fewer blocks expand the sample on long rows to keep the
candidate count within the shared buffer. Each block appends score pairs to
four interleaved queues in shared memory to reduce atomic contention.
A radix histogram gives the exact cutoff. If any queue overflows or the
sample leaves too few candidates, the cluster rescans the row. Output
entries are physical slots with -1 padding. Equal scores at
the cutoff may yield different valid subsets, so bitwise mode is unsupported.

The scorer materializes a temporary BF16 matrix with one row per query
and one column per key in the page-table capacity. CUDA graph replay
reads the current lengths and page IDs. The selector retains no per-request
state and needs no global candidate buffer.

## FlashInfer Prims-TS FP8 D576

The default `flashinfer_prims` solution consumes native E4M3 queries and KV
without a BF16 conversion. It supports SM100/SM103, 1–128 local query heads,
latent dimension 512 with a 64-channel QK-only tail, page size 64, top-k
512/1024/2048, and decode widths 1–8. Both prefill and decode return BF16;
optional LSE is FP32 in natural-log units. Empty selections produce zero
output and negative-infinite LSE. Negative slots inside a visible prefix are
masked. Omitting lengths inspects the full selected-slot width.

The pinned FlashInfer 0.7.8 provides the Prims-TS sparse MLA wrapper. It has
priority over TRTLLM for supported FP8 prefill and decode, with or without
KVP. Explicit solution pins and kernel plans are preserved; use
`solution="flashinfer_trtllm"` to select TRTLLM. The indexer is unchanged.

FlashInfer owns internal PDL scheduling; `--disable-pdl` does not alter this
backend's launches. The caller prepares Q and the selected
indices. `k_scale` multiplies the logit scale, as in the D576 facade;
native MLA value storage stays at unit scale.

Plans bucket request capacity to powers of two. Live rows and lengths remain
runtime inputs. Scratch is separate per CUDA stream. Warm the geometry and
row count on the capture stream before capture, inside the normal runtime
warmup. Use `tokenspeed_kernel.workspace.capture_session(graph)` when capturing
standalone calls. Captured plans live with their graph owner. Graphs sharing
a plan must replay in order; concurrent streams need their own warmed plans.
The runtime registers its CPU-backed workspace allocation region for retained
plans and their lazily created row metadata. Weight release/resume preserves
these buffers' addresses and contents; standalone kernel calls use the ordinary
Torch allocator unless they register a region.

The adapter tests check both solutions against an FP32 reference. From the
repository root:

```bash
python -m pytest tokenspeed-kernel/test/nvidia/ops/test_dsa_flashinfer_prims.py
```

## FlashInfer batch-invariant sparse MLA decode

`flashinfer_batch_invariant_dsa_decode` (solution `flashinfer_batch_invariant`)
runs a KVP decode's sparse core through FlashInfer's public batch-invariant
sparse MLA plan API, `flashinfer.batch_invariant.mla.plan(...).run`, from the
pinned FlashInfer 0.7.8. It registers on SM107 only, at `SPECIALIZED + 2`, for
`dsa_decode` calls that return an LSE with at least 96 query heads
(`num_heads_min`; the DSA backend's probes pass the KVP group's gathered
heads), 2048-slot lists, page size 64, latent dimension 512 with a 64-channel
rope tail, and 1–8 query tokens. Query and cache are BF16 or FP8 of one dtype.
A core-only microbench found it slower than trtllm-gen at fewer heads, without
an LSE, and on shorter lists, so those decodes keep their selection.

One launch per call writes the BF16 output and the natural-log LSE. It takes
the query's heads as they are, so a 96-head KVP decode query is not padded to
128 heads; the padded-query probe (see FlashInfer sparse query head counts)
names only the trtllm-gen cores. Rows without selected slots get an LSE of
−inf from the core itself, whatever the LSE buffer held, so the leaf launches
nothing after it; a test pins that contract, and a FlashInfer that breaks it
needs `mask_empty_lse_rows` back. A supplied `out` must be BF16 on the query
device: the leaf runs the plan without FlashInfer's own validation. A row's
output does not depend on the other rows of the call, but it is not bitwise
equal to trtllm-gen's.

The plan API takes no caller-owned buffers. One plan per device, head count,
query dtype, and rope width allocates each row count's list, length, and LSE
scratch on that count's first call and keeps them. The leaf builds the plan
and makes each first call inside `persistent_workspace_region()`, so these
buffers are released and restored with the runtime's persistent state; it
then repeats the call and raises if FlashInfer allocated again. A plan or row
count first met under CUDA graph capture raises: warm every captured row count
before capture, as the runtime's warmup does.

```bash
python -m pytest tokenspeed-kernel/test/nvidia/ops/test_dsa_batch_invariant_decode.py \
    tokenspeed-kernel/test/nvidia/thirdparty/test_flashinfer_batch_invariant_mla.py
```

## Decode indexer scheduling

For replicated decode, `dsa_plan` returns a `DSADecodePlan` for every scorer.
The plan owns the selection settings and query width for this forward.
Each layer passes the same plan and its own tensors to `dsa_decode_topk`.
The layer checks the query and index-K geometry and actual input formats
without selecting a kernel again.

| Module | Responsibility |
| --- | --- |
| [paged_topk.py](paged_topk.py) | Run the selected scorer, select visible positions and map them to KV slots. |
| [trtllm_cutedsl.py](trtllm_cutedsl.py) | Prepare the TRT-LLM schedule, compute FP8 or MXFP4 logits and score KVP candidate pages. |
| [deep_gemm.py](deep_gemm.py) | Prepare the DeepGEMM schedule and score replicated or sharded index keys. |
| [gvr_topk.py](gvr_topk.py) | Share GVR selection, warmup and workspace handling across decode, prefill, KVP and KPool. |
| [cute_dsl.py](cute_dsl.py) | Implement the Kimi fused decode front and the K3 KV-parallel candidate and ownership kernels. |

1. At initialization the backend stores the index geometry, cache layout,
   input dtypes and numerical policy in an immutable `DSADecodeTopKConfig`.
   Each forward passes this config and `seq_lens_2d` to `dsa_plan`. The shape of the
   lengths supplies the current request count and query width. By default
   the scorer is selected for that width. For batch-invariant packed BF16
   and FP8 indexers, the backend calls `plan_dsa_topk` at initialization to
   bind one scorer covering all supported widths. Each step validates and
   reuses that scorer through `dsa_plan(kernel_plan=...)`.
2. A scorer declaring `requires_dsa_schedule` must register a scheduler under
   the same `solution` in mode `dsa_plan`. The score registration determines
   the solution, so scheduler priorities cannot change the provider.
   TRT-LLM and DeepGEMM each register a scheduler. Scorers such as Triton
   reuse the selected kernel with `plan.schedule` set to `None`. Without
   a fixed scorer or retained schedule, the provider can change with width.
3. The backend refreshes the plan and any schedule buffer in place with
   `out=` before each forward or draft step. Each layer calls the bound
   scorer through `dsa_decode_topk`. Kimi can fold FP8 query scales
   into weights when the scorer advertises both the folded format and
   `folded_query_weights` and the plan allows that input signature.

### Migrating decode callers

Move static arguments such as `page_size`, `topk` and `slot_order` into the
config. Move `solution=`, scorer `override=` and any fixed `kernel_plan=`
to `dsa_plan`. The pinned scorer must agree with explicit choices.
An override for the scheduler itself uses the `attention/dsa_plan` registry
override. Prefill keeps its existing `kernel_plan=` argument. KVP prepares
its own candidate plans.

```python
# Once per step. fixed_scorer is None for per-forward selection.
plan = dsa_plan(
    config=config, seq_lens_2d=lengths, kernel_plan=fixed_scorer, out=previous_plan
)
# Per layer, including scorers without a GPU schedule.
slots, counts = dsa_decode_topk(
    q, weights, seq_lens, block_table, plan=plan, softmax_scale=scale,
    index_k_cache=keys, q_scales=q_scales, seq_lens_2d=lengths.view(-1, 1),
)
```

On SM100, SM103 and SM107 the TRT-LLM CuTe DSL paged scorer covers packed
FP8 and MXFP4 planes with 32 index heads, head dimension 128, page size 64,
top-k 512/1024/2048 and 1–8 query rows per request. Its schedule stores CTA
boundaries in a fixed-address buffer. Each supported request uses one
atom, including MXFP4 width 8. The scheduler groups consecutive atoms to
fit its shared-memory prefix table, then locates each CTA boundary within
its group. Batch size changes neither the compiled kernel nor the size
of the output buffer.

The two formats have separate registry entries and share one decode launcher.
When the page table holds at most top-k keys, the launcher maps all visible
positions to slots and pads the remainder with -1. This skips quantization
of raw FP8-path queries, scoring and selection.

With larger tables, GVR returns all positions for any row with at most
top-k visible keys. When using GVR, the CuTe DSL scheduler checks the last
query in each verify group on the GPU. If all requests fit, it writes an
empty schedule for all layers and skips CTA partitioning. If any request
exceeds top-k, the batch keeps its regular schedule. KVP still needs scores
from short local shards for the global merge.

When the index-K write has already prepared the query, decode consumes
the codes, optional scales, weights and softmax scale directly. This
also avoids repeating the query projection.

Kimi-K3.1 uses the same paged FP8 scorer for writer-quantized queries
and for decode rows of mixed batches. The FP8 scorer accepts either BF16
queries or contiguous E4M3 queries with unit scales and folded FP32 or BF16
weights. Both the index-key write and the fused decode front multiply the
scales in FP32 and store the weights in the logits dtype. The scorer reuses
the E4M3 bytes and folded weights directly.

The MXFP4 scorer adapts the [TensorRT-LLM Kimi K3.1 kernel](https://github.com/NVIDIA/TensorRT-LLM/blob/a06f7f7d86547238a5f2c5da627146d6034a0f66/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/fp4_paged_mqa_logits.py)
for both BF16 and FP32 logits. At 32 heads, widths 1–7 use a single MMA
tile per KV block. Width 8 processes two four-query tiles on the same KV
data and releases the KV stage after the second MMA pass. Both passes
share one KV scale transpose and copy.

The schedule warp publishes its prefix sums before searching for CTA
boundaries. MXFP4 prepares KV scales in shared memory before waiting for
the accumulator. The two MMA warps advance independently. At a query
change, both finish reading the previous query scales before warp 0
overwrites them. Warp 1 waits for the new copy to complete. FP8 keeps the
KV stage until the math warps have read the scales. Both scorers wait for
all math warps before freeing tensor memory.

## Speculative verify width

On NVIDIA the FP8 index-K decode path supports one through eight query rows
per request; the gfx950 Gluon scorers and sparse MLA decode stop at six.
Eight rows cover DSpark's seven draft tokens plus the bonus token. DeepGEMM
scores each row separately. The row at offset `j` can select only the first
`seq_lens[request] - q_len_per_req + 1 + j` cache positions. The FlashInfer
RoPE attention core and portable Triton core consume those selected rows.
They do not attend to later draft positions.

GPU tests compare seven- and eight-row verification with independent
single-row calls. They cover short prefixes, page boundaries, sparse selection,
and CUDA Graph replay.

## DCP local candidate selection

`trtllm_cutedsl_dsa_decode_index_candidates_fp8` scores BF16 queries, E4M3
ones with per-head scales (it folds them and the softmax scale into the
weights), or the fused decode front's E4M3 ones, whose scales are already
folded (no `q_scales`, softmax scale 1); it declares `folded_query_weights`.
`dsa_decode_index_candidates_take_folded_fp8` tells a KVP decode whether the
selected candidates take that written query, so it skips quantizing again.

`deep_gemm_dsa_index_candidates` scores compact owned Index-K pages. It reads
index queries with any row stride (a projection's column view) and declares
`INDEX_CANDIDATE_SCORES_OUT_FEATURE`: its gather writes the scores straight
into a caller's `scores_out` rows, -inf for invalid candidates, and the
positions into their own contiguous matrix. Its local top-k uses a
length-aware selector with the original compact lengths, so selection
excludes the unused logits tail. DeepGEMM uses a minimum scoring length of
one on both Hopper and Blackwell to handle empty shards on Hopper. Layers
sharing the same compact pages reuse these lengths after the first access.
Top-k selection still sees the original zero lengths. Selectors are tried
in this order:

- On SM 10.0, 10.3 and 10.7, `gvr_prefill_topk` selects every row's
  `[0, length)` range in place (see "GVR top-k") for FP32 or BF16 matrices
  with unit column stride, a 16-byte aligned base and rows padded to four
  (FP32) or eight (BF16) elements. DeepGEMM's padded rows are widened.
  DCP and unfused DeepGEMM prefill share a cached buffer of zero row starts.
  GVR skips masking when no window is forced, assuming finite visible logits
  as in non-DCP decode.
- On Hopper, the in-tree CuTe DSL DeepSelect selector serves `topk <= 2048`
  on CUDA FP32 matrices with unit column stride, a 16-byte aligned base, and
  rows padded to four elements. The first eager call compiles every cluster
  variant of its survivor capacity before CUDA-graph capture; later batch
  shapes use those compiled variants.
- Otherwise the CUDA `persistent_topk` ragged selector serves `topk` 512,
  1024 or 2048 when the logits width is at least `topk`. It needs the same
  aligned FP32 rows and reads them in place: DeepGEMM's padded logits rows are
  widened rather than copied. The kernel pads short rows with `-1`; gathering
  drops those and `-inf` candidates.
- Unsupported layouts or top-k sizes, tables narrower than `topk`, and
  installations without these selectors retain the `torch.topk`
  selection.

Scoring and logits capacity follow the compact page table's width. Decode
keeps the global column count on purpose: page ownership is balanced on a
best-effort basis only, and decode graphs need a static width. That width
still costs more than the DeepGEMM logits allocation. `compact_index_pages`
zero-fills `[rows, columns]` int32 pages and positions, which the scorer and
the gather then read, and runs one program per row that walks the table
1,024 columns at a time. During DCP verification, each request's queries use
the last query's compact page list so DeepGEMM can reuse key tiles. Each query
retains its own visible length, including when the group crosses a page boundary.
Decode layers share one DeepGEMM schedule per tile, including the final
partial tile. Prefill builds its schedule when scoring each tile.

For DCP decode, all ranks must support LLExchange multicast, PDL, TRT-LLM
CuTe DSL and the same GVR output layout. LLExchange currently admits groups
of 2, 4 or 8 ranks. The fused path uses single-tile MXFP4 scoring with BF16
scores, 64-token pages, top-k 2048 and complete query groups supported by
the scorer. Its GVR plan uses one 1024-thread CTA per row in the 32768-key
bucket. The group allocates the score mailbox only if every rank has an
eligible target or draft layer. Ordinary float exchange stays independent.
The mailbox fits the smallest GVR wave among ranks and keeps a fixed stride
across graph replays.

The query gather takes 16-byte-aligned row widths within the exchange's
capacity and uses up to 64 CTAs. When it can overlap scoring, the tile caches
a separate `sm_count - 2` CTA schedule for MQA. Without overlap, scoring
reuses the full schedule. Decode warmup compiles both MQA grids, the Triton
candidate gather with global lengths and the ordinary owned selector, even
when the warmup batch only takes one path.
Unsupported shapes, DeepGEMM, split tiles and explicit overrides of either
the candidate scorer or the owned selector use the ordinary exchange.

A prefill runs eagerly, so it can plan narrower pages instead:
`plan_dsa_index_candidates(columns=)` compacts each row into its first
`columns` owned pages with a bounded kernel that walks the table 1024 columns
at a time (one binary for every table and output width). The DeepGEMM
leaf's logits shrink to `columns * page_size` scores per row, so a logits
budget fits proportionally more rows per tile. `columns` must bound every
row's owned pages; the runtime derives it on the host from the page table
(`max_owned_index_pages`), identically on every rank. A row past it still
stays in bounds: it keeps its first `columns` pages, its length counts only
their tokens, and the plan's `overflow` reports the pages it left out.
`dsa_index_candidates_accepts_pages` tells whether the selected leaf scores
planned pages at all; a leaf that does not compacts the whole table on every
call, so its tiles must keep the table's width.

Length-aware selection masks only the valid prefix with a device-sized grid
(about eight programs per SM) whose programs stride over each row's length
1024 scores at a time; DeepSelect's returned values are reused. The
full-width fallback still initializes the entire logits tail, one 256-score
block per program. Every row offset in these kernels is 64-bit: strides fit
in int32, but past 2048 rows of a 1M-wide table their products do not. The
runtime also keeps one tile below 2^31 logits elements, because the
persistent top-k and the portable scorer offset rows in 32-bit arithmetic.
The mask preserves mandatory
global windows as `+inf`. Gathering bounds every selected offset before reading
positions or logits, then writes the exchange layout directly. FP32 uses
interleaved position/score pairs. With `--indexer-logits-dtype bfloat16`, each
row holds its int32 positions followed by BF16 scores (6 bytes per candidate
for even top-k). Gathering drops candidates scoring `-inf`. Attention-core selection and
cache ownership are unchanged.

Runtime DCP merges every rank's gathered candidates with
`dsa_merge_candidates`, and every rank must select the same ones from the same
records. Neither top-k a solution runs picks among tied scores reproducibly:
`triton_dsa_merge_candidates` takes a global `torch.topk`, which on ROCm keeps
different tied candidates on identical inputs, and on NVIDIA
`cuda_dsa_merge_candidates` (topk 512, 1024 or 2048) takes the CUDA
persistent-radix `persistent_topk`, whose atomics pick them in arrival order.
Both use only the k-th largest score and then keep every candidate above it
and the first tied ones, in candidate order, with one selection kernel that
processes entries in bounded blocks, so the block size does not restrict
`topk`. On gfx950, `gluon_dsa_merge_candidates_gfx950` makes the same
selection in one launch, radix-selecting the k-th score of a row held in
registers. For more information, see the
[AMD operations documentation](../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md).
It supports rows of at most 32768 candidates.

When a rank needs only its own share of that selection as local cache slots,
`dsa_select_owned_candidates` takes the ranks' gathered FP32 or BF16 score planes
(`[degree, rows, topk]`, which a declaring `dsa_index_candidates` leaf writes
straight into a collective's send buffer through `scores_out`) and its own
candidate positions. At top-2048, each rank contributes 4 KiB of BF16 scores
per query or 8 KiB of FP32 scores. Every rank finds the same k-th largest score
and tie quota from the same planes, keeps its own candidates above the score and its
share of the first tied ones (ranks in order, then candidate order), and
writes `local_page_table[request, position // page_size] * page_size +
position % page_size` in candidate order, padded with -1, with the count per
row. That is bit for bit the `dsa_merge_candidates` selection compacted to
the rank's slots, without exchanging positions. A score plane reads an invalid
candidate off its score, so `scores_out` holds -inf for every -1 offset.
gfx950 and SM100-SM107 register it for a topk of 512, 1024, or 2048, each as
one launch over the gathered planes. gfx950's leaf accepts a power-of-two rank
count, at most 16384 gathered scores per row, and rank chunks within 32-bit
offsets. `cute_dsl_dsa_select_owned_candidates` runs one 1024-thread CTA per
row: the row's scores stay in registers, three radix digits of 11, 11, and 10
bits over a shared-memory histogram find the k-th largest score, and two block
scans keep the rank's candidates in candidate order. It accepts two or more
power-of-two ranks and at most 32768 gathered scores per row.
`dsa_select_owned_candidates_supported` refuses other sizes and platforms; a
KVP decode whose sizes it refuses merges the candidates instead.

## Materialized Triton row top-k

`triton_topk_from_logits(logits, topk, seq_lens=..., enable_pdl=...)` selects
FP32 rows with descending scores and smaller column ids first on ties.
`seq_lens` is an int32 or int64 vector on the scores' device, clamped per row
to `[0, width]`; explicit `None` selects the full row. Scores and lengths may
be strided. Invalid scores inside the visible prefix still use `-inf` and
produce `-1` output padding. Entries beyond the prefix are never read and may
be uninitialized.

The sorting and radix implementations both bound input reads by these device
lengths. Radix histogram reduction excludes unwritten tiles and selects at
most `min(topk, seq_lens[row])` entries, including empty and short rows.
CUDA Graph replay may change the lengths without changing allocation or launch
capacity. QSA passes its complete compressed-block counts to both CUDA and
Triton selection, so its scorer writes only valid prefixes.

## Persistent CUDA row top-k

`persistent_topk` selects unsorted indices for `k` of 512, 1024, or 2048.
It reads only the visible prefix, applies causal lengths for grouped queries,
and pads short rows with `-1`. Equal scores may select any distinct tied indices.
Its ordered keys rank `-0.0` below `+0.0`; it does not promise lowest-index tie
selection or declare `batch_invariant`. The lowest-index tie contract in
`docs/design/numerics.md` applies to leaves selected with `batch_invariant=True`.
NaNs in the visible prefix are unsupported: value selection is unspecified,
but output indices and writes remain in bounds. The unread suffix may contain
NaNs. Empty or unmatched refinement histograms never reuse stale thresholds.

The register, streaming, and cluster implementations share a coarse FP16
histogram followed by exact FP32 selection. If the threshold bucket exceeds
the 2048-entry candidate buffer, additional FP32 radix passes narrow it before
collection. Refinement skips the leading bits fixed by the coarse bounds and
reuses the histogram storage, without increasing shared memory. It stops
when candidates fit or all remaining keys are identical. Truncation is safe only
in the latter case. Ordered integer bounds preserve nearest-even FP16 bucket
boundaries, including negative midpoints, signed zero, and infinities. Candidates
retain their integer keys through tie selection so subnormal scores remain
distinct under CUDA fast math. Cluster ranks reduce every refinement histogram
together before collecting candidates. Equal reduced histograms and counts keep
every rank's refinement rounds and cluster barriers in sync.

## GVR top-k

DeepGEMM and TRT-LLM CuTe DSL share `decode_topk_from_logits` for FP8 and MXFP4
paged logits. It marks any mandatory initial and local tokens, selects
within each query row's causal prefix, then maps the offsets through the
request's page table. Padded logits columns never extend that prefix.
The output slots require unit column stride and the counts are contiguous.

On SM 10.0, 10.3 and 10.7 both scorers use `gvr_decode_topk` for ordinary
decode, and the DeepGEMM prefill leaves select each logits tile with
`gvr_prefill_topk`. These run TensorRT-LLM's
self-sampling Guess-Verify-Refine top-k vendored under
`thirdparty/cute_dsl/gvr_topk` (VENDOR.md has the revision). Both read FP32 or
BF16 logits in place. Decode rows take the causal row lengths of the other
length-aware selectors and get unordered local offsets that
`local_topk_to_global_slots` maps to slots; prefill rows take their
`[row_start, row_end)` candidate range and get offsets relative to its start,
as `indexer_topk_prefill` gives. DeepGEMM and TRT-LLM share a per-device
buffer of zero row starts for compact KVP candidates. Smaller tiles use a
prefix of the buffer. Growth preserves addresses used by captured graphs.
The DeepGEMM KVP candidate leaves
(`deep_gemm_dsa_index_candidates` and its mxfp4 twin) select each row's owned
`[0, length)` range with `gvr_prefill_topk` too, in decode and prefill: their
widths change with every prefill forward, and the prefill plans cover any width
as described in the following list. KPool dense decode selects pools with
`gvr_decode_topk` as well.
Ordinary selection may choose any keys tied at the cutoff. Elsewhere the
leaves keep `persistent_topk` (decode, KVP candidates), DeepSelect (KVP
candidates on Hopper) and `indexer_topk_prefill` (prefill). The FP8 fused
prefill scorer, which never materializes logits, is unchanged.

For FP32 logits on these architectures, batch-invariant and sorted decode
use GVR with `deterministic=True` and `sorting="ascending"`. The first flag
breaks ties toward lower logical positions. GVR maps both FP32 zeros to the
same radix key as it reads each score, leaving the logits unchanged.
Sorting fixes the order across batch sizes and kernel routes before the
page lookup. Deterministic GVR
disables PDL for selection only, including warmup and the prefill plans used
by eager decode. The scorer, slot mapping and ordinary GVR calls keep the
process PDL setting. Deterministic BF16 decode and deterministic decode on
Hopper use FlashInfer. DeepGEMM prefill also retains FlashInfer for
batch-invariant selection.

Ordinary decode, prefill, KVP candidate selection and the decode fallback use the
process PDL setting. With PDL enabled, each GVR CTA waits before reading scores
or row bounds and signals the next grid, including on empty and short rows.
KVP slot translation, MXFP4 index packing, candidate gathering and top-m
score selection signal dependents after their final stores.
Warmup caches plans for the selected setting, which CUDA graphs retain on replay.

GVR samples each row to place a threshold bracket, counts the whole row into
256 bins in one pass and refines only the bin that crosses rank K, so most rows
take one or two reads. A launch plan compiles in about a second. Which plans
are ready for serving depends on the leaves reached during startup:

- A decode plan is fixed by the row count, the row stride, K and the envelope
  (`max_seq_len`, the block-table capacity, which stays fixed while the server
  runs). A warmup decode forward at the largest batch first runs every smaller
  multiple of `q_len_per_req` rows. CUDA graph capture also runs eager decode
  for each capture size. A serving batch without a decode plan uses the
  prefill plans described in the next bullet; an eager decode that compiles a
  plan also warms them.
  When startup runs only prefill (aggregated, `--disable-cuda-graph`, no
  drafter), KPool prefill warms its FP32 fallback for the configured pool count.
  DSA warms the fallback only if startup reaches GVR: a short prefill that
  selects all candidates without scoring bypasses it. In that case the first
  eager serving call that needs an unwarmed prefill plan can compile it.
- A prefill plan is fixed by the row count's tier (up to one wave of CTAs,
  148 on B200, up to two waves, more), K and a power-of-two bucket of the
  longest row; the bucket stops at 32K. BF16 rows strided past 64K take a
  32-bit staging plan. The first prefill top-k under warmup compiles all of
  them, whatever the context length.

Rows of a multi-CTA plan publish partial counts in a 20 MB per-device workspace
and restore its zeros afterwards. The workspace is allocated once, zero-filled,
inside the zeroed state region of `tokenspeed_kernel.workspace` (the runtime
registers its memory saver's `workspace` region there, which keeps the contents
across a release), and stored as GVR's own per-device default so that its
warmup launches share it.

## Index-K plane formats

`dsa_prefill_topk` and `dsa_decode_topk` read the storage of the index-key
plane off its dtype and pass it to selection as the `index_k_format` and
`index_k_layout` traits; a top-k leaf declares the planes it scores and
selection never hands it another one. One layout per dtype, and the facades
never convert a plane:

| Dtype | `index_k_format` | `index_k_layout` | Row |
| --- | --- | --- | --- |
| `uint8` | `fp8_scaled` | `packed` | `[slots, head_dim + 4 * head_dim / 128]`: FP8 E4M3 keys followed by one four-byte scale word per 128 elements |
| `uint8` | `fp8_scaled` | `page_planar` | any other uint8 shape: per-page planes of keys and scales, the outer page stride possibly padded |
| `bfloat16` | `bf16` | `packed` | `[slots, head_dim]`: the keys as the indexer produced them, no scale plane |
| `uint8`, named by the caller | `mxfp4` | `packed` or `page_planar` | `[slots, head_dim / 2 + head_dim / 32]` (DSV4.1's 68-byte index rows): each page stores the E2M1 code bytes of all its slots first, then one word of four UE8M0 scales per slot |

An index-K plane can be a view into a shared cache arena. Both its key view
and its scale view must preserve the plane's storage offset. The packed FP8
row described earlier is the plane's tensor shape; in memory each page stores
the key bytes of all its slots first, then their FP32 scales.

TRT-LLM CuTe DSL, DeepGEMM, Triton and Gluon score `fp8_scaled` planes.
The four-byte scale word is the fp32 scale on sm90 and, on Blackwell, that
scale rounded up to a power of two as four equal UE8M0 bytes
(`kvcache/index_k_scale.py`): DeepGEMM 2.8.2's sm100 MQA logits read it as
the MX scales of the row's four 32-element groups, and every Blackwell
writer and reader of the plane uses that encoding. A
leaf scoring the checkpoint's bf16 keys registers `index_k_format={"bf16"}`
and `index_k_layout={"packed"}`, so a bf16 plane selects it and nothing else.
A leaf that must reproduce an RL trainer's selection order also declares the
`batch_invariant` and `forced_initial_local` features; the following gfx950
leaves do not. A plane of any other dtype is a `TypeError`.

On gfx950, `gluon_dsa_decode_topk_bf16_gfx950` and
`gluon_dsa_prefill_topk_bf16_gfx950` score a bf16 plane with BF16 queries
(32 or 64 heads, `head_dim` 128, page size 64, top-k 512/1024/2048). They
declare only the `bf16`/`packed` traits: no `batch_invariant` (their radix
selection does not promise lowest-index ties), no `forced_initial_local`, and
no `index_k_workspace_rows`. They serve the plane path with
`batch_invariant=False`. Batch-invariant plans and workspace-row prefill do
not select them.

On sm100, `deep_gemm_dsa_decode_topk_mxfp4`,
`deep_gemm_dsa_prefill_topk_mxfp4` and `deep_gemm_dsa_index_candidates_mxfp4`
score a packed `mxfp4` plane with mxfp4 queries (`MXFP4_INDEX_QUERY_FORMAT`, as
`dsa_quantize_index_query_mxfp4` packs them): DeepGEMM's sm100 MQA logits
apply the query and key scales inside the MMA, so only `softmax_scale` is
folded into the weights. They take 32 or 64 heads, `head_dim` 128 and page
size 64 (the top-k leaves top-k 512/1024/2048), and share the FP8 leaves'
scoring launch and selection, features included; the candidates leaf serves
KVP decode and prefill. The prefill leaf gathers its workspace rows from the
plane and takes no rows (`index_k_workspace_rows`), so query-context-parallel
prefill refuses an mxfp4 plane at construction.

On Blackwell, `dsa_index_pack` uses CuTe DSL for 16-byte aligned BF16
query rows with contiguous channels. One launch writes the normalized
index keys and packs eight query heads per CTA into separate code and
scale buffers. Triton handles other layouts and the combined MLA prologue.

Standalone `dsa_quantize_index_query_mxfp4` packs just the scored rows and
optionally folds the softmax scale into BF16 or FP32 head weights. On
Blackwell one CuTe DSL warp packs 16 heads. Each lane computes the scales
of two 32-channel groups. The 32-byte loads require aligned BF16 rows with
contiguous channels. Triton serves other layouts and platforms.

`--indexer-logits-dtype bfloat16` selects BF16 head-weight reduction and
logits for the Blackwell DeepGEMM FP8 and MXFP4 indexers and for TRT-LLM
CuTe DSL decode. The default is `float32`. Top-k reads BF16 directly,
and tiling counts two bytes per logit. KVP exchanges selected scores in
the logits dtype when the collective supports it.
Scorers declare supported precisions through the `logits_dtype` trait and
receive that dtype explicitly. For batch-invariant or sorted replicated decode,
`deterministic_logits_dtype` further restricts that precision to what the
selector supports. This keeps ordinary BF16 decode available when only
FP32 has a deterministic selector. The DSA entry points check the scorer's
`logits_dtype` even for forced kernel overrides.

`dsa_prefill_topk` also takes the index keys as rows already in
workspace-row order instead of a plane (the query-context-parallel history
gather over page-sharded caches assembles them): `index_k_fp8` +
`index_k_scale` are the rows of an `fp8_scaled` plane (`[workspace_rows,
head_dim]` uint8 or float8_e4m3fn, `[workspace_rows, head_dim / 128]` fp32),
`index_k_bf16` the rows of a `bf16` one (`[workspace_rows, head_dim]` bf16),
each one row per entry of `kv_workspace_slots` and selecting with that
`index_k_format` and `index_k_layout="packed"`, never together and never with
`index_k_cache`; a call with neither a plane nor rows is a `ValueError`.
Rows additionally require the `index_k_workspace_rows` feature
(`dsa.INDEX_K_WORKSPACE_ROWS_FEATURE`): a leaf declares it exactly when its
launcher takes the row keywords for its format (DeepGEMM does, for the FP8
pair; a bf16 leaf declares it and takes the `index_k_bf16` keyword), the
facade hands the keywords to declaring leaves only, and a leaf that only
reads planes -- the portable Triton leaf, the Gluon wrappers -- is never
selected for rows, not by ranking and not by a kernel override (an override
skips traits but not required features). The failure is a
`NoKernelFoundError` at selection; a host whose sharded prefill hands
rows probes that selection at construction with
`dsa.select_dsa_prefill_topk_for_rows(index_k_format=, ...)`, which makes a
platform without a declaring leaf a startup error.

On the SM100 family the DeepGEMM `dsa_prefill_topk` leaf hands a chunk to the
fused scoring + top-k kernel (`thirdparty/cuda/fused_mqa_topk.py`, vendored
from vLLM, JIT-built against the installed DeepGEMM headers by the first
chunk), which selects each row's top-k without materializing the
`[rows, keys]` scores. It takes the chunks it is built for and measured
faster on: FP8 queries of 32 heads by 128, top-k 512, 1024 or 2048, at most
2^20 gathered keys, a longest row of at least 32K keys (64K for top-2048), and
a last wave of 8-row blocks on at least half the SMs unless the separate path
needs several scoring launches. It ranks every candidate by score (no forced
initial or local tokens) and breaks ties at the k-th score in launch order, so
`batch_invariant` selections and forced selections stay on the separate
scoring and top-k. The gated scan is exact up to ties in the 24-bit
ranking code. Distinct FP32 scores can share the cutoff code. A tie alone
does not trigger the FP32 rescan used for invalid counts or scratch overflow.

DeepGEMM planning takes context lengths shaped `[requests, query_rows]`.
On SM100 it flattens these lengths for the vendor API but repeats each
request ID across its query rows in both planning and scoring, allowing KV
reuse across a speculative window. Top-k still applies each row's causal bound.

The SM100 paged scorer reads the page table only at each request’s first
query. For verify width `k`, the runtime aligns the row stride to a multiple
of `k` and reserves one extra row. A read-only view with stride `row_stride / k`
then maps query `r * k` to request `r` without copying the table. Intermediate
rows overlap and cannot be used independently. Slot mapping uses the original
table. Other schedulers and incompatible layouts use repeated rows.

A `dsa_decode_topk` leaf bounds every query row itself: row `j` of a request
scored with `q_len_per_req` rows (spec verify, a multi-depth draft's k-row
window) selects over the first `seq_lens[req] - (q_len_per_req - 1) + j`
positions, derived from `seq_lens`. The `seq_lens_2d` rows the facade hands
every leaf (`[tokens, 1]`, each carrying the request's full length) are the
scoring extent the `plan` was built from, not per-row bounds; a leaf that read
them as bounds would let a verify or draft row select its window's later
rows, and a sparse core that trusts the selection for causality (`kv_seq_lens`
is optional on `dsa_decode`) would attend them.

`candidate_lens_cpu` (the CPU mirror of each prefill token's candidate count)
goes to every selected leaf registered with the `candidate_lens_cpu` feature
(`dsa.CANDIDATE_LENS_CPU_FEATURE`) and to no other: a leaf that can size its
launches from it declares the feature alongside the keyword, and the facade
reads the registration rather than probing call signatures, so a
`*args, **kwargs` wrapper never receives a keyword its launcher cannot take.

`row_starts_cpu` optionally supplies an int32 or int64 CPU mirror of each query's
inclusive workspace-row start, shape `[tokens]`. A strided mirror is valid.
Together with `candidate_lens_cpu`, it lets a leaf plan groups of queries
sharing a history without reading metadata back from the device. The caller
must provide the current invocation's values in the same workspace coordinates
as `row_starts`, including any slice or group rebase. The facade checks shape,
device, and dtype; it does not compare values against device metadata.
A stale mirror violates the contract and can produce incorrect selection.

`None` supplies no mirror and preserves selection behavior. A supplied mirror
requires `ROW_STARTS_CPU_FEATURE` (`"row_starts_cpu"`) and reaches the selected
leaf unchanged. Ordinary selection, explicit overrides, and saved plans reject
leaves without the feature instead of dropping the argument. A declaring leaf
must accept the keyword and support its omission. No in-tree production leaf
declares this feature; it is an extension contract for registered
providers, not a standalone scoring optimization.

## Slot order of the sparse cores

`dsa_decode` and `dsa_prefill` take a required `slot_order` in
`SLOT_ORDERS = ("selection", "sorted")`, passed to selection as the
`slot_order` trait: `selection` reduces a token's selected slots in the order
the top-k leaf emitted them and is what every core does by default (a core
need not declare the trait); `sorted` reduces them in ascending logical position order,
so the reduction is batch-invariant whenever the selected set is, and is
served only by cores declaring `slot_order={"sorted", ...}`, which receive
the choice as the `slot_order` keyword. Asking a silent core for `sorted`
is a `ValueError`, not a silent fallback. gfx950's Gluon cores declare both
orders since they reduce the slots as they arrive; they split a token's keys
by batch size, so `sorted` fixes their order without making them
batch-invariant. With ascending positions, a request's verify rows gather the
keys they share at about the same time, which the 64-key-tile decode core
turns into L2 hits.

`selection` preserves the selector's output order for both FP8 and MXFP4.
Deterministic GVR emits ascending positions. FlashInfer keeps its own order
unless the caller requests `sorted`, which sorts logical positions before
mapping them to KV slots.

The gfx950 standard-cache leaves (`gluon_dsa_decode_topk_standard_gfx950`,
`gluon_dsa_prefill_topk_standard_gfx950`) declare `{"selection", "sorted"}`
and order a row's selection by position in one extra launch. Which of the keys
tied at the cutoff the decode leaf keeps with `selection` depends on the
batch's shape. For more information, see the
[AMD operations documentation](../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md).

A model whose reference breaks ties as FlashInfer's deterministic top-k does
passes `required_features={FLASHINFER_TIE_ORDER_FEATURE}` in
`DSADecodeTopKConfig` and `dsa_prefill_topk`. On gfx950 this selects
`gluon_dsa_decode_topk_flashinfer_gfx950` and
`gluon_dsa_prefill_topk_flashinfer_gfx950`. A request that no leaf with the
feature serves is a `NoKernelFoundError`. Without the feature, these leaves
have the lowest priority, so the other leaves keep serving every caller.

The decode selection over sharded KV (`dsa_index_candidates`,
`dsa_select_owned_candidates`) has no such feature. It returns an exact top-k of
the same scores. Keys tied at the cutoff follow the rank order and then the
candidate order, so only these keys can differ from the FlashInfer order.

## Hopper BF16 paged scoring

`dsa_paged_score` takes consecutive `q_len_per_req` query rows per request and
one page-table row per request. `context_lens` gives each query's visible token
count. The output columns follow logical token order. The TMA inputs
require 16-byte aligned Q and K addresses, non-overlapping outer strides
that are multiples of 16 bytes, and unit stride in the head dimension.
The context lengths use unit stride.

On SM90 a group packs 1, 2, 4 or 8 consecutive queries from one request.
The group size divides the request width and shrinks for small batches. If
the query and head axes cannot be flattened as a view, the CTA scores one
query. Each query retains its own weights, visible length and output row.

One producer loads 64-token K tiles shared by up to four compute warpgroups.
Each warpgroup scores at most 64 query heads. With 32 heads, groups of four
or eight queries use two or four warpgroups respectively, four K stages and
a four-tile unroll. Other grouped shapes use three K stages. Single queries
alternate between two accumulators with four K stages.

Grouped queries use one accumulator per warpgroup. Each lane reduces its
fragment to two FP32 partial sums per query and reuses the accumulator to
issue the next WGMMA. In each four-lane group, lanes 0 and 1 store different
token scores. After the first shuffle, even and odd lanes keep only the
partial needed by their respective writer. The final shuffle pairs lanes
0/2 and 1/3, preserving the addition order. All queries in a warpgroup
finish their shuffles before the masked stores.

The launch targets one CTA per SM for four compute warpgroups and two for
smaller schedules, increasing the target when rounding would leave more
than 10% of the target CTAs unused. A single group uses at most one CTA per
SM. On a rectangular grid, groups of four or eight queries with different
visible K tile counts each receive one CTA and share the remaining CTAs in
proportion to their tile counts. Equal tile counts retain the grid assignment.

For 32 heads and groups of four or eight queries, the launcher can distribute
the visible K tiles across the full CTA target. It does this when the initial
grid leaves at least 3% of the target unused, has fewer than 32 partitions per
group and allows at least 128 K tiles per partition at the output width.

Each warp computes a prefix sum of group tile counts inside the score kernel.
A small setup cost per group spreads short groups across CTAs. Each CTA owns
one contiguous interval. At a group boundary it drains the pipeline, reloads
Q and weights and uses the new group's request page table. Uniform and mixed
batches follow the same rule. The launch depends only on shapes and device
geometry, so graph replay picks up changed lengths without a host read.

The original grid assignment covers masked columns beyond the last scored
tile, including empty rows. When distributing tiles across groups, aligned
even-width rows use paired FP32 stores for this padding.
K TMA loads use `L2::evict_first` and FP32 writes use `L2::evict_last`.

The optional `enable_pdl` keyword overrides the process default for this
call. When enabled, all CTAs signal dependent launches at entry. The caller
must arrange a matching wait in any dependent consumer before reading scores.
Changing the setting on an existing CUDA Graph requires recapture.

## FP8 decode queries and selection

For each forward or draft step, `dsa_plan` selects a scorer for the current
width or uses the scorer pinned at initialization. Kimi-K3.1 can fold E4M3 query
scales into the head weights during the index-key write when the selected
scorer accepts that format. Both query formats use the same schedule.

On SM100, SM103 and SM107, ordinary FP8 decode uses TRT-LLM paged MQA logits,
GVR top-k and a separate slot mapping launch. GVR can pick any of the keys
tied at the cutoff. Sorted slots and batch-invariant FP8 decode use the
deterministic selection described above. Both modes respect the causal
window. The FP8 and MXFP4 scorers pair the FP32 accumulators in DeepGEMM
order so rounding at the cutoff does not change the selected keys.
The FP8 scorer maps NaN and positive infinity to negative infinity in FP32
before mandatory windows are marked. If the table capacity fits the top-k,
the leaf maps the entire visible window directly.

For eligible Kimi-K3.1 decode rounds,
`index_k_layernorm_fp8_scatter_and_quantize_query` (`_triton/topk.py`)
quantizes queries and writes index keys using the row functions of
`index_k_layernorm_fp8_scatter` (one warp, so the key's LayerNorm sums in the
same order) and of `quantize_index_query_weights`, so the plane's bytes and
the query and weights are bit-identical to the two separate launches. A
mixed batch quantizes just its decode window after the separate write.
The prefill rows follow the prefill path. Eligible K3 decode-chain rounds
use the [fused decode front](#fused-decode-front).

A GLM-DSA indexer layer (`GlmDsaIndexer.forward_unrotated`) leaves its key
LayerNorm and its key and query RoPE to the write:
`index_k_layernorm_rope_fp8_scatter` (`kvcache/triton.py`) runs, per row,
`index_k_layernorm_fp8_scatter`'s LayerNorm (one warp), then `apply_rope`'s
rotation of the leading `rotary_dim` lanes of the key (rounded to the key
dtype) and of every query head, then the same quantization and scatter. One
launch replaces the LayerNorm, the dtype casts, the RoPE launch and the
quantize and scatter launches, in decode and prefill rounds alike. A token's
key runs in one program and its query heads in others beside it (blocks of
four heads), so the query adds no latency to the key's chain.

Where the platform registers both paged top-k scorers for E4M3 queries (AMD),
GLM-DSA hands them FP8 index queries (`index_query_fp8`), as DeepSeek-V3.2's
indexer quantizes its query: one FP32 scale `max(amax, 1e-10) / 448` per
(token, head), codes `RNE(x / scale)`. A decode round quantizes them in the
same launch, `index_k_layernorm_rope_fp8_scatter_and_quantize_query`, from the
rotated BF16 values (bit-identical to `quantize_fp8`'s token-group-128
division path); prefill and mixed rounds quantize the rotated query with
`quantize_fp8`. On NVIDIA the BF16 query goes to the top-k leaf, which
quantizes it itself.

## KVP decode candidates

For both merge modes, `DSAIndexCandidatePages.for_decode` compacts the local
page table directly. Compaction needs only the table, request rows, visible
lengths and page geometry. It works without DeepGEMM.

For decode, `build_dcp_index_metadata` fixes the tile size using the logits
budget and the 32-bit offset limit. It keeps verify windows intact whenever
one fits, then calls `plan_dsa_decode_index_candidates` once per tile,
including a partial last tile. Each call selects a scorer and
builds its schedule if needed. A split batch skips the full-batch schedule.

Each `DSAIndexCandidatePlan` holds its tile's view of the compact pages,
the selected scorer and its schedule. Layers pass `plan=` to
`dsa_index_candidates`, which reads the pages and query group size from
that plan. All tiles share the original page storage. Forced windows reuse
the tile's pages with the general scorer.

Changing the decode budget requires rebuilding the metadata. The owned
merge scores every prepared decode tile into one score buffer, then runs one
gather and one selection. The full merge can exchange several complete tiles
together.

The kernel mode distinguishes a KVP candidate plan from a replicated
decode plan even when their shapes match. Each forward builds fresh
metadata. CUDA graph capture includes both page compaction and scheduling
so replay picks up changes to the lengths and table.

Each rank produces logical positions and BF16 or FP32 scores, padding
invalid candidates with `-1` and `-inf`. The owned merge supplies a score
buffer and keeps positions local. The full merge exchanges both positions
and scores. Tiles cutting a verify window score individual rows. Prefill,
mandatory windows and unsupported decode shapes use the general scorer.
A forced solution or kernel must match the requested operation.

On SM100, SM103 and SM107 the `trtllm_cutedsl` solution shares the paged
decode scorer for FP8 and MXFP4. Each group of consecutive queries scores
the compact pages visible to its last row. The GVR prefill selector reads
each row's actual local length. Consecutive global tokens can belong to
other ranks, so the local length can stay constant across a verify window.
The prepared page view supplies the query group size. Both decode paths
use one schedule tensor with a single entry per CTA boundary. An eight-row
window still uses one atom even when it needs two MMA passes.

Only a row that fits the top-k **globally** can give all its candidates
zero scores. A short local prefix of a long global row still needs its
scores for the cross-rank comparison. GVR can choose any tied candidate
at the threshold. The merge breaks ties in candidate order so all ranks
agree on the same input records.

Decode and prefill pass the result of `build_dcp_index_metadata` to
`select_dsa_topk`. Prefill shares compact pages across layers only when the
owned width is known and fits the memory cap. Otherwise it compacts each
tile on demand. Set `TOKENSPEED_KERNEL_VERBOSE=1` to inspect kernel selection.

### Measuring the indexer

Use `attention.dsa_decode_topk` for replicated decode and
`attention.dsa_decode_index_candidates` for one rank of KVP decode. The
latter prepares the actual scorer and schedule outside the timed invocation.
`attention.dsa_index_candidates` measures the general candidate operation.
The generator uses raw BF16 queries for FP8, and quantized queries with
unfolded head weights for MXFP4. Its timing includes the remaining score
input preparation and excludes inter-rank communication.

The standard indexer benchmarks use FP32 logits and selection order with
batch invariance disabled.

### K3 FP8 candidate implementation

On SM100–SM103 the `cute_dsl` leaf uses `compile_candidates` from
`thirdparty/cute_dsl/k3_decode/dsa/indexer.py` after query quantization.
The scorer keeps a prefix sum for up to 4096 requests in shared memory.

- The scorer scores every request whose last row sees more than `topk` keys
  over every rank (`row_lengths`), as a rank's share of the merged top-k is
  unknown before the merge, over the request's compact pages: its last row's,
  of which every earlier row sees a prefix. Each row stops at its own local
  length, as rows of one verify window can end on different ranks' pages.
  Logits are bit-identical to `deep_gemm_dsa_index_candidates`' (the same FP8
  MMA and FP32 head sum).
- The select keeps each row's exact top-k (ties at the threshold to the lowest
  keys) and writes each key's logical position through the request's logical
  page columns and its logit, recovered from its order key. A row of at most
  `topk` keys takes all of them with their logits. A row whose `row_lengths`
  fit `topk` takes all its keys in key order, scored 0, without logits: the
  merged selection keeps every one of them anyway.
- Rows, requests, columns and strides are runtime values: one compile per
  `query_group_size`. At most 4096 requests per call; `topk` 1024-4096 in
  steps of 1024.

On GB300, a KVP8 rank's decode candidates of eight rows over 1.5K-token
contexts take 8.2 us against 32.9 us for the DeepGEMM leaf (quantization,
paged logits, scrub, selection and gather), 11.5 against 19.4 us for 128 rows
over 16K tokens, and 27.8 against 31.8 us for 128 rows over 64K tokens.

## Fused decode front

On SM100-SM107 a Kimi-K3.1 TP8 decode round of the K3 decode chain runs, after
its packed input projection, one cluster launch
(`thirdparty/cute_dsl/k3_decode/dsa/front.py`) in place of three:
`rmsnorm_fused_parallel` (q_a into `q_norm`, kv_a in place), the stacked
[q_b; wq_b] GEMM over `q_norm`, and the fused index-K write with query
quantization (`index_k_layernorm_fp8_scatter_and_quantize_query` for
`fp8_scaled`, or `index_k_layernorm_scatter_and_pack_query` for `mxfp4`). It is
the `dsa_decode_front` operator (`solution="cute_dsl"`; traits q_lora_rank 1536,
kv_lora_rank 512, 2304 q_b rows, 32 index heads of 128, 64-slot packed
`fp8_scaled` or `mxfp4` planes) and serves 1-64 rows (`decode_front_rows_supported`).
Kimi-K3.1 takes it up to 32 rows: on GB300 it saves about 2 us per DSA layer
at 8-32 rows, while at 64 rows the stacked GEMM path is faster.

- Grid (4, 32), clusters of 4, one CTA per SM. Cluster `h` owns index head `h`
  (128 wq_b rows) and q_b rows `[72 h, 72 h + 72)`; CTA `p` holds K columns
  `[384 p, 384 p + 384)` of those 200 rows. It issues its 150 KB of weights in
  six 64-column blocks (cp.async, L2 evict_first) before the PDL wait, so the
  weight stream starts under the input projection's tail, and the MMAs of a
  block start as it lands.
- After the wait, eight warps load the rows' q_a quarter. Each CTA sends its
  peers (DSMEM bulk copies) one whole warp sum and 16 thread chains of the
  RMSNorm per row, from which every CTA rebuilds `rmsnorm_fused_parallel`'s
  exact reduction tree (an FMA chain per 8 columns, a butterfly per 256, the six
  warp sums as `((w0 + w4) + w2) + ((w1 + w5) + w3)`, `-use_fast_math`
  arithmetic), normalizes its quarter in place and runs BF16 `mma.sync` with FP32
  accumulators. The FP32 partials overwrite the weight buffer; after a cluster
  barrier the owner of a row adds the four K quarters in rank order, rounds to
  BF16, writes the projection and quantizes the head (`quantize_index_query_weights`
  for `fp8_scaled`, or per-32 E2M1 + UE8M0 matching `dsa_quantize_index_query_mxfp4`
  plus `head_weights * softmax_scale` for `mxfp4`). Both formats store the
  folded weights in `weights_dtype`.
- A ninth warp writes token `4 h + p`'s index key with the Triton write's
  instruction sequence (132 B/slot for `fp8_scaled`, 68 B/slot for `mxfp4`) and
  normalizes its kv_a row in place.

Numerics: `q_norm`, the normalized latent, the plane bytes and the quantized
query (of the front's own BF16 projection) are bit-identical to the separate
launches. Only the projection's K summation order differs from a GEMM
library's, so a projected value may differ from the unfused GEMM's by one BF16
step, and its FP8 query and scale follow it. Rows are a runtime value: one
compile per 16-row tile and slot / LayerNorm dtype.

Kimi-K3.1 selects the front at construction with a writer-compatible FP8 scorer
(`index_k_write_quantizes_query`) or MXFP4 index queries (`index_query_mxfp4`)
and takes it for decode rounds of the decode chain without a breakable capture;
the front runs inside the layer's eager break, and `forward_dsa_core` takes its
outputs as `written_index_query`. Under
a KVP placement the round's slots are virtual: `slot_owner` hands the front
`virtual_slots_to_local`'s geometry, and the front writes only this rank's
index keys, at their local slots. Prefill and mixed rounds, the non-chain
forward and bitwise numerics keep the separate launches.

## Row top-k selection in CuTe DSL

`deepselect_topk(scores, ends, topk, capacity=..., cluster_size=...)` selects
the `topk` largest entries of every FP32 row and returns their unsorted
column indices and values. It is an in-tree CuTe DSL rendition of the
DeepSeek DeepSelect algorithm for Hopper, where the upstream package ships no
cubin; the V4.1 indexer uses it on sm90 for both row selection and
block-maxima selection.

Contract:

- `scores` is CUDA FP32 `[rows, width]` with unit column stride, a row
  stride that is a multiple of 4 elements, and a 16-byte aligned base;
  `ends` is int32 `[rows]` and bounds each row (clamped to `[0, width]`).
- `capacity` is the compiled survivor capacity (512, 1024, or 2048) and
  bounds `topk`; `capacity_for` gives the smallest one that serves a `topk`.
- A row with `ends[r] <= topk` yields `0 .. ends[r]-1` then `-1` slots
  scoring `-inf`. Otherwise every slot is a distinct index below `ends[r]`.
  Ties at the k-th value break arbitrarily but deterministically, so `-inf`
  masking may be selected when fewer than `topk` finite entries exist;
  consumers filter by value. NaN entries are never selected and leave `-1`.
- `cluster_size` in `{1, 2, 4, 8}` splits a row across a thread-block
  cluster (non-leader CTAs ship their survivors to the leader over
  distributed shared memory). `choose_cluster_size` picks it: rows of at
  least 32K entries, and only while every cluster stays resident (about 60%
  of the SMs for 4- and 8-CTA clusters, 80% for pairs). Every configuration
  a call may pick must be compiled with `warmup` before CUDA-graph capture.

Algorithm per CTA: an 8-bit radix select over order-preserving keys selects
the first 8192 entries (the row's in-order tail of up to 4096 entries plus
the first pseudo-randomly ordered 512-entry segments) exactly and sets the
running threshold; the remaining segments stream through a three-stage
`cp.async.bulk` ring, and the CTA appends only entries above the threshold
as `(index, value)` pairs; once 4032 candidates accumulate, and once more at
the end, a radix select over survivors plus candidates re-selects `k` pairs
and raises the threshold. Per-pass histograms send non-matching keys to a
sink slot so the passes stay branch-free; one warp locates the pivot bucket
while the others wait, since the search is a latency chain.

An initial window with fewer than `k` real entries keeps a negative-infinite
threshold until reconstruction. Its local minimum is not a valid k-th value:
lower scores from later segments may still be needed to fill the result.
Regression tests also exercise a compact single-CTA geometry to cover this
invariant when changing the tail and round sizes.

The portable Triton attention implementations support `return_lse=True` for
both dense and packed latent caches. They return `(output, lse)`, with FP32
natural-log LSE shaped `[tokens, heads]`; all-invalid rows produce zero output
and negative-infinite LSE. This permits exact softmax-weighted merging of
context-partitioned sparse attention. Supplying `out` preserves the supplied
output buffer even when returning LSE. Omitting `topk_lens` uses the full padded
slot width, with negative slots still excluded.

DeepGEMM index scoring registers for 16, 32, or 64 index heads. The
16-head case pads queries and weights to its native 32-head ABI with zeros;
caller-provided scoring scales and forced initial/local candidate policies
remain unchanged. Kernel traits exclude other head counts.

DeepGEMM's FP8 logits kernels take no query scale, so
`quantize_index_query_weights` quantizes each (token, head) query to E4M3
with the 1x128 token-group quantizer's arithmetic and folds that scale and
`softmax_scale` into the head weights in one launch, bit-exact with NVIDIA's
`quantize_fp8` followed by `combine_topk_weights`. DeepGEMM scores pass directly
to top-k: ordinary prefill and decode selectors use each row's candidate
length, including the causal window of each verify row. FlashInfer selection
masks the unused columns before its full-row top-k.

FlashMLA sparse prefill (regular BF16 KV) and sparse decode (packed FP8 KV)
also support `return_lse=True`. Both return natural-log LSE `[tokens, heads]`
and normalize empty rows to zero output / negative-infinite LSE for the shared
DCP reduction. `topk_lens` masks excluded columns before dispatch, and supplied
output buffers retain their identity. Decode transposes the vendor's
`[batch, heads, query]` LSE to token-major order. With `return_lse=False`, both
paths still zero empty output rows but skip LSE layout conversion and masking.
This does not reinterpret regular BF16 KV as packed FP8 or change its Triton
decode selection.

## Runtime backend selection

The runtime selects DSA with `--attention-backend dsa`, or automatically from
the DSA architecture. The same name resolves to `AscendDSABackend` on Ascend
and `DSABackend` on GPU platforms. The Ascend implementation owns its device
metadata and operator adaptation; model projections and indexer selection
parameters remain model-owned. Its constraints are BF16 KV and index
keys, 128-token kernel pages, target verification of at most eight tokens,
and no draft-model attention. Target verification can still consume draft
candidates. The Ascend backend checks these constraints.

## Sharded Index-K candidates

`dsa_index_candidates` scores a bounded query tile against rank-local Index-K
for prefill and decode. Inputs are a position-preserving page table (`-1` for
absent pages), request IDs, and global causal lengths. Outputs are global logical
offsets and scores in the logits dtype. Invalid candidates use `-1`/`-inf`, and forced
initial/local candidates use `+inf`. Cross-rank merging belongs to runtime DCP.
Runtime setup validates a positive power-of-two candidate count when the KVP
group has multiple ranks, using the cache-parallel topology (`kvp_group` and
`kvp_size`). Single-rank selection keeps its top-k choices.

DeepGEMM compacts owned, causally visible pages and maps results back to global
offsets, masking padding and handling partial tails and empty shards. Query
quantization and head padding match the unsharded path; portable Triton provides
the same interface. On gfx950, BF16 queries with 32 or 64 heads of width 128 and
an `fp8_scaled` index take `gluon_dsa_index_candidates_bf16_gfx950`, for every
model. It scores the compact owned pages with the arithmetic of the unsharded
`gluon_dsa_decode_topk_standard_gfx950`, so each decode score has the same bits
as without KV parallelism. Prefill rows apply the softmax scale before the key
scale, and the unsharded prefill scorer applies it after. Their last bits can
differ unless the softmax scale is a power of two, as in GLM-5.4. On AMD these
are the draft layer's rows by default, because the target's prefill scores
gathered histories. The portable leaf rounds differently. The order of a row's
keys and the choice among tied keys are fixed: keys ascend by position. So a sum
over them does not depend on the order in which they arrive. It still depends on
which ranks hold the pages. The leaf selects with the row-bounded gfx950 top-k
and one launch that orders the rows, so its cost follows the owned keys of a row
and not the width of the page table.

Query tiling bounds scratch memory, and fixed-shape GPU
metadata supports CUDA graph replay without host reads. The runtime bounds
the candidate exchange by the same budget. Consecutive tiles share one
all-gather and merge while the gathered records and merge scores,
budgeted at `degree * topk * 12` bytes per row, fit it, so a long
prefill chunk never exchanges every row at once. Without a budget (DCP
decode by default) every row joins one exchange.

A KVP prefill of at least 1024 rows
merges each row on one rank instead of on every rank. An exchange's rows are
padded with invalid candidates to equal slices, one per rank; an all-to-all
sends each slice's candidates to its owner, which runs the same merge on
them, and two all-gathers return every row's positions and counts. A row's
merge input is unchanged, so its selection is too, up to the order of equal
scores. This exchange budgets `topk * 24` bytes per row whatever the degree.
DCP decode keeps the all-gather. Owned-width tiles described earlier are held to
the rows one exchange of the same kind fits, so with both the row-owner merge
and owned-width tiles a 16K chunk
after 200K cached tokens at KVP 8 and a 512 MiB budget scores 4 tiles in 2
exchanges, against 27 tiles in 7 exchanges at the table's width.

Generic candidate calls over the same table can share one compaction.
`plan_dsa_index_candidates` selects the leaf `dsa_index_candidates` would
select and compacts the table once when that leaf declares
`INDEX_CANDIDATE_PAGES_FEATURE` (the DeepGEMM and gfx950 candidate leaves do).
For any other leaf, or for zero rows, it returns `None`. The query, weights
and cache only supply the selection signature and traits. The result is a
`DSAIndexCandidatePages`; `rows(start, end)` views a query tile's rows.
`dsa_index_candidates(..., pages=...)` hands them only to declaring leaves.
It refuses pages planned for another leaf or for a different row or column
count. Planned pages are fixed-shape device tensors derived from the table
and causal lengths, so a captured plan refreshes them on replay.

The portable selected-slot kernel groups query heads into tensor-core tiles
and gathers each latent KV tile for both scoring and value accumulation.
Small grids split the selected keys across programs and combine their FP32
partial outputs using base-2 log-sum-exp weights. The public `return_lse`
result remains FP32 in natural-log units for both split and unsplit launches.
Empty selections produce zero output and negative-infinity LSE. Negative slots
inside the live prefix are ignored; live lengths are clamped to the slot width.
Packed FP8 keys retain a BF16 residual when scoring so dequantization rounding
does not reduce LSE accuracy. FP16 and FP32 dense keys retain the same residual.
Value tiles and probabilities use BF16 with FP32 accumulation.

Under DCP, runtime compacts every selection row before the sparse core.
`compact_owned_slots` (`ops/kvcache/triton_cache_placement.py`) moves the
rank's owned live slots, translated to local slots, to the front of the row
in selection order, fills the rest with `-1`, and returns the owned count,
which runtime passes as `topk_lens`. The portable kernel splits only
`[0, topk_lens)` across its programs, so each rank visits about
`topk / kvp` entries rather than the whole width; masking non-owned slots in
place saved KV reads but not this loop. FlashMLA sparse prefill (BF16 KV)
masks columns at or past `topk_lens` and also passes them as FlashMLA's
`topk_length`, whose kernels stop each row after
`ceil(topk_length / B_TOPK)` blocks, so its work shrinks the same way. Each
rank receives the same owned set in the same order as
before, so `slot_order="sorted"` stays sorted, an empty rank still returns
zero output with negative-infinity LSE, and the cross-rank LSE merge is
unchanged. Only the in-rank split tiling of the portable kernel changes, so
partials can differ from the masked layout at rounding level. A rank's work
follows its owned count, so a row whose selection concentrates on one rank
is bounded by that rank. Compaction is one program per row over the static
width; its grid and output shapes are fixed, so CUDA graphs replay it.

The Triton FP8 indexer skips Q/K scoring for tiles with no causally visible,
owned entries. Empty tiles still write negative-infinite logits, including
when lengths or ownership change during graph replay. Partially valid tiles
keep the per-entry mask and global forced-window policy. This avoids redundant
arithmetic without changing the launch grid, logits capacity, or Top-K scan.

### Dense matrix cores on gfx950

`gluon_dsa_decode_gfx950` and `gluon_dsa_prefill_gfx950` run one of two
matrix cores over a latent of 512 (all heads of a row in one 16-row MFMA
block, keys split across programs, partials merged afterwards):

- the 32-key-tile core (`_dsa_dense_mfma_kv_kernel`), double buffered: decode
  batches below 32 rows, DCP records, mixed query/cache dtypes, and caches
  without RoPE;
- the 64-key-tile core (`_dsa_sparse_prefill_fp8_kernel`), one tile in flight
  and four CTAs a CU: native-FP8 prefill, and native-FP8 decode batches from
  32 rows (`_WIDE_TILE_DECODE_MIN_ROWS`; an MTP verify of 8 requests of 6
  rows is 48 decode rows), which split for about 512 CTAs below 128 rows and
  1024 from 128 (for projected decode splitting, see
  [Projected decode values](#projected-decode-values)). From 32 rows it is
  faster than the 32-key core, and from about 256 rows it streams the
  selected rows at the HBM limit when rows share no keys. It places
  consecutive rows (a request's verify rows) on one XCD at about the same
  time, so keys they share hit its L2, the more so when those rows list their
  keys in one order (ascending, as under `slot_order="sorted"`).

Both gather key rows by slot, and a layer's pool can pass 2**31 bytes (4.1M
FP8 latent rows of 576 bytes, 2.36 GB, at GLM-5.3 TP8). Below 2**32 bytes
they take buffer copies at unsigned 32-bit row offsets, whose masked lanes
read zero; a pool spanning more takes 64-bit pointers
(`_kv_needs_wide_offsets`). Query, selection, output and LSE offsets stay
32-bit and the launcher refuses tensors past 2**31 bytes.

### Projected decode values

`dsa_decode_projected_value` merges a key-split decode's partials straight
into the per-head value projection (`w_vc`), one launch for the split
reduction and the projection after the dense core. On gfx950 the leaf
(`gluon_dsa_decode_projected_value_gfx950`) serves every key-split decode of
a 512-wide latent whose value heads are whole 64-column blocks: Kimi-K3.1's
12 x 128 projection over the 32 splits whose reduction it repeats bit for
bit, and any other shape (GLM-5.3's 8 or 16 heads of 256 values) with one
FMA chain over the splits and one MFMA chain over the latent, within a BF16
step of a library GEMM's projection. Those other shapes split the keys more
than the plain decode, since the merged projection costs less than the
reduction and a GEMM after it. Over the native-FP8 cores the split count is
a power of two, so every split runs the same number of key tiles, and the
largest whose CTAs fit one a CU over the 32-key core or two over the 64-key
core (half as many again for at most 8 heads), at two to four 32-key or two
to eight 64-key tiles a split. More splits leave the merge more partials to
read: its programs take fewer rows each (the partials share LDS with the
value columns) and spill into a second wave. This count measured close to
the fastest power of two and mostly faster than the occupancy-only counts it
replaced. An unsplit decode has nothing to merge, and past 256 rows a library
GEMM projects faster, so both keep the separate projection. A program merges
up to 16 rows of one head, as many as its staged partials and value columns
fit in 128 KB of LDS. GLM-5.3 hands its `w_vc` through
`owned_decode_value_weight`; on gfx950 this replaces the reduction and a
hipBLASLt batched GEMM.

Given `fp8_out` and `fp8_scales_out`, the same launch also quantizes the
projected BF16 rows for the FP8 block-scale GEMM after it (`o_proj`): E4M3
codes and one FP32 scale a row and 128-column group, bit for bit as the
standalone token-group quantizer's reciprocal form computes them from the
stored BF16 values (scale `max(amax, 1e-10) / 448`, codes
`clamp(y * (1 / scale))`), so no quantization launch follows. The BF16 rows
are the same with or without them. On gfx950 a program then owns one
128-column group of its rows rather than 32 or 64 columns. Its partials and
the group's 128 value columns do not fit LDS together, so it projects two
64-column halves in turn, the second half's columns loading into the LDS the
partials leave once the merge has read them. As each such program holds a CU
on its own, it merges as many rows as keep the bytes each CU stages lowest
(waves of programs times each one's partials and value columns). Since a
program reads its rows' partials once for all 128 columns, the fused
quantization costs less than the standalone quantizer launch it replaces.

### Partial records written by the core

The head-sharded KVP prefill gathers every rank's query heads, attends the
rank's pages with all of them, and sends each head's output and LSE to the
rank owning the head. Through `dsa_prefill` that takes a relayout of the
gathered heads to `[tokens, ranks * heads]` and a repack of the partials by
`dispatch_dcp_attention_partials` (`mla/_triton/dcp.py`).
`dsa_prefill_dcp_records` skips both. It reads the query rank-major,
`[ranks, tokens, heads, dim]`, as an all-gather lands it, and returns the
int32 records `[ranks, tokens, heads, kv_lora_rank / 2 + 1]` that the
all-to-all sends. Each record holds BF16 output pairs, low half first,
followed by the natural-log FP32 LSE bits. The records are bit-identical to
the repacked output of Triton `dsa_prefill(..., return_lse=True)`, including
empty rows (zero output, `-inf`) and NaN.

The op has its own name, `("attention", "dsa_prefill_dcp_records")`, and only
the Triton leaf registers it. A `dsa_prefill` registration would make it a
candidate for ordinary calls. The leaf runs `_dsa_dense_kv_kernel`'s
single-split program over dense KV, with the same jitted body
(`_dsa_dense_kv_attend`) and launch configuration. The token count is a
runtime argument (`do_not_specialize`). The leaf accepts a size only when
`dsa_prefill` would not split the keys either: the launch needs at least
about one program per SM. The records ops pass their sizes (rows, every
rank's heads, the selection width and the dtypes) as selection traits, and
each leaf states its size rule as a `problem_filter` over them, so selection
refuses any other size. `dsa_prefill_dcp_records_supported` and
`dsa_decode_dcp_records_supported` implement that selection, which callers make
from host sizes before they gather the query; `dsa_select_owned_candidates`
does the same over its gathered scores' sizes.

`dsa_decode_dcp_records` is the decode counterpart, with the same layouts and
bit-identity to `dispatch_dcp_attention_partials` over
`dsa_decode(..., return_lse=True)`. Only gfx950's dense matrix core
(`gluon_dsa_decode_gfx950`) registers it. Its key-split programs read the
rank-major query, and its split reduction stores each head's output and LSE
straight into the head owner's record. The kernels are the ones `dsa_decode`
runs, with the heads per rank as a compile-time constant: 0 compiles the
token-major indexing unchanged, and a model's local head count gives the
records layout one more binary. The rank stride stays a specialized runtime
argument, because the query's direct-to-LDS copy needs its 16-element
alignment. `dsa_decode_dcp_records_supported` accepts a
size only when that core splits the keys, since only the reduction writes
records. The core splits while one program per row and 16-head block stays
under two waves (512 programs on 256 CUs), so up to 85 rows at 96 heads. A
BF16 query with RoPE never splits, and other platforms are refused.

### Persistent CUDA top-k dependencies

`ragged_decode_topk` needs no workspace and requires an explicit `enable_pdl`.
With PDL, selection waits before reading lengths or scores, including empty and
short rows. Cluster and single-CTA launches both honor the PDL flag.

For non-cluster PDL grids with no more rows than SMs, the launcher selects a
one-block register budget to reduce packing of waiting CTAs. Larger grids keep
the two-block budget. Launch bounds guide register allocation; they are not a
hard limit on resident CTAs. Both variants use the same radix algorithm.

### FlashMLA query padding lifetime

Sparse FlashMLA pads small query head counts to the kernel's supported width.
Prefill and decode padding tensors are call-local: PyTorch's CUDA allocator
reuses released storage with stream ordering, and allocations made during graph
capture belong to the graph's private pool. Do not cache these writable tensors
by shape: variable prefill lengths retain every allocation, and concurrent calls
or independent graphs can overwrite each other's queries. Cross-stream users
must still follow PyTorch's normal tensor synchronization/lifetime rules.
Padding remains an exact copy of the original heads plus zero-filled extra
heads; this changes neither arithmetic nor the supported numerics envelopes.

### FlashInfer sparse query head counts

TRTLLM-GEN does not accept 65–127 query heads. The FlashInfer sparse adapter
pads these queries to 128 heads and returns only the original heads; the
selected KV slots, scales, and FP8/BF16 input values stay unchanged. The DSA
backend's startup probe enables padded KVP queries per mode when the cache is
FP8, no kernel plan is set, and every LSE selection of the mode is
`flashinfer_trtllm_dsa_prefill` or `flashinfer_trtllm_dsa_decode`. When this
optimization is enabled, a KVP prefill or decode that gathers 65–127 heads
lands them in a zero-padded 128-head query itself, which the adapter runs
without a copy, and keeps the live heads' partials. Supplied output buffers
retain their identity and shape. Padding tensors are call-local
and follow the same stream and graph lifetime rules described earlier.
An output buffer must use BF16 and reside on the query device, as required by
the underlying FlashInfer operation.

`flashinfer_trtllm_dsa_prefill` declares the `row_shard` feature: one read of
a row's selected latent KV serves every query head of the row, so a rank that
attends a share of the rows with every head reads the selected KV once where a
head shard reads it once per rank. The DSA runtime splits a KVP prefill over
gathered histories by rows only where the LSE-free sparse prefill selection
declares `row_shard`, and pads the gathered heads as described earlier.

## Ascend fused decode resources

The fused Prolog returns query, index-query and score, or writes them through
an explicit caller-output form. KV and Index-K caches remain caller-owned
persistent state. QA is private operator workspace; auxiliary debug copies are
not part of the production interface. RoPE accepts real positions and cos/sin;
NoPE takes neither input.

`DSAResources` retains the communication window and producer/statistics views.
LSE merge takes those real data tensors and the communication group. Peer
window addresses and shape offsets are resolved inside the operator; the
framework never receives a pointer table. Destroy referencing Graphs and drain
forwards before releasing the resources or their dedicated process group.
