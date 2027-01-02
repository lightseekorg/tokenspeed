# DeepSeek V4.1 indexer scores

Staged prefill prepares index Q and head weights before `index_topk`, while
decode can pass `IndexQueryInput` to defer preparation to the scorer. The
native Blackwell kernel applies RoPE to Q, packs it as MXFP4 and rounds the
scaled head weights once to BF16. A Reindex window can use the same rounded
values for Full or native sparse scoring.

Blackwell paged fused decode (`selected_attention_fp8` with `prefill_kv=None`)
accepts 16-byte-aligned strided token rows with dense `[H, 512]` heads,
matching Ascend. This allows a joint main-and-index FP8 query projection to
split its output without copying either slice. Startup warmup compiles
`_index_query_rope_quant` for both dense and strided query layouts, while
`_compressor_pool` and `_compressor_tail_scatter_kernel` keep projection row
strides as runtime parameters so standalone and joint compressor outputs share
one compiled kernel.

The native Blackwell DeepGEMM indexer writes BF16 logits and passes BF16 rows
through masking, alignment, candidate gathering, and Top-K selection. For
replicated-KV decode and verification (where `history_rows` is `None` and
`replicated_kv` is `True`), eligible BF16 selections with `k` in
`{512, 1024, 2048}` and sequence bound `<= 16384` (such as sparse Reindex
`2048 x 8 = 16384` rows and short-context Full/candidate pools) dispatch to
the vendored Blackwell CuTe DSL GVR selector (`gvr_row_decode_topk`), which
allocates its shared workspace inside the runtime's zeroed state region and
warms the shared prefill fallback plans before serving so uncaptured serving
batches never trigger CuTe DSL compilation. Sharded-KV decode
(`replicated_kv=False`) and callers that leave KV ownership unspecified
(`replicated_kv=None` or no `index_metadata`) stay on DeepSelect so every
KV-parallel rank breaks cutoff ties consistently before filtering by local
page ownership. Wider decode rows (`> 16384`), prefill, and other `k` values
or layouts also keep DeepSelect because GVR's `R=1` self-sampling path
regresses on sparse or tied ReLU MQA logits above 16,384 columns. Full dense
and
paged scoring reduce heads in FP32 by default. Set
`TOKENSPEED_DSV41_MQA_REDUCE_DTYPE=bfloat16` before worker startup to use BF16
head weights and BF16 reduction. Native sparse candidate scoring uses BF16.
Paged scoring uses the caller's query tile. Replicated-cache decode supplies
the complete local query batch, including speculative verify rows. Owner-local
history retains its per-request windows.
This design avoids splitting a decode batch solely because its configured
history capacity is large. Each score tensor uses 2 bytes per query-by-history
entry; paged native logits and their cleaned copy can coexist, so peak storage
includes the score matrices, alignment, and selection scratch.

On Blackwell and Ascend 950, replicated-cache Full prefill batches requests
by their page-rounded history width. Consecutive tiles owned by one request
can share a packed history. Each BF16 logits tile still fits
`TOKENSPEED_PREFILL_INDEX_LOGITS_MB` (10 GiB by default).

On Blackwell, DeepSelect reads only the visible prefix of each row, with
invalid pages masked in place. When the packed history buffer covers the
aligned width, `_dense_scores` rounds `max_seqlen_k` up to DeepSelect's row
stride alignment and slices back to the logical capacity so `_prepared_picks`
and `prepare_native_dense_scores` borrow the score view without copying. When a
copy is still required (unaligned pointers, strided inputs, or single histories
narrower than the aligned stride), `_prepare_dense` uses vectorized 128-bit
loads and stores with `evict_first` hints, skips loads on future tiles, and
stops after each row's final aligned live segment for native selection. The
scorer releases each logits matrix before allocating the next tile. DeepGEMM
distributes work by visible key ranges at 16,384 columns for multiple histories
or 131,072 columns for one history. Shorter histories and shapes that exceed
the scheduler's shared memory or 32-bit cost limits use grid-stride scoring.
Warmup compiles both paths. Within one forward, Full layers share the visible
ranges and schedule for each query tile and SM count. Each layer still gathers
its own keys. Graph capture records the range and schedule producers so replay
uses the current page table and lengths.

The AMD Gluon gfx950 scorer instead tiles each call's FP32 logits: the same
`TOKENSPEED_PREFILL_INDEX_LOGITS_MB` bounds one live `[query rows, history]`
tile (`tiled_index_logit_rows`), with a 512 MiB default when the variable is
unset; gfx1250 keeps fixed 32 MiB tiles and 256-query chunks.
Kernel warmup uses the same weight and output dtypes as execution and compiles both
independent and request-grouped paged scoring before capture.

Invocation-owned index metadata can also carry per-query request IDs. Paged
Full passes the same IDs to schedule construction and scoring, allowing the
native kernel to reuse history across consecutive queries of one request.
Such rows share a page table and have nondecreasing visible lengths. Empty
rows get distinct scheduling labels so they cannot truncate an active request's
history bound. The runtime groups canonical decode rows; dense prefill ignores
request IDs. Free decode windows use independent rows so reordering queries
cannot truncate the history scored for an earlier row.
Request IDs, tables, and lengths remain unchanged while sharing metadata;
graph replay refreshes their captured producers.
`prepare_index_topk` builds that geometry ahead of the scoring call, from the
same table, length and candidate tensors: paged Full's sanitized tables and
schedules, or the native sparse scorer's normalized candidates and schedule,
under the keys `index_topk` looks up. The runtime uses it to move the builds
off a decode layer's index chain.

The paged selection cleaner writes its final aligned score layout directly.
It masks invalid pages and initializes the last live tile's prefetch padding;
wholly future tiles are unspecified. Native token selection consumes this
buffer with exclusive row ends, avoiding another alignment copy. Candidate selection masks holes in the visible pages and computes the
last eight-key block's score using only live keys. A finite or positive
infinite maximum pins this block. An empty block stays at negative infinity
and a NaN remains a NaN. The Ascend reducer schedules 16K-key tiles from
the current per-row lengths on the device. It writes a BF16 maximum for
each live block into aligned rows. DeepSelect consumes these rows up to
their exclusive block counts on each graph replay. The full-width
cleaner and generic score-preparation helpers retain their contracts.
Paged Full skips the cleaned copy whenever DeepGEMM's row stride meets
DeepSelect's input alignment, both with and without prepared blocks. It sets
invalid table pages inside `[0, end)` to `-inf` in place
(`mask_invalid_table_pages`) and returns DeepGEMM's rows at the cleaned copy's
padded width. For candidate sources (`prepare_blocks`), it then computes
aligned eight-row maxima and block ends read-only from those masked rows
(`block_max_from_logits`) instead of allocating a full `[queries, capacity]`
cleaned matrix. The full cleaner (`clean_logits_and_block_max` or
`clean_logits_for_selection`) remains as the fallback when DeepGEMM's row
stride misses DeepSelect's input alignment.

Paged DeepGEMM scoring obtains a device-side invalid-page flag from
`safe_metadata_with_invalid_flag` (which already scans the active table
prefix across parallel column chunks) and passes it to
`mask_invalid_table_pages`. Dense prefill scoring mirrors this pattern:
`gather_index_pages_with_invalid_flag` records a 0D `int32` device flag in
`_gather_index_pages_i32` (and its unaligned fallback) whenever any gathered
history page is out of range, and `_dense_scores` passes that flag to
`mask_invalid_pages`. When the flag is zero, a single persistent wave in
either mask kernel exits immediately without rescanning page tables; when
nonzero, the wave strides over `(row, 1024-page chunk)` tasks in parallel
across SMs so a long row's pages do not serialize on one CTA.

On Ascend, paged Full prepares a contiguous int32 page table, bounded row
lengths and query IDs for DeepGEMM in one launch. Consecutive verified
queries from one request share the KV reads and keep their own causal
lengths. The scheduler uses the last live query's length and the first
query's page table. Padding receives a separate ID. Windows without known
request order give each row its own ID. Invalid pages map to zero for
addressing. Selection uses the original table to exclude those holes.
Paged Full with native DeepSelect checks table entries only
through each row's device-provided end. Up to eight programs per row stride
over the visible pages, including interior holes when a graph replay has a
longer history than capture. For up to 64 query rows with at most 512 picks
and a physical slot mapping, one program per row writes the selected slots.

Each native selection tile finishes in one kernel (`finish_write_selection`):
the filter and position sort of `finish_selection`, the output copy and
counts of `write_selection`, and, when the caller passes `SelectionSlots`,
the `global_slots` lookup. A candidate-source pass finishes its row and block
picks in the same launch, on separate programs, unless the caller enters
`defer_candidate_extraction(collector)` on a decode candidate-source layer.
Under deferred candidate extraction, `index_topk` finishes row picks and
physical slots immediately and queues candidate block reduction
(`block_max_from_logits` or `prepare_native_block_scores`), block Top-K, and
`finish_write_candidates` onto `collector` so the model can join row picks for
core attention and run candidate extraction asynchronously on `aux_stream`
before Reindex geometry preparation reads the published blocks. That overlaps
the layer's FFN, whose expert kernel waits for the reduction's last program, so
`prepare_native_block_scores` splits each row over enough programs to fill the
GPU instead of leaving the longest context to a few. Native sparse
Reindex skips the candidate mask: rows whose candidate pool fits the selection
width were not scored, and the kernel takes such a pool whole, as the mask's
equal 0.0 scores did; scored rows are read only on [0, end). DeepSelect and
GVR both take the short-row identity path without inspecting scores on rows
that short, so their uninitialized logits are never evaluated. Rows, lengths,
candidate blocks and slots stay bit-identical to the separate finish, write
and slot passes.

Native candidate block maxima preserve the producer's score dtype (BF16 on
Blackwell, FP32 on Hopper), with the newest-block pinning and logical-position
mapping. Because `max` and `+inf`/`-inf` pinning over BF16 scores are exact in
BF16, keeping BF16 halves block-score traffic and routes candidate Top-K
through DeepSelect's BF16 kernel. Equal BF16 scores may select different valid
boundary ties from an FP32-score Top-K. Correctness checks therefore compare
selected score multisets against the same BF16 input, while model-quality
checks must assess the precision change separately. The Hopper score producer
retains FP32 output.

Blackwell with DeepGEMM and DeepSelect, and Ascend 950 with DeepGEMM, support
batching MXFP4 prefill queries across requests. The dense scorer packs each
request's keys once per batch and passes its own K range for each query.
On Ascend, optional DeepSelect reads BF16 logits up to the query's exclusive
end and returns its picks in ascending index order. Dense prefill over aligned
page-planar keys packs valid pages in logical order. The per-query K range
excludes holes, including a hole containing the causal boundary. DeepSelect
reads that same range. Its output writer restores logical token IDs by page.
Candidate selection requires the original block coordinates. On a
candidate-producing layer, a single vector kernel
masks those holes for token selection and reduces each eight visible token
scores to a block score. It propagates NaNs and pins the latest block only
when its maximum exceeds negative infinity. The adapter keeps that order when it removes masked picks,
pads the tail with `-1` and writes the valid count. When a prefill window
is narrower than the configured row or block top-k, DeepSelect requests at
most the score width. The writer still fills the caller's full capacity. Without
DeepSelect the Torch selector also needs the unused tail masked. Sparse
Reindex scores only candidate blocks and maps its picks back to logical IDs.
Hopper and portable scorers retain per-request windows. Cache planning uses
the same capability check as window merging.

Ascend 950 Full prefill charges two bytes per BF16 score and releases each
score tensor after TopK, before allocating the next tile. With 1,048,576
history columns, the default 10 GiB logits budget fits 5,120 query rows.
Packed index keys and selection scratch also occupy device memory.

Ascend 950 paged Full and native sparse Reindex decode use the caller's
query tile, like Blackwell. An input with 256 requests and four verify rows
per request scores 1,024 rows together. Full produces BF16 logits across the
history width. With DeepSelect installed, paged Full selects rows from these
BF16 scores and candidate-source Full also selects blocks from FP32 block
maxima. The Ascend selector supports score widths below 2,097,152 columns.
An Ascend sparse consumer can bind the owner's index cache to this
forward after the owner has written it. Layers sharing that cache, the
same candidates, table, visible lengths and stream pack the selected K once.
Full and Reindex share page geometry even when they score different K owners.
Each owner has its own packed keys. Each layer scores its own Q and weights.
Capture records the first pack so
every replay reads current page bytes. Without an immutable cache binding,
each call reads K again. Sparse Reindex selects the scored rows with
DeepSelect and maps compact row indices back to request-local positions.
Graph replay reads the current visible length for each query. The cache planner
reserves capacity for the larger peak, including selection temporaries.

Dense prefill scoring packs each request history's pages and row starts once
per `IndexMetadata`, keyed by table width, so layers sharing the metadata reuse
them. Dispatchers build their dense signatures through the cached
`dense_format_signature`. A warmup launch of `finish_write_selection` compiles
the specializations serving reaches from that launch's score dtype: Full with
and without a candidate pool at each pool block width, Dense Reindex, and BF16
native sparse Reindex with and without unscored short rows. A launch with slots
also compiles the slot-free variants and both compression ratios.

On Ascend 950, prefill and unpartitioned decode (including speculative
verification) pass the BF16 index Q from the joint projection and its RoPE
table to the scorer. TileKernels rotates the trailing 64 channels and packs
each group of 32 into MXFP4 for MQA. The scorer applies the head-weight
scale once. Prefill and decode write compressed main K and index K directly
into their page planes. The main writer rotates and quantizes the compressed
latent. The index writer also applies RMSNorm to the projected key. Ascend
fused attention reads main Q at the token stride of the joint projection. Slot resolution applies page
bounds, causal limits and the prefix replay floor on device. Owners with the
same compression ratio share workspace addressing; cached KV contents still
belong to one owner. Unsharded global FP4 history is read from its actual
page table. One launch loads all requests in a workspace batch. Each request
supplies its table row, destination start and row count. The Ascend SIMD
kernel reads the FP4 value plane and E4M3 scale plane separately, writes
BF16 directly into the workspace, and zeroes missing pages. A strided
Triton implementation handles fields with padding inside a page.

In dense Ascend prefill, the DeepSelect finishing kernel also writes the
global field's physical slots for reuse layers. It resolves the original
logical rows against the global table and applies the per-query causal
bound, including when the index and global fields have different page IDs.
The candidate-producing layer copies each dense index page in 32-bit words
and keeps the original row and block coordinates across missing pages.
Each query's causal end bounds the row and block selections. The shared
indexer accepts up to 512 rows and 2048 candidate blocks. For a shorter
history DeepSelect selects at most the available columns and pads the output
with -1. The word copy requires contiguous page bytes, a 4-byte-aligned field
address and a page stride divisible by 4. Other fields use the byte-wise gather.
For native sparse prefill, candidate blocks are deduplicated and compacted
before MQA. The last block may end partway through a page. DeepSelect
receives the exact valid row count; its finishing kernel restores selected
rows to their original logical positions. A live pool that fits top-k is
returned in full without using its scores. The fused FlashMLA prefill kernel
can read the main Q view straight from a joint main/index projection when
each token's heads are contiguous.

## Device verification budget selection

`dsv41.verify_layout` assigns a selected budget to request prefixes on GPU and
Ascend. It ranks sequential FP32 products of conditional confidence probabilities,
breaking ties in request and token order. The outputs are counts, packed source
rows, CSR boundaries and a validity flag. Padding keeps its anchor and receives
no additional positions. The Ascend implementation uses device tensors and
linear scratch under ACL graph capture.

`dsv41.select_verify_budget` evaluates `VerifyBudgetPolicy` directly on GPU for a
decode batch (`request_slots`, `seq_lens`, `latest_scores`) against the bucket's
installed `VerifyCalibration` regions (`profile_ranges`, `profile_native_ms`,
`profile_capacities` descending, `profile_step_ms` pre-offset by `policy_ms`).
The single-CTA Triton kernel checks context bounds at
`max(seq_lens) + context_advance`, rejects non-finite slot scores or non-positive
contexts back to `padded_bs * verify_width`, computes sorted survival rewards in
FP32, and writes `(selected_q, min_ctx, max_ctx)` as three `int32` scalars without
per-step host score transfers. Runtime batch size, context advance, and profile
dimensions stay unspecialized (`do_not_specialize`), pointer arguments opt out
of alignment specialization (`do_not_specialize_on_alignment`), and
`latest_scores` slot indexing uses 64-bit offsets.

On Ascend 950, pure prefill with local attention and 64 or 128 query heads
(eight per output group) can consume the BF16 workspace and selected rows
with fused FlashMLA. It rotates the canonical Q and returns inverse-rotated
FP8 output with two per-32 scale exponents per int16 for the grouped output
projection. The same rotations and quantizer serve local V4.1 decode. Each
SWA page stores 512 value bytes and 16 scale bytes per row in two planes.
Each compressed page stores 256 packed value bytes and 32 scale bytes per row
in its own two planes. Ascend canonical decode requires FlashMLA's
`decode_page_planar` entry point. The kernel gathers both planes directly into
its on-chip buffer using physical slots and per-query lengths. The vector unit
computes payload offsets and scale displacements for slot pairs. Eight consecutive
rows in a page use two strided transfers. Gaps, duplicates and page crossings use
per-pair transfers. Planar reads use an L2 allocation hint so neighboring queries
can reuse records. Builds missing
this entry point raise an error. The indexer
scores its own pages of 64 keys, with 4,096 bytes of MXFP4 data followed by
256 bytes of scale exponents per page.
The grouped FP8 output projection can write its quantized result and scales
directly for the final output projection.

For current SWA rows, the Ascend prefill path gathers the retained prefix
before reusing its sliding-window slots. It normalizes BF16 rows, rotates
the tail using the shared position table, and encodes each row in the page's
KV and scale planes. Attention reads BF16 values restored from those same
codes. When all current rows fit in a single workspace batch, the fused
writer uses the batch's source and destination row maps to fill the
workspace directly. The other batches gather from restored rows in source
order.

The Ascend prefill Q up-projection shares the canonical per-32 exponent
bytes with the indexer when their projections share the same latent input.
For supported shapes, one TileKernels launch computes the reciprocal RMS,
applies the norm weight, rounds to BF16, and writes E4M3 values and exponents.

On Ascend 950, prefill uploads the request spans in one packet. A single
kernel expands token positions and request indices, resolves SWA and both
compressor-tail slots against the scheduler's LCM tables, and emits the
decoder's retained rows alongside the full coordinates. Extend and verify
rows can share a batch. Missing pages resolve to -1. Standalone compressor
and page-table queries use the same address rules.

For packed decode, the verify-layout producer bounds each request's retained
prefix and the total query count. Ascend graph replay reads the current CSR
boundaries from device memory. Eager calls also check their values on the host.

For each unsharded prefill batch, `prefill_workspace_rows` expands compact
scheduler spans in one launch into SWA prefix and current-row maps, query
windows and per-ratio global history bases. SWA rows are relative to the
segment after the owner's global history, so owners with different compression
ratios reuse the maps when their request grouping agrees. A different batch
split gets its own maps. A CED decoder tail starts at its first retained row.
Sharded prefill computes request-local windows for its local rows with
`prefill_swa_indices`; free query subsets resolve their actual source rows.

Ascend 950 prefill builds workspace indices in one launch. Query rows and
candidate columns tile independently so wide selections fit vector-core
local memory. A logical row or physical slot below zero produces a masked
history index. Valid history indices include the per-request workspace base.
When fused FlashMLA also needs RoPE positions, the first column tile gathers
the same query rows and writes contiguous int32 positions with padding mapped
to zero.

For mapped SWA prefill, Ascend's TileLang solution uses the four-accumulator
FP32 RMSNorm and FP8 round trip from DeepInfer. The projection and norm
weight are BF16 with contiguous channels. RoPE operates on the last 64
channels. The kernel writes each mapped BF16 workspace row and copies the
retained payload and scales to separate planes in the LCM page.
The 584-byte format preserves the final 64 channels in BF16. Projections with
non-unit channel stride are packed before the vector transfer. Other norm-weight types use
the Triton implementation.

On Ascend 950, the TileLang decode writer reads the 512 BF16 channels of a
new SWA KV directly from the joint projection using its row stride. In one
launch it normalizes, rounds to BF16, rotates the last 64 channels and
writes the page's KV and scale planes. The V4.1 528-byte cache uses the same
four FP32 square-sum accumulators and compensated reciprocal square root as
its prefill writer. If finite BF16 inputs overflow the FP32 sum of squares,
the fused V4.1 decode writer stores E4M3 NaN codes (0x7f) and zero scale
bytes for that row, matching DeepInfer. The 584-byte cache retains the device
FP32 mean's reduction order, square root and correctly rounded reciprocal.
The portable writer
handles strided channels and other weight types. Canonical decode prepares
nonnegative int32 RoPE positions with the SWA window once per step. All
target layers reuse that buffer when calling FlashMLA.

On Ascend, the candidate-source indexer computes one maximum per eight valid
keys and passes the device block counts to DeepSelect. The page mask also
checks the newest partial block, including holes and NaNs. Vector cores
reduce tiles of visible keys. Each replay can change history lengths without
scanning the unused tail of the reserved logits row.

Decode derives packed query owners, SWA read slots and compressor addresses from
the same live row spans. Full index layers gather selection pages and lengths on
device. The Ascend host page-table upload transfers only the live segments when
the device reconstructs the complete graph input.

For 16-byte-aligned, 64-row paged `global`, `index`, and `swa` caches
(including LCM pools with 16-byte-aligned strided page offsets),
`cache_gather` uses tiled 32-bit vectorized Triton kernels
(`_gather_fp4_u32_kernel` and `_gather_swa_u32_kernel`) into 16-byte-aligned
contiguous BF16 outputs with exact bitwise E2M1 decoding, falling back to the
general byte-strided `_gather_kernel` for FP32, V4, unpack (`slots=None`), or
unaligned views. Both vectorized kernels specialize cache and output pointer
alignment, pass the page stride in 16-byte units, tile eight rows per four-warp
CTA, mark large output stores `evict_first`, and support programmatic
dependent launch. `snapshot_swa_prefix` applies the same 32-bit vectorized FP8
and UE8M0 decode inside `_snapshot_swa_prefix` for 16-byte-aligned `swa` caches
(four rows per four-warp CTA across a persistent grid, with `evict_first`
stores, 64-bit page offsets, a runtime 4-byte output-alignment guard, and
programmatic dependent launch), falling back to `_gather_kernel` for `swa_v4`
or unaligned caches. On Blackwell, the global KV path converts E2M1 pairs to
FP16 in hardware before scaling and packing the BF16 output.

`dspark_workspace` splits the history copy (`_dspark_workspace_kernel`) from
current-block normalization, RoPE, and SWA encoding
(`_dspark_workspace_current_kernel`). The history copy issues 128-bit `uint64`
vector loads and stores at two warps when the window and output strides are
16-byte aligned, falling back to BF16 row copies for unaligned views.
`dspark_workspace_history` and `dspark_workspace_current` expose those two
halves separately over a caller-owned `[batch, history + block_size, 512]`
workspace so draft stages can overlap the history copy on an auxiliary stream
with main-stream QKV projections and join before encoding the current block.

`dspark_rows_multi` fuses per-stage DSpark context-window writes into one
Triton launch (`_dspark_rows_multi_kernel`) across up to four stages per launch
(chunking larger stage counts). Each token program loads its physical SWA slot,
position, and RoPE cosine/sine pair once, computes all stage window addresses in
64-bit integer arithmetic without multiplying `pages * page_rows` in 32-bit,
and keeps tensor strides, pool page counts, and pointer alignments
unspecialized so warmup covers serving pool sizes without recompiling.

`dspark_block` accepts an optional contiguous `int32` `rope_positions`
destination and populates `max(position, 0)` in the same launch that builds the
draft block's `int64` positions. Draft layers wrap that buffer in
`PreparedRoPEPositions` and pass it into `selected_attention_fp8`, avoiding
per-stage `clamp_min(0).to(torch.int32)` launches across draft stages.

### Sixteen-head Blackwell decode

Compressed layers with 16 local heads and two FP8 projection groups use
CuTe DSL on SM100, SM103 and SM107 with PTX 9.2 or newer. The fast path budgets
two waves of CTAs at ten tiles per row (128 SWA and up to 512 global
slots). This covers 30 rows on a 152-SM GB200 and 29 on a 148-SM B300.
The count includes graph padding and never depends on live KV lengths.
Short contexts can lose the speedup on the third wave. The fast path
requires the canonical V4.1 SWA and global fields, whole 64-slot selection
tiles and a complete local softmax. SWA-only layers, the draft workspace,
larger graphs, prefill and KV-parallel partials keep their existing attention.

The paged backend selects the grouped FP8 output before the query prologue
chooses its head count. The projection accepts either BF16 heads or the
grouped codes and scales produced by this epilogue. Both use the canonical
output weights and the same tensor-parallel reduction.

Each CuTe CTA decodes a 64-slot SWA or global tile to BF16. Four lanes
read each row. QK and PV share the decoded tile in shared memory. Both
matrix products put the 16 heads on the N axis. The value product uses BF16
probabilities and FP32 accumulation. A second CuTe kernel merges one head's 128
output channels across tiles, includes the sink once, rounds to BF16, and
applies inverse RoPE and the canonical per-32 FP8 quantizer. Partial sums
and statistics live for one invocation. The split reduction can
change token decisions relative to FlashMLA.

With programmatic dependent launch enabled, the split kernel releases the
merge during tensor-core work. The merge waits before reading the tile
statistics and partials. It then releases the following projection so that
the weight reads can overlap the output conversion. The projection waits
before reading its activation and scales. Disabling PDL keeps all launches
ordered by the stream.

## Blackwell interleaved KV cache

The [CUDA 13 dependencies](../../../../requirements/cuda-thirdparty.txt)
install `flash_mla` for V4.1 on SM100, SM103 and SM107. Paged MLA, DSA and
V4.1 on Hopper use `flash_mla_legacy`. CUDA 12.9 uses the
pybind wheel under `flash_mla`. CUDA 12.9 and Ascend keep page-planar KV.

Check `dsv41.INTERLEAVED_KV` on both prefill and decode workers. Switching
layouts requires clearing cached pages and restarting all workers together.

The SWA writer stores 512 FP8 bytes and 16 E8M0 scale bytes per token.
The global writer stores 256 packed FP4 bytes and 32 E4M3 scale bytes.
The fused writers, vectorized and strided gathers, H16 decode and FlashMLA
all consume the same layout without repacking pages. Index keys stay planar.
