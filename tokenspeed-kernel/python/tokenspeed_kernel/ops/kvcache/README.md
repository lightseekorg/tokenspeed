# KV cache kernels

## Stable owner splitting

`split_slots_by_owner` maps contiguous valid virtual slots to a rank-major
all-gather layout. Each owner keeps rows in input order, including duplicate
slots. `fetch` receives only the calling rank's physical slots; the caller
initializes any send padding, which the split leaves untouched. Empty inputs
leave both outputs untouched. Gather indices and per-owner counts are int32;
the host rejects gathered spans larger than `2**31` rows before launching.

CUDA and ROCm count each owner's rows in parallel 1024-row tiles, scan the
counts across tiles, then place each tile independently. A row's destination
within its owner is the exclusive count of earlier tiles plus its inclusive
count inside the tile, minus one. This preserves stable order without atomics
or a serial walk through the history. The two temporary int32 tables each
have `ceil(rows / 1024) * next_power_of_2(degree)` entries. Row counts and send
widths remain runtime kernel arguments; fixed ownership geometry determines
specialization. A single tile has no preceding rows, so it skips counting
and scanning and uses zero carry in the same placement kernel. The runtime
grid check does not add a shape specialization or allocate scratch for that
case. The CPU fallback keeps the same layout contract.

## MLA context injection write

`mla_latent_norm_rope_scatter` is a draft's whole context-KV write for every
MLA layer in one launch: each layer's pre-norm latent row is RMSNormed over
`kv_lora_rank`, its RoPE tail rotated, and the row stored into that layer's
plane at the row's slot, skipping rows whose `write_mask` entry is False. The
planes are addressed through `LatentPlanes`, a device table of their pointers
plus their shared geometry (dense `[slots, 1, width]` rows or a paged view of
them); build it outside graph capture, once per bound pool.

It stores the bytes of the per-layer chain it replaces on NVIDIA. The norm
gives each of FlashInfer's CuTe DSL RMSNorm lanes its columns in the same order
(lane `t` sums the squares of columns `b * vec * lanes + t * vec + e` in
sequence) and adds the lane sums neighbor by neighbor, as the warp butterfly
does; the RoPE pair is `fma(x1, cos, -x2 * sin)` and `fma(x2, cos, x1 * sin)`;
both round to bf16 with integer round-to-nearest-even (a float round trip can
be folded away), and the store then sanitizes and converts like
`set_mla_kv_buffer_triton`. FlashInfer's row geometry covers rows up to 3072
wide in one warp, which is what the kernel reproduces. The CUDA RoPE flushes
subnormals and canonicalizes NaN payloads; this kernel keeps subnormals, so
outputs below `2**-126` can differ. The AMD per-layer chain normalizes with the
Triton RMSNorm, whose reduction order differs, so the fused write there matches
it to rounding only.

## MLA latent writes

`set_mla_kv_buffer_triton` picks its launch shape, and so its kernel, from
the row count. A prefill writes as many rows as it commits, so under kernel
warmup (`warm_variants`) one write compiles every shape.

## Range clearing

`kvcache.zero_byte_ranges` dispatches by physical placement. Device allocations
use the original Triton helper; pinned host allocations use
`cute_dsl_zero_host_byte_ranges` on the execution device's current stream. CPU
arenas clear synchronously. Host callers retain backing storage until stream
completion, including before a CPU read. Offsets are relative to the tensor view;
the CuTe kernel uses int64 byte addressing and a bounded grid that strides each
range, preserving unaligned tails and neighboring bytes. Range counts, lengths,
and pointers are dynamic arguments and do not trigger new compilations.

This scheduler/lifecycle operation consumes a CPU range list outside CUDA graph
capture. Capturing it fails explicitly rather than retaining a temporary pinned
metadata pointer in a graph. Model forward graph replay is unchanged.

## Sparse KV offloading

`offload.py` is the runtime boundary. NVIDIA uses the registered
`cute_dsl_offload_materialize` implementation and CuTe DSL row helpers.
The private `_cute_dsl` Python package ships in both wheels and source archives.
NVIDIA tests check the GPU vendor before importing CuTe; ROCm also exposes
`torch.cuda`, so GPU availability alone does not identify this backend.
It accepts physical history IDs (positive int64; zero/negative are invalid),
request IDs (int32 or scheduler int64), persistent hot tags/LRU, and preallocated
scratch. An invocation resolves the whole request's Q×K selection union.
Original order, duplicate references, and invalid masks survive in the output.

One 1024-thread CTA per request constructs an open-addressed selection hash.
Atomic minimum of original indices makes duplicate ownership deterministic.
After a CTA barrier, resident scanning selects the minimum physical slot for
duplicate tags, protects selected/current ordinary rows, and stably partitions
the old LRU. Unique misses use first-occurrence order and the oldest unprotected
slots. Before publishing tags, an unconditional device trap rejects capacity
overflow; probes are bounded.
The new LRU is remaining old slots, installed misses, then protected old slots.
Reserved/ring rows participate in lookup but cannot be victims.

History tags, hash keys, miss/writeback history IDs, and complete hot row
addresses use int64 throughout lookup, seeding and accepted-prefix writeback.
The final Top-K read mapping remains int32 for attention's read ABI, so the
bound configuration rejects hot partitions whose row addresses exceed int32.
This does not limit authoritative Host history addresses. Page IDs, logical
positions, request IDs, counts, and per-request LRU slot indices retain their
types. Runtime-scaled address products widen before multiplication.
The allocator and budget planner share per-entry widths, including int64
`entry_dest` scratch and int32 final read mappings.

Shared tables pack a positive 47-bit history ID and a 16-bit owner into a
64-bit slot. A per-selection cache records the hash slot for miss detection and
output mapping. `hash_geometry` prefers a single power-of-two or 1.5x table
(capped at 24,576 slots) when the full CTA scratch fits the device's opt-in
SMEM limit (229,568 bytes for W8 with Top-K 2048). When a single table would
overflow SMEM (for example W16 on SM90 or smaller-SMEM GPUs) and a bounded
reserved/ring region is present, `HashResolve` switches to a two-tier SMEM plan
that first indexes reserved/ring tags in a small power-of-two SMEM table so
ring hits short-circuit before main-table insertion and the main table only
needs to size for `hot` ordinary keys. If neither SMEM plan fits, the storage
planner budgets a global table with int64 keys and int32 owners.
Global `entry_dest` separates canonical destinations from the final output.
Each request's first `miss_counts` pairs hold the compact miss list in
first-occurrence order. A persistent copy grid reads those counts on the GPU
and exits early for requests with no misses.

CuTe row copies and seeding use 16-byte L1-bypassing PTX transfers
(`ld.global.cv.v2.b64` + `st.global.cg.v2.b64` for Host-to-device and
`ld.global.cg.v2.b64` + `st.global.wt.v2.b64` for writeback) when both base
addresses and row sizes are 16-byte aligned, falling back to 4-byte and byte
transfers for smaller alignments. Current/seed/accepted/reset helpers also use CuTe. With prefetch enabled, the
prefetch stream seeds the consumer, prepares its current-token write slots, and
resolves and copies misses before recording readiness. The execution stream
can run the intervening projections before joining that event. The caller joins
write-through before reusing current slots. Shared tables are rebuilt on every
replay; padding rows never write persistent tags or LRU.

Compiled executors are cached by device, static geometry, and pointer element
types. Batch size, pointers, table width/stride, and sequence/accept counts remain
runtime values. Warmup precedes graph capture; an unwarmed capture fails explicitly.
The runtime also warms admission's int64 request reset before serving.
The residency path uses only CuTe DSL. Hash ownership merges duplicate loads
while preserving all attention references; upstream top-k ordering remains part
of the attention numerical contract.

## KVP page tables

Under KV parallelism (KVP), `virtual_pages_to_local_table` translates a
virtual page table to one rank's local pages in one launch. A page lies in
virtual block `page // pages_per_block`, which the cyclic block rule of
`virtual_slots_to_local` places with the page's offset kept; pages the rank
does not hold become -1 rather than a safe 0, so the table needs no owner
mask.

## Ascend KVP page compaction

Compact KVP tables retain owned physical pages in their original virtual
position order. Ascend uses an inclusive owner scan and a device scatter:
owned column i writes to prefix[i]-1; an unowned column writes zero to
total_owned+i-prefix[i]. These destinations partition the whole output row,
so every entry is written exactly once, including padding. No general sort
or host read of the owned-page count is needed.

With a page-prefix buffer, allocated draft reserve pages are retained and
causal token counts still exclude rows beyond the current endpoint. Without
it, only pages intersecting the endpoint are packed. Both paths refresh the
caller's persistent buffers and support changed tables/lengths in NPU graph
replay. This device-op implementation avoids the synchronous lock setup in
the current Ascend Triton scan launcher during capture. It uses AIV scan and
scatter tasks, rather than the int64 sort that dispatches to AICPU.


### Large Ascend clear grids

`zero_page_fields` caps the flattened Ascend launch grid at 65535 programs
and strides over remaining page/field ranges. The logical page count remains
a runtime argument. The tile dimension is at most 1024 for every nonempty
range list, so dividing the launch limit by it always leaves at least one
range program. Only selected fields are cleared; surrounding arena bytes
must remain unchanged. A small-grid device test exercises both the range
stride and payload-tile stride, including partial tiles and unselected pages.

`copy_state_rows` uses the same conservative 65535-program cap. Large state copies
split along logical rows while retaining global layer indices and physical row
strides. CUDA keeps one launch. The start row is a runtime argument.

### Ascend recurrent prefill state

The common `prepare_prefill_state_inputs` and `store_state_rows` entry points
use Triton on Ascend as well as CUDA. They honor strided convolution and
recurrent arena views, preserve shared input snapshots, and mask fresh
recurrent rows to zero without reading the null page. Stores require
contiguous integer destination indices and write only destinations in
`(0, num_blocks)`, where `num_blocks` is the slab's block count: the null
page `0`, negative padding such as `-1`, and ids at or past `num_blocks` skip
the row without touching any slab memory.
Model plugins use these common operations through the state backend.

State scatter tiles each request independently and specializes the fixed state
shape and inner strides; changing the request count or the slab's block count
does not recompile it.

Prefill source/destination index slices are runtime metadata. Both gather and
scatter kernels ignore their pointer alignment when choosing a specialization,
so moving a slice within a request-index buffer does not compile another kernel.

## Head cache page strides

`store_kv_cache` accepts dense token-row destinations and page-major
`[pages, rows, heads, dim]` destinations. Page-major fields may share a plane:
a slot resolves to its page at the field's page stride, then its row at the
row stride. K and V keep separate pointers and strides so sibling fields
and padding remain untouched.

## Ascend NPU host cache transfers

`host_transfer.transfer_cache_blocks` supports compact Host L2 and retraction
snapshot transfers on Ascend NPU without mapped-Host zero-copy kernels:

* Under `backend="auto"` (`--kvstore-io-backend kernel`, the default), NPU
  selects `HostTransferMode("staged_dma", layer_ready=False)`. For each active
  cache group in `(geometry_offset, num_geometry_rows)`, `HostTransferGeometry`
  merges contiguous Host field intervals into minimal disjoint spans once per
  slice. On D2H, `stage_cache_blocks` gathers a chunk of scattered Device
  fields into a bounded HBM `StagingBuffer` (default 64 MiB each for write
  and load staging in `HostCacheExecutor` — 128 MiB of staging HBM per rank by
  default, with direct `StagingBuffer()` defaulting to 32 MiB — all
  overridable via `TOKENSPEED_NPU_HOST_STAGING_BYTES`, grown only if a
  single block exceeds that floor) in the exact compact Host block layout, then
  submits one batched SDMA copy (`aclrtMemcpyBatchAsync` via `libascendcl.so`,
  chunked to 4096 entries with `aclrtMemcpyAsync` fallback when the batch
  symbol is absent). H2D reverses the order per chunk. For both single-stream
  and ring execution, chunk block capacities are bounded by a per-chunk
  descriptor budget (`1536 // len(spans)` so each chunk emits at most 1536
  descriptors across disjoint spans) and rounded down to a multiple of the
  group's Host packing when at least one full pack fits so LCM blocks stay
  coalesced across chunk boundaries.
* `StagingBuffer(...)` creates a single-stream FIFO buffer, while
  `StagingBuffer.with_stream_ring(ring_size=..., ...)` opts into a private
  stream ring on Ascend NPU (rejected on non-NPU devices).
  * **Queue spreading**: staged chunks round-robin across the ring to spread
    descriptor queue depth against Ascend's 2048-SQE per-stream hardware queue
    (inheriting caller priority when `stream_factory` is supplied).
  * **Ordering**: inter-stream `Event`s serialize chunks on the shared HBM
    staging buffer and fence the ring tail back onto the caller stream
    (resolving `current_stream(device)` when `stream=None`).
  * **Failure recovery and buffer replacement**: if event chaining fails, the
    last ring producer stream is synchronized directly; if that drain itself
    raises, the buffer is marked unhealthy so subsequent loads and commits fail
    closed before overwriting block-ID metadata. Growing or replacing the
    backing staging tensor drains any active ring producer stream first, while
    same-size reuse stays asynchronous.
* For `staged_dma` H2D loads (independent of `ring_size`),
  `staged_layer_chunks` partitions layers into two fixed monotonic stages: the
  first 2 layers (`[0..2)`) followed by one coalesced bulk pass for layers
  `2..N` (`[2..N)`). The leading 2 layers land promptly to give idle-pipeline
  forward compute a two-layer overlap window, while coalescing the remainder
  into a single bulk pass keeps SDMA descriptor count and submission latency
  stable across load scales and preserves strict layer ordering for
  `layer_done_events`.
* Under `backend="dma"` (`--kvstore-io-backend direct`), NPU submits expanded
  ranges directly through `ascend_memcpy_batch_async` instead of per-range
  PyTorch tensor slicing, using zero AI Cores.
* `stage_cache_blocks` keeps slice bounds, group ids, chunk offsets, block
  counts, and block strides as runtime `do_not_specialize` arguments with
  64-bit scalar base offsets plus 32-bit in-tile lanes and a bounded program
  grid (`TOKENSPEED_NPU_HOST_CACHE_GRID_CAP`, default 32). Only `DIRECTION`,
  `USE_WORDS`, and `BLOCK_SIZE` (16 KiB for 4-byte aligned word copies, 4 KiB
  for the unaligned byte fallback) are compile-time constants; alignment is
  resolved on the host per geometry slice so the hot path has no inner-loop
  alignment branch and varying batch sizes, layer slices, or cache recipes do
  not trigger recompilation after startup warmup.
* In `HostCacheExecutor`, write and snapshot-store transfers share a 64 MiB
  `StagingBuffer.with_stream_ring(ring_size=8)` (pre-warmed at startup with
  default-priority streams and ordered with `write_stream` via ring events),
  and load and restore transfers share a 64 MiB
  `StagingBuffer.with_stream_ring(ring_size=8)` (pre-warmed at startup with
  `load_stream_priority()` streams and ordered with `load_stream` via ring
  events). Both buffers are allocated inside
  `memory_saver_adapter.region(tag="kv_cache", enable_cpu_backup=False)` so
  colocated RL `pause("kv_cache")` releases staging HBM without CPU backup,
  while static geometry and block-ID metadata remain in
  `named_region("cache_transfer")`.


On Ascend 950, monolithic arena clears across groups share one launch.
A step uploads validated page IDs and per-group field-table addresses, then
tiles over just those pages on the clearing stream. All offsets are in bytes.
The arena owns the field tables for the lifetime of its backing allocation.

## Huffman coding for byte pages

`kvcache.huffman` provides three registered operations for packed KV batches.
The caller owns all device buffers, including table storage. Each operation
uses the current stream. Complete a write before publishing its slot and
retain the writer's table and any raw tail until the last reader finishes.

* `kv_byte_histogram` **adds** one count per byte to an `int64` tensor shaped
  `[2, layers, channels, 256]`. Zero the counts before the first batch.
* `huffman_lookups` builds CPU `int32` tables from right-aligned `uint16` codes and
  `uint8` widths, with one complete prefix code per group. Each encoding entry
  stores the length above bit 15 and the code below it. Each 11-bit lookup
  yields the length above bit 7 and the symbol below it.
* `huffman_encode` writes a slot and, on overflow, a raw tail.
  `huffman_decode` restores both keys and values in the requested layer range.
  It leaves the other layers untouched.

A `uint8` page has shape `[2, layers, tokens, channels]` in contiguous K then V
order. The leading batch dimension may have a larger stride. Channel groups
have shape `[2, layers, channels]`. The group IDs, tables and stored pages are
trusted inputs and must belong to the same pool. All buffers are disjoint.
Pages and slots use 64-bit base offsets. The kernels allocate no GPU tensors.

Each layer of keys or values forms an independent field. A field of B bytes
uses W = ceil(B / 512) streams. Stream j codes positions j, j + W, ... in
most-significant-bit order with zero padding to a 32-bit word. The encoder
appends up to two symbols per stream at a time. An unpaired final symbol
contributes only its own bits. The decoder checks for a refill once per pair,
then advances by the actual code length after each lookup. The first
`int32` in a slot is the total number of used words, followed by the start
word of each stream relative to the slot base. The directory doubles as
temporary space for the length scan. The slot must hold the directory, and
one page must fit a single scan with at most 65,535 streams.

A zero first word marks raw storage. All bytes after that word hold the
beginning of the page, up to the page size. For slots shaped `[pages, words]`,
reserve contiguous `uint8` tails of shape
`[pages, max(0, page_bytes - 4 * (words - 1))]`. Only raw pages use them.
This representation has no embedded pointers or device-specific addresses.

### Moving Huffman pages

`huffman_fields` gathers one cache group's byte fields by Device block ID.
Its input descriptor lists each field's block-zero offset and stride in bytes
in K then V order. The inverse operation scatters only the requested layers.
A Device block holds the same number of codec pages as a Host block.
Wide fields use larger tiles to share each field address lookup across
more bytes. The tile size depends only on the field layout.

`huffman_host` copies the used words of each slot and accesses a separate
tail only for a raw page. A write program copies the same tile index in
the slot and, for a raw page, the tail. The larger region determines the
number of tiles per page. Reads use the stream directory to fetch just
the selected layers. Keep slot-relative offsets intact through decoding.
Parent rows and tails can have trailing padding. The tail ID slice can start
at any block boundary without specializing on its pointer alignment.
The Host block ID is one-based and the tail index is zero-based. The pool
owner validates and pins the mappings for the lifetime of the transfer.
Do not read the marker as a completion flag. Wait for stream completion
before consuming a slot or recycling its tail.
