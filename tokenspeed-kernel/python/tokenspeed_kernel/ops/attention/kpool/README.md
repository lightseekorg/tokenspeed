# KPool attention kernels

KPool selection scores compressed index keys, selects logical pools, expands
each selected pool into raw FlatKV slots, and appends the visible incomplete
pool tail.

The GLM-5.3-Flash specialization has fixed geometry:

- 32 query heads with head dimension 128
- 4 raw tokens per compressed pool
- 16 compressed rows per index-cache page
- 512 selected pools
- BF16 queries, signed BF16 or FP32 head weights, and scaled FP8 E4M3 keys
- weighted per-head ReLU scoring and global FlatKV-slot output

## Prefill selection

DeepGEMM scores one row per completed pool, so the DSA selector's
request-relative offsets are the pool IDs. The expansion returns global
FlatKV slots that prefill attention and subsequent MTP steps can reuse.

The hybrid Gluon implementation keeps one orchestration path across AMD
architectures. The architecture backend supplies two stages: scoring through
either the request page table or the precomputed physical-slot plan, and the
architecture's top-k over logical columns.

Every query row's pools are scored in one window and selected once, so no
per-window selections are merged. Rows of at most 2048 pools fold signed head
contributions in logical head order and take the portable deterministic sort,
which keeps ascending pool ids for equal scores. Longer rows take the scorer's
tree head reduction and the architecture's top-k (on GFX950 the sampled
one-pass selector once the window reaches 65536 columns); a Gluon emit pass
turns the selected columns into pool ids and drops ranks past a row's
selection and pools with non-finite scores. Pool-to-FlatKV expansion stays
portable Triton. The window spans the batch's longest prefix rounded up to
one of four widths per power of two, which bounds the compiled variants of
the width-specialized stages while wasting at most a quarter of the logits
columns; the scorer writes, and the selection reads, only each row's own
pools. The portable path's `chunk_pools` does not apply.

GFX950 scores a block of query rows per program, sharing each gathered key
tile across them. For more information, see
[gfx950 KPool prefill scoring](../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md#gfx950-kpool-prefill-scoring).
GFX1250 uses Wave32 WMMA-v3 scoring and its Wave32 radix selector.

Production prefill supplies `pool_workspace_slots`, `row_starts`, and
`row_ends`. These tensors preserve request-local logical pool order while
addressing physical cache rows directly. The eager-only compatibility path
reconstructs request IDs and causal lengths and scores through the index page
table.

Query rows are tiled, in even tiles, under `max_logits_bytes`. The cap includes
the persistent sort or selection buffers as well as the logits; one row
remains legal when its workspace exceeds the cap.

The startup's dummy extend has no prefix, so its rows sort at one window
width. Under kernel warmup the selection also runs its first row tile, into
scratch, through every sort width and the top-k path it did not take.

## Decode selection

The dense decode scores each query row's visible pools into an FP32 row as wide
as the static pool bound, then selects `topk_pools` of them. On SM 10.0, 10.3
and 10.7, when `topk_pools` is a multiple of four, it selects with the DSA
family's [GVR top-k](../dsa/README.md#gvr-top-k) (`gvr_decode_topk`), which reads only
each row's pools; its launch plans follow
the row count and that static width, as for the DSA decode leaves. Elsewhere it
takes the architecture's bounded logical selector or `torch.topk`.

GFX950 (32 index heads, 1 to 8 query rows a request, ReLU scores) takes the
Gluon decode selection instead (see
[gfx950 KPool decode selection](../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md#gfx950-kpool-decode-selection)):
a scorer that splits the batch's index pages over the whole GPU
and reads each page once for all its request's rows, the DSA decode top-k
over the rows' pool counts, and a Gluon expansion. Its scorer also scores one
part of each request's index pages (pages `i, i + n, ...`) with the whole
row's scores, for splitting a selection over ranks.

## Selection split over tensor-parallel ranks

Attention-TP ranks hold the same index cache and queries, so the runtime splits
a selection over them instead of repeating it. Two pairs of entry points serve
that, alongside the fused `kpool_prefill_topk` and `kpool_decode_topk`:

- `kpool_prefill_select_pools` returns the planned prefill selection as
  request-local pool ids, before `kpool_expand_pools` maps them to FlatKV
  slots. A leaf must select each row from its own inputs and the batch's
  `max_num_pools` (the scoring windows) alone: any subset of the rows selects
  what the whole batch selects for them. The runtime selects a strided share
  of the rows on each rank and all-gathers the ids, a quarter of the expanded
  slots' bytes.
- `kpool_decode_select_candidates` keeps one part of every decode row's pools:
  part `p` of `P` scores the row's index pages `p, p + P, ...` and returns its
  `topk_pools` best pool ids with their FP32 scores. A leaf must score a pool
  as the whole-row selection does, so the best `topk_pools` of all parts'
  candidates (`dsa_merge_candidates`) are the row's selection;
  `kpool_decode_expand_pools` expands them. The portable leaf scores the part
  through a table of only its pages, with the part's share of the static
  context bound as its score width, and selects as the dense decode does;
  the gfx950 leaf runs the Gluon decode scorer over the part's pages.

Both splits select the same set of pools as the unsplit selection, except
pools whose FP32 scores tie a row's `topk_pools`-th within rounding: the gfx950
scorers round a row's scores with its place in a tile, so such pools may swap,
as they already do between devices and runs of an unsplit selection (about
one pool in one row of a thousand on random keys). Neither split fixes the
order of a row's pools, which the radix selectors emit in a run-dependent
order.

## Hy4-flash compressed KPool

`hy4_compress.py` provides Hy4-flash's 4:1 gated group pooling
(`hy4_pool_group_keys`), interleaved 3D M-RoPE (`compute_hy4_mrope_cos_sin`,
`apply_interleaved_rope_last_dim`), and masked FP8+scale scatter writes
(`hy4_quantize_and_store_index_k`) into the paged index-K cache with raw int32
scale bit stores and runtime page-count / stride arguments.
