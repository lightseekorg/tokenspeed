# QSA on T-HEAD PPU

## Sparse attention

`--qsa-backend auto|fa3|tilelang` selects the attention kernel for both
target and draft. Index precision and block selection are independent.
An explicit choice must match any
`TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_SPARSE_ATTENTION` override.
Unsupported layouts and build errors then surface directly.

### FlashAttention

The SDK provider supports 256-wide heads, 1–32 query heads per KV head,
and BF16 or FP8 E4M3 caches. It accepts strided KV storage with a contiguous
head dimension and 16-byte aligned base addresses and outer strides.
It discards non-positive slots and returns zero for a row with no valid key.
With FP8 caches, the attention kernel converts BF16 queries to E4M3
at unit scale and uses scalar descales for keys and values.

For small BF16 batches, splitting long sparse rows across more blocks
increases parallelism. This can change softmax rounding while preserving
the selected slots.

### TileLang

Automatic dispatch prefers TileLang for eligible unit-scale FP8 layouts.
It uses FlashAttention for other layouts or if a TileLang kernel fails
to build. Device execution errors propagate.

Decode warmup uses the same selector and launch configurations as serving.
It links each selected attention and preparation pair once per device while
the compiled attention remains cached.

Queries in a group share KV reads only within a request. A visibility mask
preserves each query's causal tail and repeated slots.

For larger FP8 verify batches, TileLang can group a request's queries
to reuse overlapping KV reads. Grouping can change softmax rounding.
The last split resets its counter for reuse on the same stream. Each
captured graph owns its counters.

## Block scoring and selection

On PPU 1.5, the FP8 E4M3 logits kernel handles uniform runs of at least
three queries per request with four 128-wide query heads, one key head and
a page size divisible by 32. Each warp loads 32 keys once for up to four
queries from the same request. Selection uses each row's own valid length.
Shorter and ragged runs retain Triton scoring.

The vectorized top-512 selector bins contiguous FP32 logits by their high
bits and resolves the cutoff bin with the original FP32 scores. Strided
inputs and large cutoff bins use exact selection over the valid columns.
NaNs rank above finite scores. Ties can return different valid block IDs.

### Compact QSA index

On PPU, the optional FP8 index stores both normalized, rotated queries and
compressed keys directly in E4M3. Raw keys and verify staging retain their
original precision. This choice is independent of the attention KV dtype.

### Streaming block selection

On PPU 1.5, HGCC can fuse BF16 or FP8 E4M3 block scoring and candidate
collection for four 128-wide query heads, one key head and top-512. The
32-key bulk load requires a page size divisible by 32. FP8 collection loads
64 keys per panel when both the page size and key-pool capacity are multiples
of 64. The final physical page may be partial.
Uniform and ragged request runs share K within 32-query tiles. Ragged groups
start at tile boundaries or ownership changes, using the existing request IDs
without a separate grouping buffer; sampling, collection and repair use the
same boundaries. For a one-row page table, the native PPU kernel infers the
full request width when the caller omits the hint. Portable Triton streaming
uses one query per group in this case.
Explicit `stream` can use this kernel for one query
and a workspace holding just one row: 64 bytes per 256 columns (rounded up),
8 bytes per candidate for at least 1,024 candidates, and 8 bytes for counters
and threshold. The output is separate. Automatic dispatch estimates the benefit
from score volume, query-tile utilization and K reuse across a request.
For PPU top-512 prefill in `auto` mode, when physical slots are materialized
after selection, the 32 MiB streaming budget can grow up to the smaller of
the logits budget and the slot matrix size. This lets more queries from
each request share a scoring pass.
The fused scorer reuses each query tile across eight sampling intervals and
prefetches the next key tile while collecting candidates for the current tile.
One thread block per row selects the final candidates. Rows whose candidate
count cannot certify top-512 still use exact recovery.
Automatic dispatch warms the HGCC module only for compatible inputs. If the module cannot
be built or loaded, `auto` keeps the score-tile or logits path within the
workspace budget, or uses portable streaming. Restart the worker to retry
the build after repairing the toolchain. Explicit `stream` reports a load
failure for an otherwise eligible fused call. Kernel execution errors propagate.

The other BF16/FP16 top-512 streaming path materializes FP32 scores in a
reusable row tile. If neither implementation fits the workspace, the portable
streaming kernel selects blocks without allocating a global score buffer.

On PPU, the Triton scorer can share key tiles within each request.
The group size must divide the request width. Ragged runs with no known
width use one query per group. Warmup covers all selectable group sizes.
