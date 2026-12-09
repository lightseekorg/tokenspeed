# DeepSeek V4.1 indexer scores

Staged prefill prepares index Q and head weights before `index_topk`, while
decode can pass `IndexQueryInput` to defer preparation to the scorer. The
native Blackwell kernel applies RoPE to Q, packs it as MXFP4 and rounds the
scaled head weights once to BF16. A Reindex window can use the same rounded
values for Full or native sparse scoring.

The native Blackwell DeepGEMM indexer writes BF16 logits and passes BF16 rows
through masking, alignment, candidate gathering, and DeepSelect. Full dense and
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
Canonical replicated-cache prefill scores densely: the runtime batches request
windows, and splits a request whose own logits exceed the budget, so one call's
BF16 logits stay within `TOKENSPEED_PREFILL_INDEX_LOGITS_MB` (10 GiB by default,
`index_logit_rows`); scoring only checks that bound. DeepSelect reads the MQA
view's [0, end) using the padded row stride; dense Full, including
candidate-source Full, does not copy a cleaned matrix and sets invalid pages
inside [0, end) to -inf in place (`mask_invalid_pages`). The sparse candidate
scorer already produces BF16 logits.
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
buffer with exclusive row ends, avoiding another alignment copy. Candidate
block reduction similarly initializes only live blocks and their final aligned
segment, and native selection uses the valid block counts. The full-width
cleaner and generic score-preparation helpers retain their existing contracts.
Paged Full without prepared blocks skips that copy, as dense Full does: it
sets invalid table pages inside [0, end) to -inf in DeepGEMM's own rows
(`mask_invalid_table_pages`) and selects from them at the cleaned copy's
padded width. It keeps the cleaned copy when DeepGEMM's row stride misses
DeepSelect's input alignment. The cleaner remains for prepared blocks.
The mask runs one program per row and 1024-page chunk, so a long row's
pages are checked in parallel rather than by one looping program.

Each native selection tile finishes in one kernel (`finish_write_selection`):
the filter and position sort of `finish_selection`, the output copy and
counts of `write_selection`, and, when the caller passes `SelectionSlots`,
the `global_slots` lookup. A candidate-source pass finishes its row and block
picks in the same launch, on separate programs. Native sparse Reindex skips
the candidate mask: rows whose candidate pool fits the selection width were
not scored, and the kernel takes such a pool whole, as the mask's equal 0.0
scores did; scored rows are read only on [0, end). DeepSelect does not run
its NaN check on rows that short, so their uninitialized logits are never
inspected. Rows, lengths, candidate blocks and slots stay bit-identical to
the separate finish, write and slot passes.

Candidate block maxima remain FP32, with the existing newest-block pinning and
logical-position mapping. Converting BF16 scores to FP32 for this reduction
does not recover precision lost when the producer wrote BF16. Equal BF16
scores may select different valid boundary ties from an FP32-score Top-K.
Correctness checks therefore compare selected score multisets against the
same BF16 input, while model-quality checks must assess the precision change
separately. The Hopper score producer retains FP32 output.

Blackwell with DeepGEMM and DeepSelect, and Ascend 950 with DeepGEMM, support
batching MXFP4 prefill queries across requests. The dense scorer packs each
request's keys once per batch and passes its own K range for each query.
On Ascend, optional DeepSelect reads BF16 logits up to the query's exclusive
end and returns its picks in ascending index order. Only holes in visible
pages need masking. The adapter keeps that order when it removes masked picks,
pads the tail with `-1` and writes the valid count. Without
DeepSelect the Torch selector also needs the unused tail masked. Sparse
Reindex scores only candidate blocks and maps its picks back to logical IDs.
Hopper and portable scorers retain per-request windows. Cache planning uses
the same capability check as window merging.

Dense prefill scoring packs each request history's pages and row starts once
per `IndexMetadata`, keyed by table width, so layers sharing the metadata reuse
them. Dispatchers build their dense signatures through the cached
`dense_format_signature`. A warmup launch of `finish_write_selection` compiles
the specializations serving reaches from that launch's score dtype: Full with
and without a candidate pool at each pool block width, Dense Reindex, and BF16
native sparse Reindex with and without unscored short rows. A launch with slots
also compiles the slot-free variants and both compression ratios.

## Device verification budget selector (`select_verify_budget`)

`dsv41.select_verify_budget` evaluates `VerifyBudgetPolicy` directly on GPU for a
decode batch (`request_slots`, `seq_lens`, `latest_scores`) against the bucket's
installed `VerifyCalibration` regions (`profile_ranges`, `profile_native_ms`,
`profile_capacities` descending, `profile_step_ms` pre-offset by `policy_ms`).
The single-CTA Triton kernel checks context bounds at
`max(seq_lens) + context_advance`, rejects non-finite slot scores or non-positive
contexts back to `padded_bs * verify_width`, computes sorted survival rewards in
FP32, and writes `(selected_q, min_ctx, max_ctx)` as three `int32` scalars without
per-step host score transfers. Runtime batch size, context advance, and profile
dimensions stay unspecialized (`do_not_specialize`), while `latest_scores` slot
indexing uses 64-bit offsets.
