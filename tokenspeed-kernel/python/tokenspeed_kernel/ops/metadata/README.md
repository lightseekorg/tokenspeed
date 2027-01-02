# Metadata operations

## Stop conditions

`apply_stop_conditions` validates tensors and dispatches the in-place update
through `metadata.apply_stop_conditions`. NVIDIA, AMD, and Ascend retain the
portable Triton leaf; higher-priority Ascend plugins can override it. CPU retains
the scalar reference. Device leaves accept the public function's ten tensors
followed by `num_extends`, `num_prefill_outputs`, `decode_width` and `padding_index`,
all passed positionally. Device leaves must preserve EOS, token budgets,
speculative width truncation, stopped requests, unfinished prefill and padding
semantics, without host tensor reads during graph capture or replay. Every row
also gets its `request_ends` entry: `REQUEST_ENDED` once the device ended its
request (in this forward or an earlier one), else 0, padding included; the
control plane publishes a deferred decode state only on `REQUEST_ENDED`.

Masked gathers use an in-range input address for inactive lanes, including
the short prompt-length slice and the packed output tokens. Predicated
slot writes retain the original indices so gather substitutes never
alias a live request's stopped state.

## Accepted frontier

The frontier advances each live slot by its extend input length or its
accepted decode length. On Ascend, a device branch skips padding rows
before computing a cache address, so they cannot access the cache or
alias a live row's update. The update stays on the execution stream for
graph capture and replay.

## Block-table rows

`expand_block_table_rows` rebuilds the scheduler's block-table rows on the
device from the span each row uploads: null holes (0) before it, its entries,
and -1 padding after. A sliding-window row at a long context is mostly holes,
so the bridge can upload the spans. CUDA and Ascend 950 use Triton kernels
to expand them. The Ascend 950 kernel bounds its reads to each row's stored
window. Other devices expand spans with tensor operations. The reference is
`torch_expand_block_table_rows` in `numerics/torch/metadata.py`.

When all groups requiring absolute rows already have full-width windows,
the bridge uploads their entries directly. This skips the per-row descriptors,
expansion kernel and separate device allocation for the expanded rows.

On Ascend 950, the scheduler bridge uploads compact spans when the caller
only needs device tables and the transfer saves at least 2 MiB, including
span metadata. One kernel expands all groups into their absolute device
rows. For smaller savings, host mirrors and other Ascend devices, the
bridge fills the shared pinned host buffer and uploads the absolute rows.
Groups requested in `compact_group_ids` ride the same upload without
expansion so decode backends can update persistent tables in place via
`update_windowed_page_table`.

## Last accepted rows

`gather_last_accepted_rows` copies each request's last accepted row out of a
verify batch of `rows_per_request` rows per request: row `r *
rows_per_request - 1 + accepted`, the accepted count clamped to the request's
rows and the row clamped into the batch. CUDA runs one Triton launch over
requests and column tiles; other devices run the same arithmetic as tensor
ops. A drafter seeds its next proposals from these rows.

## K-row lengths

`expand_k_row_lengths` writes a k-token verify's per-token rows from the
request lengths in one launch: the indexer's context rows (each request's
length repeated `k` times) and the sparse decode core's causal KV rows (row
`t` of a request sees `length + t - (k - 1)` tokens, clamped at zero). CUDA
runs the Triton kernel; other devices run the same integer arithmetic as
tensor ops.

`expand_k_row_requests` writes the same verify's rows for a KV parallelism
(KVP) indexer in one launch: every row's request and its causal end
`length + t - (k - 1)`, not clamped, so a row past a short request keeps a
non-positive end.

## Block-end lengths

`broadcast_block_lengths` serves a block drafter's draft decode, where every
query row of a request has the same cache length. It clamps each request's
block-end length to `[low, high]` and writes it to the per-request row and to
each of the request's entries; a block-causal draft's entry `e` of `n` gets
`n - 1 - e` fewer tokens. CUDA runs one Triton launch for both; other devices
run a clamp and a copy or subtraction.

## Causal window slots

`causal_window_slots` maps each query row's last `window` tokens to cache slots
through its request's page table, for a sliding-window read that takes explicit
slots. A `k`-token verify passes request lengths; prefill rows pass their own
lengths and page-table rows. NVIDIA and AMD GPUs run one Triton launch with one
program per row. Other devices use equivalent tensor operations.

## Decode tables and write locations

`prepare_decode_tables` refreshes page tables and write locations once per batch.
On Ascend, int32 page tables select a registered `metadata.prepare_decode_tables`
implementation (`npu_prepare_decode_tables` via `tokenspeed_kernel_npu` when
`flash_ops` provides `custom::npu_prepare_decode_tables`, falling back to the
Torch reference otherwise). Other non-CUDA devices call the Torch reference
directly.
The Torch implementation gathers each request's pages along its own table row,
keeping page holes and padded requests zero. Positions and physical-slot
arithmetic use int64; destinations retain their integer dtypes and
storage addresses. Query width changes the columns gathered for each row and
does not introduce per-request Python work.

## Engram seed validation

When Engram rebuilds a slot's accepted history, its device cache length must
equal the snapshot position or be one token ahead. An accepted tail
can be used at any position. The same Triton kernel on CUDA, ROCm and Ascend
checks that condition while reading the three lookbacks and computes the hash
IDs. Ascend uses unsigned integer remainder for the hash. GPUs use a
precomputed reciprocal and a high multiply. Both implement exact integer
modulo. An uncovered seed raises a device error which may surface at a later
synchronization and invalidate the device context.

After verification, the same Triton operation on Ascend and CUDA commits
each request's three accepted lookback IDs, seed flag and cache length.
On Ascend without a drafter, it also writes the sampled IDs for the next
forward to the request's slot. Only completing prefill requests have a
sampled row. Decode requests use their packed output span. Padding slots
receive no writes, and zero accepted inputs preserve the prepared history.
On uniform decode, `prepare_ngram_inputs` can also read raw token IDs
directly from a pool-indexed `future_inputs` table and write clamped model
IDs into `bounded_ids` in one launch.

### Ascend prefill setup

A packed extend or mixed batch uploads its request spans, stop criteria and
prompt/shifted token IDs together. One device operation stages these inputs,
refreshes logits rows and padding, resets admitted slots and binds stop criteria
only for changed owners. Decode rows retain their committed lengths. Each
upload owns its pinned source until the asynchronous copy completes.
Engram reads the raw IDs for lookbacks and hashes. The same operation writes
the bounded IDs used by the embedding to separate storage.

## Eagle chain draft step

`advance_draft_chain_step` ends one Eagle chain draft step in one launch: it
writes the step's ids (mapped through `hot_token_ids` when the draft has its
own vocabulary) into the verify window's column and, before another step,
moves every request's draft position and draft sequence length one token on.
CUDA and ROCm run one Triton kernel over the requests; the column, the batch
and whether a step follows are runtime arguments. Other devices run the copy
and the two adds it replaces.

## Deterministic draft publication

For a point proposal the draw is the proposed token itself. On CUDA and
ROCm, `publish_point_window` writes the next input window, the separate
draw record without the anchor, and the readiness bit in one launch.
The saved slots identify the requests that owned the draft. Live slots
are unique. Repeated trailing graph padding writes only the sink slot.
The writes complete together at the existing stream boundary. The bit
does not synchronize other streams. Invalid token IDs stay intact so a
handoff can detect them. Dense proposals keep their own draw records.

## Decode handoff and slot binding

`prepare_decode_handoff_chain` and `prepare_decode_handoff_nonchain` fold the
decode-step PD admission handoff into a single Triton launch on CUDA: candidate
proposal validation (dense `draft_probs`, point proposals, or sparse
`DraftTreeQ`), draw-record consumption, explicit anchor writes, readiness
clears, optional dirty-mask zeroing, and (when TP=1 passes
`DecodeHandoffIsolation`) in-place `invalid_drafts`, `force_single`, and
synthetic-acceptance updates.

`clear_verify_masks` zeroes both verify mask buffers in one launch on the step
following a handoff. `write_remote_spec_candidates` updates a remote landing's
candidate window, draw record, and readiness bit in one launch, and
`bind_sampling_scalar_slots` packs newly admitted slots' temperature, top-k,
top-p, and seed scalars into one pinned host-to-device transfer and one Triton
scatter launch. All runtime counts, offsets, and strides are non-specialized
arguments with int64 address math.

In `ops/attention/mla`, `scatter_slot_block_table_runs_pair` fuses two
append-only slot block-table run scatters into one launch, and
`refresh_decode_page_tables_2w2s` refreshes two compact windowed page tables
and two slot-gathered page tables in one launch.
