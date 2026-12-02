# Stop conditions

`apply_stop_conditions` validates tensors and dispatches the in-place update
through `metadata / apply_stop_conditions`. NVIDIA, AMD and Ascend retain the
portable Triton leaf; higher-priority Ascend plugins can override it. CPU retains
the scalar reference. Device leaves accept the public function's ten tensors
followed by `num_extends`, `num_prefill_outputs`, `decode_width` and `padding_index`,
all passed positionally. Device leaves must preserve EOS, token budgets,
speculative width truncation, stopped requests, unfinished prefill and padding
semantics, without host tensor reads during graph capture or replay. Every row
also gets its `request_ends` entry: `REQUEST_ENDED` once the device ended its
request (in this forward or an earlier one), else 0, padding included. A commit
that defers decode state raises a row whose state it could not complete to
`REQUEST_ENDED_INCOMPLETE`; the control plane publishes such a state only on
`REQUEST_ENDED` and stops on the incomplete report.

# Block-table rows

`expand_block_table_rows` rebuilds the scheduler's block-table rows on the
device from the span each row uploads: null holes (0) before it, its entries,
and -1 padding after. A sliding-window row at a long context is mostly holes,
so the bridge uploads spans instead of whole rows. CUDA and Ascend run the
Triton kernel, whose programs stride over a row's tiles; other devices run
the same fill in tensor ops. The reference is `torch_expand_block_table_rows` in
`numerics/torch/metadata.py`.

On Ascend, `prepare_decode_tables` uses 128-entry table tiles for a single
batch row. For larger batches, it rounds the table capacity up to a power
of two and clamps the tile size to 128–256 entries. Write-location tiles
follow the verify width with the same rounding, clamped to 8–64 entries. The
launch covers both tile ranges. Each program writes at most one location
tile, including when the verify width spans more tiles than the table.

# Last accepted rows

`gather_last_accepted_rows` copies each request's last accepted row out of a
verify batch of `rows_per_request` rows per request: row `r *
rows_per_request - 1 + accepted`, the accepted count clamped to the request's
rows and the row clamped into the batch. CUDA and Ascend run one Triton
launch over requests and column tiles. Other devices run the same arithmetic
as tensor ops. A drafter seeds its next proposals from these rows.

# K-row lengths

`expand_k_row_lengths` writes a k-token verify's per-token rows from the
request lengths in one launch: the indexer's context rows (each request's
length repeated `k` times) and the sparse decode core's causal KV rows (row
`t` of a request sees `length + t - (k - 1)` tokens, clamped at zero). CUDA
and Ascend run the Triton kernel. Other devices run the same integer
arithmetic as tensor ops.

`expand_k_row_requests` writes the same verify's rows for a KV parallelism
(KVP) indexer in one launch: every row's request and its causal end
`length + t - (k - 1)`, not clamped, so a row past a short request keeps a
non-positive end.

# Block-end lengths

`broadcast_block_lengths` serves a block drafter's draft decode, where every
query row of a request has the same cache length. It clamps each request's
block-end length to `[low, high]` and writes it to the per-request row and to
each of the request's entries; a block-causal draft's entry `e` of `n` gets
`n - 1 - e` fewer tokens. CUDA and Ascend run one Triton launch for both.
Other devices run a clamp and a copy or subtraction.

# Decode tables and write locations

`prepare_decode_tables` refreshes page tables and write locations once per batch.
The Torch implementation gathers each request's pages along its own table row,
keeping page holes and padded requests zero. Positions and physical-slot
arithmetic use int64; destinations retain their existing integer dtypes and
storage addresses. Query width changes the columns gathered for each row and
does not introduce per-request Python work.
