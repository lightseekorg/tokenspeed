# Sampling kernels

## DeepInfer discrete sampling

`plan_deepinfer(device, vocab, width)` in `sampling.deepinfer` selects the
`sampling/deepinfer_sample` operator. NVIDIA SM90 and Blackwell use
`cute_dsl_deepinfer_sample`; Ascend and AMD use `triton_deepinfer_sample`.
The portable implementation shares its math, Philox, integer draws and interval
pairing across Ascend and AMD. It does not invoke another sampling backend.
CuTe code is loaded only after selection. Triton is loaded through `_triton.py`.
The algorithms derive from DeepInfer revision
`cdd32f0ce5827ccdb817745d961d27c5353ec61e`; the upstream notice and Apache 2.0
license live under `thirdparty/deepinfer`.

The kernel takes contiguous FP32 `[rows, vocab]` logits, FP32 temperatures and
TopP, int32 TopK, and int64 seeds and logical positions. All vectors have `rows`
entries on the same device. Optional FP32 `max_gaps` supplies Min-P logit-gap
bounds; omission disables Min-P. `draft_probs`, `draft_ids` and `verify` must be
supplied together or all absent: FP32 `[rows, vocab]`, int32 `[rows]`, and bool
`[rows]`. The required `eos_token_id` is in `[0, vocab)`. Outputs are int32 token
IDs, FP32 probabilities and optional bool verification acceptance.

Inputs must exclude NaN and positive infinity. Temperatures are finite and
nonnegative; zero is greedy. TopK outside `(0, vocab)` disables TopK. Stable
logit order prefers the lowest token ID. TopP uses full-softmax integer mass
before TopK and Min-P intersect the retained prefix. Log-domain normalization,
explicit FP32 FMA, the fixed reduction order, and exponential coefficients
preserve the translated arithmetic. AMD uses native FMA and disables implicit
FP32 fusion. Ascend retains its compensated vector FMA.

Each emitted probability has integer weight
`min(floor(probability * 2**31), 2**31 - 1)`. Philox draws by rejection modulo
actual mass. Draft verification pairs intervals in the same integer prefix
tree. Draft rows must be finite and nonnegative, and their selected candidate
must be in range with positive quantized weight. Quantized row totals must be
at most 3,000,000,000 so signed int64 pairing products fit. Callers validate
externally supplied draft rows before staging them; kernels do not scan host
payloads. Inactive verification rows do not read their draft candidate.
An all-negative-infinity target row emits EOS, one-hot probabilities and false
acceptance. Zero-mass draft rows yield an invalid token and false acceptance
for caller isolation.

Vocabulary and verification mode are static; row count, seeds, positions, EOS
and filter values are runtime inputs. CuTe compiles ordinary and, when
`width > 1`, draft-aware variants during plan construction. Construct the plan
inside the CPU-backed `runtime_states` memory-saver region: the plan owns the
768-byte immutable exponential table and no process-global device cache holds
it. All invocation scratch is temporary. Ascend limits a call to 65535 rows.
CuTe vector loads require 16-byte aligned logits and draft rows when vocabulary
is a multiple of 8192. Global row and vocabulary offsets are widened before
multiplication, including the padded leaves of the integer tree. On NVIDIA,
`cute_dsl_deepinfer_sample` uses deterministic multi-CTA Split-V over static
16,384-column chunks (`S = ceil(vocab / 16384)`, independent of batch size)
with fixed split-order reductions and bounded ephemeral scratch so `rl-bitwise`
batch invariance and zero-byte memory release hold across all batch sizes.

`test/ops/test_sampling_deepinfer.py` checks filtered probabilities, fixed
upstream bit patterns and mixed verification. The `flat`, `grouped` and `math`
files beside it exercise both portable devices, graph replay, padded reads,
large offsets, runtime EOS and the complete fractional exponential grid.
`test/nvidia/ops/test_sampling_deepinfer_cute_dsl.py` checks CUDA alignment and
large row offsets. Target-device validation is required for each toolchain;
CPU collection or syntax checks do not establish numerical equivalence.

The runtime pre/post wrappers around `deepinfer_sample` dispatch through
portable registry ops in `sampling.deepinfer` (`triton` on NVIDIA/AMD in
`ops/sampling/triton/deepinfer_ops.py`, `torch` fallback on Ascend/CPU in
`ops/sampling/torch.py`): fused target score cast/penalties/bias/sanitize
(skipping `counts` and `logit_bias` loads per row when inactive), verify
metadata preparation, active-only draft probability gather, verify
finalization/count accumulation, and fused draft logit preparation/publication.
All batch/row/width/stride values are runtime parameters with 64-bit global
offset arithmetic (`test/ops/test_sampling_deepinfer_ops.py`).

## Packed grammar masks on Ascend

The sampler reads one int32 per 32 vocabulary IDs. The Ascend implementation
tests each bit on the vector cores and fills disallowed logits with negative
infinity. It uses only device operations during graph capture, so replay reads
the current mask even when the preceding batch allowed every token.

## CUDA fused top-k and top-p

The CUDA Top-K/Top-P apply stage retains its 128-thread FP32 reduction and
per-thread addition order, including when no tokens are cut. Its aligned
read loop is unrolled to issue independent loads earlier; it does not skip
renormalization or change the reduction tree.

The Top-P radix passes accumulate each bucket's mantissas with 32-bit shared
memory atomics. Each wrap of the low word increments the high word once.
The two words are read together only after the CTA barrier, so the global
histogram still receives the exact 64-bit sum.

The final block of each radix pass reuses shared memory for global bucket
counts, keeping the serial boundary search local and in its original order.
Only the first pass computes the full row total, used locally to set the
mass budget. It is not the denominator for normalization. The last pass
uses 1024 buckets for its 10-bit digit; the global row stride is unchanged.
The register budget targets four resident blocks per 64-warp SM. The
occupancy query still sets the grid from the device and batch shape.

With Top-K disabled, the three radix passes select by cumulative probability
mass, not by a fixed candidate count. During the first scan each group records
the highest threshold it meets using the first radix digit as a level.
The last block chooses the threshold at the bottom of the boundary bucket
and packs group decisions into a bitmap. Each group covers 128 probabilities.
The second scan skips groups strictly below it. This does not change the
histogram, rerun selection, or impose a capacity on winners.
Refinement cannot move the cutoff below this bucket, so
unmarked groups have no contributions. A marked group still uses the final
inclusive FP32 threshold, preserving all ties. The bitmap reuses the last-pass
output buffer. Unaligned inputs, incomplete 4096-value words and
uncut rows are processed without pruning.

During refinement each warp checks 32 successive iterations of its
grid-stride loop in one ballot and visits only the marked groups. The grid
targets at least four blocks per row when enough tiles are available to
spread uneven boundary hits across blocks.

One 128-thread block per Top-P row computes the normalization factor. Each
warp loads probabilities for up to two active bitmap words at a time, but
sums the first word before the second to preserve per-thread FP32 rounding.
Separate blocks then write every output position, including zeros. Both
kernels use the same row predicate.

Top-K uses the per-row rank and a fixed output stride of 128. Keys are
ordered by descending FP32 probability then ascending token ID. Each of 256
threads nominates the best key in a disjoint sample. The Kth nominee is a
safe inclusive bound: at least K distinct input keys are as good. A missing
nomination sorts last.

Each CTA scans disjoint 2048-token tiles after sampling. If a tile has more
than 128 qualifying keys, exact radix selection retains its best 128. Each
discarded key has at least 128 better keys in that tile, so it cannot win
globally. The row buffer has 128 slots per tile; no truncation by arrival
order, retry, or second dense read is needed. The final CTA selects the
exact requested rank using only this contiguous list. The apply stage sorts
its winners before the original FP32 Top-P prefix scan.

Each Top-K CTA clears its output tile as it collects candidates. In place,
a thread can clear the two aligned vectors it just consumed. For a tail or
an unaligned tile, all threads finish reading before any thread clears it.
The main stream owns Top-K rows through scatter, and the side stream owns
Top-P-only rows through writeback. Both wait for initialization and join
before the next consumer. Inside CUDA graph conditional-node capture
(`begin_capture_to_if_node`), `single_stream_fused_topk_topp` passes a null
side-stream handle so both paths stay on the active stream rather than forking
onto a side stream already captured by the enclosing graph. Greedy and uncut
rows remain untouched in place.
Out-of-place output must not overlap the input. Empty batches are a no-op.
The vocabulary must be nonempty.

The eager and captured paths use the same kernel boundaries. With PDL,
each consumer waits via `cudaGridDependencySynchronize()` before reading its
producer's output. `test/nvidia/ops/test_sampling_topk_sync.py` delays actual
candidate writes and checks each iteration for delayed writes, candidate
bounds, stable IDs, values and adjacent Top-P pointers. In
`test_sampling_topk_pdl.py`, a producer signals before replacing stale peaks
that would otherwise make the sampled bound exclude fresh winners.

## Direct-from-logits fused small-K sampling and chain verify

`fused_small_k_sample` and `fused_small_k_chain_verify`
(`tokenspeed_kernel.ops.sampling.fused_small_k`) avoid full-vocabulary FP32
probability materialization when rows use finite small Top-K
(`1 <= top_k <= 128`) on large vocabularies (`16384 <= vocab_size < 2**24`):

* **Candidate selection**: A disjoint stripe pass (`_small_k_bounds_kernel`)
  establishes a safe inclusive lower bound per row, followed by one vectorized
  `evict_first` scan (`_small_k_scan_kernel`) over BF16/FP16/FP32 logits into a
  compact per-row candidate buffer.
* **Exact `sample()` joint semantics**: `_small_k_scan_kernel` simultaneously
  reduces per-tile `(row_max, sum_exp)` so `_small_k_merge_joint_sample_kernel`
  computes exact full-vocabulary `(gmax, Z_full)` and evaluates
  `filter_apply_order="joint"` (`count(p > p_i) < k` and `sum(p > p_i) < p`)
  against true full-vocabulary probabilities (never substituting a
  candidate-only denominator). Surviving candidates are sorted by ascending
  token ID and sampled with Philox4x32-10.
* **Exact `verify()` Top-K-first then Top-P + sparse chain rejection**:
  `_small_k_verify_merge_renorm_kernel` applies Top-K first (lowest-index
  tie-broken, canonical one-hot for `top_k == 1`, selecting the maximum raw
  logit when `greedy_raw_logit_argmax=True` to match deferred large-vocabulary
  verification or FP32 probabilities otherwise) then Top-P renormalization
  over the `<= 128` candidates. `_small_k_sparse_chain_verify_kernel` checks
  acceptance and draws the residual `max(p - q, 0)` or bonus token using
  either dense `draft_probs` (`<= K` scalar 64-bit gathers) or sparse
  `DraftTreeQ` tables (`draft_q`, `draft_q_ids`, `draft_q_slot`,
  `draft_q_pos`, matching `chain_speculative_sampling_sparse_q` including its
  degenerate zero-residual target fallback), sorted in ascending token-ID
  order to match `_triton_chain_verify_sample`.
* **Zero-sync conditional fallback**: Rows with `top_k > 128` (including pure
  Top-P and unfiltered rows), tie overflow, or non-finite inputs set a
  per-row/per-request device flag handled by a single-CTA streaming fallback
  kernel without host synchronization, extra CUDA graphs, or `[rows, vocab]`
  FP32 scratch. All intermediate scratch tensors are fresh per-call allocations
  (graph-owned under capture, 0 bytes retained after memory release).
* Exposed as standalone registered Triton ops (`fused_small_k_sample` and
  `fused_small_k_chain_verify`) in `tokenspeed_kernel.ops.sampling.fused_small_k`.

## Pool-indexed verification

CUDA chain verification accepts optional `draft_pool_indices`, and Triton block
verification (`block_speculative_sampling`) requires `draft_pool_indices`, for
read-only slot-indexed proposal probabilities. Both preserve the acceptance
arithmetic and residual scan, replacing the batch gather with 64-bit row
addressing so every sampling backend (chain, block, synthetic, and full) reads
the proposal pool directly without a gather buffer.

For draft-probability chain verification at large vocabularies
(`vocab_size >= 32768` and `2 <= num_draft <= 8`),
`tokenspeed_kernel.ops.sampling.cuda.chain_speculative_sampling_target_only`
dispatches to a three-launch tiled Triton path (`BLOCK_V = 4096`) with PDL
synchronization and `evict_first` streaming loads instead of FlashInfer's
single-CTA-per-row loop. Launch 1 evaluates per-row prefix acceptance; launch 2
parallelizes per-tile `max(q - p, 0)` (or bonus `q`) mass reductions across
`(batch_size, tiles)` CTAs; launch 3 locates the winning tile and draws the
final token with 64-bit row/slot offsets and fresh per-call `tile_mass`
scratch, reserving `vocab_size - 1` for genuinely zero residual mass and
falling back on FP32 scan misses to the last positive tile and token. Because
every row reduces over fixed tiles independently of batch size, the path is
batch-invariant across all row counts. Smaller vocabularies and target-only
verification stay on the FlashInfer CUDA kernel.

When a `DeferredTargetProbs` descriptor accompanies `target_probs` (via
`try_verify_softmax_deferred` and `triton_large_vocab_softmax_deferred`),
greedy rows (`top_k == 1`) and uncut stochastic rows (`top_k > 128` and
`top_p >= 1.0`) skip writing dense FP32 target rows in softmax pass 2. Tile 0
records a compact per-row descriptor (`row_state` and `row_stats`) on device
while filtered rows materialize into `target_probs` for in-place Top-K/Top-P
renormalization inside the same single CUDA graph. Downstream chain
verification evaluates uncut rows on demand from BF16/FP16/FP32 `logits` (only
the `k` candidate scalars in launch 1, one accepted row in launch 2, and one
winning tile in launch 3), and resolves deferred greedy rows directly from the
recorded winning token ID without reading full-vocabulary target or draft
rows. Providing `deferred_target` enforces the tiled Triton contract and
raises `ValueError` rather than falling back to FlashInfer CUDA.

For finite top-k, Triton's `target_probs_from_pools` clears each tile of the
dense target row while selecting that tile's candidates. The next launch
merges candidates, applies top-p and scatters the normalized probabilities.
This keeps excluded tokens at zero when the output buffer is reused.

## Exact top-p sampling (`triton/topp_threshold.py`, `triton/gumbel.py`)

`top_p_thresholds_from_pools` finds each row's top-p nucleus: tokens ranked by
`logits / T` descending, ties by lower id, kept while the mass before them is
below `top_p` of the row. It returns the last kept token's scaled logit and id,
and `gumbel_sample_from_pools_in_nucleus` then draws the plain Gumbel-Max over
the kept tokens only, so the draw follows the nucleus distribution exactly,
whatever the top-p. It adds the noise to each token's score above that
boundary, so fp32 does not round the noise away when the logits are large.
(A sampler that retries a bounded number of draws from the whole row and then
takes the argmax over-draws the argmax when the nucleus holds little mass.)

1. Per 1024-token block: the block's max, its sum of `exp(s - max)` and its 32
   best tokens as rank keys (scaled-logit bits above the inverted id). Both
   signs of zero use the same key bits so ties match the sampler's float
   comparison.
2. Per row: the total mass, then each block's first 4 candidates and, if their
   mass cannot reach the target, all 32. Every token above the highest
   last-candidate key of any block is a candidate, so the candidates above
   that key are the row's exact top ranks. A candidate set whose mass cannot
   reach the target is not sorted.
3. Rare path, for rows whose nucleus reaches past the candidates (very flat
   rows, about 0.25% of rows of a 27B chat model at T = 1): a fixed grid
   builds radix histograms of each such row, one level per launch. Three
   levels walk the scaled logit's order-preserving bits (12 + 12 + 8) down to
   the boundary's value; two count the ids holding that value, so ties resolve
   by lowest id. Masses are 2**-40 fixed point added with integer atomics, so
   the result does not depend on the order programs add in; the first level
   sorts each block by bin and adds once per bin, since a flat row puts most
   of a block in one bin. Every row has histograms of its own (160 KiB, 40 MiB
   for 256 rows). The grid shares itself out over the rare rows: a few rows
   split their blocks over many programs each, and with more rows than
   programs a program takes several. A token adds at most 2**40 units, so
   vocabularies of 2**23 tokens or more are rejected: a row's total must stay
   within int64.

A row's boundary depends on that row only, whatever else is in the batch. A NaN
mass (a NaN logit) counts as zero, which keeps every key's bin in range. A row
whose maximum is infinite (an overflowing logit bias, say) has no finite
masses: its nucleus is its infinite tokens, set before the rare path. A row
without a finite logit keeps no token. The candidates sum masses in fp32, so a
token whose mass before it is within rounding of the target may fall on either
side of the boundary there.

## Packed probability sampling

`sample_probs` draws from already filtered and normalized FP32 rows.
`verify_packed_chain` verifies CSR-packed target rows against the draft laws
recorded when each proposal was drawn. Candidate column zero is the anchor;
target row `i` verifies candidate column `i + 1` against draft row `i`.
A request with `q` target rows verifies at most `q - 1` proposals and emits
one residual or bonus token. A zero-row padding request emits nothing.
The probability allocation may contain unused physical rows beyond the CSR
boundary. No such row, or bonus draft row, is read.

The row mapping and rejection rule follow
[DeepInfer's sampler](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/layers/sampler.py).
The CuTe implementation operates on normalized probabilities; its RNG and
FP32 scan have the explicit contracts described in the following paragraphs.

Verification accepts a proposal `x` when `u < min(1, p(x) / q(x))`.
At the first rejection it samples `max(p - q, 0)` normalized by
its total mass. A recorded `q(x) > reject_draft_prob_threshold` marks an
unavailable proposal and samples the full target law instead. When every
proposal passes, the last target
row supplies the bonus. For a zero-probability proposal, acceptance is one
if its target probability is positive and zero otherwise. The outputs retain
the fixed candidate width: `accept_length` includes the final token;
`accept_index` contains `request * width + column` for that output prefix
and -1 after it, while unused `predicts` entries are zero.

The NVIDIA CuTe leaf uses one 256-thread CTA per request. Threads sum the
vocabulary cooperatively, retaining the 1024-token tile masses in shared
memory. The inverse CDF uses those masses in the same FP32 order and only
rereads tiles containing a possible crossing. It selects the first strict `CDF > u * total_mass` crossing,
with the lowest-index argmax of the sampled weights as a roundoff fallback.
A genuinely zero residual mass falls back to the target's lowest argmax.
Proposal rows are read from the request-slot pool using `draft_pool_indices`;
the runtime does not gather a batch-sized copy of the dense proposal table.
Target-row and proposal-slot base addresses use 64-bit offsets, including
the scalar acceptance reads. Far-end tests cover acceptance, rejection, and
proposal sampling beyond 2^31 elements. Verification tests initialize only
the addressed rows and slots.
FP32 reduction order differs from CUDA/CUB and TileLang, so coins close to CDF boundaries
can select different ids. This is a probability-law contract, not bitwise
agreement with either implementation.

Random numbers use Philox4x32-10. The key is the low and high 32-bit words of
the request seed; the counter is `(position_low, position_high, rng_tag, 0)`.
The upper 24 bits of result word zero, divided by `2**24`, form a draw in
`[0, 1)`. `sample_probs` takes the encoded position directly. Verification
encodes local step `i` as `positions[request] + i * 10000019`, modulo `2**64`.
Depth streams are disjoint while a request's absolute-position span is below
10,000,019; the native V4.1 1M context window fits within this range.
Exported tags are `RNG_TAG_TARGET=0`, `RNG_TAG_DRAFT=1`, `RNG_TAG_ACCEPT=2`,
`RNG_TAG_REJECT=3` and `RNG_TAG_BONUS=4`. The one-row verify case uses the
bonus namespace too. This mapping is invariant to batch order, CSR packing
and graph padding; its random bits need not match TileLang's generator.

The compiled-function cache specializes only on device, operation, vocabulary
and candidate width. Row counts, CSR values and tensor strides are runtime
inputs. Warm the selected geometry before graph capture; replay uses the
cached executable. Launches use ordinary CUDA stream ordering with PDL
disabled, and CPU calls have no production fallback.

## Distributed argmax

`distributed_argmax` returns the greedy token of logits left sharded over the
vocabulary of a tensor-parallel group. Each rank reduces its shard to one
`(value, global id)` candidate per row, multicasts it as one 64-bit word
(`[ready flag | id | FP32 value]`) to slot `(row, band, rank)` of a
symmetric-memory buffer on every rank, waits for the group's slots of the
row, clears their flags, and keeps the largest value, lowest id on ties.
Values that never beat -inf (-inf, NaN) do not compete; a row with no
candidate yields 0.

Consecutive calls alternate between two slot bands, selected by a per-rank
`round_id` that each launch reads before any row is exchanged and advances
once after every row is done. A rank can only reuse a band after its peers
have read it, so back-to-back launches need no barrier. Every kernel sharing
one `DistArgmaxState` follows this band order, so their calls may interleave;
the group's ranks must issue them in the same order.

## Fused DSpark Markov step

A greedy DSpark walk proposes block position `k` as the argmax of
`round(base[k - 1] + round(embedding[prev] @ projection.T))`, where `prev` is
the token just proposed for `k - 1` (clamped to the embedding), the bias is
accumulated in FP32 and both roundings go to the logits dtype—the
unfused path's BF16 GEMM output and BF16 add. `markov_argmax_step` does one
position in one launch and writes the token into the next column of the
caller's token table, so the seven positions of a K3 walk are seven
dependent launches instead of about 50.

Inside the launch:

* Grid `(shard_rows / 64, ceil(rows / rows_per_cta))`, 256 threads. A CTA
  gathers its rows' latent vectors (one 1 KB row each at rank 512) into
  shared memory with `cp.async`; the row-tile count (8, 16, 32, or 64 rows per
  CTA) is a compile-time specialization.
* Each warp pair owns 16 projection rows and splits the rank dimension in
  two. Lanes load their projection words straight from global memory and
  multiply them by the latents with `mma.m16n8k16` (the projection rows as
  M, the requests as N). Both operands read the same permutation of rank
  columns, so each lane's loads are two contiguous 16-byte words per row.
* The pair adds its halves in FP32, rounds to the dtype, adds the base logit,
  rounds again, and keeps the best `(value, lowest id)` per request as one
  ordered int64 key; the CTA folds its keys into a per-row global key with
  `red.max`.
* The last CTA to finish (a global counter) reads the keys and runs the
  distributed argmax's handshake for every row on the state's slots, then
  resets the keys and the counter for the next launch.

The scratch is allocated and every specialization compiled by
`create_markov_argmax_workspace` before graph capture; each launch leaves the
scratch as it found it, so captured walks replay as is. Against the unfused
path the only difference is the FP32 summation order of the bias, which can
flip a BF16 rounding and so a near-tie. In-shard exact ties go to the lowest
id; `distributed_argmax`'s per-thread scan does not guarantee that.

## Greedy DSpark walk over vocabulary shards

`draft_markov_shard_keys` is one position of the same walk as a family op over
this rank's vocabulary shard. It records the previous position's tokens (the
anchors, or the decoded keys of every shard), adds their Markov bias to the
shard's base logits and keys each row as `draft_greedy_shard_keys` does, with
the top bit flipped so that an int64 MAX over the shards (the group's word
MAX, or a gather) is the greedy draw; `draft_markov_pick` decodes the last
position. The DSpark drafter's greedy shard walk is one step launch and one
exchange per position. The portable solution is the unfused gather, bias GEMM
and shard keys; gfx950 runs one Gluon launch (see the AMD ops README), whose
bias differs from the GEMM's only in its FP32 summation order.

## Sampled DSpark Markov step

V4.1 DSpark records each draft step's normalized FP32 distribution in
`RuntimeStates.draft_probs` for rejection sampling. A `top_k == 1` row records
a point mass at the canonical argmax. Other rows draw from the distribution.

* `dspark_markov_softmax` adds the bigram bias to the step logits, applies
  the request temperature, and normalizes the probabilities in FP32.
  It uses `torch.mm(..., out_dtype=torch.float32)` for BF16/FP16 CUDA inputs
  and an FP32-accumulating Triton fallback with IEEE dot products for FP32
  inputs.
* With fused in-place filtering outside bitwise envelopes, normalization
  writes greedy and unfiltered rows directly to
  `draft_probs[write_slots, step, :vocab]`. It records the block mass, maximum
  and lowest winning token ID in separate scratch because other tiles still
  need the softmax partials. This costs 12 bytes per padded tile per request.
  Only rows that need a cut go through `workspace.probs` and the filter.
* `dspark_probs_scatter_and_sample` records the remaining rows and their draw
  statistics, then samples from the completed table. Both kernels read
  the current filters on device on each replay. Vocabulary size and row
  alignment guide vectorized loads and stores, including the last masked
  tile. Misaligned views retain masked scalar access where required.
* Without direct recording, scatter records every row, reuses the softmax
  partials and draws from the filtered workspace. Both paths use 64-bit
  pool offsets, the same `Philox4x32-10` counter (`RNG_TAG_DRAFT`), and the
  strict `CDF > u * mass` rule with lowest-index argmax fallback. The draw
  writes `next_tokens_out[:, step]` and prefetches the next bigram embedding.

For direct recording (`record_uncut_rows=True`) on the CUDA matrix-multiply
path, `dspark_markov_sample_workspace` uses 2048-token vocabulary blocks
(`num_warps=4` with 128-bit vectorized loads on aligned BF16/FP32 logits and
proposal tables, and reciprocal multiplication in stage 2), allocates a
scalar boolean `any_filtered` flag populated during step-0 metadata gather, and
enables PDL handoffs between stage 1, stage 2, and the following filter.
Callers that own `base_logits` can opt into `dspark_markov_softmax_inplace`: on
aligned BF16 embeddings and FP32 or BF16 `base_logits` with pairwise-disjoint
step slices and DeepGEMM available, it accumulates the bigram bias into
`base_logits[:rows, step, :vocab_size]` in place via `cublaslt_gemm_nt` and
runs a read-only stage-1 reduction directly over `base_logits` (with FP32
accumulation in stage 1 and stage 2), eliminating the intermediate logit write
to `workspace.probs`. Because DeepGEMM caches one persistent cuBLASLt workspace
per CUDA stream, each capture stream must run an uncaptured launch first so
that workspace lands in `persistent_workspace_region()`. For native CUDA graph
conditional-node capture (`begin_capture_to_if_node`), direct-recording callers
can split `dspark_probs_scatter_filtered` (inside the `any_filtered` branch
with in-place Top-K/Top-P renorm) from `dspark_probs_sample_direct` (after the
branch) so uncut batches skip filtering and scatter on GPU without host
synchronization or extra graphs. The read-only `dspark_markov_softmax` entry
(and overlapping layouts) keeps `base_logits` unmodified via `torch.mm`.
Workspaces without direct recording (bitwise and non-fused calls) retain the
original 2048-token block geometry, `num_warps=4`, and reduction layout.
Large-vocab streaming loads and direct-recording stores use `evict_first` so
intermediate probability buffers do not thrash L2.

## Synthetic verify outputs

A benchmark run with a synthetic acceptance length `L` replaces each verify
row's outputs: the drafts `candidates[r, 1:L]`, then the target token, zeros
after them, the flat candidate index of each accepted token (`-1` past `L`)
and `L - 1` accepted drafts. The target token is either given per row or read
from the row's target predictions at column `L - 1`, and `L` past the verify
width counts as the width. One Triton program writes one row, so a captured
step pays one launch for the override; the CPU path is the torch reference.

For sampled verification, `sample_synthetic_targets` reads each request's
target probabilities at `L - 1` directly. Position-keyed exponential-race
sampling (`argmax_i p_i / E_i`, `E_i = -log(1 - u_i)`, equivalent to Gumbel-max
without log-probabilities) skips all-zero tiles, reduces candidates per
vocabulary block (1024-token tiles with 4 warps, with PDL handoffs when
enabled), then selects the winner. Its two launches use temporary block-sized
scratch rather than a full CDF; the ordinary verifier still runs before the
synthetic output override. When `deferred_target` is supplied, uncut rows
evaluate softmax on demand from `logits` and `row_stats`, greedy rows emit the
recorded winning token directly without reading logits or running RNG, and
filtered rows read `target_probs`.

## Large-vocabulary softmax (`triton_large_vocab_softmax`)

For vocabularies of at least 24,576 tokens,
`tokenspeed_kernel.ops.sampling.flashinfer.softmax` dispatches through the
kernel registry (`("sampling", "large_vocab_softmax")`) to
`triton_large_vocab_softmax` (`ops/sampling/triton/large_vocab_softmax.py`):
pass 1 computes per-tile `(max, sum_exp)` partials across `BLOCK = 8192` tiles
(`num_warps=8`, `evict_first` streaming loads),
and pass 2 reduces the tile partials per row and writes normalized FP32
probabilities with `evict_first` stores (returning `NaN` on all-`-inf` or
nonfinite rows, matching Torch and CUDA softmax). On SM103 GPUs, the two-pass
Triton kernel is faster than the
single-CTA CUDA `OnlineSoftmaxFusedKernel` (and its map-reduce tier) across
measured vocabularies from 32,768 through 129,280 and batch sizes from 16 to
640 rows (SM90 and SM100 shared-memory-cached rows at 32k–49k with >128 rows
were not separately benchmarked). Partial `[rows, tiles]` buffers are freshly
allocated per call (graph-owned during CUDA graph capture), so concurrent
streams never alias scratch and no device memory is retained after release.
Because every row reduces over fixed tiles independently of batch size, the
large-vocabulary path is natively batch-invariant across all row counts,
supports `skip_greedy_top_ks`, and honors PDL (`gdc_wait` before reading
temperatures, skip flags, or logits). Smaller vocabularies stay on the vendored
CUDA `OnlineSoftmaxFusedKernel` wrapper (`thirdparty/cuda/flashinfer_softmax.py`).

Dense FlashInfer block and synthetic verification can use `verify_top_ks`
for vocabularies of at least 65,536 tokens. Smaller vocabularies keep the
regular filter because in-place Top-K was slower at 32,768 tokens.
The two softmax passes also write greedy rows. Pass 1 stores each tile's
maximum and the bit pattern of the lowest matching int32 token ID in the
existing maximum and sum buffers. Pass 2 finds the lowest winning ID across
tiles and writes a one-hot row. NaNs cannot win. An all-NaN row has no
valid ID and remains zero. The alternative `skip_greedy_top_ks` mode still
leaves greedy outputs untouched. Both read the current limits on device
during graph replay.

`tokenspeed_kernel.ops.sampling.flashinfer.sparse_softmax_batch_invariant`
mirrors `softmax_batch_invariant` over sparse `[rows, K]` candidate scores
without materializing `[rows, vocab_size]` buffers: vocabularies of at least
24,576 tokens dispatch through `("sampling", "sparse_large_vocab_softmax")` to
`triton_sparse_large_vocab_softmax` (matching `triton_large_vocab_softmax`
0-ULP across 8,192-token tiles with zero persistent workspace), and smaller
vocabularies use the vendored CUDA `SparseOnlineSoftmax` kernel (matching
`OnlineSoftmaxFusedKernel` 0-ULP). At zero or underflowed inverse temperature,
both tiers collapse finite logits to `0.0` (exact uniform mass regardless of
magnitude) while keeping masked `-inf` lanes at `0.0` and propagating `+inf`/`NaN`.

On NVIDIA CUDA, `chain_speculative_sampling_sparse_q` (two-stage tiled chain
verify) and `block_speculative_sampling_sparse_q` (three-stage tiled Sun et al.
block verify for `N <= 32`) in `tokenspeed_kernel.ops.sampling.cuda` read
sparse `DraftTreeQ` tables directly with 64-bit pool addressing and `slot == -1`
sentinel semantics.

For chain and synthetic verification on vocabularies of at least 65,536 tokens
outside bitwise envelopes (and without output logprobs),
`try_verify_softmax_deferred` dispatches through
`("sampling", "large_vocab_softmax_deferred")` to
`triton_large_vocab_softmax_deferred`. Pass 1 is unchanged; pass 2 early-exits
non-zero tiles of greedy and uncut rows, reduces tile 0 into per-row
`row_state` and `row_stats` (`(gshift, inv_t, inv_sum)`), and materializes
dense FP32 probabilities only for filtered rows. When FP32 rounding leaves zero
positive residual mass after a deferred chain rejection, the verifier falls
back to the target distribution so it never emits a zero-probability or
grammar-masked token. All per-row descriptors and partial buffers are allocated
per call so no device memory is retained after release.

## Vocabulary-parallel top-k

`VocabParallelTopK` and ordinary sampling share the `vocab_shard_topk` entry.
Dispatch uses the requested mask, softcap and additional outputs. On
SM 10.0, 10.3 and 10.7, uncapped, unmasked pair output with at least 8192 shard
columns and `9 <= k <= 2048` uses GVR at any row count for BF16, FP16 and FP32;
narrower shards, `k <= 8`, and `k > 2048` stay on Triton. The lower cutoffs
(`n >= 8192`, `k >= 9`) are measured SM 10.0 / SM 10.3 performance choices,
while `k <= 2048` matches the validated GVR envelope. Hopper (SM 9.0) and
other architectures use the portable Triton implementation. GVR's underlying
prefill engine also has SM90 plans, but its vocabulary adapter has not been
validated on Hopper and is registered for SM 10.0, 10.3 and 10.7.

By default a NaN ranks above every number, as in `torch.topk`. With
`skip_nan`, `vocab_shard_topk` and `vocab_topk_merge` select as `argmax`
documents: NaNs left after the mask are no candidates, -0.0 ties with +0.0,
and a slot without a candidate gets value NaN and id -1. Only the Triton
kernels have this mode.

Candidate buffers and selection sizes derive from `k`. Each tile selects a
power-of-two candidate count, at least four for GVR's output alignment and
no larger than the padded tile width; the final kernel writes exactly `k`
pairs. Non-power-of-two `k` uses the same path.

Each GVR tile holds up to 32768 columns for 16-bit logits
and 28672 for FP32. For 16-bit inputs
the selection key encodes the scaled score, rounded to the logits dtype, and
the reversed local column index. For FP32 inputs GVR selects on the upper 24
bits of the ordered score. If it selected only part of the cutoff bin, the
remaining eight bits and the token ID determine which members survive.
When a block keeps every lane, the correction merges its candidates
incrementally instead of compiling one tile-wide sorting network.

The final kernel merges tile winners and writes descending scores and global
token IDs into the FP32 rows that the tensor-parallel all-gather consumes.
Lower token IDs win ties.

The fixed shard width and process PDL setting determine the GVR prefill plans.
Each GVR call prepares all three row tiers for that setting once, so startup
warmup compiles them regardless of the dummy batch size and later eager batches
and CUDA graph replay reuse them. Captured graphs retain their PDL setting.
Masking, softcapping before selection and full-logit outputs use Triton. The
ordinary sampler's 64/128-candidate selections use the same capability and
static shape rules.

## Full-vocabulary binary scores

`full_vocab_sum` folds `[rows, blocks]` FP32 partials in block order, starting
from block zero. Its Triton leaf parallelizes rows only. The block-sum-exp leaf,
Torch logarithm and tail logsumexp retain their arithmetic.
`full_vocab_head` combines the head gather and its explicit FP32 subtraction
form in one launch, including negative cross-entropy's sign-bit flip for
non-NaN results. Head and pack share that arithmetic, preserving Torch's NaN
representation as well as signed zero.
`full_vocab_pack` gathers the prediction row and writes the sampled ID, tail
bits, head IDs, head bits and private sampled-score bits in one launch. Both
helpers have Torch reference leaves; GPU dispatch uses the kernel registry.
The fused head and pack leaves are selected on NVIDIA. AMD keeps the Torch
leaves because its fused subtraction does not preserve Torch's exceptional
NaN payload/sign bits. The full-vocabulary output contract is unchanged.

Row counts and strides are runtime inputs; only vocabulary geometry, K and
subtraction form specialize the helpers. No helper keeps persistent buffers.
The full output/ownership contract is in
[full-vocabulary output](../../../../../docs/design/full-vocabulary-output.md).


### Selected full-vocabulary rows

Optional SM90/Torch 2.9.0 leaves defer exact head/tail scoring until GPU acceptance
and stop trimming are known. A fixed-size source-row mask preserves graph shapes;
blocks skip inactive rows without downloading a row count. The normalizer remains
available before sampling for scalar-logprob reuse. Raw logits are copied before
the sampler can overwrite them.

The CUDA Top-K keeps the matching Torch radix/gather/sort semantics. Tail head IDs
are a bitset loaded by the matching ATen max and sum reduction trees; the exp
transform is fused into sum loads. The final sum write applies CUDA `logf`, then
separately rounded addition and subtraction, without changing the reduction tree.
Its inputs are original logits; the full normalizer's `(row_max + log_z)`
addition also runs in this write, preserving the reference expression's rounding.
Head-bitset clearing and marking share a CTA. There is no probability-complement
tail and no row compaction that changes the reduction's launch geometry. Full-row scoring can
reuse Top-K's maximum, with a GPU first-index fallback for zero/non-finite values.
The copied PyTorch selection code and its license live under `thirdparty/cuda`.
For the build command and bounds, see
[Full-vocabulary output](../../../../../docs/design/full-vocabulary-output.md).

`full_vocab_pack` also accepts an absent materialized head and computes its
selected scores in the packing kernel. `FullVocabScores.logprobs` materializes
a head for inspection; normal packing avoids that launch and allocation.
Explicitly supplied head values still retain their original bits.


### Packed chain verification

The Triton CSR chain writer consumes native per-row decisions. The output
stays in request-major candidate-width storage; empty intervals produce zero
accepted length and the final live row always emits a bonus token. Dense
proposal feedback reduces only the selected request slots, using tiled
vocabulary maxima rather than materializing a second copy of the distributions.

## Packed chain verification with Sonic

`sonic.verify` accepts an optional CSR `query_start_loc` (`[B + 1]`, int32/int64)
alongside packed target logits `[rows, V]` and fixed-width `[B, g + 1]` /
`[B, 1]` control tensors (`drafted`, `accepted`; exposed by
`SonicSamplingBackend.verify` as `(predict, accept_lengths)`). Reduction,
multistep bitpack/unpack, TP candidate sharding, and verification resolve
`(batch_id, step_id)` from `query_start_loc` without host compaction:

* Target logit rows `r >= query_start_loc[batch_size]` (graph padding tail) and
  requests with `query_start_loc[b + 1] <= query_start_loc[b]` skip target reads;
  empty requests write `accepted = -1` and zeroed `drafted` (which
  `SonicSamplingBackend.verify` exposes as `accept_lengths = 0` and zeroed
  `predict`).
* Shortened request windows `1 <= c_b < g + 1` evaluate steps `0..c_b - 1`, keep
  step `c_b - 1` as the bonus target step without drafting past
  `candidates[b, c_b - 1]`, and zero unused trailing columns `drafted[b, c_b:]`.
* Sampling metadata (`vocab_mask`, `draft_probs`, `top_p`, `min_p`, `top_k`,
  `temperature`, penalties) remains compatible in both whole-vocab and TP-sharded
  paths, and Triton compiles stay invariant to runtime `query_start_loc` extents.

## Canonical draft probability recording

`draft_sample_workspace` requires an explicit `probability_order`. `tiled`
uses the fused tile reduction; `canonical` retains the softmax,
Gumbel-max and canonical argmax leaves, fusing parameter preparation, finite
checks, mixed greedy rows and the direct pool write around them. The canonical
recipe does not change the RNG counter layout or introduce an all-greedy path.
It supports mapped vocabularies, biased logits and strided output columns.
Bias must match the logits shape exactly, including the step dimension.
Canonical workspaces allocate only canonical scratch; tiled reduction storage
has zero columns and retains only the common row-capacity metadata.
Both recipes dispatch through the sampling registry; a canonical request
requires the `canonical_probability` feature, so an override cannot silently
substitute a different probability reduction.

The runtime selects the canonical recipe for `rl-bitwise`. Construct its
workspace inside the executor's CPU-backed `runtime_states` named region.
Scratch is batch-local or refreshed from the restored request frontier; the
recorded q and request parameters remain with their slot-state owners.

Independent proposal steps may be supplied as `[S, B, V]` logits with a
strided `[B, S]` output. They use the same sampling leaves in one batch,
with each row retaining its request seed and `step + s` counter. DFLASH
uses this form; autoregressive drafters still supply one step at a time.
Workspace capacity counts proposal rows (`S * B`), and remains owned by the
runtime-state memory region.
The canonical softmax groups rows only within its original dispatch recipe:
steps whose serial batch uses the split-vocabulary reduction never become a
single-CTA reduction merely because several steps are sampled together.
