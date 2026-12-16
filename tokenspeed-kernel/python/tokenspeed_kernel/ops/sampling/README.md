# Sampling kernels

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

In-place skip mode (`in_place_skip=True`) neither reads nor writes greedy rows
(top-k 1) or rows that cut nothing (top-k off, top-p 1); rows that cut come
out bitwise as from the out-of-place call. Outside bitwise numerics envelopes
the FlashInfer verifier uses it for block, synthetic and target-only chain
verification and then writes its greedy rows with `greedy_one_hot`. That
saves the out-of-place call's output memset and its two reads and one write
of every row that cuts nothing.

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

One 128-thread block per Top-P row computes the normalization factor, skipping
only groups proved empty. Separate blocks then write every output position,
including zeros. Both kernels use the same row predicate. The reduction
preserves per-thread FP32 addition order even when summing small retained
values first would change the denominator.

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

Out-of-place Top-K clearing shares the tile traversal. The main stream owns
Top-K rows through scatter, and the side stream owns Top-P-only rows through
writeback. Both wait for initialization and join before the next consumer.
In-place writes follow the last reduction or selection reading that row;
greedy and uncut rows remain untouched in this mode. Out-of-place output
must not overlap the input. Empty batches are a no-op; the vocabulary must
be nonempty.

The eager and captured paths use the same kernel boundaries. With PDL,
each consumer waits via `cudaGridDependencySynchronize()` before reading its
producer's output. `test/nvidia/ops/test_sampling_topk_sync.py` delays actual
candidate writes and checks each iteration for delayed writes, candidate
bounds, stable IDs, values and adjacent Top-P pointers. In
`test_sampling_topk_pdl.py`, a producer signals before replacing stale peaks
that would otherwise make the sampled bound exclude fresh winners.

## Pool-indexed verification

CUDA chain verification accepts optional `draft_pool_indices`, and Triton block
verification (`block_speculative_sampling`) requires `draft_pool_indices`, for
read-only slot-indexed proposal probabilities. Both preserve the acceptance
arithmetic and residual scan, replacing the batch gather with 64-bit row
addressing so every sampling backend (chain, block, synthetic, and full) reads
the proposal pool directly without a gather buffer.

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
At the first rejection it samples `max(p - exp(-5e-5) * q, 0)` normalized by
its total mass. A recorded `q(x) > reject_draft_prob_threshold` marks an
unavailable proposal and samples the full target law instead. When every
proposal passes, the last target
row supplies the bonus. For a zero-probability proposal, acceptance is one
if its target probability is positive and zero otherwise. The outputs retain
the fixed candidate width: `accept_length` includes the final token;
`accept_index` contains `request * width + column` for that output prefix
and -1 after it, while unused `predicts` entries are zero.

The NVIDIA CuTe leaf uses one 256-thread CTA per request. Threads sum the
vocabulary cooperatively and scan 1024-token tiles until the inverse CDF
crosses the draw. It selects the first strict `CDF > u * total_mass` crossing,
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

## Sampled DSpark Markov step

V4.1 DSpark records each draft step's normalized FP32 distribution in
`RuntimeStates.draft_probs` for rejection sampling. A `top_k == 1` row records
a point mass at the canonical argmax. Other rows draw from the distribution.

* `dspark_markov_softmax` folds the Markov bigram lookup (`embedding[anchor]`),
  FP32-accumulated bigram projection (`embedding @ projection.T`), addition to
  `base_logits[:, step]`, per-row temperature scaling (`exp2`), and
  normalization into a single preallocated `workspace.probs` buffer (writing
  `1.0` at the lowest-index argmax for `top_k == 1`), optionally prefetched
  from pool scalars on step 0. The projection uses cuBLAS for BF16/FP16 CUDA
  inputs and an FP32-accumulating Triton fallback otherwise, with IEEE dot
  products for FP32 inputs. When the caller allows it
  (`mutate_base_logits=True`) and the base logits are FP32, `torch.addmm`
  adds the bias into `base_logits[:, step]` in the GEMM epilogue, which rounds
  the sum once as the separate add does. Stage 1 then only reduces the softmax
  statistics, and stage 2 reads the logits from there, saving one
  `[rows, vocab]` FP32 read and one write per step. Otherwise
  `torch.mm(..., out_dtype=torch.float32)` writes the bias into
  `workspace.probs` and stage 1 adds the base logits.
* Optional in-place Top-K / Top-P renormalization (`fused_topk_topp_renorm`
  with `in_place_skip=True` for vocabularies `>= 1024`) operates directly on
  `workspace.probs` using static scratch, leaving greedy and uncut rows
  untouched.
* `dspark_probs_scatter` scatters normalized probabilities directly into
  `draft_probs[write_slots, step, :vocab]` (using `int64` offsets for tables
  above `2**31` elements) and reduces each block's draw statistics (mass,
  largest value and its lowest index) into the workspace `mass_*` arrays.
* `dspark_probs_sample` scans those block masses, draws tokens using the same
  `Philox4x32-10` counter contract (`RNG_TAG_DRAFT`) and strict
  `CDF > u * mass` rule as `packed_verify.py` (with lowest-index argmax
  fallback) from the recorded law, writes `next_tokens_out[:, step]`, and
  prefetches the next step's bigram embedding into `workspace.markov_embed`.

A workspace built with `record_uncut_rows` (the runtime sets it whenever the
fused renorm runs) skips the copy of each row the renorm leaves alone: a greedy
row, or a row whose top-k is above `FUSED_TOPK_TOPP_MAX_K` with a top-p of
at least 1. `dspark_markov_softmax` writes such a row straight into
`draft_probs[write_slots, step]` and reduces its draw statistics with the same
reduction the scatter uses, and the scatter skips the row. A step without
cutting rows then needs neither the renorm nor the scatter, so the runtime
captures both into one CUDA-graph conditional body behind the drafter's
filter flag. The values, statistics and tokens are the same in both modes; a
temperature-only step saves one `[rows, vocab]` FP32 write, one read and two
launches. Rows sharing a write slot (graph padding) then share one recorded
law, so only the outputs' validity holds for them.

With PDL, every kernel of the step waits for its predecessor before its first
global memory access and then releases its successor, so a successor launches
early without reading or overwriting live data.

## Filter flag (`topk_topp_filters_any`)

`topk_topp_filters_any(top_ks, top_ps, flag, include_greedy=...)` writes one
bool: whether any row cuts, that is, has a top-k other than 1 that is at most
`FUSED_TOPK_TOPP_MAX_K` or a top-p below 1. These are exactly the rows the
fused renorm's in-place skip mode rewrites; `include_greedy` also counts
greedy rows. One Triton program reduces every row, and the row count is a
runtime argument. The runtime gates CUDA-graph conditional bodies on this
flag, so a temperature-only batch launches no renorm.

A fused renorm captured into such a body passes `conditional_body=True`, and
its top-p radix then runs on a second per-device side stream. A side stream
that joined the enclosing capture stays in that capture sequence, and each
conditional body is a capture sequence of its own, so they cannot share one.

## Synthetic verify outputs

A benchmark run with a synthetic acceptance length `L` replaces each verify
row's outputs: the drafts `candidates[r, 1:L]`, then the target token, zeros
after them, the flat candidate index of each accepted token (`-1` past `L`)
and `L - 1` accepted drafts. The target token is either given per row or read
from the row's target predictions at column `L - 1`, and `L` past the verify
width counts as the width. One Triton program writes one row, so a captured
step pays one launch for the override; the CPU path is the torch reference.

For sampled verification, `sample_synthetic_targets` reads each request's
target probabilities at `L - 1` directly. vLLM-derived position-keyed Gumbel
sampling reduces candidates per vocabulary block, then selects the winner.
Its two launches use temporary block-sized scratch rather than a full CDF;
the ordinary verifier still runs before the synthetic output override.

## Greedy one-hot rows (`greedy_one_hot`)

`greedy_one_hot(logits, top_ks, out)` writes each greedy row (top-k 1) of an
FP32 probability table as `1.0` at the lowest index of the row's largest logit
and `0.0` elsewhere. NaN never wins, `-inf` still competes, and a row without
a non-NaN logit becomes all zeros. Other rows keep their values.

The Triton leaf runs one program per row. A row whose top-k is not 1 loads it
and exits without touching the table, so a batch without greedy rows costs one
launch. A greedy row scans its logits in blocks of up to 4096 columns for the
maximum, keeping the earlier block on ties, and then writes the row. Row
offsets are 64-bit; row strides and view offsets are runtime arguments, so row
counts and views reuse one binary per vocabulary. The CPU path is the torch
reference.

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
