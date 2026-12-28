# Sampling kernels

## Packed grammar masks on Ascend

The sampler reads one int32 per 32 vocabulary IDs. The Ascend implementation
tests each bit on the vector cores and fills disallowed logits with negative
infinity. It uses only device operations during graph capture, so replay reads
the current mask even when the preceding batch allowed every token.

## CUDA fused Top-K / Top-P

The CUDA Top-K/Top-P apply stage retains its 128-thread FP32 reduction and
per-thread addition order, including when no tokens are cut. Its aligned
read loop is unrolled to issue independent loads earlier; it does not skip
renormalization or change the reduction tree.

The Top-P radix passes accumulate each bucket's mantissas with 32-bit shared
memory atomics. Each wrap of the low word increments the high word once.
The two words are read together only after the CTA barrier, so the global
histogram still receives the exact 64-bit sum.

The multi-block Top-K radix pass publishes each CTA's histogram updates before
thread 0 increments `finished_block_cnt`. Every writer executes a device fence,
then all threads meet at a CTA barrier before that completion notification.
The last CTA can then scan the complete histogram, choose the next bucket and
clear the histogram without racing a late writer. The barrier after the
completion notification only distributes the last-CTA decision within a block;
it cannot order another CTA's earlier writes.

Accurate bucket counts bound both the survivor buffers and the K-element output.
An undercount can incorrectly trigger `len == k` early termination and write more
than K results. In the fused workspace, the last row's index output is adjacent
to the Top-P counters, so this can corrupt a Top-P input pointer even though the
two stages have disjoint workspace regions and correct stream dependencies.
The same synchronization is required for eager execution and graph replay.

`test/nvidia/ops/test_sampling_topk_sync.py` runs the real radix kernel with
delayed global histogram atomics. It checks bucket counts, stable Top-K results
and Top-P counter integrity for uniform and K+1 boundary inputs in both modes.

The bucket counts also hold only while every radix pass reads the same input.
With programmatic dependent launch (PDL), a kernel may start before the
preceding kernel's stores are visible, and the softmax kernels signal launch
completion while other threads of the block are still storing probabilities.
Every kernel of the pipeline therefore calls `cudaGridDependencySynchronize()`
before it touches global memory. A pass that histograms a row while softmax is
still writing it counts values the later passes no longer see, which exceeds
the output capacity in the same way as an undercount. `test/nvidia/ops/test_sampling_topk_pdl.py` runs the pipeline behind
a producer that signals launch completion before it stores the probabilities,
and checks the renormalized rows and the Top-P input pointers in both modes.

## Pool-indexed verification

CUDA chain verification accepts optional `draft_pool_indices`, and Triton block
verification (`block_speculative_sampling`) requires `draft_pool_indices`, for
read-only slot-indexed proposal probabilities. Both preserve the acceptance
arithmetic and residual scan, replacing the batch gather with 64-bit row
addressing so every sampling backend (chain, block, synthetic, and full) reads
the proposal pool directly without a gather buffer.

On NVIDIA CUDA, `chain_speculative_sampling_sparse_q` and
`block_speculative_sampling_sparse_q` (`tokenspeed_kernel.ops.sampling.cuda`,
gated by `sparse_speculative_sampling_available`) verify sparse `DraftTreeQ`
chains (`draft_q`, `draft_q_ids`, `draft_q_slot`, `draft_q_pos`, optional
`draft_pool_indices`) without materializing dense `[pool, N, V]` proposal rows:

* Both require an explicit `deterministic` flag (`strict_sums` is also required
  on `block_speculative_sampling_sparse_q`). Node `i + 1` reads slot
  `draft_q_slot[pool, i + 1]`; `slot < 0` marks an unavailable proposal, which
  rejects the step and samples from the full target row (matching the dense
  sentinel contract).
* `chain_speculative_sampling_sparse_q` runs a two-stage tiled residual sum and
  crossing-tile scan (`BLOCK_THREADS = 1024`, `VEC_SIZE = gcd(4, V)`) matching
  the dense `chain_speculative_sampling_target_only(..., use_draft_prob=True)`
  fast path bit-for-bit whenever `reject_draft_prob_threshold` exceeds every
  recorded proposal probability (the default `2.0` satisfies this; sparse
  verification detects missing proposals via `slot < 0` rather than a
  probability threshold), including the zero-residual fallback to the full
  target row and last-positive-token fallback inside the crossing tile.
* `block_speculative_sampling_sparse_q` supports chain widths `N <= 32`
  (wider block windows fall back to dense `block_speculative_sampling`). It
  brackets non-trivial prefix acceptance thresholds in FP64 from the sparse `K`
  support and recomputes ambiguous prefixes (or all non-trivial prefixes when
  `strict_sums=True`) via exact tiled FP32 CUB sums before the residual draw.
* Every pool, candidate, target-row, and scratch offset widens to 64-bit before
  multiplication.

## Packed probability sampling (`packed_verify.py`)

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
FP32 scan have the explicit contracts below.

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

## Distributed argmax (`cute_dsl.py`)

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

## Fused DSpark Markov step (`markov_argmax_step`)

A greedy DSpark walk proposes block position `k` as the argmax of
`round(base[k - 1] + round(embedding[prev] @ projection.T))`, where `prev` is
the token just proposed for `k - 1` (clamped to the embedding), the bias is
accumulated in FP32 and both roundings go to the logits dtype -- the
unfused path's BF16 GEMM output and BF16 add. `markov_argmax_step` does one
position in one launch and writes the token into the next column of the
caller's token table, so the seven positions of a K3 walk are seven
dependent launches instead of about fifty.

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

## Sampled DSpark Markov step (`dspark_markov_softmax`, `dspark_probs_scatter_and_sample`)

When `--enable-speculative-sampling` is active on V4.1 DSpark, each draft step
draws stochastically (or takes the canonical one-hot `top_k == 1` argmax) and
records normalized FP32 probabilities in `RuntimeStates.draft_probs`.

* `dspark_markov_softmax` folds the Markov bigram lookup (`embedding[anchor]`),
  FP32-accumulated bigram projection (`embedding @ projection.T`), addition to
  `base_logits[:, step]`, per-row temperature scaling (`exp2`), and
  normalization into a single preallocated `workspace.probs` buffer (writing
  `1.0` at the lowest-index argmax for `top_k == 1`), optionally prefetched
  from pool scalars on step 0. The projection uses
  `torch.mm(..., out_dtype=torch.float32)` for BF16/FP16 CUDA inputs and an
  FP32-accumulating Triton fallback otherwise, with IEEE dot products for FP32
  inputs.
* Optional in-place Top-K / Top-P renormalization (`fused_topk_topp_renorm`
  with `in_place_skip=True` for vocabularies `>= 1024`) operates directly on
  `workspace.probs` using static scratch, leaving greedy and uncut rows
  untouched.
* `dspark_probs_scatter_and_sample` scatters normalized probabilities directly
  into `draft_probs[write_slots, step, :vocab]` (using `int64` offsets for
  tables above `2**31` elements), scans per-block masses, draws tokens using
  the same `Philox4x32-10` counter contract (`RNG_TAG_DRAFT`) and strict
  `CDF > u * mass` rule as `packed_verify.py` (with lowest-index argmax
  fallback), writes `next_tokens_out[:, step]`, and prefetches the next step's
  bigram embedding into `workspace.markov_embed`.

## Synthetic verify outputs (`write_synthetic_verify_outputs`)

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
Torch logarithm and tail logsumexp retain their existing arithmetic.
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
See `docs/design/full-vocabulary-output.md` for the build command and bounds.

`full_vocab_pack` also accepts an absent materialized head and computes its
selected scores in the packing kernel. `FullVocabScores.logprobs` materializes
a head for inspection; normal packing avoids that launch and allocation.
Explicitly supplied head values still retain their original bits.


## Packed chain verification (`sonic`)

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
uses the fused tile reduction; `canonical` retains the existing softmax,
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
recorded q and request parameters remain with their existing slot-state owners.

Independent proposal steps may be supplied as `[S, B, V]` logits with a
strided `[B, S]` output. They use the same sampling leaves in one batch,
with each row retaining its request seed and `step + s` counter. DFLASH
uses this form; autoregressive drafters still supply one step at a time.
Workspace capacity counts proposal rows (`S * B`), and remains owned by the
existing runtime-state memory region.
The canonical softmax groups rows only within its original dispatch recipe:
steps whose serial batch uses the split-vocabulary reduction never become a
single-CTA reduction merely because several steps are sampled together. Both
the dense canonical sampler (`triton_canonical_draft_sample_and_record`) and
the sparse canonical walk (`dflash2_sample_path_canonical`) center finite rows
by their unscaled row maximum before temperature scaling and adding Philox
Gumbel noise (`gumbel_sample_from_pools(..., row_max=...)`), avoiding FP32
mantissa swamping at very low temperatures.

The dense and sparse CUDA softmax kernels use the smallest positive normal
FP32 value when the temperature is zero or fast math flushes its reciprocal
to zero. This keeps masked logits at `-inf` during scaling so they receive
zero probability.

For sparse `K`-candidate DFlash2 lattices on NVIDIA CUDA,
`sparse_softmax_batch_invariant` (`tokenspeed_kernel.ops.sampling.flashinfer`)
reproduces the exact slice (`DEFAULT_SLICE_SIZE = 8192`, `V >= 24576`) and tile
(`BLOCK_THREADS = 1024`, `VEC_SIZE = gcd(4, V)`) reduction topology and
unscaled-max non-FMA `(x - max) * inv_temp` rounding of
`softmax_batch_invariant`, tiling oversized batches across the 1 MiB persistent
workspace. `dflash2_sample_path_canonical` (`tokenspeed_kernel.ops.sampling.triton`,
with `canonical_sparse_walk_workspace`) walks the lattice, stages the selected
`K` candidates, normalizes them with `sparse_softmax_batch_invariant` (or
centered `torch.softmax` on non-NVIDIA platforms), and writes `DraftTreeQ`
directly.
