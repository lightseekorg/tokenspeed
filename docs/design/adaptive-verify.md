# Adaptive verification

Adaptive verification retains the native candidate and output window W while
computing only a prefix per request. The physical graph capacity T is selected
from measured decode graph tiers using completed N-2 feedback and expected
accepted-token throughput. Missing feedback or an unmeasured context falls back
to the full window. CPU capacity selection never reads current proposal
features or acceptance draws. Inside the selected CUDA graph, GPU prefix
allocation reads the current proposal distributions before target verify.

DFlash packs target inputs and positions by the layout's source rows; the CSR
indptr describes actual query intervals, not graph capacity. The target writes
only these input prefixes (plus reserved null slots for graph padding).
Candidates, draft probabilities and committed output storage retain W. After
stop handling, accepted lengths select the corresponding target inputs,
including an empty prefix for an idle or stopped request. The graph publishes
CSR directly into drafter-owned device buffers at target entry, before
compacting inputs. There is no pinned host layout ring or CSR H2D upload.
Recurrent metadata binds those device addresses, and MoE load masks refresh
after publication inside the graph. Expert-load recording requires rank-local
routing or equal attention TP and MoE TP-EP sizes. Other layouts are rejected
at startup: device CSR publication has no peer masks or reduce-scatter shard
offsets, and must not add cross-rank mask collectives inside the graph.
Draft storage retains native width. The executor configuration explicitly carries
`enable_adaptive_verify` from the server arguments to graph owners, including
ordinary non-speculative startup where it is false.

## Causal allocation and online calibration

For each sampled proposal position, read its peak probability, sampled-token
probability and mass excluding one peak lane (sparse laws). Dense laws use a
vocabulary reduction without gathering a `[B,W,V]` copy. Allocation features and
fallback priorities depend only on causal prefix validity through each position
(`~greedy & cumprod(valid)`), so a later conditional proposal collapsing to a
one-hot distribution never changes earlier positions' features or survival
probabilities. Invalid and greedy positions use peak-odds feature 0.62 and
surprise zero. Valid peak odds are
`clip(log(max(q_max,1e-4)/max(excluded,1-q_max,1e-4)),-7,7)`. Surprise is
`clip(log(max(q_max/max(q_sel,1e-12),1)),0,20)`; position k reads only the
surprise at k-1, with zero at position zero.

The persistent float32 model is `[omega,gamma,beta_0,...,beta_(W-2)]`,
initially `[0.5,0,-0.2,...]`. Acceptance probabilities are the sigmoid of the
two features and the position intercept. Their clipped cumulative products are
survival scores. Reserve one target query per active request and select exactly
the remaining top-M scores, ties by smaller position then smaller request
index. Padding requests receive zero queries. Stable position-major sorting and
an inverse permutation build lengths; cumsum and searchsorted write CSR in
place. The attention TP leader broadcasts features and lengths on the device
group.

After verify and stop handling, the execution stream passes device accepted
lengths and end flags to the calibration hook. Accepted length includes the
correction/bonus token: observe k only if `k < accepted` and `k < qlens-1`,
label it accepted only if `k < accepted-1`. Ended requests and missing laws are
excluded. No shortened boundary is treated as a rejection. TP broadcasts the
outcomes before fitting so every rank accumulates identical observations.

Per-position Fisher information stores `(wf²,wf,w,wfe,we²,we)` and gradients
store `(residual*f,residual,residual*e)`. Every 32 steps with observations,
eliminate the position intercepts and solve the resulting 2-by-2 Schur system
for the shared slopes. Use L2=1, determinant >1e-12, damping n/(n+50), slope
and intercept steps capped at 0.25, and reject any omega step crossing zero.
Back-substitute intercepts using the applied slope steps, with per-position
damping. Reset the entire statistics window after each refit (including a
singular refit) to bound accumulated information. All gates remain device
scalars. Parameters, statistics, prediction scratch and CSR buffers belong to
the CPU-backed runtime_states memory-saver region.

Asynchronous N-2 feedback copies the GPU model's pre-update calibrated logits
for rows with a request-wide valid proposal law (`has_q == True`, i.e.,
`~greedy & valid.all(1)`) and writes `NaN` for rows without one (such as greedy
rows or unavailable proposal rows). Host feedback
publication skips non-finite rows, so any batch containing an active row whose
completed N-2 round lacked a valid proposal law (including persistent greedy
rows and steady mixed
batches) retains native full-width verification rather than shrinking on an
uncalibrated fixed prior. If a later conditional proposal loses validity on the
current round while a packed graph replays, earlier valid positions keep their
exact causal features and calibrated survival probabilities (only positions at
or after the invalid step use the `1.0` fallback priority), while the row's
`NaN` feedback excludes it from calibration and triggers native fallback once
that round reaches the N-2 host window. Startup seeds legal nondegenerate
synthetic laws before every replay and times allocation, CSR publication, verify
and sampling together; it never calls the observation hook and therefore leaves
regression weights unchanged.

Opt in with `--enable-adaptive-verify` on a supported chain model. Startup profiling calibrates captured tiers before admission. Each batch's context
ladder is clipped to the largest synthetic working set that fits disjoint cache
pages on every rank; no measurements are extrapolated beyond that coverage.
Each timed replay has grammar work queued before timing, and post-replay NaN
flags are consumed only after their host copy completes. Local padded batches
retain native verification because the fully occupied cost table does not
measure their occupancy. Startup measures reachable verify sampling variants
only. The device state uses asynchronous feedback from recorded dense or sparse
proposal distributions. It admits PP1 TP and DP graph groups on supported
attention leaves. TP rank zero owns the decision and prefix scores; DP agrees a
common capacity with one reward contribution per TP group. Idle replicas
contribute no reward. GDN scans compact rows but retains fixed-width private
endpoint and ReplaySSM coordinates; zero accepted prefixes never publish a
state page. The output-only Hopper+ GDN WY scan uses CSR starts and lengths
with its native checkpoint tiles; the packed chain convolution writes live
ReplaySSM payload rows directly into the fixed-width tape alongside the
convolution endpoints. Inactive payload rows are never consumed. QSA and PLE
side-state consumers retain uniform verify and do not yet admit CSR. Packed GDN
verification uses ReplaySSM without retained history and requires one
Householder update per token with no decay floor. Multiple updates or a decay
floor require native verification. Adaptive DFlash disables
automatic GDN history selection and rejects an explicit
`--linear-attn-history-capacity`. Persistent storage belongs in memory-saver
regions. Packed MHA length scratch is allocated
in the attention-state memory region during packed graph capture; fixed-width
serving owns no packed scratch.

The final PD prefill chunk transfers the anchor, candidate IDs and FP32 proposal
rows. Decode installs them in the request slot before the first verify. Later
rounds use the local proposal table. The sampler and the allocator read the
same verification slots, including the reserved slot for isolated failures.
A multi-token packed chain requires exactly one recorded proposal law.
FlashInfer consumes dense rows, including one-hot proposals.
Its compact rows use the same native temperature, top-k and deterministic top-p
renormalization as uniform verify, gathering filters from the original request
slots. Both paths use generic filters for vocabularies smaller than 1024. The packed
FlashInfer sampler kernel handles both greedy and stochastic parameters, while
DFlash's adaptive controller retains native full-width verification whenever an
active row has no completed N-2 feedback from a valid proposal law (including
greedy requests and steady mixed
batches). Startup profiles the representative nucleus path; the fast FlashInfer
backend does not support min-p, and the penalty-bearing full backend has no
packed path. The Triton
packed chain consumes the DFlash2 sparse selector records. Sparse rejection
sampling uses the native finite-top-k or no-filter per-row kernels with CSR
coordinates. The boundary row is a bonus draw; it never tests the unverified
next proposal. The fixed-width chain writer commits only the accepted prefix.
For speculative Triton sampling, filter combinations without an exact native
row rejection kernel retain native verification rather than reinterpret the
proposal law. Unsupported penalties, a bound grammar matcher (including a
thinking budget), or bias also select native verification. Every rank, including
idle ranks, uses the agreed sampling variant and capacity for replay. The runner
passes them through the attention backend's graph selection before looking up
the captured graph. Sparse packed and native rows share position-keyed random
streams. Dense block and packed chain trajectories may differ, so compare
their distributions.

Adaptive DFlash rejects FlashInfer under bitwise numerics envelopes. A peer
can force the batch onto native verification, which draws acceptance coins
from a different random stream than packed verification. The same request
seed can then produce different tokens across batches. Disable adaptive
verification to keep FlashInfer with `--numerics rl-bitwise`.

The distributed device state keeps one common veto collective even when no
measured tier can win. A packed tier's reward cannot exceed native reward, so
if all its costs exceed the native cost divided by the required gain, score
processing and policy calculation are unnecessary. For DP groups the veto and
feedback share one fixed-size all-gather; no one enters a second collective on
local evidence. Local occupancy or local context alone never decides collective
participation.

## Ownership and teardown

The drafter owns the host controller and device state independently. The
controller retains no device allocation callbacks. Device state receives the
controller and profiling inputs only for the duration of a call. Pending copies
retain copy storage but have no references back to the drafter.

Dense residual sampling uses `max(p - exp(-5e-5) * q, 0)`, retaining the existing
packed/DSpark dense verifier convention. FlashInfer native verification uses
the exact `max(p-q, 0)` residual instead. The extra residual mass before
normalization is bounded by `1 - exp(-5e-5)` (less than `5e-5`). Normalization
can amplify that difference when the residual mass is small, so this is not
an exact `max(p-q, 0)` law.

Initial DFlash packed MHA admission is restricted to SM90 (Hopper) GPUs
(`current_platform().is_hopper`); SM100 (Blackwell) and other GPU architectures
are intentionally excluded until their packed MHA kernels are verified on
hardware. Packed MHA admission also excludes E5M2, MXFP8, Triton FP8,
per-tensor scaled FP8 and retained window sinks. Layer-level scales and sinks
are checked before adaptive DFlash is admitted. Restoring a slot invalidates
completed host feedback even when the slot and admission identifier are reused.
Startup metadata resolves layout views by both batch size and query capacity;
capture initializes the active mask before its first device allocation.

## Packed Triton kernel isolation

The packed Triton modules `ops/sampling/triton/packed_rejection.py`,
`ops/sampling/triton/packed_topk_topp.py`, and
`ops/attention/gdn/packed_triton.py` are intentionally kept separate from the
native `rejection.py`, `topk_topp.py`, and `gdn/triton.py` modules. Isolating
CSR-packed variants prevents changes to Triton JIT specialization, register
pressure, and dispatch latency on native hot paths when
`--enable-adaptive-verify` is disabled. Shared Philox constants such as
`COIN_OFFSET_SALT` are imported directly from `rejection.py` to avoid silent
stream drift, and uniform-layout equivalence against the native kernels is
enforced by parity tests in
`tokenspeed-kernel/test/ops/test_packed_triton_parity.py`.


## Ascend adaptive verification and observation

Ascend DFlash uses ACLGraph, owner-local sampling and a model and attention
backend that declare packed verification support. DFlash keeps the native
candidate window for draft and output. An attention backend with
`requires_full_verify_window` receives fixed-width metadata at capture and
replay when the model restores the candidate rows before attention. The sampler
still receives the packed CSR layout.
The inverse row map has a validity mask in fixed-width candidate order.
Only columns below each request's CSR length may read packed results through
that map. An empty request has no valid lanes.

For W8, the default NPU graph capacities are 8 at BS1, 8 and 16 at BS2, 16, 24
and 32 at BS4, and 24, 32 and 64 at BS8. The policy uses completed feedback and
measured replay times to agree on a capacity. All ranks must configure the same
ladder. `TOKENSPEED_VERIFY_DIAG_T4=1` adds BS1/T4,
`TOKENSPEED_VERIFY_DIAG_T12_T20=1` adds diagnostic capacities at BS4 and BS8,
and `TOKENSPEED_VERIFY_DIAG_PACKED_FULL=1` captures a full-width packed
reference for BS greater than one. `TOKENSPEED_VERIFY_DENSE_BUCKETS=1` uses
the dense ladder at BS4 and BS8. `TOKENSPEED_VERIFY_PARTIAL_FEEDBACK=1`
reserves the full window for live requests without feedback on DP32/TP1.
`TOKENSPEED_VERIFY_FEEDBACK_GRAPH=1` captures the online feedback update.

`TOKENSPEED_VERIFY_NATIVE_ONLY=1` and
`TOKENSPEED_ADAPTIVE_VERIFY_MODE=adaptive-native` select the native window
and graph variant for every batch. Live native-only rounds bypass capacity
agreement and online calibration. They record draft confidence only when
verify observation or dumps are enabled. Startup still checks agreement
across ranks. For graphs with a state writer, each synthetic replay prepares
the writer after refreshing metadata for the reserved profiling pages.

Set `TOKENSPEED_VERIFY_DUMP_DIR` before startup or register a callback with
`register_verify_observer` before graph capture. During live decode, the
sampling step copies raw acceptance lengths into a fixed buffer before stop
handling mutates the sampler output. Before target packing, the drafter
captures the candidate IDs, cache frontier, sequence lengths, request slots,
forced-single mask and available draft confidence into stable device buffers.
The callback receives those device views alongside raw and committed lengths,
request end flags, query lengths, external request IDs when available, slot
generations and replay geometry. Each slot starts at generation zero and
increments when a different admission takes ownership. The callback enqueues
any copies on the execution stream before returning, so subsequent graph
replays can reuse the buffers. Confidence
columns contain the peak probability, probability of the selected proposal and
mass outside one peak. Sampled drafts use their recorded proposal law. Point
drafts can report softmax confidence from the draft head. With a dump directory
and no callback, the executor copies the fields to CPU and saves one dictionary
per observed round.
Fixed-width and forced-native rounds also emit observations. Confidence that
would normally be skipped on the native BS1 path stays out of the policy's
feedback when observation is enabled.

Verify JSONL includes the graph replay flag on active, padded, and idle rows,
and the target checkpoint path when available. Active rows can include
sampling temperature, seed, and the SHA-256 of the compact JSON prompt token
array. The drafter assembles the prompt across extend chunks for each slot
owner. It omits the digest if a cached prefix left part of the prompt unavailable.
