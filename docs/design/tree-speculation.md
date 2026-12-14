# Draft-tree speculation

This document records the invariants of draft-tree speculative decoding
(`--speculative-eagle-topk > 1`, EAGLE3 and EAGLE-style MTP drafters). A deviation from the rules here is a
bug unless this document is updated in the same change.

## The problem this solves

A chain drafter proposes one token per depth. A draft tree keeps the best
`K` candidates per step and verifies up to `N` nodes (`N <= 64`) in one target
forward, so a request accepts whichever root path the target agrees with. The
rest of the runtime — commit (`vc += accept_len`), the output processor, draft
step 0, KV and hidden-state bookkeeping — assumes a chain. Trees must not
grow a second copy of any of it.

## Invariants

### The tree is a parameter of the chain path

The sampling backend verifies the step's trees (`TreeVerifyBatch`: parents and
depths) with the `verify_tree` kernel, packing `predict` along the accepted
path. The TP-agreed path has one owner, the backend's packed verify output
(`SamplingBackend.accepted_path`). Every consumer receives it explicitly:

* the attention backend moves the path's target KV (every layer) to the
  window's leading slots (`compact_verify_window`; the cache-group router owns
  a K/V address table per cache group and the `compact_window_rows` kernel copies words, so
  it is dtype-agnostic);
* `TreeSpec.compact_rows` moves the target hidden rows to the front of the
  window and the positions back from `vc + depth` to `vc + i`;
* stateful backends receive it through
  `commit_state_after_acceptance(accepted_path=...)` (`None` for a chain).

Everything downstream sees a chain.

A chain is the tree `parent[i] = i - 1`. With `topk == 1` no tree state exists
and the chain path runs unchanged. With `topk > 1` the output processor and the
draft step-0 forward are the chain's. The named tree-only pieces are candidate
selection after step 0 (`Eagle._seed_tree_lanes`) and, in a stateful backend's
commit, the steps that read `accepted_path` (the GDN source row and replay
payload packing).

### Position follows depth, slot follows node index

Node `i` of a request's verify window has RoPE position `vc + depth[i]` and KV
slot `write_locations[b * N + i]`. Only positions change for a tree:
`TreeSpec.load_step` shifts the window's `vc + i` to `vc + depth` before
the forward, and `TreeSpec.compact_rows` shifts them back after the forward
(row `i` then holds the path node at depth `i`).

The two shifts must cancel for any `depth_buf`, including graph warmup, which
replays the forward without the step prep: `depth_buf` and `mask_buf` start as
the chain the initial parents describe (`test_fresh_spec_is_the_chain`).

### One tree attention: the leaf's decode for the prefix, a small kernel for the tree

Every row sees the committed prefix, and the 64-bit ancestor mask applies only
to the last `W` keys (`W = N` for verify). The prefix is where the time goes
at long context, so it runs on trtllm-gen's own decode kernel: a causal
`q_len = R` decode over the `P` committed keys with its base-2 log-sum-exp,
which covers row `r`'s keys `[0, P - R + 1 + r)` (no head folding, so no limit
on `R x group`). `tree_window_attention` attends the rest of each row (the
prefix tail it missed and its masked window) and merges both in one Triton
kernel. Verify runs it with `R = W = N`; a narrow verify (below) runs
`R < N` rows over the same `W = N` window, whose keys `[R, N)` it masks out.
Draft lanes run it with `R = K` over the `(S - 1) * K`-key lane window.
There is no size-dependent second path.

The `mha` leaf (the AMD path) runs the same cascade with a portable prefix
half: the Triton decode, causal over `q_len = R` rows with its log-sum-exp
(scaled to base 2 for the merge). It folds a request's `R` rows and the query
heads of each KV head into one program per key split, so the prefix keys are
read once per request rather than once per row. It is pinned to Triton
because its causal mask keeps row `r` at key `P - R + r` even when `P < R`,
which the window kernel's merge assumes.

Lanes that carry per-row tables (`TreeCascadeRows.row_page_table`) let a
sliding-window draft layer see in every lane row the window frozen at the
round's prefix end: each row decodes the prefix alone (`q_len = 1` at the
prefix's last key) and the window kernel attends the tree window only
(`causal_prefix=False`). In the `mha` leaf every lane of a request decodes the
same keys, so its prefix half folds the `K` lanes into the query heads (lane
`r`'s head `h` is head `h * K + r`, a grouped query of KV head `h`) and runs
the same folded Triton decode with `q_len = 1`: the keys are read once per
request instead of `K` times.

Where a `tree_decode` kernel serves the cache (gfx950: the Gluon split decode
with a tree window), the `mha` leaf skips the cascade: every tree row sees
all of the prefix (or the sliding window ending at the prefix end) plus the
window keys its mask words set, so `tree_decode_attention` reads each key
once per KV head in one pass over `[kv_start, P + W)`, split along the keys
and merged by the decode's reduce, with no log-sum-exp round trip, no lane
folding and no window kernel. Window V pages are sanitised (non-finite to 0)
so an unseen slot cannot poison `P @ V`, and a row without keys (padding)
writes zeros. Verify and lanes, full and sliding, take the same kernel.

An FP8 KV cache (E4M3, unscaled like every FP8 KV cache here) changes no
structure: trtllm-gen takes the query cast to FP8 as it does for any decode,
and `tree_window_attention` takes the unquantized query and widens the
window's FP8 K/V to its dtype after loading them. In the `mha` leaf only the
`tree_decode` kernel reads an FP8 cache: the tree rows keep the activation
dtype (`query_dtype` returns it for a bound tree), and the kernel widens each
FP8 K/V tile to it after the LDS read, so scores and probabilities stay out
of FP8 for the rows that decide acceptance. Without that kernel (or with
MXFP8, E5M2 or per-tensor scales) `tree_support` refuses the FP8 cache.

MLA runs the same cascade over its latent cache. The prefix half is the leaf's
own MLA decode with its base-2 log-sum-exp: trtllm-gen's MLA decode for
`trtllm_mla`, the CuTe MLA decode (causal) for `tokenspeed_mla`. The window
kernel reads each token's latent row once: its `kv_lora_rank` leading channels
are both the key's latent part and the value, and the rotary channels after
them add a second score product (`ROPE_DIM`; zero for GQA). The absorbed query
the prologue returns is FP8 under an FP8 cache. The window kernel takes it
widened back to the model dtype, which is exact.

### Recurrent state follows the parent

Linear-attention (GDN and Mamba2) layers keep one conv window and one recurrent
state per verify node in the backend's verify scratch. Node `t` starts from the
state after its parent, not after node `t - 1`: `mamba2_verify_scan` takes
`parent_indices` and `gdn_decode_mtp` the tree's ancestor mask (the one tree
attention reads), and both reload the parent's state at branch points (a chain
never reloads). `causal_conv1d_update` with `parent_indices` rebuilds each
node's window from its ancestors' inputs and the initial window. Where the
selected GDN verify kernel takes a separate destination pool
(`gdn_decode_mtp(output_state=...)`), roots read the committed recurrent state
in place and only the node states go to the scratch, so the scratch is never
seeded with a copy of the committed state. The commit copies the scratch row of the
last accepted node, `1 + path[accept_len - 1]`, which for a chain is the
familiar `accept_len`. The fused KDA verify kernel follows a chain and refuses
trees.

Draft trees use ReplaySSM like chains (on by default; staging a recurrent
state per node and per layer grows with the tree, Qwen3.8: 3 MiB x 48 layers
per node). Under ReplaySSM the verify
never writes the state pool. The verify runs a GDN tree of 8 to 16 nodes
(`GDN_TREE_VERIFY_CHUNKED_MIN_NODES`, `GDN_TREE_VERIFY_CHUNKED_MAX_NODES`) in
the chunked form of the delta rule, every node at once with the ancestor mask
in place of the causal one, and keeps no node states; it also writes each
node's replay payload row (`[k | v | a | b]`) as it reads them, so that verify
skips the q/k/v split.

On supported NVIDIA geometry, the kernel registry prefers the CuTe DSL WY leaf
for short chains and 8–16-node output-only trees. Head dimensions, token count,
output-only execution and tree support are selection traits shared by runtime
capability queries and the actual verify call; the runtime does not choose a
WY-specific solution. It computes the same operation with native TF32 MMA and
can fill the same replay payload; state ownership and replay commit stay the
same.

Chains and trees enter through `gdn_decode_mtp`; the runtime passes no
ancestor mask for a chain. The kernel package owns selection between CuTe WY,
the Triton chunked chain and general MTP, including any one-path mask used
internally by the fallback. Capability queries use that same selection
contract, including the pool's state dtype.

Selected implementations prepare their finite compilation variants during the
normal startup forward under `kernel_warmup`; the runtime neither dispatches a
vendor solution nor builds special warmup launches. Unsupported geometry or
platforms use normal registry fallback. Automatic BF16 state writes require the
kernel package's `padding_safe` capability; read-only verify leaves the null
page untouched and ignores padded outputs.

In other trees the state of every branch point (a node with a child other than
the next node) goes to one workspace shared by all layers
(`gdn_decode_mtp(intermediate_states_buffer=...)`, one layer's worth per node),
and a branch reloads its parent from there. Mamba2 has no such workspace: its
elementwise update lets a branch replay the parent's ancestors over the read
state, cheaper than storing and reloading a 4 MiB state. The commit packs the
accepted path's replay payload rows to the window's front (`compact_window_rows`)
and replays them like a chain (`gdn_replay_commit`, or `mamba2_replay_commit` for
Mamba2). With `--disable-replay-ssm`, or where the replay kernel is
unsupported, the per-node staged path remains.

KV compaction covers the attention layers only (`history_group_by_layer`, read
by the router from its bound pool) and moves each physical region once per
cache group, at that group's own verify window.

### Draft lanes write the draft cache like any draft step

Drafting steps `1 .. S-1` run `K` lane rows per request. Step `s` lane `r`
writes draft-cache slot `frontier + (s - 1) * K + r` through the attention
prologue (`publish_draft_step_locations` with `K` tokens per request), like the
chain's draft steps (`(S - 1) * K <= N`, checked in `server_args`). Their K/V
are valid only while the round drafts its tree. The target's verify overwrites
the window (a narrow verify, each request's first `R` keys; the next verify
window starts at the new frontier and writes its keys before it reads them).

Draft writes reach past the verify window: lanes up to
`frontier + (S - 1) * K - 1`, chain steps up to `frontier + S - 2`. Both stay
inside the next verify window (`(S - 1) * K <= N` and `S - 1 <= N`), so a
speculative decode on a decoding role reserves one more verify window behind
its own, from the first decode on (the prefill role hands off before drafting
past its first window). That window stops at the request's token limit (prompt
plus `max_new_tokens`), which admission may have prepaid in full, so it never
demands a page past that limit. A request without a declared budget reserves
no such window: admission validated only its first verify window. Known
limitation: within `N` tokens of the
limit some draft writes (chain steps, block drafters and tree lanes alike)
still land past it. A position past the allocated extent resolves to the dummy
slot, and attention reads it through page 0. This costs draft acceptance
only. The next verify rewrites target KV.

Lane attention is the same cascade with `R = K` over the draft paged cache:
every lane row sees the accepted frontier and, inside the window, only its
ancestors' slots (`lane_mask`). It reads `TreeDraftInputs` (the frontier and
window lengths `frontier + (S - 1) * K`, the lanes' ancestor masks, and
`active`, a Python flag set around each lane forward), which the drafter owns
and writes within the round: lengths once per round, masks by
`draft_tree_expand` for the next step. This is the one exception to the
refresh-only draft metadata contract of
[the unified decode path](unified_path.md). It is graph-safe because the
runtime binds the buffers once at fixed addresses and in-graph ops
write them before the lane forward reads them.

### A drafter may finish its round in the next forward

A drafter may leave its round pending past the forward (`BaseDrafter.finish_round`)
and write the next round's tree in the next forward's settle (`complete_round`;
see [Event loop: design principles](event-loop.md)), which runs before that
forward's draft refresh, so its lanes
read the tables they started on. EAGLE-Harness does, and lists where it departs
from this document in `drafter/eagle_harness/__init__.py`.

A drafter that sizes its tree in that settle may also narrow the verify
(`BaseDrafter.decode_graph_query_capacities`): the decode graph then forwards
each request's first `R < N` window rows, the narrowest captured width holding
every request's tree nodes, which come first, so the rows past them are never
accepted. A batch gathers those rows request-major with their tree metadata
(`target_forward_context`). `prepare_decode_graph_token_layout` picks the
width on the host after the settle, and the drafter pads the target's outputs
back to `N` rows per request. Only EAGLE-Harness does, on graph replays where
its rounds do not chain on the GPU (ROCm); attention DP, vocabulary-sharded or
DP-sampled logits, and a batch holding a request no tracked round drafted for
verify the full window. It describes this in
`drafter/eagle_harness/__init__.py`.

### The drafter scores, the tree selects

`Eagle._score_candidates` is the one place a drafter decides how to score
candidates (today `logprob_topk` over the full draft vocabulary). `DraftTree`
only records `(scores, tokens)` and selects. A child's score is at most its
parent's (`draft_tree_expand` clamps child log-probabilities at 0). A new
drafter changes the scorer, not the tree machinery.

### Next round's tree rides with next round's tokens

The drafter's parents for a pool slot live in `RuntimeStates.future_parent_map`
next to its candidate tokens in `future_input_map`. Rows reset to dummy tokens
(bootstrap, recovery) reset to the chain.

### Tree construction is deterministic

`DraftTree` keeps the best `N - 1` of the `K + (S - 1) K^2` scored candidates.
A child's cumulative log-probability never exceeds its parent's and ties go to
the lower candidate id (the parent's), so the kept set is a tree. `DraftTree`
numbers nodes depth first with each node's best child first, so the most
likely path is `0, 1, 2, ...`. NaN scores (padded requests) rank last, so
lanes and nodes are always fully written.

### Sampled verify keys noise by position

The `triton` sampling backend draws a verify row's target token by Gumbel-max
keyed by `(seed, position)`. For a tree the key is the position predicted by the node
(`vc + depth + 1`, with `vc` the pre-forward input frontier), never its row: each node row samples with its request's
parameters and its offset advanced by its depth, so the token accepted at every
position is the one plain decoding samples there. Acceptance is the greedy tree
walk over those draws, accepting a child when it equals its parent's draw.

The flashinfer backend instead accepts every tree by recursive rejection
sampling (`TreeRejectionSampler`), against the draft q that drew a sampled
node's children (`RuntimeStates.future_draft_q`), exact in distribution rather
than the plain-decoding draw.

The Triton backend does the same for a sampled tree (`tree.draft_q` set) on the
routes with an exact filtered distribution
(no filter, finite top-k with any top-p): each backend computes its own target
p' (the distribution it samples plain rows from) and hands it to the shared
sampler.

Its uniforms are keyed by position too, salted apart from the plain stream: a
node at depth `d` takes lane `i` (its node index) of row
`max(d - 1, 0)`, the bonus lane `N` of row 0, and the next round's offsets
start past every row consulted. The same backend's dense chain rule (the step
drafters' recorded `draft_probs`) keys its accept coin on lane 0 and its
residual draw on lane 1 of the verified row.
The Triton backend's chain verify (DFLASH with a DFlash2 draft under
`--enable-speculative-sampling`) gives up the plain-decoding draw the same way
for rows that carry a recorded q (`future_draft_q`, chain layout: node `i`
reads slot `i - 1`): it accepts by rejection sampling against the filtered
target and resamples from the residual, so the accepted token is an exact
sample from the same distribution but not the token plain decoding draws there.
Its random streams stay disjoint: the residual and bonus draws reuse the plain
stream's position keys, while the walk's draft noise and the accept coins
use their own salted offsets. Greedy rows, rows without a q (slot `-1`) and
routes without an exact filtered distribution (top-p only, mixed batches)
keep the plain-decoding draw.

The `sonic` backend draws every node row the way its `sample` draws
(`sonic.tree_targets`): Philox noise keyed by the request's offset and the
node's depth, and penalties counting the tokens of the node's path on top of
the request's decode counts. The same walk accepts the child holding its
parent's draw, and the emitted tokens then join the decode counts. Like
`triton` it reads no draft q, so the tokens it emits are exact samples of the
target for any tree, and a sampled node is accepted at its target probability.

Backends that can do none of these keep `supports_tree_verify = False` and the
executor refuses tree drafting with them at startup.

## Scope

EAGLE3 and EAGLE-style MTP drafters (the `Eagle` drafter; the multi-depth `Mtp`
drafter refuses trees at startup) and EAGLE4; `greedy`, `triton`, `flashinfer` and `sonic` sampling backends; the `trtllm`
attention backend, the `mha` backend with bf16 KV (or unit-scale FP8 E4M3 KV
on gfx950, through the Gluon `tree_decode`), or `trtllm_mla` / `tokenspeed_mla` for MLA targets and drafts (no
KV parallelism), with bf16 or FP8 E4M3 KV in full-history KV cache groups, alone or inside the
hybrid linear-attention backend (GDN or Mamba2, ReplaySSM or staged); no structured output,
no mixed batches, no pipeline parallelism, no prefill/decode disaggregation, no
attention data parallelism, no sliding window in target layers (draft lanes take a frozen window), no attention sinks in the target
or draft layers, no target or draft that reads request token history or
n-gram (Engram) input history, and separate target and draft attention backends.

Each attention backend node declares its own part through `tree_support()`
(verify and lanes, each supported or refused with a reason).
`resolve_tree_support` composes it over the target and draft backend trees
through `child_backends()` once at startup, before any bind, and reports every
blocker together. Composites never forward the question, so a new composite
cannot silently skip a child. Sliding window and attention sinks are the named
exception: they are per layer and per call, so the `trtllm` and `tokenspeed_mla`
forwards refuse them (`trtllm_mla` takes no sliding window at all), except a
sliding window in the `trtllm` draft lanes.

## Not scheduler or cache state

The only per-request fact that crosses steps is the next round's `parent[N]`,
an attribute of the candidate block `future_input_map` already carries on the
executor side. Lane K/V are round-local: they live in the request's draft
window until the next verify overwrites it (never prefix-matched,
transferred, or freed with blocks), and the per-node GDN states live in
verify-time workspaces (the verify scratch, or the ReplaySSM node-state
workspace), so nothing here is a cache group for the C++ scheduler to own.

## Intended direction

* Tree refresh inside `refresh_decode_metadata`, and leaves branching on a
  tree mask in the verify metadata instead of the query shape.
* The parallel tree conv kernel as the only verify conv kernel if it benches at
  or above the serial chain kernel.

## Tests

* `tokenspeed-kernel/test/ops/test_tree_speculative.py` — the tree window
  kernel against fp32 references from a reference prefix partial (masks up to
  64 nodes, short prefixes, non-finite unseen slots), tree verify and KV-row
  compaction (`test_compact_window_rows_moves_every_buffer`, bf16 and fp8).
* `test/runtime/test_tree_attention_cascade.py` — verify and lanes through the
  `trtllm`, `trtllm_mla`, and `tokenspeed_mla` leaves (each leaf's prefix decode plus
  the window kernel) against fp32.
* `test/runtime/test_tree_attention_cascade_mha.py` — the same through the
  `mha` leaf (the Gluon `tree_decode` on gfx950, else the Triton prefix half),
  over bf16 and, where served, FP8 E4M3 caches.
* `tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_mha_tree_decode_gfx950.py`
  — the Gluon tree decode against fp32: verify and lane rows, one and two
  mask words, sliding, padding requests, NaN in unseen window slots, BF16 and
  FP8 caches under BF16 and FP8 queries.
* `test/runtime/test_draft_tree.py` — tree construction against a per-request
  EAGLE-2 reference, depth-first order, strided roots, NaN scores.
* `test/runtime/test_tree_spec.py` — hidden-row and position compaction; the
  fresh-spec chain; per-group router compaction over aliased layer buffers and
  over MLA latent rows (the value view moves with its key row).
* `test/runtime/test_tree_support_resolution.py` — backend capability
  resolution: supported trees, linear-attention layers, each named blocker.
* `test/runtime/test_cli_config_compat.py` — tree options and every startup refusal.
* `test/runtime/sampling/test_tree_sampling.py` — a chain-shaped tree verifies
  like the chain; every node samples the chain's draw at its depth.
* `tokenspeed-kernel/test/ops/test_attention_gdn.py`,
  `test/runtime/test_causal_conv1d_tree.py`, `test/runtime/test_qwen35_gdn_replay.py`
  — per-node GDN states and conv windows against a per-path reference; the
  ReplaySSM tree commit.
