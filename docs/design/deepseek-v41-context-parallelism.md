# DeepSeek V4.1 context parallelism

DeepSeek V4.1 separates three independent responsibilities:

- Query context parallelism (QCP) partitions prefill queries.
- KV parallelism (KVP) partitions persistent global KV and indexer K pages.
- Decode context parallelism (DCP) computes decode attention over those pages.

All three groups are subgroups of attention tensor parallelism (TP); these
modes do not add devices.

## Query computation

The model-specific indexer QCP path interleaves query rows across attention TP
before indexer query/weight projection. Each rank scores its local queries
against the complete logical history. Logical Top-k IDs and lengths are
gathered back in original row order. The candidate-producing Full indexer and
CED-tail Reindex remain on their existing paths.

Attention QCP exchanges local-head queries for a contiguous subset of query
rows with all heads. Selected prefill attention computes that subset, then an
inverse exchange restores the TP head layout. Layers with only sliding-window
attention (SWA) and global-attention layers have separate minimum query counts
to amortize communication.

These are operator-local partitions. Hidden states, Engram, mixture-of-experts
(MoE), compressor work, and DSpark auxiliary states retain their existing
layouts. The model-wide `--query-context-parallel-size` layout described in
[Model-wide QCP](#model-wide-qcp) is separate; the two cannot be enabled
together.

## Model-wide QCP

On the prefill role in prefill/decode disaggregation (PD),
`--query-context-parallel-size` shards each extend
forward's rows in per-request zigzag order over attention TP (`QueryShardPlan`), from
the embedding through the final norm. Attention heads stay replicated, so a
rank attends its own rows with every head against the complete history and
no partial attention is merged. Backend metadata, positions and cache
coordinates always describe the complete span; only compute rows are local.

- Cache production uses the complete span. Compressor projections and SWA
  rows are gathered before pooling and cache writes, so every rank writes the
  same rows (owner-masked under KVP). Gathered rows are restored to span
  order before compressor pairing, SWA planning, or cache writes. A rank boundary is never a cache prefix
  or a compressor pairing boundary.
- CED narrowing keeps each retained row on the rank that owned it in the
  encoder: the decoder plan retains the original row owners and gathers
  selected rows back into canonical order, without redistribution. The backend plans these row maps once
  per forward from host spans.
- Ranks without local rows still join every collective: projection and SWA
  gathers, KVP history gathers, and Engram and MoE.
- With TP-sharded Engram tables, Engram gathers hash IDs and reduce-scatters
  table contributions back to local rows. A shared host table or a group of
  peer-mapped Engram shards reads each rank’s local query IDs directly.
  The output gathers only the sampled rows. With DSpark it also
  restores gathered CED taps to span order, so the drafter writes the
  replicated SWA-window fields from complete rows.

KVP is either 1 (replicated KV) or equal to QCP, in which case every rank
gathers the same per-request history from the page owners. Model-wide QCP
requires eager, text-only pure prefill without pipeline parallelism (PP).

## Cache ownership

The global ratio-1 and ratio-2 cache groups use existing page-cyclic KVP
ownership. Indexer K shares the ownership of its global KV group. Writes
translate virtual slots to local slots and mask nonowners; logical selections
remain valid across all owners. Prefix matching, allocation, transfer, and
eviction continue to use LCM cache groups.

SWA, compressor tails, and DSpark state remain replicated. Prefill materializes
one request's packed history at a time. Communication copies complete packed
pages, preserving quantized values and scale offsets without dequantizing
and requantizing them.

## Decode computation

Decode and DSpark verification share the metadata-refresh path for eager
execution and CUDA Graph replay. Query heads are gathered across the KVP
group; each rank attends its owned global pages. Replicated SWA contributes
on one rank, and the attention sink is applied once when merging the partial
outputs by log-sum-exp (LSE).

On supported Hopper indexer paths, ordinary Full and Reindex compute local
Top-k candidates and merge their scores and logical IDs across ranks.
The candidate-producing Full source retains complete-history materialization
because its block maxima feed later Reindex layers. Unsupported native paths
also materialize history. This is exact distributed Top-k selection under the
kernel's score/tie rules, not a reduced candidate budget.

Graph decisions use static capacity bounds, never the current verify width as
a substitute for history length. Pointer-keyed selection and geometry caches
are scoped to one forward and invalidated by metadata refresh.

## Configuration

For TP8, enable either or both operator-level QCP paths with:

```text
--deepseek-v41-indexer-query-parallel-size 8
--deepseek-v41-attention-query-parallel-size 8
--disable-prefill-graph
```

Each query size is either 1 (disabled) or the attention TP size. Only
attention QCP requires `--disable-prefill-graph`; indexer QCP also runs under
the prefill graph and requires sufficiently long query/history windows.
Attention thresholds are set by `--deepseek-v41-attention-query-min-tokens`
and `--deepseek-v41-attention-query-swa-min-tokens`.

For V4.1 aggregated KVP+DCP, select the backend and matching sizes:

```text
--attention-backend deepseek_v41
--kv-parallel-size 8
--decode-context-parallel-size 8
```

KVP may be any supported divisor of attention TP. Shared launch validation
requires matching KVP/DCP sizes for aggregated and PD decode engines, and
separate prefill/decode rounds for aggregated DCP. QCP can be enabled with
either replicated or sharded KV. The following V4.1-specific restrictions
apply.

For model-wide QCP on PD prefill, with the global cache replicated
(`--kv-parallel-size 1`) or sharded over the query group:

```text
--query-context-parallel-size 8
--kv-parallel-size 8
--disable-prefill-graph
--disaggregation-mode prefill
--disaggregation-layerwise-interval 0
```

PD prefill can use KVP with DCP size 1 and
`--disaggregation-layerwise-interval 0`. PD decode with KVP takes an equal DCP
size and runs the DCP decode path; prefill with KVP 1 or the same KVP feeds it
through the page-owner transfer planning. KVP requires eager prefill, no
mixed batches, and either no speculation or DSpark; with DSpark both roles
enable it, so the transfer carries the context windows. CUDA Graph decode is
supported.

## Validation and tradeoffs

Runtime tests cover query ordering, head exchange, packed-page transport,
cache ownership, metadata refresh, and selection reuse. Kernel tests compare
partial outputs/LSE against a reference, local Top-k against replicated
scoring, and repeated graph replay with changing lengths. A four-GPU
reduced-model test (`torchrun`) checks model-wide QCP sampled outputs against
the unsharded model, and QCP with KVP against QCP with replicated KV exactly,
including empty query owners and CED narrowing.

QCP targets long-prefill latency. KVP trades communication for persistent KV
capacity; V4.1's small selected-attention workload does not imply a decode
speedup. Performance and model accuracy need paired workload measurements.
Changing collective/reduction order can change greedy outputs, so equal task
accuracy is not a claim of token-for-token equivalence.

### Same-source prefill history reuse

A sharded SWA address plan retains its identity for the same source plan and
query shard within a forward. Both inputs are held by strong references;
equal row counts are insufficient because CED can change row ownership.
Metadata refresh clears these plans together with the existing SWA plans.
Empty query owners retain request entries to participate in KVP collectives.

The existing owner-specific prefill layout can consequently reuse historical
KV already held in its workspace. SWA rows are still rewritten each layer.
An owner write, metadata refresh, or workspace replacement invalidates the
held history. This does not retain history across chunks or change persistent
KV allocation. Under KVP, a hit skips the attention history all-gather and
workspace conversion; Indexer KVP history reuse is tracked separately in
`docs/design/cache-concepts.md`.
