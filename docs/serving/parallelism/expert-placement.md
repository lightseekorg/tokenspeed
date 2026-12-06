# Balance MoE expert placement

Use redundant expert slots and recorded routing load to balance MoE traffic.
Choose a static placement derived from a profile, or rebalance the placement
while serving.

## Static expert placement with redundant experts

Real routing is skewed: a few experts of a layer draw many times their
uniform share of routes, and the rank holding them carries the layer's
critical path. `--ep-num-redundant-experts R` gives every MoE layer
`P = E + R` physical expert slots, `P / ep_size` per rank, and an *expert
placement* decides which logical expert each slot holds, so the placement
replicates a hot expert across ranks. TokenSpeed derives the placement from
recorded load with DeepSeek's EPLB algorithm — once at startup from a
profile record, or online from the live counters ([dynamic
rebalancing](#dynamic-expert-rebalancing)). Models opt in explicitly
(`supports_expert_placement` on the model class) by building their MoE layers
from the placement and loading every placed slot — LongCat-Flash does, and
Inkling2 does for static placements (it does not expose its expert weights to
`--enable-eplb`), and so does Kimi-K3 with attention DP and EP-only MoE
(MegaMoE, or the all-to-all / all-gather dispatch to the local MoE; static
dispatch, no load recording or online rebalancing).
DeepSeek-V4.1-Flash supports static placement and online rebalancing with
attention TP1, MoE TP1, MegaMoE and `--ep-dispatch-algorithm static`.
TokenSpeed refuses the placement flags for any other model, so it
never installs a placement only to ignore it.
`--ep-num-redundant-experts` also needs expert parallelism (`ep_size > 1`):
replicas live on other ranks. It also serves an EP size that does not divide
the routed experts: Kimi-K3's 896 experts run at EP20 with
`--ep-num-redundant-experts 4` (900 slots, 45 per rank).

Record, place, and route a static placement in the following order:

1. **Record** the load of a representative workload. Serve with
   `--expert-distribution-recorder-mode stat --ep-dispatch-algorithm
   static_with_zero_expert` (`static` for models without zero experts): the
   router counts every route into a per-layer, per-physical-expert counter
   on the device, and the `EXPERT_LOAD` profile activity frames the window.
   Only real tokens count: a padded replay (a decode graph at a ladder batch
   size, a prefill graph at a bucket, an idle attention-DP rank) feeds
   filler rows through the MoE layers, and the graph owners mark those rows
   in a device-side live-row mask before the replay and clear it after, so
   the counters see traffic, not padding. Startup forwards (autotune,
   warm-up, graph capture) are not traffic either: the runtime zeroes the
   counters once capture is done, so the first window -- a profile's or a
   rebalance's -- starts at the first served forward.

   Start a profile with the `EXPERT_LOAD` activity and an `output_dir` (the
   engine's `ProfileReq` control operation, which the frontend driving the
   engine sends; under `ts serve`, the gateway's `POST /start_profile` with
   `{"activities": ["EXPERT_LOAD"], "output_dir": ...}`), serve the
   workload, then stop the profile (`POST /stop_profile`).

   Stopping writes one record per rank,
   `<id>-<rank tag>.expert-load.pt`, holding what *that rank's* router
   counted: `physical_count` (`[layers, slots]`, int64), the same summed
   over each logical expert's replicas as `logical_count`
   (`[layers, routed experts]`), the `physical_to_logical_map` that produced
   them and the rank's `ep_rank` / `ep_size`. **The serving path deliberately
   does not reduce the records**: a profile stop reaches attention-DP
   workers independently, and a rank running a collective inside the request
   would wait on a peer still synchronizing its scheduling round.
   `merge_expert_load_records` takes the sum over the EP group when it
   consumes the records: under all-to-all EP every rank counted its own
   tokens, so the merge needs every rank's record; under replicated-input EP
   every rank counted every token, so one record is complete and merging
   more only scales the counts uniformly, which the placement algorithm is
   blind to.

2. **Place**: restart with the redundant slots and the recorded load,
   pointing `--init-expert-location` at the directory (or a glob) of the
   records to merge them. Records with `[windows, layers, experts]` logical counts
   retain matching windows across ranks. Different window counts or a mix with
   `[layers, experts]` records are combined using per-expert totals.

   This command fragment uses `/tmp/expert-load` as the record directory;
   replace that path with your directory or glob:

   ```bash
   --ep-num-redundant-experts 128 \
   --init-expert-location /tmp/expert-load \
   --ep-dispatch-algorithm static_with_zero_expert
   ```

   `P` must divide over the EP size (LongCat 2.0: 768 + 128 = 896 slots at
   EP128, 7 per rank). The loader fills every local slot from the logical
   expert the placement assigns it — one checkpoint tensor lands in each of
   its replicas, and RL weight sync through the same path does too.
   `--init-expert-location` also accepts a single record file (its
   `logical_count` alone). A file holding only a `physical_to_logical_map`
   pins a placement exactly. `--eplb-algorithm` selects the balancing
   algorithm (`auto` picks the hierarchical variant when the model's expert
   groups divide over the nodes). The merged record's per-layer
   *balancedness* (mean rank load over the busiest rank's load) is what to
   compare between placements.

3. **Route**. The router emits physical ids. Zero experts (LongCat) stay
   `-1` and never enter the tables. How a route picks among an expert's
   replicas follows the MoE kernel:

   - Under all-to-all EP (DeepEP) each rank routes only its own tokens, so
     every rank dispatches to its *nearest* replica — one on the same GPU,
     else on the same node (nodes taken from the EP group's actual ranks),
     else a seeded fair draw — through a static per-rank map
     (`--ep-dispatch-algorithm static*`; the `dynamic*` variants draw at
     random per route). The runtime computes the map only on this path.
   - Under replicated-input EP (every rank routes every token, such as the
     rl-bitwise slot-combine path) exactly one rank must compute each route, so the
     replica is a pure function of the token:
     `replicas[logical, (token row + route rank) mod replicas]`, identical
     on every rank. TokenSpeed refuses random replica choice on this path.

   Under `--numerics rl-bitwise` the placement must be deterministic (static
   algorithms only). The MoE output remains
   a pure function of the token and its routes, so a placed server stays
   bitwise aligned with the trainer.

A placement is only as good as the recorded distribution's match to the
traffic it serves: record on production traffic and re-derive when it
drifts. Decode benefit depends on the kernel being row-bound. Where a grouped
GEMM streams every touched expert regardless of row count (small decode
batches), balancing the rows changes little.

<a id="deepseek-v41-with-dspark"></a>
## DeepSeek V4.1 with DSpark

With online EPLB, V4.1 hashes each local token row and its EP rank to a replica and counts live routes.
When using its DSpark draft, choose explicitly whether to rebalance it.
`--eplb-balance-draft` starts the draft with a trivial placement and gives it
its own redundant slots, staging buffer and apply chunks.
`--no-eplb-balance-draft` keeps the draft on its ordinary layout.
Offline `EXPERT_LOAD` profiles record the target.

## Dynamic expert rebalancing

`--enable-eplb` re-derives the placement while serving and moves the expert
weights to match, so the placement follows drifts in the traffic's expert
distribution without a restart. For example, a LongCat launch can use this
command fragment:

```bash
--enable-eplb \
--ep-num-redundant-experts 128 \
--expert-distribution-recorder-mode stat \
--ep-dispatch-algorithm static_with_zero_expert \
--eplb-rebalance-num-iterations 10000 \
--eplb-rebalance-layers-per-chunk 4
```

`--eplb-window-size W` sets the number of forwards sampled per snapshot.
The first snapshot is taken after `W` forwards, then every
`--eplb-rebalance-num-iterations N` forwards using the most recent `W`
(default `W = N`). Real and DP-idle forwards both count. The runtime derives a
new placement from those routes, and the weights move. `--eplb-rebalance-layers-per-chunk L`
bounds the stall each scheduling round pays: the rebalance switches the
model's MoE layers `L` per round, each layer's weights first and its routing
tables right after, so a forward never sees a layer whose tables and slots
disagree.
TokenSpeed allows `--ep-num-redundant-experts 0`: the rebalance then only
permutes experts across ranks. `--init-expert-location` still seeds the first
placement. The `RebalanceExpertsReqInput` control operation starts one
rebalance with weights resident on all ranks. A full-window trigger snapshots immediately.
With a short window it opens a sample or waits for the remaining forwards.
A missed deadline starts a fresh window after the previous rebalance. TokenSpeed refuses the
`EXPERT_LOAD` profile activity under `--enable-eplb`, since the rebalance
owns the same counters. The engine log reports the balancedness each snapshot
saw and the one the new placement is expected to reach.

Each rebalance proceeds through the following stages:

1. **Snapshot.** The runtime copies the counters to the host and zeroes them
   in one step on the execution stream, so the window boundary is exact at
   forward granularity. Logical counts credit the expert owning each slot at dispatch,
   even when a window spans a placement switch. Under replicated-input EP (every rank routes every
   token) each rank's counters already are the group load, and the runtime
   compares the ranks' checksums — a difference means the ranks routed
   differently within a forward, a correctness bug, so the server fails
   rather than average the difference away. Under all-to-all EP (DeepEP) each
   rank counted its own tokens, and the runtime sums the load over the EP
   group.
2. **Compute and commit.** EP rank 0 derives the placement on a solver thread.
   After 200 more forwards it
   broadcasts the result over the EP group, and every rank plans the same
   slot moves from the old and new rows. Only the `[layers, slots]` map
   crosses the wire. Each rank rebuilds the inverse tables locally.
3. **Apply, one chunk per round.** Each rank receives every incoming slot
   into a staging buffer reserved at startup (one layer per participating model, before
   startup sizes the KV arena) and sends every outgoing slot from its live
   tensor, in one batched P2P over the EP group. A same-GPU move goes
   through staging too, and a slot that needs an expert an earlier local
   slot just received copies it from there. Both ends order the P2P by
   logical expert id, so the pairs match on every rank by construction. The
   rebalance prefers a same-node source and spreads destinations evenly over
   the sources. The processed parameters move as bytes — quantized weights
   and scales included — so the rebalance re-derives nothing.

Snapshot, commit and apply each run through the same
attention-DP same-round gate as the RL weight ops, so all ranks switch a
layer in the same round and a weight update can never interleave with a
chunk (both are blocking device ops, one per round). A weight update between
chunks lands in the current placement: the loader reads the live map, and
the pending chunks copy whatever the source slots hold. An idle engine takes
no snapshot (the counter is frozen) and a pending commit waits for forwards.
The engine refuses a memory-saver release while a rebalance is in progress.

The routing path is unchanged: slot ownership stays contiguous per rank, the
replica choice is a pure function of the token, and a placement change alters
only table entries and slot contents. Under `--numerics rl-bitwise` the
MoE combine must be placement-independent (slot-order combine) for the
output to stay bitwise identical across a rebalance. The envelope folds
`--moe-combine-order slot` in, so it accepts the combination (see the
[numerics design](../../design/numerics.md)).

To verify a rebalance, inspect the engine log for the balancedness observed
in each snapshot and the balancedness expected from the new placement.
