<a id="scheduler-admission-retraction-and-restore"></a>
# Scheduler: admission, retraction, and restore

The C++ scheduler (`tokenspeed-scheduler/`) decides, once per round, what each
engine does next. This document covers one axis of that: **at what granularity
KV capacity is admitted**, what happens when admission fails, and how a
retracted request comes back — per engine role.

For the control plane and data plane split that consumes these plans, see
[Event loop: design principles](event-loop.md). For the vocabulary used here—
prefix granularity, cache groups, and LCM blocks—see
[Cache concepts: prefix matching vs. storage](cache-concepts.md).

## Request slots and active decode capacity

The rank-local `max_batch_size` bounds model forwards and, on a D role, active
decode permits. The separate `max_resident_requests` bounds the shared request
pool. On a D role, `disaggregation-decode-extra-slots` adds resident rows without
enlarging model batches. `RemotePrefilling` and a `PrefillDone` waiting for its
first decode hold a request row and KV pages but no execution permit. All
these requests share one pool; extra rows are not a dedicated transfer pool.

On a D role, the first local decode acquires a move-only permit and keeps it across rounds.
The wait for that first permit is a time-to-first-token cost: the first-token
boundary is the first local decode output, so `decode_ready_wait_seconds`
lies inside TTFT and outside TPOT.
Permit admission for a newly completed prefill does not displace an
already streaming request; KV-capacity recovery follows the victim policy below.
Restoring a Decoding request reserves a permit before issuing the restore;
the transfer owns it until acknowledgement, including after cancellation.
Finishing requests keep their request row, KV pages and any decode permit
until outstanding results land.
An abort drains those results without publishing its completed pages.
This cancellation rule applies to all engine roles, including when the
extra count is zero.

A client cancellation after remote KV lands must not wait for a first decode
permit. The control plane queries the scheduler's PrefillDone state, with no
forward result in flight, and immediately applies the existing Abort event.
The ordinary data-plane release and replica retirement fences still complete
before its resource certificate. A transfer in progress or an already queued
decode does not satisfy that predicate and retains its existing owner lifetime.
Retraction relinquishes the permit once the existing in-flight guards allow
the request to leave; readmission obtains a new one ahead of fresh work.

A missing request row or decode permit is a scheduling wait, not a cache
capacity failure. Only a failed KV admission enters the existing capacity
recovery policy. Only the D role allocates decode permits, including during
restore. The P role hands execution to its peer; the fused role already
bounds resident requests by max_batch_size. Both roles report zero active
decode permits and zero requests waiting for a permit.

Forward resources belong to the request's current FSM state. Admission may
reuse a reference to those resources within one attempt; the reference must
not cross a state transition or outlive the request.

### Execution slots

Each forward row carries an **execution slot** (`ForwardBatch.execution_slots`,
`Request::ExecutionSlot`) in `1..max_batch_size`, indexing per-slot execution
workspace outside KV pages, including GDN and KDA retained decode records.
Its capacity follows `max_batch_size`.

- **D role:** the decode permit (`-1` on `plan.remote_prefill` before permit
  acquisition).
- **P / fused roles:** the request row (`-1` on `plan.remote_decode`, run by
  the peer).

Runtime contract (slot RAII lifetimes and in-flight guards are unchanged):

- Rows in one batch hold distinct execution slots; a slot is released only once
  no forward is in flight for its holder.
- `execution_slot_fresh` is true only on a request's first forward under its
  current `ForwardResources` (after admission or restore),
  telling the runtime to clear that slot's workspace before the forward.
- **Fold, then clear.** Retraction captures the victim's execution slot in
  `state_folds` (column 1 of `state_folds_arrays()`) before releasing it, so a
  later row in the same plan may take it fresh; the runtime runs folds ahead of
  stores, copies, zeroing, fresh clears, and forward on the same stream.
- **Only forwarded slots fold.** `liveDeferredStatePages` requires
  `Request::ExecutionSlotForwarded()` (set on the first forward); a restored
  victim retracted before its first resumed forward emits no fold, preventing
  stale records from a prior owner overwriting its restored live block.

<a id="1-admission-is-per-chunk"></a>

## Authoritative admission for Ready D

Ready D requires completion reservation and no retraction. Its authoritative
admission entry prepares the ordinary first remote-prefill admission before
acknowledging a frontend. That admission owns a real request-pool row and the
physical pages for the prompt, declared remaining output, and overlap/verify
headroom. Sliding-window and State groups keep their existing group-demand
rules. A cached prefix may share immutable pages; writable completion pages
are already allocated. There is no separate logical capacity subtraction.

An unsubmitted AdmissionReservation owns the request and its prepared
first-chunk event. The request's AdmissionResources holds that event while
grammar or Bootstrap is pending, so cancellation destroys the same slot and
page owners without requiring a scheduling round. First-chunk planning reads peer landing and shared L2
metadata from these resources while the request still awaits bootstrap.
Submission checks the complete immutable RequestSpec and the originating scheduler, then moves the
same request into the ordinary queue. Bootstrap makes it eligible to consume
the prepared event; it does not allocate again. Pressure thresholds gate new
preparations, never execution of a preparation that already owns its pages.

Ready imports and legacy Add calls on this service use the same entry. A
legacy batch acquires every guard before submitting any request; Busy drops
all of those guards. Pending imports count toward the existing import quota,
while free residency always comes directly from the physical row allocator.
After the first remote-prefill operation is emitted, its ordinary PD lifetime
owns the resources: cancellation or a failed transfer cannot release them
until transport retirement and any outstanding forward results are known.
Frontend disappearance, retries, and lease expiry do not retire those owners.

An active Ready request retains its received and generated KV through every
completed-page publication. The cache may index an existing canonical block,
but publication must not redirect the live request to it: equal token hashes
do not establish bitwise-equal KV when producers used different prefill shapes.
This uses the same copied publication references as P transfer sources; the
request keeps its original physical owners within its prepaid completion budget.
After the final forward and transport retirement, ordinary terminal publication
and RAII release still apply. This state-preservation rule does not promise
bitwise equivalence between separate cold and cached prefill computations.

The authority is limited to Ready D. P-role chunked prefill and ordinary
non-Ready scheduling retain their existing queued admission behavior, and
reject this authoritative API. Mirrored-rank agreement and idempotent
frontend acknowledgement belong to the native control plane. A guard must not
outlive its scheduler; the native binding retains the scheduler owner with it.

## 1. Admission is per chunk

An optional `--chunk-prefill-kv-size` also bounds the KV read by a local
prefill batch. The runtime converts its token capacity to
`max_kv_page_num` using `prefix_granularity`. Admission rounds each request's
cached-prefix-plus-current-chunk length up separately, then sums those page
counts; shared prefixes still count for every request. A candidate may use only
the remaining pages. When configured, the page-aligned token capacity must be
strictly greater than `max_req_input_len`; startup rejects an undersized budget
instead of reducing the prompt limit. Decode and remote PD landing do not spend
this local-prefill budget. Omitting the limit preserves the existing policy.

The scheduler schedules a prompt's prefill in chunks bounded by
`max_scheduled_tokens` (`--chunked-prefill-size`). It admits capacity **for
the chunk being
scheduled, never for the whole prompt**: `schedulePrefill` /
`schedulePrefillFirstChunk` build one `GroupDemand` per cache group sized by
this chunk's tokens, and the coordinator either grants the pages or the
request stays put. Alongside the demands, one `RequestProgress` per request
carries what it computed since its previous admission — the prefix pages
completed and its computed-token count — which the coordinator publishes
and reclaims inside the same `Admit` (`AdvanceRequestProgress` in
`scheduler/operations/progress.h` is the one place that hashes those pages
and builds it; see [Cache concepts](cache-concepts.md#the-coordinator-layer-csrccachecoordinator)
for why publication rides with admission).

**Only scheduler admission may grant Device cache pages to a request.**
When the scheduling policy selects a request for a step, its admission path
submits the per-group demands to the cache coordinator (`CacheCoordinator::Admit`).
For a first prefill chunk, one grant covers both the Device destinations for
loading a cached prefix and the new pages for computing that chunk. Transfer
code must use the destinations in that grant. It must never allocate pages
directly from the Device pool or make a separate admission call ahead of the
policy to reserve them. A resident prompt receives capacity one chunk at a time.
An early reservation can take the pages it needs to reach its next chunk.

Pages are published only for later admissions to match
(`SchedulerConfig::PublishesCompletedPages`). With prefix caching disabled, no
admission matches either tier or prefetches from L3, so chunk ends, decode
steps, and the finish hash and publish nothing, and a finished request's pages
return straight to the pool. Published, they could only stay resident until
an allocation evicted them, and on a D node, which allocates every request's
whole prompt, every allocation would first walk the eviction order. Admission
does not hash the prompt either, since there is nothing to probe, and nothing
is written to a Host cache, which no probe could read. A retraction publishes
its victim either way; with a Host cache, the image's L2 leg is built from that
publication.

Decode-role remote admission covers the complete unmatched prompt in one
landing window. Local prefill chunk limits and junction cuts do not shorten
it: the peer transfers the full prompt's KV past the hit and its prompt-end
state (unless this node already holds that exact checkpoint, §3.2). The window
must reach `PrefillSize()` so the first decode consumes its reserved input
width. A truncated remote window would leave that reserve at zero and delay
later cache growth even though the device has committed the full prompt.

**L3 is fetched before admission, never by it.** A request waiting for QUERY
or GET is `Prefetching` and absent from forward candidates. `Submitted` keeps
its ordinary admission meaning, including mixed-mode token reservations and
retraction demand. The wait carries a `Bootstrapping` or `Submitted`
continuation so PD bootstrap can overlap it. A completed read's bounded Ready
hold moves with that continuation until admission acquires its Host sources.
`StorageTransferManager` owns query/GET/PUT tickets, Host references and the
bounded backup queue. The request holds no Device pages or request-pool slot
while preparing. Runtime workers report object and retirement facts; the C++
group matcher chooses the
reusable boundary and ordinary admission acquires the resulting Host entries.
A soft deadline permits recomputation without retiring native I/O. Failed GET
rows and detached GET jobs cannot publish data. An attached, retired GET may
publish its successful rows even when other rows failed; ordinary group
matching determines the reusable boundary. Buffers still owned by native I/O
remain held.
State groups use the same checkpoint matcher and fixed two-slot layout as
local hits. Retraction remains an exact image restore, never an L3 re-prefill.
The D role probes Device and Host history and receives missing data from
its peer.
For lifetime and admission limits, see
[Asynchronous global L3 cache](async-l3-cache.md).

**A shared L2 pool is asked before admission, never by it.** With
`shared_l2_config` the rank's Host tier is the proxy of one Host L2 pool that
every rank of the prefill and fused instances shares (the decode role does
not use one): an owner process keeps the pool's index
(`SharedL2Pool`, the Host L2 code over pages it holds no bytes of) and
provider processes its bytes. The main rule is three sentences:

1. At the head of each scheduling round a rank sends the prefixes of
   its newly arrived prompts to the pool's owner in one blocking call, and
   applies the answers before it plans.
2. A hit is admitted like a local Host L2 hit: Device pages are allocated,
   the pages are read from the pool by RDMA behind the forward, and the
   prompt computes only the tokens after the hit.
3. Pages a forward completes are written to the pool once that forward has
   landed; the owner registers them under the Host L2's retention rules, and
   every rank's later lookups can hit them.

The scheduler's part of each sentence follows. The loop's part, and the one
list of the special cases with where each is handled, is the *Shared L2
pool* entry of `event-loop.md`.

- *Lookups.* `StartSharedL2Lookups()` hands the runtime each waiting prompt's
  lookup once, and none for a prompt whose Device prefix already covers what
  it may reuse. Before a plan the runtime asks the owner about all of them
  in one request, waits for the reply and applies the answers
  (`ApplySharedL2Answers`), each of which names its prompt by its request
  id; a `Submitted` prompt is absent from forward candidates until its
  lookup is settled, that is answered or turned out not to be needed
  (`AdmissionResources::shared_l2_lookup_state`). A miss is an answer that
  names no page, and its prompt computes.
- *Hits.* An answer becomes proxy Host entries, each standing for a pool
  page the owner pinned under the answer's ticket; from there admission,
  junction cuts and load-back are the Host L2 code. The prompt's
  pre-admission state holds the entries
  (`AdmissionResources::shared_l2_hit_blocks`): dropping it lets them go,
  while a load-back the admission started holds its sources until its ACK.
  Each plan drops a ticket's proxy entries from its answer's last one back,
  up to the first one a waiting prompt or a load-back still holds, and
  releases the tickets left without an entry: an entry nothing
  holds stays while a later one of its ticket is held, and the owner keeps
  the ticket's pages pinned meanwhile.
- *Writes.* Publications are written to the pool from the write-through
  store queue (`TierTransferManager::StartSharedL2Writes`): at most
  `max_writes_in_flight` writes of `max_keys_per_write` blocks are in
  flight, and only those pin their Device sources, until the runtime reports
  each one done; the rest wait as keys. A plan starts them after its
  admissions; a request's finish starts them too, before its pages are
  released, so that the next plan's admissions cannot evict the pages those
  writes read, and the next plan carries those writes, even one that runs no
  forward. Because the rank's Host tier is only a short-lived proxy of active
  lookups, finish skips leading prefix pages confirmed in the pool at
  admission or freshly queued by contiguous streaming publications
  (`CacheProgress::shared_l2_covered_prefix_pages`) and queues only the
  remaining full pages, any published tail, and any newly published
  page-aligned State checkpoint on an already-covered boundary. A write carries each State
  checkpoint among its blocks (its tokens, page hashes and tail), which the
  owner's checkpoint retention ranks by. The runtime relays the plan's shared L2 ops (write, release,
  touch) to its pool client and none blocks it.

A first admission with no free request-pool row skips prefix matching; with
prefix caching, the prompt was hashed when it was submitted. This is a slot
constraint, not a KV capacity failure: it does not trigger retraction.
Asynchronous L3 preparation runs before forward scheduling and can still fetch
Host data while rows are full, because it owns no row. Resident prefill chunks
and restore admissions keep their existing paths.

**What the probe may claim.** Before the first chunk, `matchPrefixAtAdmission`
probes the prefix cache for the prompt's leading pages and for a published
tail inside the page after them (`PrefixProber::ProbePromptPrefix`, see
[Cache concepts](cache-concepts.md#the-coordinator-layer-csrccachecoordinator)):
the hit boundary `T` is a token count, and `extend_prefix_lens` carries it
as is. The probe is bounded
in tokens, and the bound is the minimum of two rules: the configured replay
tail (`prefix_replay_tokens`, at least the final prompt token, which is always
recomputed to produce logits) and the request's own
`RequestSpec::max_cached_prefix_tokens` (default `INT32_MAX`, no bound); a
hit may end exactly at the bound. The
per-request bound exists for prompt (input) logprobs: a request that returns
them from position `s` needs logits for every position at or after `s`, and a
cached position has none, so the runtime admits it with the bound set to `s`
and the positions `>= s` are recomputed as ordinary prefill input whatever the
cache holds. The bound limits the probe itself, not a later trim, so excluded
hit pages are never claimed and the recomputed suffix lands on private pages.
Only a `Submitted` prompt is probed: a retracted request is never re-probed;
it comes back by restoring its image (§4), so no position whose logits were
produced is ever matched against another request's pages or recomputed. The
decode role of a disaggregated deployment never computes prompt rows (the
prefill node returns the logprobs), so the runtime leaves its bound at the
default.

The input's full-page chain hashes and their expansion into per-group cache
keys are prepared once per request. A failed first admission reuses those
immutable identities and probes the current Device and Host contents again;
it never reuses a previous residency result. The keys are shared with the
pending probe, including optional checkpoint retries. The pre-admission state
owns the request's reference and releases it when the first admission succeeds.
The pending match views the request-owned hashes. Mutable execution progress
copies the reused prefix only after admission succeeds.
KV-event descriptors are also registered only after first admission succeeds,
before any new cache publication, so capacity-blocked retries do not rebuild
them; cold absent pages are deferred until their publication, while Host-warm
extension pages and any resident, undescribed lower-tier full pages (for
example, after an L3 read into Host) are registered at admission.

An eviction write-back releases its Device entries before its Host segment
becomes visible. If recorded or in-flight segment keys would extend a submitted
prompt's hit under the ordinary matching rules, first admission waits for
the copy ACK and probes again. The request holds no pages or request slot
while waiting and is not a capacity blocker; other prompts and decodes can
run. Unrelated copies, keys without a complete usable checkpoint, and keys
beyond the request's cache bound do not delay admission. The pending keys
are only evidence that waiting may help: no load or hit accounting uses
them before publication.
The coordinator maintains their membership from eviction recording through
segment settlement, including evictions by earlier admissions in the same
plan, before the transfer manager drains them. Repeated records of one key
keep it pending until all settle. A segment refused Host placement settles at
the drain, so its keys cannot keep a later plan waiting. Each probe uses fresh
cache residency with this maintained key set; it does not rebuild the set or
reuse a previous reachability result.

Decode consumes an existing reserve and reclaims any expired sliding-window
blocks in place when no page or pending State checkpoint became complete and no
group needs new blocks; such a step needs no admission. Any other step
publishes and admits on progress staged in place (see "resources and publication
progress land when an admission succeeds" in §2), so a failed admission still
leaves the request unchanged. Previously published checkpoint holders are
released after the in-place step, as they are after a successful admission.

Two adjustments ride on top of the raw chunk size. Both are pure token
arithmetic kept out of the planner: how a chunk is cut lives in
`scheduler/operations/prefill_chunk.h` (`PrefillChunkTokens` is the one
entry both prefill paths call), what each group demands for it in
`scheduler/operations/group_demands.h` (`ReservePrefillDemands` and
`ShapeReplayablePrefillDemands`).

**Junction cut.** A chunk is never shortened to a page boundary: a prompt
end publishes its partial page as a tail (§1.2), so a chunk ending mid-page
costs nothing. The one cut is the *junction* of a hit: when the KV reach `T`
lies past the hit `T_s` (`AdmissionResult::junction_tokens`, kept in
`CacheProgress::junction_tokens` until a chunk passes it), the first chunk
after `T_s` ends exactly at `T`, so the natural checkpoint it leaves coincides
with KV already cached and the next prompt sharing that prefix resumes at `T`
in every group. With restricted State groups (G > 1) chunk ends stay on the G
grid, so an on-grid junction publishes only when a chunk end lands on it.
With a State group, the KV reach is at least the
prefix-closed groups' coverage, rounded down to the checkpoint grid (a
restricted State group, `checkpoint_granularity` G > 1, publishes only on
multiples of G, so a junction off that grid could never be resumed at):
`T_s` falls short of it where a State checkpoint is missing, and also where a
sliding window is -- a producer publishes its window only where its chunks
end, so a prompt that diverges inside another prompt's chunk finds the full
history cached but no window there. The chunk cut at `T` writes its own
window and publishes it with the checkpoint, like any chunk end's completed
pages. Without a State group (a sliding-only model) there is no checkpoint to
publish, and the D role's probe leaves the State groups out (its prompt
arrives by transfer): both keep the reach every token-spanned group accepts,
as before. The next chunk's admission publishes that checkpoint
(`PublicationPoint::kStateCheckpoint`): the state under the junction's key
and the windows the chunk wrote under their own page keys, but not the
full-history KV there, which is cached already, so the owner keeps writing its
partial block and needs no copy-in (`cache-concepts.md`, copy-in). Every other chunk end publishes only
its completed full pages.

The trade-off: a junction publishes one checkpoint, and reaching past a
missing window moves it from the producer's chunk end below the coverage
(the last boundary with a window, where the cut used to land) up to the
coverage itself. A later prompt diverging between the two finds neither and
resumes at the next checkpoint below (for example, a producer chunk end at 8, a
coverage of 10: a prompt diverging at 9 resumed at 8 before and now at 0).
The common case it serves is the opposite one: siblings that share the whole
prefix up to the coverage, which now resume there instead of a chunk earlier.

**Reserve.** What an admission holds beyond the chunk it computes is stated
once per round (`PrefillReserve`: decode width, whether the round completes
the prompt, prompt headroom, the sliding-window growth recycling cannot
fund) and turned into each group's page demand by
`ReservePrefillDemands` — the only writer of `GroupDemand::reserve_tokens`.
It picks the rule by the group's kind, never by call site:

- *Full-history* groups hold the decode slot — the chunk that
  completes the prompt reserves `decode_input_tokens`, so the first decode step
  is guaranteed a slot; intermediate chunks reserve nothing because they are
  not about to decode — raised on a decoding role's first chunk to the rest of the prompt
  plus the admission headroom (§4), so a partially prefetched request is never
  stranded.
- *Sliding-window* groups recycle slid-out pages, so they hold the decode
  slot, raised on a decoding role's first chunk, while another request holds
  pages, only to the growth recycling cannot fund, capped by the window's
  lookback (`window - 1` tokens) and the prompt headroom. That growth is the
  larger of two terms: a prefix hit (a shared page frees nothing when it
  slides out), and the rest of the prompt when a local chunk leaves some
  behind (the next chunk reads this one's lookback before any of it can slide
  out). A replayable group skips both prepay terms and holds only the decode
  slot: its hit pages are private, and each local chunk materializes only its
  trailing retention window as a sparse suffix (§1.3), so slots prepaid right
  after chunk 1's boundary would sit unused whenever chunk 2 jumps past the
  window; chunk 2 therefore asks the pool for its fresh boundary window (while
  chunk 1's boundary remains readable, after which chunk 3+ recycles the prior
  boundary window), and unfunded chunk-2 growth falls back to empty-round
  retraction (§2). For non-replayable sliding groups the hit term also drops to
  0 once the prompt's own tokens after the hit reach
  `window - 1 + block_granularity`: every hit page then slides out before the
  first decode. A remote landing has no later local chunk, so it prepays only
  the hit. Any other page holder raises the reserve, not only one sharing the
  hit: the prepay deliberately covers hit pages that may become shared after
  the admission. With no other request holding pages the raise is 0 and the
  group holds only the decode slot: hit pages are then held by the prefix
  index alone and recycle like the request's own, and the single-request bound
  (§1.4) counts no prepay, so a prepay could leave a request the bound accepts
  inadmissible on its own. Growth left unfunded by pages taken after the
  admission is left to the victim policy's empty-round retraction (§2).
  Broadcasting the headroom to them once kept a 54K-token DeepSeek-V4 prompt
  waiting on a pool that had room for it.
- *State* groups reserve nothing: their two-slot table holds one live block in
  steady state whatever the prompt length, and non-publishing intermediate
  prefill chunks and decode steps write the live slot in place (§1.2).

The decode slot is reserved on **every** role, the P role included. A P node
never decodes locally, but with speculation configured the forward that
completes a prompt runs the drafter once and writes its candidate block into
the `decode_input_tokens` slots behind the prompt — the same window a decoding
role verifies into — before `plan.remote_decode` ships the candidates. Without
that reserve those rows have no page and fall to the dummy slot, and the block
attention that reads them back proposes garbage. What P does *not* reserve is
decode growth: no admission headroom, no overlap protection (§3.1). The
capacity model (§1.4) states the same split.

<a id="11-head-of-line-an-incomplete-prefill-holds-the-queue"></a>
### 1.1 Head-of-line: an incomplete prefill holds the queue

Local prefill scheduling is selected once when Scheduler is constructed.
The PrefillPolicy factory selects fifo or short-prefill-first through
`--prefill-scheduling-policy`. The `--enable-short-prefill-first` flag is
temporarily retained for backward compatibility; use
`--prefill-scheduling-policy short-prefill-first` for new configurations and
migrate existing uses to it. Omitting both selectors preserves the existing
default; supplying both is rejected.
This controls local engine admission order; gateway routing is configured
separately.
These are the two production policies. Their Schedule methods
run one shared serial template, and PrefillSchedulingContext reuses the
scheduler's existing admission operations. Policies carry the request pointer
and its position in the round's stable candidate span together. The context
checks both in constant time at prefill admission, rejecting
out-of-range positions and mismatched requests without rescanning the queue.
The prefill gate runs before carry probes, preserving the bounded probe window. Head-of-line stopping,
oldest-request protection and P-role carry/fill retain the rules below.

The serial policy stops selecting candidates after scheduling a chunk of a
prefill that is still incomplete. Nothing behind it is scheduled that round
(on the P role, whole prompts complete beside it in the budget its chunk
leaves; see the end of this section). A resident chunk that fails
admission ends the prefill phases too: admitting anything behind it would
strand it.

The reason is that per-chunk admission gives an in-progress prefill **no claim
on the capacity it still needs**. Let a newcomer take pages while a prompt is
half prefilled, and the half-prefilled one may never assemble its remaining
chunks — it holds pages, makes no progress, and eventually has to be retracted,
throwing away work already done.

The cost is one round of queue latency; the alternative risks a retraction
cycle. One full chunk already saturates the GPU, so interleaving a newcomer
into the same round buys no throughput to offset that risk.

**Holding is a property of the *incomplete*, decided at plan-build time.** A
chunk that reaches the end of its prompt moves the request to `PrefillDone`
inside the same plan build (`SchedulePrefillEvent` picks the successor state
by whether the window reaches `PrefillSize()`), so a prompt scheduled in full
never holds the line. A round can therefore carry **several prefills that
complete this round plus at most one truncated one — and the truncated one is
necessarily last**, because the serial policy seals the phase the moment it
appears; a chunk that carries whole prompts (end of this section) is admitted
before them, but its row moves behind theirs. The runtime relies on this order
(`unified_path.md`, "Prefill requests without generated outputs"). With 6K of
budget left and prompts of 2K / 1K / 10K waiting, the round schedules the 2K
and the 1K in full and the first 3K chunk of the 10K prompt, then stops. The
same rule makes the finishing round of a chunked prefill cheap: its final
chunk releases the line *within* the round, so the prompts queued behind it
start in that round, not the next.

**Decodes are not part of the line.** In mixed mode the decode batch is built
before the prefill phases and takes its token budget first (§3.3), so a round
is *all decodes + the completing prefills + at most one truncated prefill*.
Outside mixed mode, prefill and decode never share a round at all — decodes
get the round only when no prefill scheduled, or ahead of the prefills while
a prefill/decode interval is owed (§3.3) — so head-of-line only ever
orders prefills against each other, never a decode behind a prefill.

**A chunk that cannot finish shares its forward (P role).** A chunk that
cannot finish its prompt this round — a resident's, or a new prompt's first —
shares its forward with waiting bootstrapped prompts that fit whole: they
fill the budget it leaves and, with `prefill_chunk_yield_tokens` N
(`--prefill-chunk-yield-tokens`, opt-in), it first gives way to them. Once per
round, `wholePromptsAfter` probes up to eight `Submitted` candidates (for a
new prompt's chunk, only those behind it). With chunk yield enabled, a
candidate whose confirmed peer Host prefix is still held can use its published
end to estimate the input tokens, replay included, when they fit the yield
budget. Other candidates use prefix matching, which screens out a pending
eviction store that would extend the prefix or a junction that would cut the
first chunk short. Both estimates exclude a chunk that would span an in-forward
checkpoint from inside a page. With State groups and prefix caching, both also
exclude a candidate whose first missing KV page the resident is about to publish.
After the holder's chunk, complete-only Device admission matches every carried
prompt against the current cache and checks capacity. For a candidate sized
from its published end, this is where pending stores and junctions can prevent
it from running, leaving some of the yielded budget unused. A 100k-token prompt
with 1k input tokens left, including replay, needs 1k tokens of budget. With N > 0,
`carriedPrompts` keeps those of at most N tokens in FIFO order while together
they fit N, the batch, the free request slots and, with `max_kv_page_num`, the
page budget. The chunk then ends on the last page (with aligned State
checkpoints, segment boundary) at least their total before the end of its
budget (`YieldingChunkBudget`). Once it is admitted and keeps the head of
line, `carryWholePrompts` admits each carried prompt only if its first chunk
completes it on the budget left; the first capacity failure ends the fill.
Then whatever budget the chunk still leaves — a junction (§1) or another cut
ended it short, or it gave way to nothing, like a prompt that fits the budget
but is cut at its junction — is filled the same way from the same list
(probed after the chunk's admission if the round has not probed yet), which
keeps the prompts within N or the budget left, whichever is more: N bounds
what the chunk gives way to, not what completes beside it. A prompt sharing
the junction the chunk ends at is not filled — the State there is published
only when the next chunk is admitted — and resumes there later. With
`--prefill-scheduling-policy short-prefill-first` the fill takes the ranked
prompts instead of the list (see the following paragraphs).
No carried or filled prompt holds the head of line, so the round is still
*completing prefills + at most one truncated prefill*, and the truncated one
still runs last: `carryWholePrompts` then moves its row behind the carried
prompts', so the completing prefills form a prefix of the batch. The fill
takes none of the chunk's tokens, but what it admits keeps its pages until
its transfer is acknowledged, like any completed prompt: in a tight pool the
chunk's next admission may wait for those acknowledgments, which need
nothing from it (the decode node allocated their destinations before they
were bootstrapped).

The chunk gives way only while such prompts wait, and only what they take:
fewer than N plus one page. N is at most half of `max_scheduled_tokens` (B),
so with R = B - N - page + 1 the long prompt advances by at least
`max(R, page)` tokens in every round it starts with the whole budget (a
resident always does; a first chunk may find part of it spent by prompts
admitted ahead of it), less a hit's replay window, and finishes U uncached
tokens within `1 + ceil((U - B) / R)` such rounds. A final chunk never gives
way. A resident chunk whose admission fails still blocks everything behind
it, and the chunk that gave way is admitted first again next round. With
`prefill_chunk_yield_max_rounds` Y (unbounded by default), a prompt gives way
in at most Y of its rounds: a round counts when its chunk was cut shorter for
the carry or a carried prompt ran beside it. After Y such rounds its chunks
end where they would without the option, and only the budget they leave is
filled; so at most Y of the rounds the bound above counts advance by less
than a whole budget for the carry. With
N = 0 (the default) no chunk gives way: it ends where it would without the
option, and only the budget it leaves is filled. The fused role does
neither: there, retraction picks the largest incomplete prefill first, and a
carried prompt could make the chunk's own request that victim.


**New prompts retain submission order by default.**
`--prefill-scheduling-policy short-prefill-first` opts in to ordering by prompt
tokens minus currently reusable Device or Host prefixes, plus any tokens
replayed to regenerate replayable groups. Resident chunks retain priority. The policy applies to P and fused
local prefill; D's remote admission and decode ordering are unchanged.

With the default `--short-prefill-aging bypass`, only the oldest waiting prompt
counts successful later first admissions. Equal-ranked prompts keep submission order.
After eight, it receives selection priority; once it starts or leaves, the
next oldest gets its own allowance. Priority is reevaluated after each
admission, including within one batch. Failed admissions and resident chunks
do not count. On the P role, first admissions filling the budget a chunk
leaves, and those it gave way to with chunk yielding, count toward the same
allowance. The fill follows the ranking, and so honors the protected
prompt: a chunk that keeps the head of line fills the budget it leaves from
the new prompts the ranking still holds (for a resident's chunk, ranked
after its admission, which publishes what its last chunk completed), in
rank order, priority reevaluated after each admission, whether submitted
before the chunk's prompt or after, with no probe limit. It skips a prompt
whose ranked work exceeds the budget left or whose first chunk would not
complete it, such as one cut at its junction, and stops at a full batch or
the first capacity failure. The carry does not consult the priority: its
bounded scan keeps submission order, and a ranked new prompt's chunk gives
way only to prompts submitted after it. A protected prompt the carry passes
over can still fill the budget the chunk leaves.
On the fused role, a first admission granted after capacity retraction also
counts; a resident chunk granted capacity does not.
Priority cannot bypass resource or transfer dependencies. In the new-prompt
phase an inadmissible protected prompt does not block other admissible
requests; in a fill, its capacity failure ends the fill, as any prompt's does.

With `--short-prefill-aging wait-rounds`, each waiting prompt ages once per
local prefill scheduling opportunity. The scheduler counts the round before
admission, even when a resident chunk consumes the budget or all candidates
are waiting for an eviction write-back. A round that admits several prompts
still counts once. Decode-only rounds imposed by the prefill gate do not count.
From the fourth eligible round, the ranking cost is capped at the full configured
chunk budget. On equal cost, prompts that have reached the threshold come first,
then the one with more waiting rounds. Ties keep submission order. A steady
stream of shorter prompts can still delay a long one.

With `--short-prefill-aging none`, waiting prompts are ranked by remaining
work throughout their wait. Ties keep submission order. A longer prompt can
wait indefinitely while shorter prompts continue to arrive.

Both policies share the same admission and execution path. Ranking does not
reserve pages or replace the admission-time cache check. With the option
disabled, there are no extra prefix probes for ranking or bypass counts.
When the new-prompt phase runs with the option enabled, ranking probes every
eligible submitted candidate, without a fixed scan window; so does the fill
of a resident's chunk on the P role, after its admission. This finds
short work beyond the front of a deep queue, but adds prefix-index lookup
cost on each such round. Request hashes and keys are reused; cache matches are not
cached across rounds because publication, eviction and transfers can change them.

<a id="12-state-groups-two-slots-natural-checkpoints"></a>
### 1.2 State groups: two slots, natural checkpoints

A State group (a recurrent layer's state, `AttnKind::kState`) keeps no
history: one block holds the whole state after some prefix, so the group has
no token span (`block_granularity = 0`) and its table has **two slots**
whatever the prompt length. Slot 0 is the input checkpoint a forward reads
(null when starting from the zero state or evolving slot 1 in place), and
slot 1 is the live output block it writes. A forward reads slot 0 when it holds
a block and slot 1 otherwise (or the zero state when the request has no
history), and always writes slot 1 — the row contract the runtime's
`block_tables` carry. Every admission states what the pair does through the
group's `StateStep` (`MakeGroupDemands` sets it for all State groups at once):

- `kRotate` — a first local/peer prefill chunk, an intermediate prefill chunk
  publishing a junction or checkpoint boundary, or the first decode of a fused
  request whose prompt end is a publication point: the previous output becomes
  the input (slot 1 → slot 0) and a fresh block is acquired for slot 1. The
  input it displaces is released, which only frees it when nothing published
  it. On a prompt's first admission the pair is shaped instead: slot 0 is the
  checkpoint the probe matched or **null** on a cold start (the forward starts
  from the zero state without allocating an input block), and slot 1 is fresh.
  When a chunk-end or fused prompt-end rotation cannot fit because the pool has
  no spare State block, the step degrades to `kRelease` and skips State
  publication at that boundary (on fused first decode, also skipping prompt-end
  tail publication and releasing any unused copy-in blocks), so a pool sized at
  one State block per live request (§1.4) never wedges at a publication point.
- `kRelease` — every non-publishing intermediate prefill chunk, every later
  decode step, a fused first decode whose prompt end is not published (prefix
  caching off, a dead prompt end the in-forward checkpoint skips below, or the
  tight-pool fallback above), and a chunk-end publication fallback: slot 0 is
  let go and slot 1 is written in place. Nothing is acquired, so these steps
  consume no State capacity (`ConsumeReservedTokens` skips State groups; the
  in-place decode fast path releases slot 0 through `ReleaseStateInputs`).
- `kKeep` — a restore and the D role's first decode: the pair is left as it
  is (the landed or restored slot 1 is the state the decode continues from).
- `kLand` — the D role's remote landing: slot 0 is the claimed prompt-end
  checkpoint or null (nothing on this node reads a zero state), slot 1 a
  fresh block the peer's transfer fills whole, so it is not zeroed.

**Natural checkpoints.** A state is published only at a point where its owner
stops writing it — a `PublicationPoint` other than an ordinary chunk end
(§1): a fused prompt end (the first decode's admission publishes slot 1 under
the prompt's key before rotating it into slot 0), a chunk end that falls on a
junction (§1; the full-history KV there is cached already, so only the state
and the sliding windows the chunk wrote are published), and a finish or
retraction on every role (`kFinal`: the P's
transferred prompt, the D's and the fused engine's last decoded state),
except the dead prompt ends and finishes that the in-forward checkpoint
skips (below). An ordinary chunk end or decode step publishes nothing for a State
group (`CompletedPages::publish_state` is false). The key is the key of the
exact token count `T`: the chain hash of the last page when `T` is a page
multiple, otherwise the tail hash `hash@T` the KV groups use — so one key
names a request's progress across every group kind (`cache-concepts.md`). A
published state block is never written again: rotation moves it to slot 0,
where it is read only, and the next step releases the request's reference
while the cache keeps the block.

For State groups with `checkpoint_granularity > 1`, only prefill-produced
states may become reusable checkpoints. Publication remains in the ordinary
scheduling path: a later admission publishes any retained in-forward
checkpoint before rotating or reclaiming the owner's blocks. The first fused
decode admission may deliver the preceding prefill's prompt-end and interior
checkpoints; it does not publish a decode-produced state. Later decode states
stay private at finish and retraction even when their positions are aligned.
A prefill finish may still publish its endpoint, and retraction still saves
the private live state for that request's own restore. The D role does not
publish its transferred prompt state in this restricted mode. Unrestricted
State groups keep the policy above. Forward result events carry no checkpoint
data and do not trigger publication.

**In-forward checkpoint (opt-in).** By default a prompt that diverges inside
the last page of an earlier long prompt, or resends it, resumes from an
earlier checkpoint: the prompt-end state cannot serve a hit that must replay
the final token. With `state_checkpoint_in_forward`
(`--enable-state-checkpoint-in-forward`, off by default, requires prefix
caching) the forward that spans the last prefix-page boundary before a long
prompt's replay tail (`PrefillStateCheckpointTokens`: a prompt longer than
`max_scheduled_tokens`; the tail is at least one token, `prefix_replay_tokens`
and the largest replayable group's window) also writes the state there. No
chunk is cut: the admission of that forward acquires one more block per State
group outside the two slots (`StateStep::checkpoint`,
`AdmissionResult::state_checkpoint_blocks`), the forward's rows carry it as a
third entry with the tokens before it (`extend_state_checkpoint_lens`), and
the runtime stores every State group's state at that position into it. The
request holds the block in `CacheProgress` until its next publication point --
the next chunk's or first decode's admission, a finish or a retraction --
which publishes it under the boundary's page hash, like a natural checkpoint,
with the sliding window behind it as the endpoint's window, even at a chunk
end, never as an unproven boundary that eviction takes first
(`cache-concepts.md`).
For restricted State groups (`checkpoint_granularity = G > 1`), the boundary
instead is `floor((prompt_tokens - 1) / G) * G`, including prompts that fit
within one chunk. A prompt of at most `G` tokens therefore has no positive
input checkpoint. The P and fused roles require this flag, prefix caching,
and a chunk budget of at least `G`; `G` must be a multiple of the prefix page
size. The D role neither needs this flag nor publishes its transferred state
as a reusable restricted checkpoint. An interior checkpoint does not mean
that every shorter aligned prefix was saved: another request can reuse only
a boundary whose State and all required KV dependencies remain present.

A boundary a chunk ends on needs none (the chunk end's slot 1 is published
there, as at a junction). The scan emits states only whole pages from a
forward's start, and the budget a batch's decodes leave rarely ends on a page,
so a chunk ending less than a full chunk before the boundary ends on a page
when the budget reaches one, unless a junction at or past its end comes first
(the chunk after the junction starts there anyway). A chunk that would still
span the boundary from inside a page (a hit on a prompt-end tail) ends at the
boundary, and so does one whose admission cannot also hold the extra block (a
cache with no spare block): the next chunk's admission publishes its live slot
there, at the cost of one more round. Multi-turn traffic whose next turn
re-renders the end of the previous prompt then reuses the common prefix
immediately, and the prompt ends and finishes that such a turn cannot
resume at are skipped (dead checkpoints, below).

An active request retains one such aligned input checkpoint and its cached,
non-replayable sliding windows across both tiers. Its full-history tables
already hold the remaining dependencies. This matters for restricted State:
a long decode cannot publish a replacement checkpoint, so releasing the input
as soon as it leaves slot 0 can lose the next turn's reusable prefix while its
producer is still running. The hold uses ordinary references in the shared
cache pools, acquired once when the input checkpoint becomes available; decode
does not scan or refresh it each step. Retention requires a nonzero input
checkpoint boundary, including when publishing completed pages from a prior
chunk. At finish, its entries become recent without counting as a cache hit,
then ownership is released. An admission that cannot fit drops its own optional
hold before retrying, then drops peer residents' optional holds oldest-first
(`access_epoch`) before failing or triggering retraction; retraction also drops
the victim's hold before imaging the request. Neither an incomplete checkpoint
nor a partial set of sliding-window dependencies is retained.

**Dead checkpoints.** A next turn that re-renders the end of the previous
prompt and its reply resumes at neither that prompt end nor its finish. That
is the traffic the in-forward checkpoint serves, so with
`state_checkpoint_in_forward` the scheduler skips both on a model with State
groups, KV tails included; without it nothing is skipped. A prompt end `T`
inside the page its pre-tail checkpoint `C` (`PrefillStateCheckpointTokens`,
the in-forward checkpoint's boundary) starts is dead (`promptEndCheckpoint`);
any other prompt end is published as before. A request that resumed from a
tail beyond `C` keeps its prompt end: it extends an earlier prompt end in
place, and its successor likely extends this one the same way. An identical
prompt cannot resume at `T` (it replays the final token) and resumes at `C`;
a longer prompt repeating `T`'s partial page resumes at `C` too, recomputing
less than a page. The fused role's first decode skips a dead prompt end and
is then an ordinary decode step: the partial page stays the owner's and the
live slot is written in place (`kRelease`). That decision reads only the
prompt and where the request resumed, so the prompt's admissions take it
too, before `C` exists, and reserve no copy-in block for a dead prompt end
(§1, `cache-concepts.md`, copy-in); it stands even if `C` has left the cache
by the first decode. `C` normally exists by then: the forward spanning it
writes it, and a chunk that starts or ends there finds or leaves the state
cached. A publication in place at `T` — the P role's finish (§3.1), or a
fused finish no decode ran past — skips `T` only once `C` exists: pending
from the request's final forward, which the same publication publishes, or
cached in every State group, on either tier as the probe takes it
(`promptEndIsCoveredByCheckpoint`). The request's own hold on a cached `C` is
optional (above): once an admission lets it go and evicts `C`, such a
publication publishes `T`. A fused finish past the prompt end publishes like
a chunk end as well, whether or not the prompt has a pre-tail checkpoint —
its completed full pages, no tail and no state (`finishCheckpointIsDead`). A
next turn that repeats the previous reply verbatim therefore resumes at `C`,
or at a prompt end the rule kept, and recomputes the reply (without the
in-forward checkpoint it would resume at the finish). The skipped entries
occupy no cache block and never reach Host. A retraction still publishes its
frontier (§2), the D role publishes as before, and a model without State
groups keeps its tails: they are resume points there. With aligned State
checkpoints (below), which require the in-forward checkpoint, `C` is the
prompt's last segment entrance -- for any prompt longer than one segment,
whatever the chunk budget -- so the rule covers a prompt end in the first
page past it. It never skips an aligned checkpoint: a dead prompt end is
never a page boundary, and a finish past the prompt end holds a
decode-produced state, which those groups keep private anyway. Their other
unaligned prompt ends still publish a KV tail, although no hit resumes there
either.

**Short prompt ends.** A prompt too short for a pre-tail checkpoint
(`PrefillStateCheckpointTokens` is 0: by default a prompt within one chunk
budget) has no `C` to make its end dead, so the rule above publishes it. With
`drop_short_prompt_end_checkpoints` (on with
`--enable-state-checkpoint-in-forward`, P role only) the P role's finish skips
that end too when it lies inside a page: it publishes the full pages alone,
like a chunk end (`shortPromptEndIsDropped`). A re-rendered next turn cannot
resume at that end either; a longer prompt that repeats the whole prompt
resumes at an earlier checkpoint instead and recomputes the rest of it. A
page-aligned end keeps its state: it is a chain boundary a longer prompt
resumes from. The decision reads only the prompt, so it holds whatever the
cache holds, and nothing before the finish depends on it: the P role
reserves no copy-in block for its prompt end and never retracts. Such a
finish publishes no end state, and it marks no input superseded (below): the
tail it resumed from, if any (a junction's, whose state a junction cut
published), may still be the deepest checkpoint a prompt extending it
resumes at. Under write-back the pages it leaves, with no checkpoint at or
under them, are dead entries an eviction drops instead of writing back. The
fused role keeps its short prompt ends, and `Validate` refuses the flag
there: the drop is a P-role policy, chosen from PD measurements. The same
case exists at the fused first decode, which publishes a short prompt's end
and moves off it into its copy-in blocks; applying the drop there, decided
at admission like `promptEndCheckpoint`, is a possible follow-up.

**A finish settles when its last forward has landed.** `forward::Finish`
(and the P role's `pd::SucceededEvent`) moves a page-holding request to
`Finishing` and nothing else; after every batch of events,
`settleFinishedRequests` publishes the frontier of each `Finishing` request
with no forward in flight (`kFinal`: KV tail and state, unless they are
dead, above) and releases its pages (`ReleaseEvent`). This final publication
advances the owner's `CacheProgress` in place: its hashes and checkpoint
references remain alive through publication and Host-store pinning, then leave
with `ReleaseEvent`. Finishing does not need a rollback copy of the history.
Page-reference release still grows with the number of held pages. One path for
every schedule: a request that finished
quiescent settles with its Finish event — the timing every caller always
saw — and one whose finish was decided on a landed token while the overlap
schedule had already dispatched the next decode settles when that decode's
result lands, at the frontier the tokens it reports leave. The live slot is
therefore never published while a forward writes it, and a paused loop, which
drains its forwards without building plans, settles its finishes all the
same. The runtime reports every landed forward row, tracked or not
(the control plane's forward commit, `ts-control`'s `output`), so the count
always reaches zero. A `Finishing` request is never scheduled and never a
retraction victim; an abort releases it without publishing.

**A finish publishes the state before the stop token.** The device ends a
request where the control plane does: a verify round keeps its accepted
tokens only through the first stop token and within the token limit, so the
state commit and the frontier never pass the token the finish is decided on,
and the decode the overlap schedule dispatched behind that round runs the
request as a padding row and reports no token. Whatever the schedule and
however many tokens a round accepts, the finish frontier `T` is therefore the
stop token's position (the last kept token's for a token limit): the state
and KV before it, a prefix of the next turn's prompt when its chat template
keeps the reply verbatim, whether or not it keeps the stop token. A finish
the device cannot decide (a stop string, a grammar, a client abort) reports
every token the round kept instead, so the frontier still names the state
the device holds (`cache-concepts.md`, "Recurrent state").

**Hits.** The probe (§1, "What the probe may claim") resumes a hybrid model
at the longest `T` with a published state checkpoint in every State group and
KV coverage in every token-spanned group; the state lands in slot 0 as a
claimed cache block (a Host checkpoint is loaded into a fresh slot 0 like any
Host hit). The tiers combine under the Host-suffix rule
([Cache concepts](cache-concepts.md#the-coordinator-layer-csrccachecoordinator)):
the KV is the Device's prefix plus a Host suffix, and each State group's
checkpoint comes from whichever tier holds it, the Device first -- so Device
KV with a Host checkpoint resumes, loading the checkpoint alone. When the KV
groups reach further than the state (`kv_tokens >
num_common_tokens`; with a State group at least the prefix-closed groups'
coverage on the checkpoint grid), the difference is the junction: the first
chunk ends there and publishes the checkpoint and the sliding windows the
cache lacked, so the next prompt that shares the prefix resumes at the KV
boundary in every group. For unrestricted
State groups no alignment is imposed on a chunk, and apart from the opt-in
in-forward checkpoint above no checkpoint is produced inside a forward: a
chunk's state output is its own natural checkpoint.
The backend contract for the two slots is in
[Cache concepts](cache-concepts.md#recurrent-state-two-slots-natural-checkpoints).

**A superseded input leaves first.** A prompt that resumes at a tail
checkpoint on the Device -- where its previous turn ended
(`AdmissionResult::resumed_tail_hash`) -- dates it with its access epoch at
admission, and its finish dates the end state it publishes with the same epoch.
The two would rank level in the Device's eviction order, so block location would
decide, and as often as not the end state the next turn resumes at would leave
first. The finish that publishes the end state (on the P role, once the transfer
completes) therefore marks that input superseded (`MarkSupersededStateInput`) on
every role, under either Host write policy and without a Host tier: its
checkpoints and its tail's KV blocks are registered again at access epoch 0,
level with the blocks no cache entry holds. It stays cached and matchable -- the
same prompt sent again resumes there -- and is the first eviction candidate: an
admission or a restore that needs its room evicts it, counted as request
reclaim, and one whose later victims make the room alone keeps it. A request
that resumes there again unmarks it until its own finish (an earlier request
finishing meanwhile leaves it unmarked, even once an older request's
publication of the same tail has dated it back; a request's own restore, which
dates what it loads back with the request's epoch, is no later hit), and a
request that fails before its finish (a transfer that fails) marks nothing, nor
does a finish whose end state is the input itself (a D request that claimed its
prompt-end checkpoint and leaves before any decode). One at a page
boundary -- a junction or an in-forward checkpoint, which other prompts
resume at -- is never marked. On the fused role a turn also publishes its
prompt end, at its first decode and at the same epoch: that one and the end
state still rank level, since which of them the next turn resumes at depends
on whether the client sends the reply back as it was generated. A dead finish
that publishes no end state (above) marks the input all the same: the prompt
end, or the pre-tail checkpoint the next turn resumes at instead, was
published or found cached earlier. A short prompt end the opt-in drop skips
(above) is the exception: nothing replaces the input, so it stays unmarked.

**Superseded checkpoints.** With in-forward checkpoints, each turn
of a conversation that re-renders the end of the last prompt resumes at the
checkpoint the turn before wrote and writes its own, and the prompt ends and
finishes that such a turn cannot resume at are skipped (dead checkpoints,
above). A long conversation therefore leaves a chain of in-forward
checkpoints, and only the newest two serve its next turn (one that diverges
inside the last turn resumes at the older). With
`demote_superseded_state_checkpoints` (on with
`--enable-state-checkpoint-in-forward`; it requires in-forward checkpoints and
has no effect on the D role or without State groups) a finish that publishes an in-forward checkpoint
`C(n)` past the page boundary it resumed from, itself an in-forward checkpoint
`C(n-1)` whose request resumed from an earlier one `C(n-2)`, demotes `C(n-2)`:
its State entries and the sliding-window blocks behind it, less any block
`C(n-1)` or `C(n)` resumes with, are dated back to access epoch 0 on both tiers
and marked demoted (`CacheCoordinator::DemoteEntries`). The Device and a
write-through Host evict them first, ahead of every dated entry and of the aged
checkpoints checkpoint retention ranks at its cutoff, which keeps the live
conversations' prefixes cached longer. A write-back Host segment plan takes a
Host-only checkpoint boundary whose checkpoints are all demoted after dead
entries, Host boundaries the Device covers or supersedes, and the Host copies
of KV a request holds on the Device, but before the Host copies of unheld
Device KV ([Cache concepts](cache-concepts.md)). The scheduler records which
in-forward checkpoint each finish published and where its request resumed
(`CheckpointLineage`, bounded). A shared `C(n-2)` stays: one another first
admission also resumed at, or one an acquisition or publication touched after
`C(n-1)`'s request resumed there
(`BoundaryTree::Node::latest_state_access_epoch`) -- a fork, or a system prompt
every new conversation resumes at. The scheduler sees no conversations, so a
boundary only this conversation has resumed from so far is demoted even when
another request published it before, until the next hit there. A boundary no
in-forward checkpoint was recorded at (a junction or a prompt end alone) is
never demoted. That holds for its State entries, not for the window blocks it
shares with `C(n-2)`: another checkpoint whose own window reaches into
`C(n-2)`'s, such as the prompt end of the turn that wrote `C(n-2)` when that
one is not dead, or a junction just before it, can still need a demoted
block. No entry a request or a transfer holds is demoted either; a hit, touch
or republication dates an entry forward again and ends its demotion. No new store
or eviction write-back copies a demoted entry to the Host: a finish's store
skips it, and an eviction under the write-back policy drops it whatever evicted
it (counted under that cause and in
`HostCacheStats::demoted_entries_not_written_back`). A Host copy made before
the demotion stays there, demoted too, and one an eviction write-back is still
carrying lands demoted (`TierTransferManager::DemoteInFlightEvictions`). Only
a demotion marks an entry demoted
(`PrefixCacheIndex::CachedBlockMetadata::demoted`): a demoted session's entries
(`DemoteSessions`) and superseded inputs sit at epoch 0 too, but keep their own
rules with the flag on or off.

**Aligned state checkpoints.** A State group can declare
`checkpoint_granularity`, a multiple of the prefix-hash grain. Its published
and matched states must end on that boundary. Intermediate prefill forwards
end on whole segments; a remaining prompt fitting the budget runs once. The
existing in-forward checkpoint mechanism saves the entrance of its last
segment, `(prompt_tokens - 1) / grain * grain`, including when the whole
prompt fits one round. Thus 8192 tokens run in one forward while saving the
state at 4096. Prefix reuse stays strictly below the prompt length, so a full
8192 match resumes at most at 4096. Only that extra entrance is retained;
aligned prefill endpoints remain reusable through the same admission path.
A decode step reaching an aligned position creates no checkpoint. The grain constrains
each request's logical position, independently of its packed batch offset.
Unrestricted groups preserve their original scheduling and publication.

**Capacity.** A State group's steady-state working set is one live block per
live request on every role — never a page per token — so `ReservePrefillDemands`
reserves nothing for it and the capacity model (§1.4) charges `1` per request.
Slot 0 is occupied transiently only when resuming a prefix hit (released on the
next chunk or decode step), restoring a retracted request (`kKeep` rebuilds the
pair and the next step releases slot 0), or rotating to publish a checkpoint
(skipped via in-place `kRelease` fallback when no spare State block exists). An
in-forward checkpoint's block is an extra block only between its forward and
the next publication point, and only when the pool holds it then (otherwise the
chunk is cut at the boundary); the bound charges nothing for it. On the D role
the landing writes slot 1 and slot 0 stays null unless this node already holds
the prompt-end checkpoint (§3.2).

**Retraction and restore.** A victim publishes its frontier like a finish, so
its slot 1 rides the L2 leg of the image when there is a Host cache and the
unpublished slot 0 goes to the snapshot pool (§2). The restore rebuilds the
pair in place (`StateStep::kKeep`), copying the published slot 1 into a fresh
block rather than claiming it — the resumed request writes it next — so a
resumed request needs no checkpoint it did not already own (§4).

<a id="13-bounded-replay"></a>
### 1.3 Bounded replay

A sliding History group can be declared **replayable** (`CacheGroupConfig::
replayable`, see [Cache concepts](cache-concepts.md)): it leaves
prefix caching entirely — never matched, published or streamed — and the
model regenerates its rows from **re-fed prompt tokens**. DeepSeek V4.1's SWA
rows and compressor tails are the motivating case: caching them persistently
costs more than recomputing a bounded window, and the prefix hit should
depend on the global KV alone. What a hit re-feeds is the group's whole
retention window: retention keeps exactly what the queries after the hit
read, and every page the group retains must be regenerated, so there is no
second number to declare.

**Prefill read contract.** In prefill, a replayable group reads nothing from
cache below the previous chunk's trailing retention window (and reads nothing
from cache over its own replayed prefix window); current-chunk rows pass
through forward activations or registers rather than being read back from the
cache, and cache writes skip null-hole slots (`0`). Only the trailing retention
window `[max(0, extent − window + 1), extent)` needs backing pages at a chunk's
end so the next chunk or decode can read it.

The cache facts live on the `CacheCoordinator`, next to the specs they
derive from: `ReplayWindowTokens()` (`W`, the largest `sliding_window_tokens`
over the replayable groups) and `ReplayTokens(P)` (`min(W, P)`, what a hit at
`P` must re-feed). The
scheduling rules live with the other chunk-cutting rules in
`scheduler/operations/prefill_chunk.h`; the forward planner never branches on
replay — the two decisions below reach the common path only through
`PrefillChunkTokens`, the one chunk-sizing helper both prefill paths call,
which also carries the junction cut (§1):

- **After a prefix hit at `P`**, the first chunk re-feeds `[P − min(W, P), P)`
  ahead of its new tokens, so the queries at and after `P` find the whole
  window regenerated. This is the only place tokens are re-fed.
- **No prompt's final chunk is shorter than `W`** (`ChunkKeepingFinalWindow`):
  a chunk that would leave `0 < remainder < W` is shortened so exactly `W`
  remain. A junction (§1) that falls inside that final window yields: no
  chunk end satisfies both rules, so the chunk passes the junction and the
  State groups publish their checkpoint at the prompt end instead of the
  request waiting forever. The model narrows its decoder to the prompt's last window, which
  must therefore arrive in one forward — as new tokens, never by re-feeding
  what an earlier chunk of the same request already computed.

The re-fed rows are ordinary forward input — they consume the round's token
budget like any other row and `input_length` counts them — but they are not
progress: `TokenContainer::Window{begin, size, replay}` keeps `begin`/`size`
as the tokens this chunk computes (`replay` is non-zero only on a hit's first
chunk), and `MakePrefillInfo` derives the model input
`[begin − replay, begin + size)`. The runtime sees the pair
`extend_prefix_lens[i] = begin − replay` and `extend_replay_lens[i] = replay` on the
`ForwardBatch`; positions `[extend_prefix_lens[i], extend_prefix_lens[i] +
extend_replay_lens[i])` regenerate the replayable groups only and must not be
written into any other group, whose rows already sit in the shared cached
pages the hit claimed.

Capacity: a replayable group claims no hit pages, so at first admission its
table is empty. Under the prefill read contract above,
`ShapeReplayablePrefillDemands` (`scheduler/operations/group_demands.h`) shapes
every local prefill chunk — first and later — to a sparse private suffix
starting at `first_block = max(0, extent − window + 1) / block_granularity`
whenever `first_block > table.NumBlocks()`, leaving interior chunk slots as null
holes while keeping the previous chunk's trailing boundary blocks readable
across a later chunk until the next admission reclaims them. When a hit's first
chunk has `first_block == 0` (or when a caller admits a dense demand directly),
`CacheCoordinator::Admit` (`CacheStore::ReplayedDemands`) still materializes the
sparse private suffix from the replay window's first token; demands already
shaped to a `SparseSuffix` pass through untouched, while closed groups keep the
dense demand beyond `P`. Because each chunk's boundary window jumps past the
prior table rather than continuing densely, `ReservePrefillDemands` holds only
the decode slot on the completing chunk (no `swa_later_chunk_tokens` prepay on
chunk 1; chunk 2 allocates one fresh boundary window while chunk 1's stays
readable, and chunk 3+ recycles the prior boundary window). The FSM derives the
window's `replay` from the same coordinator (`SchedulePrefillFirstChunkEvent`),
so no event or scheduler operation carries a replay parameter.

Budget: `SchedulerConfig::Validate` requires `max_scheduled_tokens ≥ W +
max(W, P)` — a hit chunk re-feeds up to `W` and must still carry the prompt's
final window whole, and keeps at least a prefix page of new tokens when the
window is smaller than a page (a junction cut may shorten a chunk to any
positive count, so it imposes no minimum of its own) — the first chunk spends
the hit window before sizing its new tokens (and waits for a fresher budget
when none is left), and in fused mixed mode the decode batch leaves that same
amount for a pending local prefill (`MinPrefillChunkTokens`). Replay is derived at admission only: a retracted
request's replayable pages are imaged with every other group's, and the chunk
it resumes has `replay = 0` by construction, so nothing is re-derived at
restore (§4). Replayable groups combine freely with State groups: a junction
inside the final window yields to the window rule (above), and nothing else
about a State group constrains a chunk.

PD: the decode role caches none of a replayable group's pages, so remote
admission allocates its **whole retained window**, independently of the
global prefix hit. `full_suffix` selects the same complete window for the
destination manifest, its validation and the prefill peer's layerwise
selection: every page intersecting the last `sliding_window_tokens − 1`
positions. Ordinary cached windows still reuse their matched pages.
The prefill role replays on its own local hits exactly as the fused role
does, so every page of the retained tail exists when it sends it. The
decode role computes no prompt rows, so
`SchedulePrefillFirstChunkEvent` gives a remote prefill `replay = 0` and
`Admit` leaves a demand that already names the landing's sparse suffix
alone; the landed tail is what the first decode steps read, with no
regeneration anywhere.

<a id="14-what-bounds-a-single-request"></a>
### 1.4 What bounds a single request

The runtime's usable request length is the minimum of the model context and
`MaxSingleRequestTokens`. Input admission leaves room for the first decode/verify
window. The generation budget is capped at `usable_length - prompt_length`;
that input reserve is not subtracted again from the remaining output budget.

`MaxSingleRequestTokens` is a **startup** bound computed by binary search over
`CapacityModel::SingleRequestGroupPages` (`csrc/scheduler/capacity_model.h`):
the largest prompt whose worst-case working set — dense or sliding history
with its decode reserve and overlap-depth protection, the blocks a tail
handover holds for one admission, one live block per State group — fits the
pool.
However large the pool, it stops at `CapacityModel::MaxRequestTokenLimit`,
the int32 token range less what the scheduler adds past a token limit (the
decode windows and the rounding to a block or prefix page), which
`SubmitRequests` enforces on every request.
It is not a live check against currently free capacity; a prompt within the
bound can still fail admission right now and waits. What it does promise,
with the five exceptions at the end of this section, is that such a
request completes once no other request holds pages beside it: alone and
quiescent, every step of it is funded in the end, by the means below in
this order. The bound counts
no sliding-window prepay (§1), and a request with no other request holding
pages prepays nothing, so the prepay never makes a request the bound accepts
inadmissible on its own. Beside other requests the prepay can ask for up to
one window lookback more than the bound counts; such a request waits until
their pages are released, at the latest until it is alone, unless later
arrivals keep taking the pages. Under Host write-back (§3.1) the Device
evicts by whole segments, and a segment holding a block in use cannot leave
— the request's own blocks included, such as the pages under the checkpoint
it resumed from. So once whole segments cannot fund the admission of a
request no other one holds pages beside, the blocks they passed over leave
one by one (`LoneRequestAdmission::Admit`; `cache-concepts.md`,
`AdmissionPlanner`): alone, there is no release left to wait for. Only the
admission's last variant takes them: an optional part of it — an in-forward
checkpoint's block (§1.2) — is dropped first and never pays for such an
eviction, and neither does the optional retained input checkpoint: the
ordinary admission lets it go and tries again first. Lone requests are kept
out of the ordinary path. It calls the plain `Admit` and `Restore`, and hands
over to `LoneRequestRecovery` (`scheduler/lone_request_recovery.h`) through one
entry per kind (`AdmitFirstChunk`, `AdmitStep`, `Restore`) at the point
its last attempt fails, not later in the build: an admission in between would
leave the request no longer alone. A failed admission changes nothing, and
`LoneRequestAdmission::Admit` plans as `Admit` does up to the block-by-block pass, so
trying `Admit` first changes no outcome. The one trace lone requests leave on
the ordinary path is the plan mark below (`ActedInPlan`). Beside
another page holder no block leaves one by one: the request waits for that
holder's release (on the P role, until its PD transfer is acknowledged),
where write-through, which evicts block by block, could fund it at once.
The block-by-block pass lifts only the segment rule. Under either policy the
blocks the admission's own prefix hit keeps never leave; at a first
admission alone they move instead (below).

A request's expired slots and released State input are different from live
pins: `Admit` releases their table references before evicting those blocks. Once the plan
selects their reclaim set, a later segment may absorb that set even though
the table still holds its references during planning. Segments rejected before
that selection are reconsidered before any block-by-block fallback: a cached
rejection is valid only while the selected reclaim blocks remain unchanged.
Another retry requires newly selected reclaim blocks, so an unchanged pin
cannot cause an endless scan. The merge counts each physical block once,
and minimization keeps or restores the combined set whole. This lets a P
request rotate past a junction and evict its unpinned
canonical KV duplicates in the same admission. Another reader's reference,
or a prefix hit this admission keeps, still prevents reclaim.

Eviction alone does not always keep the promise. The bound counts a packed
group's blocks densely — `ceil(h / K)` parents for `h` blocks at `K` per
parent — while placement fills holes first (`cache-concepts.md`, `BlockPool`):
a request admitted alone beside cached pages can hold one block per parent, a
parent stays bound to its group while any occupant remains, and evicting the
pages beside its blocks frees holes for that group alone, never a parent for
another. Nothing else moves a block, and a lone blocker is never retracted
(§2). So when the block-by-block pass leaves the step unfunded, the request's
own blocks are what stands in the way, and the last means is **lone-request
compaction** (`LoneRequestAdmission::Compact`; from
`LoneRequestRecovery::AdmitStep` after the retained-checkpoint retry, so for
every later chunk and decode, and from `AdmitFirstChunk` at the first
admission): the request's blocks of
every packed, token-spanned group — at a first admission, the Device pages and
tail blocks its prefix hit takes — are gathered into fewer parents, the
parents they leave return to the empty FIFO, and the admission is retried once
in the same plan build. It runs only when all of these hold: the admission
failed in its last variant, no other request holds pages, no forward result or
PD transfer of the request is out, no load-back or pinned store is in flight
(a retraction's two global gates, §2), with a shared L2 pool no publication
waits in the store queue for its write (the special cases of the *Shared L2
pool* entry in `event-loop.md` say why), and a dense layout of the blocks plus
the demand fits the pool bucket by bucket (`DenseLayoutParents`:
`ParentsNeededForBucketsAndPairs`, the demand's copy-in pairs counted) —
otherwise the shortfall is the bound's own and compacting would only churn.
Per group every parent holding a block that cannot move is kept — a page this
very admission publishes (the runtime stores it before the plan's copies
land), a block another holder pins, a hit another request pins — then the
densest, of equally dense ones the one holding more bucket-bound blocks,
until as many are kept as a dense layout of the request's blocks alone needs
(`ParentsNeededForBuckets`, the demand not counted; the fixed parents count
toward it). The rest are vacated in the reverse order — sparsest first, and
of equally sparse ones a parent of free blocks alone before one holding a
bound block, since free blocks re-place with no copy and no displacement —
a parent whole or not at all, and only one whose other occupants the
retry can take (a slot it reclaims as the request's own, or cache the
block-by-block pass may evict): a held page keeps a parent bound whatever
leaves it. Vacating stops as soon as the retry plans. An unwritten reserve
block re-places into any kept parent and is zeroed, so it may change bucket,
unless the request holds a copy-in block for its slot: the two share a bucket,
so each re-places within it, the copy-in block swapped in the request's hold
and not zeroed (the copy-in fills it whole, in this very plan when the retry
spends it, and the runtime copies before it zeroes); a written block moves by
a Device copy into a slot of its own bucket (`pages_to_copy`, the owner's
copy-in contract). With no slot of its bucket left in the kept parents, it
takes the one a free unwritten block of the request there gives up, which
re-places first, in its own parent before any other: it leaves before the
written block arrives, and a parent left empty in between would be released
by the pool, unbound from the group. The keep order rules that out: no
parent holding a bound block ranks after a kept parent whose one block of the
request is free, so that block never gives its slot up, and any other kept
parent keeps a block of the request until the written block arrives.
Re-placing within its own parent, whose free or clearable slot is in another
bucket, keeps the free block there as well, whatever the order. A published
block's index entry moves onto the copy
(`PrefixCacheIndex::Relocate`) with its key, epochs, boundary kind, session
and boundary-tree hold, so no hash, KV event or tree node changes. A page or
tail block the probe hit moves the same way, and the retry's private copy of a
moved tail block reads where the block was: the plan's copies compose (§5). At
most one tail block moves per compaction — two whose copies land on each
other's old places would need their bytes swapped — so a tail spread over
several parents leaves them over several plans, and a parent holding two of
its blocks is never vacated. A slot a cache entry holds in a kept parent is
cleared first, block by block as the planner's last pass would take it (under
write-back recorded as a segment of this plan's drain,
`DeviceEvictionStats::compaction`), never a slot that pass keeps (a page, tail
block or State checkpoint the probe hit). Such an eviction takes along what
any eviction of its entry does — a tail's blocks in the other groups, a
page's State checkpoints — without consulting the planner, and the slot may
be one the probe leaves a hole: on the D role a tail's partial block, or the
prompt's last page, past the probe's bound while the prompt-end checkpoint is
claimed. So every Device block the probe hit, in every group (on the D role
each State group's prompt-end checkpoint too), is held through the
compaction, and the retry still finds it. The cache in the vacated parents is
left to the retry's own eviction, which can now take whole parents. A group's
parents never increase, at most one compaction runs per plan, and each is
counted by `LoneRequestAdmission` (`HostCacheStats::lone_compactions`,
`lone_compaction_moves`) and logged. The plan a compaction ran in admits
nothing more in its prefill phases, on any role (a chunk holding the line, §1.1,
carries no whole prompt in it), and its capacity retraction takes no request
whose blocks the plan's copies or zeroing still fill: the
runtime runs a plan's stores — an eviction's write-back, a retraction image —
before its copies, so a later admission evicting a moved block nothing holds
(the probe's tail once the retry copied it, a hit page of a retry that
failed), or an image or an abort taking the request's moved blocks, would
store or hand out bytes the copies have not written yet (§5). A grant behind
that retraction can still admit one request in the plan, but only when the
compaction left no moved block nothing holds: a resident's compaction moves
only its own blocks, which then fill its table, and a copy-in block it
re-places stays held. When the step still does not fit —
nothing could move, or not enough, as when the scattered written blocks are
the very pages this admission publishes — and it has completed pages left
unpublished, they are published first, by a zero-growth admission
(`publishCompletedPagesFirst`), and the step waits for the next plan, where
they are published blocks that move.

A retracted request has no block to move. What can scatter instead are the
cached pages its restore claims (§4), which sit wherever their keys are
cached, not necessarily where the victim held them: one per parent beside
cached pages, they can bind more parents than a dense layout of the image.
Alone, a restore whose claims leave no plan plans again claiming nothing:
every slot is copied back from its Host copy into a fresh block, which fits
whenever the image and its reserve fit the pool bucket by bucket and no
transfer in flight pins the cache it would evict.

Five shapes stay outside. On the P role every page-holding state is pinned
until the PD ACK (§3.1), so past its first admission a request there waits as
before: its pin counts as a transfer in flight, so no stall is counted for it
either (§2). A written block keeps its bucket (so do a copy-in block and the
block it is held for, each slot a restore rebuilds, and a page or tail block a
first admission's probe hits, with the tail's copy), so when one bucket's
bucket-bound blocks alone need more parents than the dense layout and no free
block can give its slot up, the layout does not fit and the request waits.
Compaction's dense-layout check may not see it: it counts the groups
compaction gathers and the demand, not the parents the probe holds in the
others (a hit page or tail block of a group of one block per parent, a State
checkpoint). Under KV parallelism a first admission whose probe hits a Device
tail can pass it and still never fit: the tail's block, its copy and the
copy-in block take one bucket, and the tail-handover charge (below) is
bucket-blind. An ordinary continuation prompt (a cached prompt plus new
tokens) that needs nearly the whole pool can reach this, and it would fit if
admitted without its cached tail; no admission retries without it. Two of
the probe's tail blocks in one parent never leave it
(above), so when that parent is not among the densest kept, the request's
blocks hold one parent more than a dense layout of them. A
State group with packing above 1 is not compacted: its two slots can sit in
two parents beside cached checkpoints. Under write-back a lone request can
hold private copies of pages whose keys stay cached on the Device under
other blocks: when the key of a slot a restore copies back is published on
the Device while the copy is in flight (in randomized runs, by another
request), the republish at its ACK leaves the copy unindexed (§4), and
every later image records that slot without a key, so later restores copy
it back from the snapshot pool and never republish it. Those cached blocks
are boundary-tree ancestors of
the request's own pages in use, so neither eviction pass takes them, and
compaction does not merge a copy with its cached block: a step short of
exactly those parents is never funded (randomized runs reached this only
under forced retraction, §2). On the fused role such a request is
not left waiting for good: after `Scheduler::kNoProgressAbortPlans` (4096)
consecutive plans that ran nothing with nothing in flight, in a plan where
compaction had nothing left to move or publish first, it is aborted with
`AbortReason::kNoProgress` (§2, "Stall diagnostic"). On the P and D roles
the abort does not run and such a request waits behind the stall warning as
before: there a stuck `Submitted` request's PD transfer is already registered
(under early allocation the decode peer holds pages for a P request), and a
scheduler abort does not conclude it, so the peer would wait for its own
timeout and the engine's transfer layer would keep the room for good.

The `CapacityModel` is deliberately **config-only**: it reads every
`SchedulerConfig` field that is known before a pool exists and no
`total_pages`, validating that subset through
`SchedulerConfig::ValidateCapacityInputs()`. That is what lets the Python
recipes size a pool from the same model before the arena is allocated
(`recipes/scheduler_bridge.py` builds an unsized config and asks
`ConcurrentGroupPages(max_total_tokens, max_context_len)` for each group's
demand at max_resident_requests live requests), and then lets the Scheduler
bound requests against the pool they sized. The per-request working set —
`decode_width + overlap_schedule_depth * decode_width` protected tokens, the
next verify window a speculative decode's draft steps write on the roles that
decode (`DraftWindowTokens`, which `scheduleDecode` reserves from), the
live State block of a request (`kStateLiveBlocksPerRequest`), the most blocks a sliding
window can need behind a boundary (one more than behind a page-aligned one,
`SlidingWindowBlocks`) — exists in that one file; neither side restates it. The two answers are tied by an
invariant the model's tests sweep: for one live request of `L` tokens,
`ConcurrentGroupPages(L, L)` is never below `SingleRequestGroupPages(L)` in
any group, so a pool sized for the configured concurrency admits every
request the bound accepts.

Per group, `ConcurrentGroupPages` charges: a State group one live block per live
request (the working set does not grow with history); a prefix-closed history
group `ceil(T / g)` dense pages plus,
per request, `ceil((g - 1 + protected) / g)` for the unaligned tail and the
protected tokens (the draft window included) that may spill past it; a sliding group, per request,
`ceil((min(W - 1, ctx) + decode_width + protected + g - 1) / g)` resident
pages, plus one in-flight prefill chunk behind its lookback (or, on the
decode role, the landing bound `min(dense, lookback + window)` per request).
With the prefix cache on, every token-spanned group adds per request the
blocks a **tail handover** holds for the length of one admission
(`tailHandoverBlocks`): a hitter copies a tail's blocks out of shared entries
that stay pinned as sources until the copies land. A tail is at most `P − 1`
tokens, so that is `ceil((P − 1) / g)` blocks on a role that prefills locally
and `floor((P − 1) / g)` on the D role (its partial block is a fresh page,
not a copy); a sliding group caps it at its lookback. The fused role, whose
first decode publishes the prompt end and keeps writing past it, adds the
same count again for the **copy-in blocks** (`copyInReserveBlocks`,
`cache-concepts.md`, copy-in): the request holds them beside its tables from
the admission that allocates the blocks they serve -- the first, in
full-history groups -- until that decode copies the published blocks into
them, and the first admission can be a hitter's that still pins its copy
sources. A dead prompt end (§1.2) holds none, but whether a prompt end is
dead depends on the prompt, so the charge stays.
The charges are bucket-blind, so a sharded group whose copy's
bucket is full while other buckets have holes can still make such an
admission wait.

Speculative decode admission grows from the committed token frontier plus the verify
spans still in flight, the span being scheduled and the next span, which the
draft steps write. The next draft anchor is bounded by the request's token
limit, but its complete block remains backed beyond that limit: non-causal
block attention reads those positions even when only the first proposals
can be emitted. Both single-request and concurrent capacity bounds charge
that full draft window. A request without a declared budget reserves no
additional draft window. Already reserved slots cover that extent first.
A prefill interruption must not charge the same
speculative slots again when decode resumes; otherwise rejected draft tokens
accumulate in the logical tables beyond the context-length bound.

A State group's steady-state working set is one live block on every role: a
cold-start chunk leaves slot 0 null and writes slot 1, ordinary intermediate
prefill chunks and decodes write slot 1 in place (`kRelease`), the D role lands
into slot 1, and optional checkpoint rotations retry after temporarily unpinning
peers' optional Device input-checkpoint holds before degrading to in-place
`kRelease` when no spare block is free (§1.2). When a lone, quiescent
first-chunk admission (no load-backs, pinned stores, pending shared-L2 stores,
or same-plan compaction in flight) matches a State checkpoint that cannot fit
alongside slot 1 under the 1x bound, it retries as a cold start so the cached
checkpoint can be evicted to fund slot 1. Tests cover small pools that must
reject an oversized request instead of accepting a request that can never
produce a forward.

<a id="2-retraction-when-admission-fails"></a>
## 2. Retraction: when admission fails

`maybeRetractForCapacity` fires when **no prefill made progress** this round
(`PlanBuild::NoPrefillProgress()`: nothing was admitted and no resident prefill
advanced a chunk) and an admission failed for capacity. Decode steps do not
count as progress — they release no capacity, so a round of pure decode leaves
a stalled prefill exactly as stuck as an empty one. Imaging a victim needs a
snapshot pool (`SchedulerConfig::HasSnapshotPool()`, §4) and a blob slot; a
round that finds no victim it can image falls back to the last resort below
and **aborts** one instead, so a capacity block never waits on a host budget.

**Only a resident the round being built has dispatched no work for is offered
as a victim**, in both tiers (below). One with this round's forward out cannot
quiesce before the retraction runs, and the next round schedules it again
before retraction runs, so waiting for it would last as long as its reserve
does while every request blocked beside it holds idle pages; nor can its pages
free in this round, which is what an abort is for. A request armed by the
debug knob (below) sits its round out: marked scheduled with nothing
dispatched, it stays offered. In the plan of a lone-request compaction, nor is
one whose blocks the plan's copies or zeroing still fill: its image would
store, or an abort hand out, bytes not yet written (§1.4). When every offered
resident still has an outstanding forward or PD transfer — an earlier round's
result still landing — capacity retraction waits before ranking or planning
images: no possible choice can quiesce in that round. Otherwise the normal
rank and Host-fit order applies among the offered residents, including waiting
for a better-ranked one whose earlier forward is still landing. Decode release
counts are computed once per candidate for each ranking pass, before sorting.

**A retracted request loses no work.** It is *suspended*: its block tables are
imaged to Host byte-for-byte, its Device pages are released, and the restore
(§4) copies the image back into fresh pages and resumes the request in the
state it left — mid-prefill at its next chunk, or at its next decode step. The
cost of a retraction is the image's bytes (proportional to the pages held)
plus the client-visible pause; nothing is recomputed.

**Retract-and-grant, in one round.** The retraction serves a specific request —
the first eligible candidate whose admission failed for capacity
(`AdmissionFeedback::capacity_blocker`). Victims are retracted and the blocked
admission is **retried in the same plan build**, looping (retract → retry →
retract) until it fits or the victims run out. The freed capacity therefore
reaches the request it was freed for within the round; there is never a free
page waiting for whoever asks first next round, which is what previously
required a cross-round capacity barrier. The empty-round retraction (below) is
the one exception: it offers the freed pages to the round's decodes first. A
round with no room left for the grant — its batch full or its token budget
spent — retracts nothing: the victim would serve nobody, and its pages would
wait for whoever asks first next round. A D-role round full by batch count
retracts nothing either, although its remote admission takes no batch slot:
the batch already runs as many requests as it can hold, so retracting a
resident for the admission would add no throughput and cost an image and a
restore.

With the fused [prefill gate](prefill-delay.md#4-what-the-gate-does-not-hold),
a prefill excluded by the current window or watermark is ineligible both as
a capacity blocker and as a grant recipient. The blocker-redirect order below
filters every prefill alternative through that same live eligibility check.
Such a prefill cannot cause a retraction or acquire its freed pages through a
retry; decode-driven retraction and readmission restores are unchanged.

Two edges of the loop:

- **The victim may BE the blocker** (a resident request blocked on its own
  next page is the preferred victim). It comes back through the restore
  phase, so the grant is redirected: to the next request whose admission
  failed for capacity this round (`AdmissionFeedback::capacity_blocked`, in
  phase order), else to the first waiting prompt, else to a resident prefill
  the head-of-line rule (§1.1) kept from trying this round — granting the
  pages straight back to the victim's own readmission is the loop the grant
  exists to break. The held-back prefill is who the victim's wait would
  starve: behind a prefill blocked on its next chunk no other prefill runs,
  so two prompts mid-prefill holding every page, with a waiting readmission
  sealing new prompts and no decode left, would wait for a completion
  nothing can bring. With nobody to redirect to, the victim is **not**
  retracted (except in the empty-round retraction below, when a decode is
  left to take its pages): the retraction would cost its image's copies and
  its restore and serve no one, so it waits for a completion instead.
- **A grant that cannot legally join its round's batch** (a fused prefill
  beside decodes outside mixed mode) still retracts one victim, and the
  blocker waits for the next round, whose restore phase runs first (§3.3):
  the victim's own readmission, once its image has landed, can take the freed
  pages back before the blocker tries. So while decodes keep running, the
  victim can be retracted and restored as often as every other round, paying
  its image and its restore each time, and a redirect (above) does not break
  that loop. It ends when the decodes finish: with no decode in its round,
  the grant joins that round.

**The image has two legs, both stream-ordered.** `retractVictim` first
publishes the victim's computed frontier into the Device index exactly as a
finish does (`AdvanceRequestProgress` at `PublicationPoint::kFinal` +
`CacheCompletedBlocks`: the full pages, the partial page as a tail, and each
State group's slot 1; §1.2), then `TierTransferManager::SplitRetractionImage`
classifies every data slot of every table and `StartRetractionStores` takes
the image as the split planned:

- *The L2 leg.* A slot whose Device block is a published prefix entry becomes
  an ordinary Host L2 entry, acquired — like every Host copy — in the Device
  block's bucket (`cache-concepts.md`, placement). Keys already Host-cached, or
  carried by a store still in flight that publishes them at its ACK (never an
  eviction write-back's segment, which may publish late or not at all), are
  pinned rather than copied again; the rest ride one `WriteBackOperation`
  issued with `StoreSourceGuard::kStreamOrdered`. The image holds a pinned
  `CacheBlockRef` on each Host entry until the restore lands, so the planner
  cannot evict it and `ClearCache` refuses, but the entries are published
  prefix cache like any other and later prompts may hit them. The pin follows
  the publication, not the ticket's block: when the store's ACK finds the key
  already canonical on Host (an L3 prefetch of the same page by another prompt
  landed first), `PrefixCacheIndex::Register` redirects the ticket to that
  entry, and `CompleteWriteBack` hands the entries as published to every
  `Retracted` request that waited for the op
  (`RetractionImage::FollowPublished`), which re-points its slot to the
  canonical block and lets its own unindexed block return to the pool. An image
  therefore never pins a Host block the index does not know, and the restore's
  L2 rows always come from published entries.
- *The pool leg.* Every other slot — a State group's unpublished slot 0,
  replayable groups, any block the index did not take, the published slots
  the Host does not take (below), and with no Host cache the whole image —
  gets a block of the request-private **snapshot pool** (`snapshot_allocator`;
  never prefix-indexed, never evicted), again in the Device block's bucket.
  These rows, plus the **slot-state blob** of the request's runtime row
  (sampling state, speculative readiness — exported by the runtime into
  `snapshot_slot`), ride one `SnapshotStoreOperation`; the op may carry zero
  page rows, the blob always.

A State group may defer its decode state
(`CacheGroupConfig::deferred_decode_state`: the runtime commits a decoding
request's state to slot 1 only at its end or at this retraction, first thing
in the plan). The retraction lists a decoded victim's slot-1 block in each
such group in the plan's `state_folds`, as (page id, execution slot),
once its publication is done and before the split: a victim whose image the
split then refuses is aborted, but the publication stands and still needs
the fold. A block the publication swapped for another request's equal entry
is left out. Local readers order behind the fold on the device, but a peer
does not: with peers, the slot-1 blocks this publication put into the index
for a decoded victim join the plan's `state_commit_fence`, and
`PeerPagesMatch` refuses them until `cache::StateCommitDone`.

The split plans the L2 leg before anything is acquired or evicted for it. The
slots to copy are grouped by boundary (a content hash, with every group's slot
at it), the shallowest first, and the Host takes the leading boundaries that
fit whole (`HostCache::NumHostBoundariesThatFit`, using the shared
eviction planner). All rows fit jointly against shadow capacity before any
placement is committed; the retraction (`AcquireHostBoundaries`) evicts exactly the planned
victims and places exactly those rows. The first boundary the Host cannot take
whole goes to the pool with every later one, even where the Host has room for
some of their rows. Under the write-back policy the plan takes Host room for
every boundary as an eviction write-back does, by whole segments first
(`AcquireHostSegments`' plan: whole victims, none above a page an eviction
write-back is still bringing, boundaries dropped from the deepest), then block
by block, as above, for the boundaries the segment step dropped, against the
Host less its victims. Both policies can use all eligible capacity: the
segment step changes victim preference, while the shared block planner fits
the remaining rows jointly. Placing block by block may take the
Host page above an eviction write-back in flight. The write-back still
publishes at its ACK — the settlement reads the tail hint and the checkpoint
boundaries under its node, not the gap above — and the next dead-entry
collection takes it as dead entries under the gap, and may widen the gap: a
copy wasted, accepted because the image comes before the cache.

An image **does not fit** when no blob slot is free (`SnapshotSlotAllocator`,
`max_retracted_requests` slots) or when the pool cannot hold what the split
leaves it (`ImageShortfall`): `kSnapshotPool` when it could not even with
every published slot on the Host, `kHostL2` when it could but the Host takes
too few of them. `retractVictim` then reports the shortfall before anything is
acquired or evicted for the image (the publication it did is written back as
the victim's progress). **The last resort is an abort, in one place.**
`chooseVictim` ranks only candidates whose image fits (`imageShortfall`: a
blob slot is free and the split of the image the retraction would take once it
has published, projected without mutation, has no shortfall — the probe and
the retraction run the same plan of the L2 leg); when none does — and
without a pool none ever does — it names the newest retractable resident it is
offered (the least work lost among those whose pages can free this round;
exempt requests excluded, they finish on their own reserve, except in the
empty-round retraction below) and `Scheduler::onImageDoesNotFit`
aborts it with that resident's shortfall: `fsm::AbortEvent` frees its pages
and slot in that very round, the blocked grant proceeds exactly as after a
retraction, and the plan records it (`ExecutionPlan::aborts`, a
`SchedulerAbort{request_id, AbortReason::kImageDoesNotFit, detail}`) so the
runtime fails the request toward its client with the shortfall and the knob to
raise (`--retraction-snapshot-host-gb` / `--retraction-snapshot-ratio`,
`--retraction-snapshot-max-requests`, or for `kHostL2` `--kvstore-size` (or
`--kvstore-ratio` when no size is given), with the Host's size, its pinned
entries and whether copies are in flight). The same site aborts a chosen
victim whose image its own publication left without room, which the probe does
not foresee: a tail that publication drops under the per-prior cap takes its
Host entries along; under the write-back policy the segment step ranks Host
victims by what the Device holds, which the publication adds to; and under KV
parallelism a slot the publication re-points to the Device entry already
holding its key rides the snapshot pool in that entry's bucket, not the one
the probe counted. The split made after the publication can then fall short.
Waiting instead would deadlock once every resident needs a page; charging
worst-case host room at admission would cost concurrency on every request to
protect against a rare shortfall.
The debug knob (below) is not capacity pressure: it probes its victim with
`imageShortfall` before `retractVictim` publishes anything; a victim that does
not fit is refused, logged and left running. A victim refused only after the
publication (any of the ways above) is aborted at the same site, never left
running: the publication registered blocks it would write again (its partial
page as a tail, and a State group's end state, which a decode step writes in
place), and a published block is never written again by its owner (the prefix
cache depends on it).

**The victim's pages are released — and grantable — immediately**, before
either copy has run. Both legs are stream-ordered: their tickets pin only the
Host destinations, and the runtime fences the **forward thread's stream** on
the D2H copies' completion ahead of everything else the plan does to those
pages — that stream carries the zeroing, fences the forwards, and gates a
granted remote prefill's RDMA trigger (see `DeviceHandle.execute` and
`event-loop.md`) — so the copies read the old bytes whatever the scheduler
does with the pages. The Host write-back policy's eviction stores (§3.1) are
the third stream-ordered kind, for the same reason: the pages an admission or
a restore evicts fund the admissions and restores of the same plan. These are
the only stores that pay for their ordering on the forward's critical path,
and they have to: the pages are gone in the same round.

**Every other store pins its Device sources until the ack.** Boundary
publications of a live request and the finish-time flush (write-through only)
are issued with
`StoreSourceGuard::kPinnedUntilAck`: the ticket holds a `CacheBlockRef` on
each source, so the block stays cached and unevictable — the admission planner
cannot take it, `ClearDeviceCache` refuses, `NumNewlyReleasableLcmBlocks` does
not count it — until `CompleteWriteBack` publishes the Host entry and drops the
pin. Nothing else needs to know the copy is in flight, so the runtime copies
on its own stream and no forward waits. A cached block is never written again
by its owner (prefix reuse already depends on that), so the pin alone makes
the copy race-free. Both guards share one ticket (`StartPendingStores(guard,
cause)` drains the publication queue; `StartRetractionStores` builds the
image's L2 leg from the victim's tables; `StartEvictionStores` drains what the
plan's admissions and restores evicted), and the op carries `source_pinned` to
the runtime, which branches on the guard and never on the cause. Whatever its
guard or cause, the op is a `WriteBackOperation`, batched in the plan's
`WriteBackBatch` (`WriteBackOp` in Python) and acknowledged by
`CompleteWriteBack`: "write back" in these names means any copy from the
Device to Host L2, under either Host write policy, not only under
`write_back` (§3.1). The `HostStoreCause`
(publication, finish, retraction or eviction) names the drain point; it only
selects the Host L2 counters a store's outcomes land in, which no scheduling
decision reads. They count deterministic events only (no clock), so the
mirrored schedulers on every rank hold the same values.

**Per-victim quiescence, not global.** A request whose own forward is still
out must not be retracted — its result would land on pages it no longer owns,
and the image must know the landed tokens — and one whose pages a PD transfer
still pins must not be either. Both are checked on the chosen victim; if it is
not quiescent — an earlier round's result still landing — retraction waits for
it rather than sacrificing a worse-ranked request. A request the round being
built has dispatched work for is never offered (§2, above), so this wait ends
when that result lands. Two global gates remain. An in-flight load-back: it is
writing pages its admission owns, and the victim policy cannot see that write.
And an in-flight *pinned* store: it holds Device capacity the ack returns by
itself, so retracting anyone for that capacity would be the thrash of §4 — the
blocked admission retries against the released pins next round instead.
Stream-ordered stores — both legs of an image, and eviction write-backs —
hold nothing and gate nothing, and an in-flight restore gates nothing: its
request is `Restoring`, invisible to `chooseVictim`.

The forward-out check is a count in `fsm::ForwardResources`, incremented when
a forward is scheduled and cleared when its result lands. It lives in the
resource bundle rather than on the states that consume a *token*, because a
forward is out against the **pages**, and the bundle is what holds the pages.
Every page-holding state carries one bundle, and a transition moves it whole
to the successor state — so the count, like the pages, cannot be dropped on
the way from one state to the next.

The bundle follows one rule: **resources and publication progress land when
an admission succeeds; a state transition only moves them, never modifies
them.** The coordinator fills the block tables inside `Admit`; the scheduler
advances the cache progress (prefix-hash chain, pending junction) in place,
hands it to that same admission — which publishes the newly completed pages —
and keeps the advance only if the admission succeeds (`StagedCacheProgress`
in `scheduler/operations/progress.h`). A failed attempt truncates the chain
back to its length before the attempt, which only appended to it, and
restores the other fields from copies. Staging in place instead of on a copy
keeps a step's cost independent of the context length: the chain holds one
hash string per page. A failed admission therefore leaves both untouched
(except the optional retained input checkpoint, which admission may release
for capacity), and the retry re-derives the same completed pages and asks for
their publication again. Committing progress before admission would record
the pages as hashed while never publishing them.
The scheduling events carry nothing but the shape of the next state (chunk
size, decode reserve). An intermediate prefill chunk produces no token but
does write KV, so it reports back with an empty `ExtendResult`: the arrival
is the point, not the payload. Work this
engine does not perform — the peer's decode on a P node, the peer's prefill on
a D node — is not counted here; those are fenced by the PD transfer ack.

**Victim choice** (`chooseVictim`, shared by D and fused). Neither tier loses
work, so the key is who frees the most for the least interruption: an
incomplete prefill first — no client is streaming it yet, and the mid-prompt
prefill is usually the request that blocked on its own next page, so
retracting it and granting its pages to a prompt that can finish is the
shortest path out of head-of-line — largest first, freeing the most at once;
then decode work by most newly releasable LCM blocks and fewest **generated**
tokens — the needed pages with the fewest victims disturb the fewest clients,
and among equal frees the client that has streamed least is interrupted.
Only offered residents are ranked — none the round being built has dispatched
work for (§2) — and among them only those whose image fits, the Host L2 leg
planned as the retraction places it (the abort fallback above takes over when
none does).
Exempt in both tiers: a request whose reserve already covers its whole
generation (`Request::ReserveCoversGeneration`) — retracting it frees exactly
what its restore must take back, pure thrash — and it is not aborted either,
except in the empty-round retraction below. Excluded by state: `Retracted`,
`Restoring`, `RemotePrefilling`.

**Empty-round retraction.** The exemption trusts the admission reserve to cover
all growth, and a sliding-window group's does not always: it prepays only
against pages other requests hold at the admission (§1). A page that becomes
shared after the admission (a later prefix hit on it, or publish-time dedup of
identical prompt pages) frees nothing when it slides out, and a sequence still
shorter than the window, or a prompt whose next chunk still reads its
lookback, has nothing to recycle yet. When no resident can be retracted under
the exemption and the round built nothing — no forward, restore, remote
prefill or decode — no completion of it can free capacity, so the choice is
repeated with the exemption dropped. A round that runs anything keeps the
exemption: that work moves toward completions that free capacity without a
retraction. So does a round in which a finished request still waits for its
last forward (`Finishing`, §1.2): its pages come back when that forward
lands. The empty-round retraction changes who may be chosen and where
the freed pages go first; the quiescence checks, the global gates and the
abort of a victim whose image does not fit still apply. The round ran
nothing, so none of its decodes got a page, and they are offered the freed
pages before the blocker: a generated token survives any later retraction, so
each empty-round retraction that lets a decode run is progress no
retract/restore cycle can undo. Granted to a prompt instead, the pages can go
to one that blocks the same way on its next chunk and becomes the next
victim; granted to nobody (the victim was the blocker and no other request
wants its pages), the victim can be restored ahead of the decodes and take
the same pages back, round after round. A victim that is the blocker, with
nobody to redirect to, is therefore retracted here whenever the round has a
decode left to offer its pages to — there is no completion to wait for — and
otherwise waits as above. Only when no decode fits does the blocker get the
grant, by the same rules as for any victim, and the loop may take several
victims in one round until a decode or the blocked admission fits.

**Stall diagnostic.** `NextExecutionPlan` counts consecutive rounds whose plan
carries nothing — no forward, remote stream, cache op or abort — while
requests are live and nothing is out (no forward result, PD transfer or tier
transfer) that could change the next plan, and warns at
`Scheduler::kStalledRoundsBeforeWarning` (1024) such rounds and every
doubling after. The warning never changes a plan. On the fused role the
**no-progress abort** does, decided on the same count: at the
`kNoProgressAbortPlans`-th such round (4096, two doublings after the first
warning, so the warning precedes the abort in every log), unless lone-request
compaction ran or published pages first in that plan (§1.4), the request the
build left blocked for capacity — the first whose admission failed for it,
else the landed image the restore phase tried first, the head of the
readmission order (`rankedReadmissions`, below), whose restore failed even
claiming no cached page — is
aborted when no other request holds pages (`fsm::AbortEvent`, recorded in
`ExecutionPlan::aborts` as `AbortReason::kNoProgress` with the pool's
occupancy as the detail, so the runtime fails it toward its client like
the image-fit abort above). It is the one abort of a request that is no
retraction victim: alone, with nothing left to evict, move or unclaim,
waiting would last for good. Its plan ends the streak, like any plan
carrying an abort, so the next request stuck alone gets a window of its own.
The P and D roles keep only the warning (§1.4): a scheduler abort does not
conclude a PD transfer the stuck request has registered.

**Forced retraction** (`debug_force_retraction_interval`, a debug knob; `0`
off) exercises the path without pressure: every `|interval|` plans the oldest
`Decoding` (`> 0`) or `Prefilling` (`< 0`) request is *armed* — kept out of
that round's batch so its outstanding forward lands — and retracted at the
first plan where it is quiescent, bypassing the victim policy's exemption but
not the image-fit refusal (probed before the publication; a refusal after it
aborts the victim, see "does not fit" above). It runs at the start of the D
and fused grammars, before the restore phase, so the freed pages are granted
by the ordinary phases.

`debug_force_retraction_max_per_request` optionally limits successful forced
retractions of each live request. Omission keeps unlimited forcing; an explicit
value must be positive and requires a nonzero interval. The count lives on
`Request`, so reusing an external RID starts a new budget. Waiting for a forward
or a store, and refusing an image that does not fit, consume none. Once capped,
a request is no longer armed and the debug entry considers later candidates.
The ordinary capacity path neither reads nor increments this counter; its
headroom escalation and reserve exemption are unchanged. With sufficient
capacity, the finite injection leaves a continuation tail for recovery tests.
Capacity recovery can still retract the request, so a scored-output test must
measure its tail after the last actual restore, not just after spending the
forced budget.

The P role never retracts: `buildPrefillWorkerPlan` does not call
`maybeRetractForCapacity` (the only two call sites are the D and fused
grammars). See §3.1 for why.

## 3. Per role: explicit phases

Each role's plan builder is a sequence of **phases** over one stable
candidate order: **submission order** (`requests_` is a vector — the FIFO —
with a side index by id for lookups). It is identical on every rank because
the mirrored schedulers receive identical submission batches, so no sort is
needed for determinism, and within a phase older requests win — FIFO is the
fairness policy, not an accident of key order. There is no priority ladder:
what used to be a rank in a ladder is now the position of a phase in its
builder, readable top to bottom. A round schedules each request at most once
(`PlanBuild::Scheduled`), whatever states it moves through while the phases
run.

A pass's mutable state is split in two on a layer boundary. `PlanBuild` — the
output plan, the batch under construction, budgets, and the composition flags —
is held by the role grammars alone, and every operation enters the batch
through one gate, `pushOperation`, where budget and flag accounting live. The
per-request admission layer (`admit`, `schedulePrefill*`, `scheduleDecode`)
sees none of that: it receives only the output plan (to record fresh pages to
zero) and an `AdmissionFeedback` (`admission_failed`, `capacity_blocker`, the
`capacity_blocked` list the grant may be redirected to), so it can report
outcomes but never compose the batch.

<a id="31-p--prefill-worker"></a>
### 3.1 P — prefill worker

**Phases:** completed prompts out on `plan.remote_decode` (their pages stay
pinned until the transfer finishes, so releasing them outranks feeding more
prompt work), then the shared local-prefill phases
(`scheduleLocalPrefillWork`): resident chunks, then new prompts. A chunk
that cannot finish fills the budget it leaves with whole prompts and, with
`prefill_chunk_yield_tokens`, first gives way to those waiting behind it;
they complete in its forward, ahead of its row (§1.1). Each carried
prompt's pages are then pinned until its own transfer is acknowledged, like
any completed prompt's.

Peer prefix reads land into Host before admission. The reader starts a lookup
when its maximum possible gain meets `min_fetch_tokens`. A timely, valid offer
that extends the prefix observed at lookup proceeds to Host reservation. The
scheduler checks the current local hit and available Host capacity at reservation.
Lookup and transfer can overlap another prompt's non-final chunk. The reader
reserves only Host destinations for the fetch, subject to its per-rank byte
limit. A completed fetch makes the prefix available in Host memory. When the
prefill policy selects the request, ordinary first-chunk admission rechecks
the local Device and Host hits and grants the pages for load-back and suffix
computation together.
A full landing quota alone does not advance either GDS watermark. Actual cache
evictions follow the ordinary tier policy. Both `NextExecutionPlan()` and the
saturated-queue entry point `PreparePrefetch()` run the exact same unbounded
`L3 -> Disk -> Peer` prefetch stage (`preparePrefetchStage`, with no per-round
request budget) and shared operation collection (`collectPrefetchOperations`):
`StorageTick` settles already-completed Disk/L3 reads before checking
`wait_timeout_us`, and `PreparePrefetch()` emits no forward batch, device cache
ops, or background cleaning. Deferring peer lookup while local Disk read
credits are transiently busy uses a deadline on `peer_now_us_`
(`min(50 ms, disk_config.wait_timeout_us)`) so timeout behavior stays
independent of `EventLoop` polling cadence under `async_complete`.

**Reserve: the decode slot, nothing else.** The completing chunk reserves
`decode_input_tokens` like every role, because the drafter writes the first
candidate block there before the remote decode carries it to the peer. The
growth reserves stay off: no admission headroom (nothing is ever retracted),
no overlap protection (no local decode is ever in flight).

The transfer ACK (`pd::SucceededEvent`) publishes the prompt like a finish —
its full pages, its partial page as a tail and each State group's prompt-end
state (§1.2) — and releases request ownership; cached entries remain subject
to normal eviction. With the in-forward checkpoint a prompt end it covers is
published like a chunk end instead, and with
`drop_short_prompt_end_checkpoints` so is a short prompt's end inside a page
(§1.2).

**Host L2: write-back.** With `host_write_policy` `kWriteBack`
(`--kvstore-write-policy write_back`; this role or the fused one (§3.3), no
L3, and in the runtime one pipeline stage and no
query shard) nothing streams to the Host at publication. Instead what an
admission evicts for the cache leaves by whole segments — or, for a request
alone that whole segments cannot fund, block by block (§1.4) — and is
written back in the same plan, by the drain right after the build (one
stream-ordered op, §2);
how a segment is recorded, placed, published or dropped is in [Cache
concepts](cache-concepts.md#the-coordinator-layer-csrccachecoordinator). Every
attention-TP rank of the replica runs the same plan and copies the rows it
owns, each Host block in its Device block's bucket (§5, "Every tier transfer
pairs blocks of equal residue"), and each round's head hands the scheduler
only the ACKs every rank holds (`CacheOps::acknowledged`, `event-loop.md`), a
rank that owns none of an op's rows included. Nothing depends on an ACK
arriving before the next plan is built, so it can land several plans later: at
overlap depth 1, or across a rank's idle rounds under attention DP. So the two
tiers together hold distinct content up to about the sum of their capacities,
less pinned and in-flight blocks, where write-through keeps on the Host a copy
of what the Device holds.

**Decode allocation** (`SchedulerConfig::decode_allocation_policy`). The
policy is this role's alone: under either one the D role allocates a
destination for every request its transfer peer lets in. A config without a
policy is `early`, as a caller built before the policy existed sends it.
Under `early`, a request starts in `Bootstrapping` and becomes a candidate
with `pd::BootstrappedEvent`, once every Decode rank allocated its destination.
Under `deferred`, a request starts in `Submitted` and can compute as soon as
local resources allow, without any Decode announcement. Its destination has
its own event, `pd::DestinationReadyEvent`
(`Request::MarkDestinationReady`), which may come in any state: a prompt whose
final result lands before it waits in `PrefillAwaitingDestination`, with its
pages and request-pool slot, until the event moves it to `PrefillDone`, whose
remote decode sends the KV. The policy is read where a final result makes that
choice and where the prefill plan sets the capacity stop described in the
following paragraph. A cancellation or a failed transfer (`pd::FailedEvent`)
ends a waiting prompt as it ends every pinned request: it parks in
`PdTransferring` until the transfer stopped (`pd::TransferStoppedEvent`). The
prompts waiting are bounded by the request pool's slots (`max_batch_size`) as
well as by the pages they hold.

A prompt waiting for its destination holds pages that only the Decode node's
allocation, or its transfer's failure, gives back. New prompts are admitted
meanwhile as under `early`: a smaller prompt passes one that does not fit, so
on a tight pool a larger prompt can wait until the smaller ones behind it stop
arriving.

The transfer peer controls when the Decode node may allocate. What keeps the
two nodes from waiting for each other is their allocation order: Decode allocates a
request's destination only after this scheduler admitted the request's last
chunk, when it holds every page the prompt needs, so no destination is held
for a prompt this node cannot compute. That includes the prompt's remote
decode: the last chunk's admission reserved the decode slots it reads, so it
takes no block. Were it ever not admitted under `deferred`, the scheduler
logs an error once for that request and leaves the prompt as it is; the
Decode node's waiting timeout ends it.
`deferred` requires `--disaggregation-layerwise-interval 0` (no KV streams
during the forward), attention TP 1, KVP 1, PP 1, no external encoder and a
model without multimodal input.

The peers' side of that order is in `event-loop.md` (PD): the Decode rank
announces the room independently of prefill admission. The prefill peer
notifies the Decode rank when the plan that carries the request's last chunk
goes to the device, and sends `pd::DestinationReadyEvent` when the manifests
arrived; the Decode peer shows its scheduler a request only after that notice.

**Retraction: none.** A P node's pressure valve is the transfer itself — pages
are pinned until the peer acknowledges, then released wholesale. Retracting a
prompt whose KV is mid-transfer would strand the decode side. Under
`deferred` decode allocation a computed prompt without a destination keeps
its pages too: it is neither retracted nor computed again. Lone-request
compaction (§1.4) is gated on the same pin, so past its first admission a
request here waits as before; the pin counts as a transfer in flight, so the
stall diagnostic (§2) counts no stall for it either. The no-progress abort
runs on the fused role only.

While P holds a request, prefix publication uses a copy of its block table.
Deduplication may redirect that copy to canonical cache blocks, but the real
request keeps the physical source blocks named by queued layerwise transfers.
A client abort waits for the transfer retirement event; a failed transfer also
waits for outstanding local forward results before freeing its tables. Failed
requests waiting for those results receive no further forward work. Successful
and failed terminal paths both release the source references, without an extra
long-lived copy of the tables.

This preservation is limited to P publications while the request owns its
transfer sources (`CompletedPages::preserve_source_blocks`). Fused and D
requests use ordinary canonical deduplication once their publication is safe.
A fused owner that keeps writing past its tail retains the existing copy-in
rule: register its own tail without taking another owner's canonical block,
then copy any tail block the index took into its pre-reserved private block.

The PD pin is a function of the FSM
(`Scheduler::pdTransferInFlight`). On this role every page-holding state is
pinned until the PD ACK finishes the request: under `early` decode allocation
the peer's decode may read the pages from the first scheduled chunk (layerwise
streaming), under `deferred` only from the remote decode on, and a prompt
waiting for its destination is pinned as well. On the D role the pin is
`RemotePrefilling`:
the peer's prefill is writing the destination pages, and `RemotePrefillDone`
ends it by leaving that state. A fused engine never transfers. Because the pin
is the state, no event handler can forget to clear it.

A transfer reads and writes pages through the page IDs its operations
exported, so while the pin holds, a pinned table loses no block a transfer may
still address. P publication keeps its source references, including State
checkpoints, and D publishes its landing table after successful receive.
The owner-tail copy-in runs only on the fused role, which never transfers.

A pinned request that ends — an abort, or a failed transfer — does not free
its pages: the transfer may still be reading or writing them. It parks whole in
`PdTransferring`, which is pinned on both roles, until the transport reports
`pd::TransferStoppedEvent` once every reader and writer on every rank stopped
(or the transfer's success lands first), and every outstanding local forward
result has landed. Observing transport retirement before a local result records
that fact in `PdTransferring`; a repeated abort preserves it and cannot restart
the transfer wait. The state owns this record along with the retained resources,
so leaving it needs no separate abort-marker cleanup. Nothing is scheduled,
published or retracted from that state.

**Restore: n/a.** Nothing on this role is ever `Retracted`, so the restore
phase does not exist in its grammar; `Validate` refuses a snapshot pool on it.

<a id="32-d--decode-worker"></a>
### 3.2 D — decode worker

**Phases:**

0. Forced retraction, if the debug knob is set (§2).
1. The one restore this round may start (§4) — the first of the ranked
   `Retracted` requests whose landed image fits, resuming a streaming client,
   so it takes capacity ahead of fresh work. It rides **beside** the batch as
   a cache op: no token budget, no batch slot, no forward.
2. The decode batch (`scheduleDecodeBatch`) — every PrefillDone first decode
   and Decoding step; decodes consume no token budget on this role.
3. Up to `max_remote_admissions_per_round` (default **one**) remote admissions
   — each covering a whole prompt at once (the peer prefills it), riding
   `plan.remote_prefill` **beside** the decode batch: they consume no token
   budget and no batch slot, so there is nothing to defer for. Bounded per
   round because each reserves an entire prompt's pages; admitting an unbounded
   queue's worth in one round would drain the pool before any KV arrives.
   Head-of-line (1.1) does not apply — there is no mid-way. A restore that
   failed for capacity in phase 1 **seals** this phase: a newcomer taking the
   pages it waits for would starve it. So does a lone-request compaction in
   phase 2: evicting a block it moved, an admission would store bytes the
   plan's copies have not written yet (§1.4).
   Remote admission therefore bypasses local prefill chunking and prefix
   promotion boundaries; the destination tables must cover the entire
   unmatched suffix and each replayable group's complete retained window
   advertised by the transfer manifest (§1.3).
4. `maybeRetractForCapacity` (§2), whose grant also rides beside the batch
   (a remote admission) or joins it (a blocked decode).

A decode batch, a restore and a remote admission coexist routinely. Nothing on
this role is ever `Prefilling`: a prompt is the peer's work, and a retracted
request comes back by restore, never by a local prefill — so no round is ever
claimed by an extend forward, and the capacity model charges no prefill peak
(§1.4).

**What the D probe may claim.** The remote admission probes this node's own
Device cache, then its Host (`PrefixProber::ProbeDecodePrefix`), so the peer
transfers only what is missing. For the token-spanned groups it is the
ordinary probe: `extend_prefix_lens` is the hit `T`, page-aligned or a
published tail, and the block containing an unaligned `T` is left a hole for
the peer to fill whole. The Host continues the Device's history in whole
pages only, so a Host hit ends on a block boundary of every group: the
admission loads it below the landing (`load_pairs`), no block is both loaded
and landed, and the data plane starts the receive behind those loads, since
the request's first decode runs in a later plan whose layerwise load waits
name only that plan's loads; the tail's full blocks below it, when a group's
blocks are smaller than a page, are the hitter's own copies like on every
role (`pages_to_copy`). The peer fills whole every full-history block up to
the prompt end, so the landing lists none of them in `pages_to_zero`
(`GroupDemand::landed_tokens`), as a copy destination is never listed: it
zeroes the block holding an unaligned prompt end and the reserve pages
beyond it, and no State slot. For the State groups only one checkpoint counts: the one at
**exactly the prompt end** (`PrefixProbe::state_at_prompt_end`). When every
State group holds it, the admission claims it as slot 0 and reports
`state_prefix_cached` on the `PrefillOperation` (per extend row on the
`ForwardBatch`), and the peer omits the state from the transfer; the first
decode then reads slot 0 and writes slot 1 (`StateStep::kKeep`). A state
checkpoint at any shorter `T` is ignored and claims nothing — this node runs
no prefill that could continue from it, so the KV hit is trimmed
independently and the peer's prompt-end state lands in slot 1 as usual. On
finish (and on the transfer ACK) the D publishes its own frontier like a
fused engine: the KV tail and slot 1 (§1.2), which is how the exact
prompt-end checkpoint of a repeated prompt comes to exist on this node.

**Retraction and restore:** victims are chosen by the shared rule in §2.
PrefillDone requests waiting for their first decode permit and Decoding
requests are eligible, subject to the reserve exemption and in-flight guards.
RemotePrefilling is pinned by the peer's in-flight prefill and never a victim.
Ready-waiting requests have no separate victim priority: among eligible
requests whose images fit, the rule favors more newly releasable blocks,
then fewer generated tokens. Restoring PrefillDone does not acquire a
permit; its first decode does. The image is taken from this node's own
pages and nothing crosses the PD wire: the receiver and admission record were
already released at `RemotePrefillDone`, and the bootstrap token lives in the
request's token container, so a `PrefillDone` victim restored to `PrefillDone`
still gets its first decode exactly as before. On every role the **first
decode after a restore carries its input token explicitly**
(`decode_input_id = LastToken()`, the marker `fsm::RestoreMarker` that
`RestoreDoneEvent` sets and the first `ScheduleDecodeEvent` consumes): the
request sits in a new request-pool slot, and the capture its last forward left
belongs to the slot it was retracted from, so the device cannot fill the input
itself as it does for an ordinary overlapped decode. A restore runs no forward, so a
decode engine whose attention layout cannot run an extend (head TP,
`--attn-head-tp-size`; see `docs/serving/parallelism.md`) retracts and
restores like any other.

<a id="33-fused--one-engine-everything-local"></a>
### 3.3 Fused — one engine, everything local

**Phases, mixed mode** (`enable_mixed_prefill_decode`): forced retraction
(§2) and the one restore this round may start (§4) first on every mode — the
restore resumes a streaming client and takes no budget — then decodes: a
client is streaming them, and a long prefill chunk must not starve them of
token budget; then the shared local-prefill phases (resident chunks, then new
prompts) spend what remains, then `maybeRetractForCapacity`. The decode batch
leaves `pending_prefill_reserve` untouched when a local prefill is pending:
the budget a hit chunk needs to re-feed its replay window and still advance
(`MinPrefillChunkTokens`, §1.3; zero without replayable groups). A restore
that failed for capacity seals new-prompt admission for the round
(`new_prompts_sealed`), as on the D role, and a lone-request compaction ends
the round's prefill work, resident chunks included (`scheduleLocalPrefillWork`,
so on the P role too; §1.4).

**Phases, non-mixed:** after the restore, the prefill phases run first and
alone; decodes get the round only when no prefill scheduled. No prefill
reserve is needed — scheduling order is the capacity priority.

**Prefill/decode interval** (`prefill_decode_interval` `N`, either mode; `0`
is off): a round that schedules a local prefill chunk owes the running decodes
`N` decode rounds. Until they have run, decodes are scheduled first, and a
round that scheduled any skips the prefill phases. Every chunk starts a new
interval, but no prompt is held back more than `N` rounds in total. Each
`Submitted` or `Prefilling` request that a round does not schedule counts the
rounds in which the interval skipped the prefill phases while it waited
(`Request::PrefillDeferredRounds`). The count is never reset: a victim
retracted in such a round counts the round, and the count survives the
restore. While any request has counted `N`, the scheduler suspends the
interval and plans the round as if no decode rounds were owed. So the interval
adds at most `N` decode steps to a prompt's time to first token, whatever its
number of chunks and however many other prompts' intervals it waits through. A
round that the prompt would have waited anyway, for a request slot, for
capacity, or behind an older chunk, counts too.

A suspended round runs without the interval: outside mixed mode, the overdue
prompt's remaining chunks, and any older chunk ahead of it in the line (§1.1),
run back to back while the decodes stall. A round with no decode to schedule
runs prefill work as usual, so the engine never idles for the interval. A
deferred prefill tries no admission, so it never blocks on capacity; a
deferred resident chunk holds its pages idle and is the first victim (§2) when
a decode blocks. A capacity grant that admits a prompt (mixed mode) still runs
and starts a new interval. The counters follow the plans alone, so mirrored
ranks agree; under attention DP each replica counts its own rounds. The P and
D roles refuse the knob: neither runs local prefill and decode on one engine.

**Minimum interval** (`prefill_decode_min_interval` `M`, either mode; `0` is
off): a round that schedules a local prefill chunk also owes the running
decodes `M` decode rounds, on the same terms, but no overdue prompt suspends
them. A suspended interval's overdue chunks then alternate with `M` decode
rounds instead of running back to back: while a decode can run, no prefill
round directly follows another. The price is the time-to-first-token bound:
on top of the interval's `N`, a prompt waits `M` decode steps per prefill
chunk the engine runs before its last one, its own included. A round that `M`
holds back counts toward `N` like the interval's own. With `M >= N` the
interval owes nothing `M` does not; `M` alone bounds nothing. The P and D
roles refuse it as well.

**Bounded suspension** (`max_consecutive_prefill_rounds` `K`, requires the
interval): the suspension above lets a queue of overdue prompts run its
chunks back to back for as long as the queue lasts, with every decode stalled
throughout. With `K`, an overdue prompt suspends the interval only until `K`
prefill rounds have run back to back; the round that reaches `K` owes the
decodes the whole interval again, and no overdue prompt suspends that one.
In exchange the held-back count restarts whenever a round runs one of the
prompt's chunks, so the `N`-round bound applies to each chunk rather than to
the prompt in total: a prompt in `c` chunks waits up to about `c` intervals.
A run counts only rounds that hold a decode back: a round with nothing ready
to decode ends the run (prefill while nothing decodes stalls nothing and is
not limited), and in mixed mode so does every round that decodes beside its
prefill: there the cap is never reached, and what `K` changes is the restart
alone, so each chunk of an overdue prompt waits the interval. The counters follow the plans and the candidates, identical on every
rank, like the interval's. With both `K` and the minimum interval `M`, a
round owes decodes when `M` has rounds left or when the interval does and no
overdue prompt may suspend it.

**Decode threshold** (`prefill_interval_min_decoding` `T`, requires `K`; fused
role only; `0` is off): `N` and `M` are owed only while at least `T` requests
are ready to decode (`PrefillDone` or `Decoding`) before the round. With
fewer, the interval and `M` are waived, but not `K`'s bound on the run: once
`K` prefill rounds in a row have held a decode back, the next round owes one
decode round, not the whole interval, and no overdue prompt suspends it.
That round ends the run, so the few decodes stall at most `K` prefill rounds
at a time instead of for a whole queue of prompts. Below `T` the decode-side
guarantees therefore weaken: `M`'s "no prefill round directly follows
another" becomes `K` prefill rounds, then one decode round. Below `T` a
waiting prompt is held back at most one decode round per `K` prefill rounds;
its held-back count may pass `N`. A held interval survives the waiver and is
owed in full once `T` is met. The threshold adds no state: it is a function
of the candidates, so the counters, held-back counts and run count follow
the plans, identical on every rank, like the interval's; under attention DP
each replica compares its own ready decodes with `T`. A retracted or
restoring request is not ready to decode, so a retraction can drop the count
below `T` and waive the rest of the interval: from the round it is planned
for a forced retraction, which runs before the count, and from the next
round for a capacity retraction, which runs after it. In mixed mode a round
below `T` runs its prefill beside the decodes, which ends the run, so `K`
never forces a round there. While few
requests decode, this trades their token latency for first-token latency; at
or above `T`, and with `T` unset, every plan is unchanged.

**Retraction:** the shared victim rule (§2): incomplete prefills first, then
decode work. The Host cache decides the image's split, not whether there is
one: with L2 the published prefix — tail and state checkpoint included —
travels as pinned L2 entries and only the unpublished slots go to the snapshot
pool; without L2 the whole image goes to the pool.
Either way the request resumes where it stopped, and never competes for
admission as a newcomer.

**Host L2: write-back.** With `host_write_policy` `kWriteBack` this role
writes back as the P role does (§3.1): nothing streams to the Host at a
publication — the prompt end at the first decode, each page a decode
completes, the finish, a retraction — and what an admission or a restore
evicts for the cache leaves by whole segments (an admission of a request
alone also block by block, §1.4), copied to the Host in the plan that evicts
it. A mixed batch's admissions and decode steps share the one
drain after the build. A segment's ACK can also land after a plan that only
restores (§4). A retraction image's L2 leg takes the published slots not on
the Host already as §2 plans them (whole segments first), and the snapshot
pool the rest. The fused role adds three shapes to what the P role sees:

- A decoding request holds the KV pages under its prompt end, so when the
  prompt ends on a page boundary that checkpoint boundary's segment can leave
  the Device only after the request finishes.
- A turn that decoded leaves two checkpoint boundaries, its prompt end and
  its finish; the next turn continues from one of them, and the other, once
  evicted, is written back like any other cache.
- An eviction in a plan that only decodes is written back on that plan's
  ordered stream ahead of its forward, unthrottled: the evicted pages are
  not pinned, the forward reuses them, so the copy cannot wait for a later
  plan.

<a id="4-suspend-and-resume"></a>
## 4. Suspend and resume

What the scheduler keeps across requests for retraction is **one integer**
(`next_retraction_epoch_`) and **one slot allocator** (`snapshot_slots_`, a
`SnapshotSlotAllocator` handing out blob slots `1..max_retracted_requests`);
everything else lives on the two FSM states a suspended request moves through
and is dropped with them. There is no queue to keep in step with the FSM: a
request that finishes or aborts while suspended stops qualifying, and
its `CacheBlockRef`s release what it held.

**`fsm::Retracted` holds no Device pages.** It carries the request's token
container and cache progress, the `RetractionImage` — per group an
`ImageTable` (`num_blocks`, `reclaimed_prefix_blocks`, `available_tokens`,
and per data slot its `slot_index`, a pinned ref on the Host block that holds
the bytes — an L2 entry with its `CacheKey`, or a snapshot-pool block with
none) — the blob slot, the `ResumeShape` that names the state it resumes
(`ResumePrefilling{window, reserve}`, `ResumePrefillDone{window, reserve}` or
`ResumeDecoding{reserve}`), its `retraction_epoch` and `resumes_generation`
stamp, and `image_stores`: a `StoreWait` on every op the image waits for —
both legs' own ops and any earlier in-flight store carrying one of its keys.
Each wait is a weak reference to the op's in-flight record, which the
transfer manager drops at the op's ACK (`cache::WriteBackDone`,
`cache::SnapshotDone`). The image is **landed** (`ImageLanded()`) when every
wait has expired; nothing records the ACKs on the request. Until then the
request is not a readmission candidate, because a restore started earlier
would copy bytes that have not arrived.

**Readmission order** (`rankedReadmissions`) is derived, not stored: among
this round's candidates whose image landed, victims with generated output
first (they resume a generation a client is already reading), then oldest
epoch. The flag is `Request::HasGeneratedOutput()` — token count above the
submitted prompt size — rather than "was the victim decoding": a victim taken
mid-prefill may still own generated tokens, and its standing survives.

**The restore phase** (`scheduleReadmission`, phase 1 of both grammars) tries
the ranked readmissions in turn until one restores — one restore per round —
scanning at most `kMaxRestoreAttemptsPerRound` (4) of them, because each
failed attempt is an admission-planner pass. So a 60K-token image that does
not fit the free Device pages does not hold a 2K image behind it hostage; it
does still **seal** new-prompt admission for the round (any landed image that
waited seals, whether or not a later one restored: a newcomer must not take
the pages it waits for). A readmission that found no request-pool slot stops
the scan without sealing — nothing later would get a slot, and neither would a
newcomer.

**The restore** (`scheduleRestore`) rebuilds the request on fresh Device
pages:

- `CacheCoordinator::Restore` gives every group a table of identical shape —
  same `num_blocks`, same null holes (a sliding group's reclaimed prefix, a
  State group's empty slot) — with one fresh block per imaged slot **in
  the imaged bucket**, then runs the ordinary `Admit` demand on the rebuilt
  tables inside the same planner pass: `DenseGrowth{0}` (`StateStep::kKeep`
  for a State group) plus the reserve `ReservePrefillDemands` derives from
  the resume shape exactly as for a first chunk — the decode slot when the
  request resumes decoding or its completed prompt, the rest of the prompt
  too when it resumes mid-prefill — and, on every resume shape, the escalated
  admission headroom (`Request::AdmissionHeadroom`, below): the restore is the
  admission that re-secures the room the retraction proved too optimistic,
  whichever state the victim was in. Cache-only blocks are evicted for it as
  for any admission, and a failed restore leaves nothing allocated. Under the
  write-back policy the cache victims a restore evicts are written back in
  the plan that evicts them, as an admission's are (§3.1), ahead of the
  restore's own copies: the plan's stores run before its loads.
- An L2 slot whose key still has a Device-cached canonical block is
  **claimed** instead of copied (the same bytes by construction — the victim's
  own block, cache-only since it was freed, or any block published under the
  key since — and protected from the planner's eviction like a prefix hit).
  Every other slot becomes one row of a single
  `SnapshotRestoreOperation`, tagged with its source tier (`HostTier::kL2`
  rows carry their key, `kSnapshotPool` rows none). Under segment eviction
  (`Restore`), or when no other request holds pages (`LoneRequestAdmission::Restore`,
  §1.4), a restore whose claims leave no plan plans again claiming nothing,
  so every slot is a row
  (`cache-concepts.md`, `AdmissionPlanner`). A copy fills its
  destination block whole, so — as for a Host hit's load-back — only the
  reserve pages appended beyond the imaged shape are listed in
  `plan.pages_to_zero`. The op also names the blob slot and the request's
  **new** request-pool index: the runtime imports the slot-state blob into
  that row.
- A victim taken before its first decode held copy-in blocks for its prompt
  end (`cache-concepts.md`, copy-in), unless the prompt end is dead (§1.2),
  which the restore decides as the first admission did, from where the victim
  resumed. They hold no bytes, so the image does
  not carry them: the retraction releases them with the tables, and the
  restore reserves them again with the blocks they serve, inside the same
  planner pass -- for a rebuilt slot of the partial page at the image's
  frontier in that slot's bucket, for a slot the reserve's growth fills (a
  victim taken mid-prompt) as a pair with its block. The copy-in fills them
  whole, so they are not zeroed either.
- The request moves to **`fsm::Restoring`**: it holds the rebuilt tables (a
  `ForwardResources` bundle, so it occupies capacity like any resident), the
  image and the op id, is never scheduled, never a victim and never a
  readmission candidate. Both ends of every row, the blob slot and the new
  request-pool row stay pinned by the transfer manager until the ACK, so an
  abort while restoring cannot re-grant a page, slot or row the copy is still
  writing. A restore takes no token budget and no batch slot; it is a cache
  op beside the batch, like a remote admission.
- `cache::RestoreDone` republishes the L2-tier destinations into the Device
  prefix index (as a prefix load-back does), drops the image — the L2 pins go,
  the entries stay published and evictable; the pool blocks return — and
  `RestoreDoneEvent` moves the request to the state its shape names: a
  `Decoding` request decodes next round with no prefill, a `PrefillDone` one
  takes its first decode, a `Prefilling` one schedules its next chunk with
  `replay = 0`.

Why a `Restoring` state at all: the copy is asynchronous and the request must
hold its pages while it runs, yet nothing may be scheduled against pages whose
bytes are still arriving. `Retracted` holds no pages by definition, and the
schedulable states must stay free of a "but not yet" flag every phase would
have to test; a state the phases do not know is the one way to hold pages and
be invisible at once.

**Finish or abort while suspended** drops the state: from `Retracted`, the
pinned Host entries become ordinary evictable entries at once and the pool
blocks return when the copies still writing them land (the tickets hold the
refs); from `Restoring`, the rebuilt tables are freed and the restore's ACK
only drops its pins — it republishes nothing, because the token descriptors
the KV-event feed needs for a publication died with the request. The two
non-page resources an image op uses follow the same rule: the **blob slot**
is a `shared_ptr<SnapshotSlotIndex>` held by the state and by the store
(`InFlightSnapshotStore`) or restore (`InFlightSnapshotRestore`) ticket that
exports into or imports from it, so it returns only when the last of them
lets go; the **request-pool row** a restore imports into is owned by the
restore ticket until its ACK (`Restoring::resources.req_pool_index` is empty
meanwhile) and handed to the resumed state by `RestoreDoneEvent` — or dropped
with the ticket when the request is gone. Neither can be re-granted to another
request while a copy still writes it. A late ACK for a dropped image is
harmless.

**Optional ownership observations.** `Scheduler::SetCacheEventSink` installs a
shared, nonblocking observer before the first submission. The scheduler owns
its reference until all requests, transfer tickets, and slot allocators have
been destroyed; shutdown needs no explicit unregister. The control plane
supplies its existing immutable `RequestSpec::admission_id`;
zero is refused when observing. The sink adds no queue, GPU work, fences, or
scheduling decisions. Its caller owns bounded delivery and engine/rank labels;
a dropped observation cannot be used as evidence of a complete recovery.

Request-slot allocations have a slot-local generation. The allocator retains
ownership metadata in one bounded record per slot; `ReqPoolIndex` moves only
the slot and its allocator, including the restore ticket's handoff at ACK.
FSM transitions therefore do not move observation strings, even when observing
is disabled. External request IDs are copied only with a sink installed and
released with the owning handle. Binding an
admission emits `OnSlotAssigned`; dropping the owning handle emits
`OnSlotReleased`, including when cancellation has left it with a transfer.
After release the allocator retains only generations and admission identities,
not a history of request IDs.
An assignment to a different admission proves an ownership handoff; it does
not by itself prove that a GPU forward wrote the row.

`OnRestoreScheduled` observes the operation after the request enters
`Restoring`. Its `RestoreTelemetry` travels with the operation and the batch:
old/new slot generations, previous destination owner, admission ID, per-request
restore sequence, and the transfer counter's generation across 32-bit wire-ID
rollover. Joins include engine instance, role, rank, operation kind, generation,
and ID; request and admission identities must agree. The retraction freezes
`committed_tokens` (the complete submitted prompt plus scheduler-accepted
outputs) separately from `computed_tokens` (the cache frontier). A mid-prefill
image can have computed fewer tokens than the full prompt; a decoding image
has not computed its last accepted token. Neither is a CP snapshot position,
client delivery count, or stop-trimmed output count. The scheduled callback
claims no copy completion or local rows/bytes: those belong to the executor's
existing copy and slot-state import fence.

Prefix loads use the same observer and transfer counter. `OnPrefixLoadScheduled`
records `PrefixLoadTelemetry` after the first admission has acquired its real
slot, for both ordinary and peer-assisted admissions. The immutable operation
and batch retain that RID, admission, slot generation, and operation generation
through cancellation and RID reuse. A late physical-copy completion cannot
establish that the admission is still live. `kCacheEventProtocolVersion` in the
native sink header lets the host discover this metadata contract before model
startup; version 1 covers prefix/restore attribution and slot ownership.

**KV-event descriptors.** With `enable_kv_cache_events`, every Device
publication is a mutation of a boundary that must already have its token
descriptor (`registerKvEventPrefixPages`), and `DrainKvEvents` drops the
descriptor of a boundary with no cached child. A boundary is `BlockStored`
only while every group holds its child -- the State groups included, whose
checkpoint exists only at a natural point or the opt-in in-forward
checkpoint (§1.2) -- so a hybrid model emits `BlockStored` for its prompt
end and its finish (unless they are dead, §1.2), its junction cuts and the
in-forward checkpoint's page boundary, never for another interior chunk
end's chain hash; a tail's
descriptor carries the rows below `T` and the residency check counts a
tail's blocks from it. A publication registers its newly hashed pages and its
tail, and every page below them it registers an entry under
(`CacheCoordinator::FirstPublishedPage`: the deepest page, where a State
checkpoint lands when no page is new, and the pages a sliding window behind
one of its boundaries reaches back into). Those pages keep their descriptors
while the request's own published blocks hold them on the Device, but not
once a restore has brought the request back on unpublished copies of them
(snapshot-pool rows) and a drain has dropped them. Retraction publishes twice
without an admission: `retractVictim` registers before `CacheCompletedBlocks`
(as the finish-time publication does), and the `RestoreDone` handler
registers the restored request's whole prefix chain, and the tails the
image's published slots sit at, before `CompleteSnapshotRestore` republishes
its L2-tier destinations — the victim's pages left the Device when they were
granted away, so their descriptors are typically gone by the time the restore
lands. No page hash names such a tail (slot 0 of a State group holding the
checkpoint of a prompt end inside a page), so the retraction reads its
boundary off the descriptor while the victim still holds it and keeps it with
the image (`Retracted::kv_event_tails`).

**A readmission that does not fit waits.** Its failed restore never
triggers retraction (it is never recorded as the capacity blocker): when the
restore needs a victim, the two do not fit together, and swapping
them — two images and two restores per swap — is pure thrash. The resident
request keeps running and its completion frees the space. Unlike
escalation-bounded ping-pong this makes the evict-each-other cycle
structurally impossible. Nor does a waiting readmission stall anyone else:
decodes run regardless, and only new-prompt admission is sealed behind it
(a newcomer taking the pages it waits for would starve it) — the remote
admission on the D role, the new-prompt tier on the fused role.

**Escalating headroom and the exemption — kept, as thrash damping.** Both
rules predate the snapshot model, when they also kept a recompute-style
retraction from losing work without bound. That reason is gone (nothing is
recomputed) and is not why they stay. They stay because a retraction is still
an expensive interruption — two Host copies, a restore, a client-visible
pause — and without them one long request can be imaged and restored on every
page boundary for as long as the pool is tight. Being retracted means the
previous admission was still too optimistic, so each retraction raises the
decode headroom the next admission must secure:

```
Request::AdmissionHeadroom(safe_steps)
    = min(RemainingNewTokens(), safe_steps * (1 + retraction_count))
```

with `safe_steps = 4096` — note the `1 +`: a *fresh* admission already
prepays one window (see `schedulePrefillFirstChunk`), so for prompts with
`max_new_tokens <= 4096` the reserve covers the whole generation up front and
retraction never touches them, except the empty-round retraction (§2).
Capped by the generation budget the request
could ever use, so after a couple of retractions it holds enough room to run
to completion — at which point `ReserveCoversGeneration` exempts it from the
victim policy and it **cannot be retracted again**, and is not aborted either
(§2): it needs no further page, so it finishes on its own reserve and frees
its pages then — except where a sliding-window group's growth outruns that
reserve (§1), which the empty-round retraction covers (§2). This is a
per-request adaptive backoff: it penalizes only the
request whose admission proved over-optimistic, and never makes anyone else
wait. The constant is a thrash bound only; no liveness argument rests on it.

The exemption compares the windows the admission secured against the budget
that was open **at that admission** (`Request::RemainingNewTokensAtAdmission`,
stamped by the first chunk's and the restore's scheduling events), never
against the current remaining budget. Decode spends the prepaid headroom
exactly as fast as it shrinks that budget, so judging the window against
today's remainder would count spent headroom as still held: a request that
outgrew a partial reserve would look covered the moment its remainder dipped
under the window — exactly when it needs a new page — and once every resident
request looked covered, retraction would have no victim short of the
empty-round retraction (§2), and nothing else could free that page.

**There is no retraction without an image.** The one case that used to
recompute — an L3 prefetch that missed after admission — no longer exists:
L3 objects are fetched into Host before admission (§1), so an admission's
load-back cannot miss and no forward is ever skipped or retracted for L3.

**Weight updates and flushes.** `Scheduler::RetractedSize()` counts the
requests suspended with an image (`Retracted` + `Restoring`), and every flush
(`ClearCache`, `ClearL1Cache`, and the `CanClearCache` probe the replica
MIN-reduces before clearing) refuses while it is non-zero: a suspended
request continues from its image once restored, so a flush under it — a
weight update — would resume old-weight KV under new weights. The pinned Host
entries of an L2 leg would refuse the Host clear by themselves, but a
snapshot-pool leg (always, with `--disable-kvstore`) is indexed nowhere and
visible through no pin, hence the explicit count. A flush is likewise refused
while any image copy is in flight (`HasAnyInFlight` includes the snapshot
ops). The pause drain counts suspended requests as waiting, so a correct
runtime never hits either refusal; they are defense in depth.
`SnapshotPoolFreeBlocks()` and `HostPoolPinnedBlocks()` are the leak checks:
with no request suspended both must read empty and zero.

**Configuration** is explicit on every role: `snapshot_allocator.total_pages`
(`1` = the null page alone = no image ever fits, so a capacity block aborts
the newest resident instead of imaging one; §2) and `max_retracted_requests`
(`0` with no pool, `> 0` with one; the runtime's slot-state arena has that
many rows plus the null row) are validated together. The P role refuses a
snapshot pool. The runtime defaults the snapshot request cap to rank-local
resident capacity C (B+E on D, B on fused); an explicit positive cap takes
precedence. This is a budget for suspended images: retraction frees Device
rows for new admissions, which can create further demand for images. The
row budget does not guarantee enough Host space. Rows and image storage
must both fit; when no eligible image fits, capacity recovery uses the abort
policy in §2.
L3 addresses page-cyclic sharded groups through replica-stable
object keys ([Cache concepts](cache-concepts.md)).
`debug_force_retraction_interval` (§2) is the only
knob that chooses victims outside capacity pressure, and it is refused
without a pool. Every diagnostic names the binding field and the server arg
behind it (`num_snapshot_pages` from the pool the runtime resolved --
`--retraction-snapshot-host-gb`, `--retraction-snapshot-ratio`, or the
derived default of `docs/configuration/server.md`, "Retraction snapshot
pool" -- `max_retracted_requests` from `--retraction-snapshot-max-requests`,
`--debug-force-retraction-interval`), because the runtime surfaces the message
verbatim at startup. The scheduler takes page counts; how the runtime arrives
at them (the Host KVStore-style size-over-ratio rule, the tail-per-request
default beside L2 that this model's `SingleRequestGroupPages` and
`LcmBlocksNeededFor` count) is `python/tokenspeed/runtime/cache/l2/sizing.py`.

**Runtime contract.** `num_snapshot_pages` is explicit (`1` without a pool).
The runtime executes and counts snapshot and restore ops alongside L2 copies.
Query, GET, PUT and cancellation are Host-only variants of `CacheOperation`.
Their `StorageDone`, `StorageTick` and `StorageDetach` events enter the same
scheduler head feedback point. `Prefetching` is a request waiting state; it
does not add a second admission or forward path. `ExecutionPlan.aborts` reports capacity
aborts for the runtime to finish toward clients. The runtime and scheduler
must use matching contracts; releases follow the sequence in AGENTS.md.

## 5. Invariants a change must preserve

- Admission never grants pages for tokens beyond the chunk being scheduled,
  except the decode reserve on the completing chunk (1) and the admission
  headroom (4) — which full-history groups hold whole and sliding-window
  groups at most one window lookback of, and only while another request holds
  pages: the growth recycling cannot fund on a first chunk (1). A request
  alone prepays nothing, so the prepay never makes a request the
  single-request bound (1.4) accepts inadmissible on its own. A State group's
  steady-state table holds one live block (slot 1), with slot 0 occupied
  transiently only for a prefix hit, a restore (`kKeep`) or a checkpoint
  rotation (1.2).
  A replayable group's private suffix starts at the replay window, which is
  inside the forward's input, not beyond it (1.3). A restore grants exactly
  the imaged shape plus the same reserve a first chunk of its resume shape
  would (4).
- A replayable group is never matched, published or streamed (1.3); its
  re-fed rows are forward input that debits the token budget but never
  advances `num_computed_tokens`; only a hit's first chunk re-feeds, and no
  final chunk is shorter than the replay window (`ChunkKeepingFinalWindow`).
  Its request-private pages are imaged and restored like any other group's.
- A prefill demand's reserve is decided once per group, by kind, in
  `ReservePrefillDemands` (1); no later step rewrites `reserve_tokens`, and the
  helper asserts it found none set.
- An incomplete local prefill is not overtaken (1.1). Decodes are never hostage
  to it: they consume no fresh capacity within their reserve, so they keep
  running beside a stalled prefill. On the P role, whole prompts may complete
  in its forward, ahead of its row, within the budget its chunk leaves or
  gives up (`prefill_chunk_yield_tokens`). The incomplete prefill is still
  admitted first, and a resident chunk that fails admission still stops
  everything behind it.
- On the P role a request is a candidate only after `pd::BootstrappedEvent`,
  and under `deferred` decode allocation its KV is sent only after
  `pd::DestinationReadyEvent` (§3.1). A computed prompt waiting for that event
  is never retracted or computed again. The Decode node must learn of a
  request only after this role admitted its last chunk.
- Retraction fires only when no prefill progressed and an admission failed
  (2). The chosen victim must be quiescent — no forward of its own in flight,
  no PD transfer against its pages (§3.1) — and, in both tiers, is chosen only
  among the residents the same round has dispatched no work for (an armed
  debug victim sitting the round out stays offered), and in a lone-request
  compaction's plan not one whose blocks the plan's copies or zeroing still
  fill (1.4); an in-flight load-back or an in-flight pinned store defers all
  retraction; stream-ordered stores and in-flight restores defer nothing. A
  victim that would serve nobody is not retracted, and a round with no room
  left for the grant retracts nobody. A victim whose image does not fit is
  aborted through `onImageDoesNotFit` and nowhere else; the debug knob aborts
  only a victim whose image is refused after its publication, and leaves one
  its probe refuses running with nothing published.
- Freed capacity is granted to the request it was freed for in the same plan
  build whenever the round's grammar admits the grant, except that the
  empty-round retraction offers it to the round's decodes first (2); the
  image copies →
  page copies (`ExecutionPlan::pages_to_copy`) → zero → load → forward order
  on the forward thread's stream is what makes the immediate release safe --
  a tail hit's copy source may be evicted and re-granted by a later admission
  of the same round, as a fresh page or as another copy's destination -- and
  changing `DeviceHandle.execute`'s ordering breaks it. The execution stream
  waits for the copies, so a later plan's stream-ordered store reads what
  they wrote even when no forward ran between. Within the copies,
  the arena reads each source byte range before any pair overwrites it
  (`CacheArena.copy_blocks` orders waves across all groups by their field
  byte ranges). This includes a sliding-window block whose LCM parent is
  re-granted to another group with different packing. Disjoint child ranges
  remain independent, so parent reuse alone does not form a copy cycle.
  Every source is read as it was when the plan was built. A copy destination
  is never zeroed: the zero would wipe the copy. A copy recorded after one
  that writes its source reads that copy's source instead
  (`RecordAdmittedPages`, which asserts as it records that no
  destination is zeroed or written twice), and one composed back onto its
  own source is dropped, so no copy reads a block an earlier copy of the
  plan writes and each destination is written once;
  with at most one tail block moved per compaction (1.4), the copies form
  no cycle. A destination's storage stays with its group for the rest of
  the plan, so composing per group rules out cycles across groups too. No
  stream-ordered store of a plan reads a block its copies or zeroing fill:
  no prefill phase admits after a compaction in its plan, and no retraction
  images, nor abort frees, a request whose blocks they fill, so a grant
  behind such a retraction admits only beside a compaction that left no
  moved block unheld (1.4).
- A published block is never written again: a tail's blocks are copied into
  the hitter's table (or loaded from Host into private pages), an owner that
  keeps writing past its published prompt end moves to copies of the blocks
  it published, in the copy-in blocks it holds, and never takes a block
  another request published into its table (a dead prompt end, 1.2,
  publishes no tail, and the owner keeps writing its private block), a chunk
  end cut at a junction publishes no KV block, and a restore copies the
  imaged tail blocks instead of claiming them (1, cache-concepts.md). A
  compaction moves one the same way: a copy that takes its entry over.
- An allocated block moves only in lone-request compaction (1.4): the
  request's own block of a packed group, or a page or tail block its first
  admission hits, when no other request holds pages, nothing of the request's
  is in flight, no load-back or pinned store is out, and a dense layout of its
  blocks fits. A written block moves by a Device copy within its bucket on
  `pages_to_copy`, under the same copy → zero → load → forward order as a tail
  copy-in, into a slot nothing else in the plan writes; an unwritten block is
  re-placed and zeroed where it ends; a copy-in block the request holds is
  re-placed within its bucket and left to the copy-in that fills it whole, in
  the same plan when the retry spends it; a published block's entry, or a
  probe hit's, moves onto the copy unchanged, its boundary-tree node with it.
  Compaction evicts only the slots it moves into, recorded under write-back
  like any eviction of the plan, holds every Device block the probe hit
  through it, empties no parent it keeps, vacates only a parent the retry can
  then empty, never increases a group's parents, and runs at most once per
  plan. A request the single-request bound accepts therefore completes once
  it is alone, or -- where a block's bucket, two of the probe's tail blocks
  in one parent, a State group's packing or a restored copy of a page
  another block keeps cached leaves its step unfunded (1.4) -- is aborted on
  the fused role after `kNoProgressAbortPlans` plans with nothing in flight
  (2); on the P and D roles it waits as before, as does a P request past its
  first admission, which the transfer pin holds.
- A request whose admission prepaid its generation never needs a block it did
  not reserve: the decode slot is reserved on the completing chunk, a State
  group's rotation swaps a released block for a fresh one, and each copy-in
  block of the prompt end is reserved with the block it serves -- in
  full-history groups by the first admission, which prepays the prompt (1,
  cache-concepts.md). Its admissions and its first decode agree on whether
  the prompt end is published: a dead one (1.2) holds no copy-in block and
  its first decode spends none. Without this a pool full of
  retraction-exempt requests wedges at their first decodes.
  A sliding-window group's growth can outrun its reserve (1); the
  empty-round retraction keeps such a pool live (2).
- A store either pins its Device sources until the ack or is stream-ordered;
  never neither (2). Only the two legs of a retraction image and the Host
  write-back policy's eviction stores are stream-ordered — their sources are
  granted away in the same round — and only such ops may be fenced ahead of
  the plan's page reuse by the runtime. A new store site chooses its guard
  explicitly (`StartPendingStores` has no default). Under write-back no
  store pins its sources.
- What an admission or a restore evicts under write-back is drained in the
  plan that evicted it (`StartEvictionStores`, right after the build); no
  record outlives its plan (by construction: only the build records, and that
  drain takes every record; `ClearDeviceCache`, which runs between plans,
  asserts none is left), and the segments of one plan that depend on each
  other — a later admission's segment taking pages an earlier one's
  checkpoint still needs — are merged before the Host places them, so they
  arrive together or not at all (3.1).
- Every tier transfer pairs blocks of equal residue (bucket): L2 store, L2
  prefix load, both image legs and the restore; the transfer manager asserts
  it when it builds a batch, so under page-cyclic sharding the rank that owns
  one end owns the other (`cache-concepts.md`).
- An admission loads Host entries only; L3 objects reach Host through a
  storage transaction issued before admission (1); its waiting request
  holds no Device page, no request-pool row and no head of line.
- Only computed tokens are published as a prefix, and exactly those.
  `Request::NumComputedTokens()` is the one frontier for prefix hashing and
  retention on admission and retraction, and the extent an image covers: the
  scheduled window end while prefilling (an incomplete prefill's whole token
  count would publish pages never computed), and every token but the last
  while decoding — feedback ends with the sampled token the next forward
  computes. It does not subtract the verify width: a decode result lands its
  accepted tokens, not a fixed number, so any margin is an estimate that lags
  the real endpoint and delays publication and reclaim behind it. A finish
  that overtakes a forward still in flight (an overlapped decode) publishes
  the KV rows below the frontier, which are final, but not the State
  groups' live slot that forward is writing (`PublicationPoint::kFinalKvOnly`).
- A `Retracted` request holds no Device pages; its image is held by that state
  alone (Host pins and pool refs) and dropped with it. It becomes a
  readmission candidate only once every store it waits for has landed, at
  most one restore starts per round (after a bounded scan of the ranked
  candidates), and a `Restoring` request is never scheduled, never a victim
  and never re-probed (4). A readmission that fails admission waits, seals
  new prompts for the round, and never triggers retraction (4).
- A request whose admission prepaid the generation budget open at that
  admission is never a victim (2) in a round that builds a forward, restore,
  remote prefill or remote decode, or waits for a finished request's last
  forward; with the
  fresh-admission prepay this bounds such retraction to requests whose
  `max_new_tokens` exceeds one safe-step window (or is undeclared). Spending
  a partial reserve never makes it qualify: the
  exemption is judged against the budget open at admission, not the current
  remainder (4). Only the empty-round retraction (2), in a round that builds
  nothing and waits for no finished request, retracts or aborts an exempt
  request.

Deferred PD cancellation belongs to the request: it first waits for transfer
retirement, then for any outstanding local forward. Repeated cancellation
cannot restart a transfer wait after its retirement event has arrived. Destroying
the request destroys this state, so reusing a client request ID cannot inherit
an old abort.

## Deferred recurrent state

Retained KDA and GDN histories use the same `ExecutionPlan.state_folds`. The
device commits state for requests that end in a forward. A host-only end
aborts without publishing a checkpoint. Retraction lists the victim's live
State pages and execution slot, including when a publication survives a
failed snapshot allocation. The runtime folds them before snapshot, store
and reuse. The holder allows peer PINs for each published State page after
the replica acknowledges its commit.

With single-round GDN replay enabled, ordinary decode completion advances
the token frontier as usual. The GPU owns the replay record. The runtime
uses the request slots already carried by snapshot operations and tracks the
last decode slot for request releases and scheduler aborts. It materializes
replay for an ending request because its State may already be in the prefix
index, including when retraction published a checkpoint before finding that
its image could not fit.

The scheduler releases slots and blocks by the ordinary request state
transitions. The runtime orders replay writeback before the plan's snapshot,
store, copy, zero, load and forward operations consume or reuse them. Host
retirement fences also cover releases queued by the preceding round's
results, even when no subsequent forward runs.

The peer holder declines new Device page PINs until retirement fences have
completed on the replica, since the source execution stream cannot order an
incoming RDMA read. The reader can use local compute. PINs for prefixes held
entirely in Host or Disk and existing leases continue independently. The same
completion tracking protects cache clear and drain.

## Checkpoint production and retention

Resolve production configuration, publication rules and retention hints once at
startup. Runtime capability validation still requires every State consumer to
write an interior output. Scheduler production and finish paths consume the
resolved contracts; default LRU preserves its filters and hints, while GDS
suppresses superseded hints on both tiers. Unsupported configurations fail
before constructing cache pools.

The materialization plan carries each group's extra State output demand and
history/window/sink requirements. These enter the existing allocation and
publication-before-reclaim path. A materialized result records the computed
frontier as well as owning output handles. `CheckpointPublication` describes
completed views; `CompletedPages` remains its adapter name.

The output's RAII lifecycle distinguishes allocated, materialized, published
and cancelled outputs. A failed admission can retry its already materialized
output without registering it or counting it twice. Only publication commit
marks it published; destruction of an unpublished output records cancellation.

`CheckpointMaterializationPlan` resolves chunk shaping, the existing checkpoint
target and its in-forward offset together. Its extra State output is an
allocation demand, not a published recovery point. If that output does not fit,
`WithoutExtraOutput` keeps the same target and ends the chunk there; a carried
prompt that must complete still waits instead. Both first and subsequent
chunks use this contract. Existing runtime checkpoint offsets and output-block
adapters remain unchanged.

Once the computed frontier reaches a reserved checkpoint,
`TakeMaterializedCheckpoint` returns its owning `MaterializedCheckpoint` value.
Publication moves those outputs into the published holder and registers their
existing canonical identities. Natural prompt/end filtering is unchanged.
Retention is a later decision under capacity pressure, using the Device
LRU/GDS policy described in [Cache concepts](cache-concepts.md#hybrid-recovery-eviction).
Explicit demotion causes distinguish superseded retention hints from a peer
handoff. A policy choice changes retention without adding another forward path
or requesting different checkpoint targets.

## Pulling the first decode from another replica

A Decode Ready pool separates the replica that receives the prefill (the
landing replica) from the replica that performs the first decode. The landing
replica can claim the request itself. Other replicas pull only when their own
ready work leaves execution slots available. Replicas use the ordinary
scheduler, request slots and cache groups on both sides. The prefill engine
releases its source protection after its writes retire.

### Starting a pool

On each participating decode service select `--decode-consumption peer
--decode-retraction-policy disabled --decode-ready-config pool.json`. Supply
the same randomly generated 32-byte pool secret through
TOKENSPEED_DECODE_READY_CONTROL_KEY as 64 hexadecimal digits. Use a distinct
control port range for each colocated service. The rank endpoint uses the
base control port plus global rank. List the advertised host and control
port of each replica's leader in every member's peer list. For example, a
two-service pool whose first member uses port 42100 could configure it as

```json
{
  "version": 1,
  "control_port": 42100,
  "peers": [["decode-a", 42100], ["decode-b", 42200]],
  "max_transfer_bytes": 268435456,
  "max_write_tasks": 16,
  "max_pending_requests": 128,
  "max_pending_bytes": 16777216,
  "max_admission_sessions": 32768,
  "max_admission_session_bytes": 8388608,
  "max_output_messages": 64,
  "local_preference_ms": 20,
  "request_timeout_ms": 30000
}
```

Set the second service's control port to 42200. Use the same model, weights,
tokenizer, parallel layout, protocol and supported cache representation.
Version 1 targets text requests before the first decode, with one prefill
token, a finite output budget, PP=1 and stream interval 1. Greedy sampling and
position-keyed random sampling are supported; the latter must use a backend
that reconstructs its sampling state from the original request identity, seed
and absolute token position. A legacy batch-ordered random stream cannot be
resumed on another replica and is rejected. Schema, regex, EBNF and structural
tag constraints use the normal grammar backend on every participating replica.
Each backend must either reconstruct its slot state on first decode or have an
explicitly supported transfer representation. Unsupported cache/state layouts,
history-dependent penalties, logprobs, sessions and custom sampling processors
remain rejected. Use ordinary serving after startup, with immutable weights and
forward code. Reconfigure pool membership and capabilities after draining.

An attention-DP replica is one landing or executor. Each attention-TP group
shares one instance ID and validates all its KV shards before publication.
Within one service the frontend registers every DP replica on the same
connection, with engine index equal to the configured base index plus the
attention-DP rank. List the advertised address of every replica's TP leader
in the pool. The listener port is the configured control port plus the
leader's global rank. For DP2/TP1 on one host these are base and base+1.
The frontend binds an imported stream to the executor identified by the
claim even when both peers share a connection.

Rank startup checks the Ready mode, fingerprint and shared secret across
attention DP and the mirrored scheduler settings within each TP group.
The fingerprint includes attention, dense, MoE, and LM-head partition sizes
and the MoE communication backend. It uses the same plugin execution-policy
snapshot as L3, including the target or draft runtime-config marker even when
there are no explicit plugin options. Checkpoint-owned and plugin-owned policies
must not share a Ready identity. A deployment derives the same B for its
DP replicas from common service arguments. Independently launched services
may use different B values. Ranks sharing forward collectives also share
the graph capture configuration, whose batch sizes depend on B.
DP workers whose forward involves a cross-replica group agree on batch
sizes each round. With MoE EP, a replica with no local tokens participates
in the peer's expert collective through its idle forward. Only the executor
emits result tokens. Fully replicated workers with no shared forward or L3
group can advance independently.

When several replicas share a deployment, a source can offer a newly published
Ready request to those replicas first. Startup identifies sibling leaders from
the deployment's attention-DP group and checks them against the pool roster.
The source starts local_preference_ms once per native Ready generation, using
the replica leader's monotonic clock. During that interval it answers probes
and requests for the handoff description from sibling replicas. After the
interval any pool member can compete. Repeated probes leave the deadline
unchanged. A value of zero, or a deployment with just one replica, opens
offers to the whole pool immediately. A sibling still allocates its own
destination, receives KV and binds its own executor. The normal exclusive
claim and native source protection apply to every accepted offer.

The native scheduler reserves each admitted request's finite completion
budget, including the overlap margin, in its token-spanned cache groups.
Capacity pressure leaves new work waiting or rejects work that cannot fit.
Imports stop at 80% active device LCM blocks and resume below 70%.
Bootstrap admission stops at 95% and resumes below 85%. Existing claims,
execution and retirement can progress across these watermarks. B bounds
running requests per attention-DP replica. B is max-num-seqs divided by the
attention-DP size, rounded down. The disaggregation-decode-extra-slots
setting E already counts slots per replica, so B+E bounds resident requests.
At most floor(B/2) imports may hold a reservation at once, including imports already executing. A replica can
import work only with B at least 2. On DP2, max-num-seqs=4 gives B=2 and
one import slot per replica. With max-num-seqs=2, B=1 and all decode is
local. Ingress also has independent count, byte and deadline limits.

Before pulling, the replica subtracts local waiting work, accepted requests
awaiting a permit and outstanding preparations from its free execution slots.
A local claim counts immediately, including for peer replies received in the
same scheduling round. A pending import reserves its resident slot and transfer
budget. While it waits for the copy, device fences or frontend acceptance,
a local Ready request can start on a free execution slot. After acceptance the
import joins the native decode queue in submission order. Later local arrivals
keep their place behind that accepted request, and running requests keep their
permits until completion.
The transfer byte limit is
a pool-wide in-flight budget. Each listed replica receives an equal share
for each direction, so simultaneous imports and exports remain bounded on
a shared network link. Unused shares stay available to their owners.

max_write_tasks explicitly bounds native D-to-D writer tasks on each rank
(1 through 4096). A source reserves one task and its nonce scratch slot on
every TP shard before committing an exclusive remote claim. Failed reservation
agreement drops all successful guards; the source remains available for local
execution or another consumer. A target with an outstanding claim request keeps
its bounded reservation and retries while the source lacks writer capacity;
capacity pressure alone does not issue a non-submission receipt that a delayed
retry could contradict. The task guard moves with the native job and is released
only after proven retirement. Cancellation, an error status or a worker panic
cannot release a task whose DMA may still be in flight.

The host output queue holds up to max_output_messages token batches,
stage notices and control replies, plus one socket write in flight.
Load-only heartbeats may be skipped while full. If another result or
control message cannot fit, the host signals overload on the independent
input connection. The frontend fails this engine group’s streams and the
host cancels its attempts through their ordinary retirement fences. On shutdown
the writer flushes accepted messages and its final sentinel in order. A
one-second flush timeout is reported on the input connection.

A successful new local prefill bootstrap enables pulling. Pulls stop when
the time since the last such bootstrap reaches
TOKENSPEED_DECODE_PEER_PREFILL_IDLE_TIMEOUT_S (default 100 seconds).
The frontend can also call set_ready_paused to change pull eligibility.
Local generation, in-flight transfers and resource retirement continue.

### Binding the output stream

The frontend adapter allocates a unique rid for each attempt and adds
ready_generation, ready_deadline_unix_ms and an opaque ready_reply_route
to the decode request. It keeps the client's session open across the prefill,
landing and final decode channels. The independent stage notifications are
available through next_ready_notice on the native Frontend connection.

1. Associate ClaimConfirmed from the landing replica with ExecutorHello from
   the named executor. Match all claim fields, the route and the prefill
   sequence boundary. Check the original request is still live and that the
   prefill stage has completed with a continuation.
2. Install the executor as the cancellation target and call accept_executor
   on its frontend connection with its registered engine index and the
   msgpack-encoded ReadyClaim. A local claim continues the original stream.
   A remote claim binds output to the executor's connection. The first
   decode consumes the prefill token and the next output follows it.
3. LandingReleased ends the source stage. A cancellation or failed claim
   ends the attempt. Keep both control connections available through
   retirement. Issue a fresh rid and generation for a new client attempt.

Descriptors bind the request generation, both process incarnations, the
source residency and the target reservation. The target allocates native
blocks and reconstructs its own slot and block table. Source release waits for
native write retirement. A stalled result consumer has a bounded token
queue and can fail independently of other requests.

### Remote claim observations

The source starts one migration when its native scheduler confirms a remote
claim. The full ReadyClaim identifies that transfer across both engine
connections. The replica leader appends each observation to the existing
bounded frontend control stream. Local claims use the ordinary handoff notices.

| Stage version | Observation | Reporting replica |
| --- | --- | --- |
| 1 | ClaimConfirmed after exclusive native claim | Landing |
| 2 | Imported after all target shards finish their landing fences | Executor |
| 3 | ExecutorAccepted after native acceptance and output binding agree on every rank | Executor |
| 4 | LandingReleased after all source ranks retire the protected residency | Landing |
| 5 | HandoffFailed if the source observes a failure before execution ownership is acknowledged | Landing |
| 6 | Completed or Failed when the accepted executor finishes or cancels the request | Executor |

Each observation in migration schema version 1 carries the reporting instance
and UNIX time in milliseconds at the transition. The frontend merges immutable
stage versions by claim across sockets. Observations on different replicas can
arrive in either order, and their wall clocks can differ. In particular,
source release can arrive after executor completion. A failed write with
unknown retirement emits the failure immediately. A write that returns no
receipt by the original request deadline emits the same failure stage with
the deadline outcome. The landing leader emits it once. Both replicas retain
their reservations and the transfer budget until every source shard provides
a matching retirement receipt. A late success receipt permits cleanup of
the failed attempt. The native Mooncake API exposes no per-write retirement
fence after an error, so such a reservation can remain pinned indefinitely. While any source shard reports unknown retirement, its
replica refuses new Bootstrap admissions, peer offers and remote claims. The
target also closes new admission and pulls while a cancelled claimed grant
still lacks the source's retirement proof. Existing local execution and transfer
retirement continue. Every rank sees the same receipt agreement; a matching
retired receipt clears only that shard's uncertainty, and the gate reopens only
when all outstanding uncertainty is gone. No deadline or pause/resume clears
this gate. The native transport separately rejects new Bootstrap registration,
import enrollment and writer reservations after observing an unfenced write.
Load reports expose write_tasks_limit, write_tasks_reserved and
unretired_transfers; a nonzero last field means new admission is closed. An accepted executor continues to report its own
final outcome after the landing replica exits.

An unsuccessful outcome identifies cancellation, deadline expiry or failure
and the phase in which it occurred. If a source-side failure crosses an
already accepted executor's final result, the executor supplies the final
execution outcome for that claim. The executor enqueues its final token batch
before reporting completion on the same frontend connection. Client delivery,
logical request status and usage come from the bound output stream. A caller
can still disconnect or exceed its own output buffer. The observations carry
no token usage and require no request-ID labels on Prometheus metrics.
