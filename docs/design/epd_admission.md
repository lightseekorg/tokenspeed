# Multimodal admission with EPD

The admission policies in this document currently apply only to **early PD**
(`--disaggregation-decode-allocation-policy early` on the prefill worker).

In encoder/prefill/decode (EPD) serving, the encoder (E) accepts media items
for encoding. The prefill worker (P) receives the prompt with a transfer
handshake for each external item and tells E where to write its embedding.
Meanwhile, the decode worker (D) can receive the same PD
room, allocate destination KV pages and send P its manifest. Once P has all
required embeddings and the complete manifest, it can run prefill and send
KV and the first token to D for the rest of generation.

Image resolution, the number of images in a prompt, and the number of video
frames sampled all change how much work the vision transformer (ViT) has to
do. An external encoder may also download remote media, decode and resize
images, or sample video frames before running the model. Network latency,
preprocessing, and E's queue make the time to the last embedding hard for
P or D to predict. If D holds a request slot and KV pages throughout that
wait, a text request can queue behind an image whose prefill cannot start.
On P, a growing staging backlog also adds work to rounds that schedule and
execute text.

**Encoder admission follows two principles.**

1. **Protect text until the multimodal request is ready on P.** While E is
   outstanding, the request may use bounded encoder and embedding-receive
   resources. Its P/D language-model slots, request KV pages, and forward-batch
   entries stay free for text. The strict policy isolates scheduling and
   execution on both workers. The first implementation permits bounded
   staging work on P and protects normal scheduling and execution on D.
2. **Start ViT early and cache its output on E.** E should start eligible
   work as soon as its inputs and resources are ready, while P and D
   schedule and execute other requests. E can reuse a matching cached
   embedding. On a miss, an encoder that supports computing ahead can reserve
   space in its bounded cache and retain the result until P grants receive
   capacity. D admission still requires the embeddings to land on P and P
   to claim the PD room.

Today the native encoder checks its embedding cache at intake. On a miss,
it launches a ViT batch once the item's P destinations are registered and
a send-ring slot is available. Advertising P's staging addresses promptly
lets ViT overlap with text execution. Running a native cache miss before P
has any address would require E to compute into its own bounded cache
independently of the send ring.
[Native encode scheduling][encode-scheduling] · [Encoder embedding cache][encoder-cache]

<a id="1-what-a-slow-encoder-costs-text-today"></a>
<a id="_1-what-a-slow-encoder-costs-text-today"></a>
## What a slow encoder costs text today

The following table summarizes how the current implementation can affect text
requests at each stage of multimodal admission:

**Table 1. Current effects of multimodal admission on text requests**

| Where | What the engine does today | Effect on text |
| --- | --- | --- |
| P ingress | A request with encoder handshakes enters EPD staging before C++ scheduler submission. Each active round scans staged requests and reduces their states across the replica. As items land, the receiving ranks issue `epd_publish` in matching rounds. | A larger backlog increases work in text scheduling rounds. Copy-out also uses the forward thread and can settle a pending draft round. |
| D admission | An early D request can register its PD receiver and, once bootstrapped, acquire a resident request slot and destination KV pages while P is still waiting for E. Its first local decode permit is acquired later. | New text requests can wait for a slot or pages already held for an image. Merely withholding the bootstrap event still leaves each receiver in the ordinary per-round peer poll and replica reduction. |
| P embedding memory | A receive slot returns after its rows have been copied to the request's tensor. P retains the tensor while the request waits for D. | Reusing the same slot across requests can grow live embedding bytes and reduce device memory headroom for text. |

The following sequence diagram shows how EPD staging and early D intake interact
with separate EPD and PD deadlines:

```mermaid
sequenceDiagram
    participant E as Encoder
    participant P as Prefill
    participant D as Decode
    par E and P intake
        E->>E: Accept media items and look up cached embeddings
        P->>P: Stage prompt with per-item handshakes
        P->>E: Advertise embedding destinations
        E->>E: Batch cache misses when a send slot is available
    and Early decode intake
        D->>D: Register receiver, acquire resident slot and KV pages
        D->>P: Early PD manifest
    end
    Note over P,D: P has an EPD request but its PD peer has not claimed the room
    alt Last item lands in time
        E-->>P: All writes confirmed
        P->>P: Submit, claim room, and prefill
        P-->>D: KV and first token
    else Unclaimed room expires first
        P-->>D: Transfer failed
        Note over E,P: EPD may still be within its receive deadline
    end
```

The two clocks start at different events. With the defaults, P allows 300 s
from EPD staging and can expire an unclaimed PD room 120 s after the first
accepted manifest touches it. An item landing at 150 s can therefore be on
time for EPD and too late for PD. The PD room identifies the whole attempt.
Each item's encoder handshake names a separate room for its physical write.
[Event loop](event-loop.md) · [Scheduler admission and decode permits](scheduler.md#request-slots-and-active-decode-capacity)

<a id="2-what-p-must-establish-before-d-can-enter"></a>
<a id="_2-what-p-must-establish-before-d-can-enter"></a>
## What P must establish before D can enter

**Reserve embedding bytes before advertising any receive address.** The
hard limit is local to each P rank. Using the model's resolved
encoder output width and dtype, reserve the sum over this request's external
items of `full rows × output width × element bytes × (1 + deepstack levels)`.
Each rank that reconstructs the output needs the full shape, even if it
receives a small or empty row shard. A later pipeline stage that creates no
tensor votes with zero local bytes. Size this budget from device headroom
after model, KV, fixed receive storage, and execution workspace.

A rank accepts when its reserved-but-unpublished bytes, live published bytes,
and the new request fit within its limit. Check and reserve atomically. All
ranks must agree before the first item gets an address. On a capacity refusal,
roll back partial reservations, record the attempt's overload outcome, and leave
text ingress available. Reserve bytes for the entire request, then let individual
items use and return transfer slots as they land. This supports more items
than receive slots. Keep the full request charge through publication and request release. Reclaim
it on a subsequent reservation once the published storage and both copy-out
and model-read fences have retired, including on cancellation. A detached
tensor may still hold the same storage after the original tensor is gone. Returning its receive slot or receiving
a PD manifest does not release that charge.
[Receive pool geometry][receive-pool] · [Publication, shard rebuild, and slot release][embedding-publisher]

**P-ready is a property of one live PD attempt.** All required E writes have
landed, their local publications are ordered, the P scheduler has accepted
the request, any required `epd_rebuild` is queued ahead of its first forward,
and the P PD peer has successfully claimed the room on every manifest target.
Include ranks that receive only an empty manifest. The selected P DP group
may confirm as a whole. An encoder acceptance ACK, one completed item, or P's
staging reduction alone is too early. Waiting for the first P forward would
deadlock early PD because that forward requires D's manifest.
[EPD staging and scheduler submission][event-loop-source]

<a id="3-strict-isolation-on-p-and-d"></a>
<a id="_3-strict-isolation-on-p-and-d"></a>
## Strict isolation on P and D

While E is outstanding, text rounds on both workers must be independent of
the number of staged requests. P keeps partial items off its text forward
queue. If D has already received the request, its ingress can hold it ahead
of the scheduler using the [bounded-impact admission
gate](#4-bounded-impact-on-p-isolation-on-d). P promotes on landing under its
ordinary admission policy, then D can obtain P's proof of readiness.

**Frontend participation is conditional on the routing guarantee.** If
strict isolation also covers ordinary P/D capacity reserved before requests
reach the engines, the owner of those reservations must participate. The
following sequence diagram shows that case. The frontend selects P using a
separate staging allowance, obtains ordinary capacity on that P after landing,
and reserves and dispatches D after P-ready. TokenSpeed owns the byte limit,
completion detection and proof of readiness in either case.

```mermaid
sequenceDiagram
    participant F as Frontend
    participant E as Encoder
    participant R as P staging
    participant P as P scheduler and peer
    participant D as Decode
    F->>R: Stage on this P using only EPD capacity
    R->>R: Agree byte reservation across P ranks
    F->>E: Submit encode outside the submission lock
    E-->>F: Accepted with item handshakes
    F->>R: Attach handshakes to the same attempt
    R->>E: Advertise receive addresses
    E-->>R: All required items land
    R-->>F: Landed
    F->>R: Acquire ordinary capacity on original P and grant promotion
    R->>P: Publish, submit, queue rebuild, and claim PD room
    P-->>F: P-ready
    F->>D: Reserve and dispatch D
    D->>P: Allocate when capacity permits and send manifest
    P-->>D: Prefill after complete manifest, then transfer KV and first token
```

P needs a staging path that can make progress without putting a partial
image on the text forward queue. One implementation is a pre-registered
staging arena with request-owned slices for landed rows. Reserve enough
space for the whole request, allow successive writes under bounded transfer
credits, and retain the rows until promotion. If promotion copies into
separate tensors, reserve the overlapping source and destination storage
before receiving. A full staging arena must still be able to promote a
landed request. Drive pending state by item completion, cancellation, and
expiry outside the text planning loop. Hand a
bounded, identically ordered set of promotions to the existing control relay.
All model-side copies and shard collectives at promotion run on the normal
data-plane path in replica order. Simply postponing today's copy-out while
pinning one fixed receive slot per item can strand a request larger than the
pool.

When that routing contract applies, the frontend keeps the attempt on its
original P. It waits for the encoder ACK outside the shared submission lock
and rechecks the attempt before attaching the handshakes. Verify that D
reservations and dispatches for the attempt stay at zero until P-ready.
For either variant, measure text latency under mixed load to capture
contention for shared device and network bandwidth.

<a id="4-bounded-impact-on-p-isolation-on-d"></a>
<a id="_4-bounded-impact-on-p-isolation-on-d"></a>
## Bounded impact on P, isolation on D

This is the implemented early-PD policy. P and D accept their existing
native requests in either order. On receiving a prompt with encoder
handshakes, P applies the byte limit before entering staging. D holds the
multimodal request at ingress and queries P directly. P keeps incremental
item copy-out, the per-round staged scan, and replica agreement. Bound staged
request and item counts as well as bytes so many small items cannot grow the
scan without limit. Its additional work is admission accounting and a
bounded read-only status query. A full D can leave published tensors on P
until prefill consumes them or the attempt ends. The byte limit bounds
this accumulation. The D isolation guarantee applies to normal requests
that reach the same D worker. The following sequence diagram shows the
implemented admission flow when D receives the request before P:

```mermaid
sequenceDiagram
    participant E as Encoder
    participant P as Selected P ranks
    participant W as D replica owner (attention TP0)
    participant D as All D replica ranks
    par Encoder intake
        E->>E: Accept encoder items and look up cached embeddings
    and D arrives before P in this example
        W->>D: Relay incoming request, each rank stages the attempt
        W->>P: Read status for this PD room
        P-->>W: Pending
    end
    P->>P: Receive prompt with handshakes, reserve bytes across ranks
    break Any P rank lacks bytes
        P->>P: Roll back and record overload
        W->>P: Read status again
        P-->>W: Failed
        W->>D: Relay Failed in the next ordered batch
        D->>D: Each rank ends the matching pending attempt
    end
    P->>E: Advertise item destinations
    E-->>P: Items land, P publishes each as it arrives
    P->>P: All landed, submit, queue rebuild, and claim room
    W->>P: Read status for the selected P group
    P-->>W: Ready from every required P rank
    W->>D: Relay Ready in the next ordered batch
    D->>D: Each rank submits the matching attempt once
    D->>P: Allocate when admitted, then send manifests
    P-->>D: Prefill after complete manifest, then transfer KV and first token
```

**D ingress.** In the target pool, all multimodal PD requests use external
encoding. D can therefore classify them locally from nonempty
`multimodal_inputs.mm_items` in the existing native request. Only P
receives the encoder handshakes. Text goes straight to ordinary admission.
A mixed pool would need a reliable way to distinguish local and external
items if they require different admission rules.

The ordinary ingress relay delivers the request to every D replica member.
Each member retains the pending attempt and its room lease in a bounded
host table ahead of data-plane admission, C++ scheduler submission, and
`DecodePeer::register`. The replica owner tracks the readiness deadline and
outstanding queries. Bound the request count, metadata bytes, new arrivals,
and promotions per round, leaving room for text and aborts. Reject excess
EPD arrivals. A missing embedding must add no entry to the normal PD poll,
no per-request replica reduction, and no model work on D.

**One D rank queries P.** Use member zero of `Ranks::replica` as the owner.
D runs with PP=1 in supported PD deployments, so this is attention-TP rank
0 of the serving group. Separate attention-DP replicas admit their own
requests independently. On P, the required manifest targets may span
pipeline stages.
[Event-loop rank groups](event-loop.md#the-process) · [PD topology validation][server-args]

The owner batches reads by P endpoint off the scheduling thread. For the
first implementation it queries every rank of the P DP group selected by
the room. This covers the union of manifest targets for **all** D members,
including targets that receive an empty manifest. Bind replies to the room,
attempt, P route generation, and responding rank. One explicit failure ends
the wait. All required ranks must confirm ready to release it. A missing or
pending reply stays with the owner for retry until the deadline. P answers
unknown or staging rooms without registering a sender, destination, or
subscription and without calling `touch`. Verify query support on the P
route before using the policy. With N waiting rooms, F outstanding P ranks
per room and polling period T, the uncapped rate is N × F / T query items
per second. Rate-limit these reads separately from transfer and retirement
traffic. KV completion keeps its existing set of expected P ranks.
[Prefill peer][prefill-peer] · [Decode peer][decode-peer]

**One ordered decision on D.** At a round boundary the owner checks the
deadline and route generation, then broadcasts a bounded list of
`(attempt, PD room, P route generation, Ready or Failed)` entries through
the existing replica control relay. Expiry is an ordered failure. The owner
and its peers apply the same list in the same round, in order with abort
and pause controls. Each rank submits a matching pending attempt once when
ready and admission is open, or ends it on failure. Repeated results and
results for a cancelled or replaced attempt are ignored. If A is pending
while B and C are ready, the owner can release B and C. If it relays B then
C, every member submits B then C. The query thread performs no collective,
and pending rooms add no per-request broadcast or reduction.
[Replica control relay][event-loop-source]

### Deployment and bounds

Enable this policy on every P and D in a homogeneous external-encoder pool.
Append these flags to the ordinary worker launch commands. The numbers are
examples; size the embedding budget from each P rank's available device
memory.

```sh
# Prefill worker
--disaggregation-mode prefill --disaggregation-decode-allocation-policy early \
  --epd-admission-max-waiting 32 --epd-embedding-budget-mib 256

# Decode worker
--disaggregation-mode decode --epd-admission-max-waiting 32
```

Without `--epd-admission-max-waiting`, workers use their existing admission
path. The option accepts 1–65,536 requests per replica. A P that enables it
requires a positive byte budget expressed in MiB. Each staged P request can
carry up to 256 external items (`MAX_EPD_ITEMS_PER_REQUEST`). P checks the
item count before reserving embedding bytes. Above the limit, P returns 400
with the actual count and the maximum. The client must reduce the item count
before retrying. If the staging queue is full or the available embedding bytes
cannot cover the request, P returns 429.

Fixed receive pools have their own allocation. The byte limit covers complete
received tensors, including deepstack. Model activations created after admission
use ordinary execution memory. A model
that projects received codes into embeddings uses
`MultimodalForwardContext.replace_received_encoding` so later prefill chunks
can validate the reconstructed tensor after the projection.

D also limits its waiting table to 64 MiB of serialized request metadata.
This measures wire bytes; Python or Rust object overhead and ingress transport
buffers have separate lifetimes. D accepts at most 32 new waiting attempts
and promotes at most 32 per round. Each owner checks batches of up to 32
rooms, waits 100 ms between batches and bounds a status I/O at 500 ms.
Unreachable ranks can increase image latency. The query worker has a bounded
input queue. When cancelled queries are still queued behind an outstanding
read, a new image can receive a temporary admission failure even after its
host-table slot becomes free. A retry uses a fresh PD room. Ordinary text
admission and forwards perform no status I/O.

Each P rank publishes a read-only HTTP endpoint on a dynamically assigned
port reachable from D. Bootstrap exposes the complete rank topology at
`GET /epd-route`. D requires every P rank in the pool to have registered
this capability, then queries only the DP group selected by the room.
Pending or unknown rooms allocate no PD state. The owner relays the proof's
route generation with Ready. The normal decode peer checks it again during
KV bootstrap, including rank lookups, before advertising a manifest.
Set `TS_HOST_LOG=info,ts_control::epd_admission=debug` to log a waiting
attempt and its promotion by request ID and PD room.
[Admission gate][admission-gate] · [Rank readiness protocol][readiness-protocol]

<a id="5-deadlines-retirement-and-verification"></a>
<a id="_5-deadlines-retirement-and-verification"></a>
## Deadlines, retirement, and verification

D's pre-admission deadline starts when D stages the request and uses
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT`. Earlier client cancellation
ends the attempt through the ordinary abort path. Repeated pending replies never extend
it. After P registers, early P's existing manifest timeout includes ready
discovery, D capacity waits, and manifest fanout. After D publishes its
destination, its existing KV-receive timeout applies. Record each interval
separately. Delaying D moves ready discovery and allocation onto the
multimodal time-to-first-token path.

Abort, pause, drain, and worker replacement must see pending requests even
though normal scheduler load excludes them. A known P rejection must end a
waiting D. A D ingress refusal produces a terminal response. If the caller does not
cancel the P half, the existing P deadline retires it.
A fresh attempt uses a new room. Discard duplicate or stale
replies and propagate failure if P disappears after ready. Before D publishes
any address it can retire locally. After even a partial manifest fanout,
hold destination pages until the existing PD retirement fence is satisfied.
P separately retires any advertised EPD addresses against the encoder write
generation. A timeout alone cannot establish safe reuse.
[Event-loop ownership and retirement](event-loop.md)

The following table lists exercises and observable acceptance conditions for
the admission design:

**Table 2. Admission exercises and acceptance conditions**

| Exercise | Acceptance condition |
| --- | --- |
| Delay the last encoder item while text requests keep arriving at P and D | Before P-ready the multimodal request occupies zero P/D inference slots or KV pages. Under strict isolation, neither worker adds a backlog-sized scan or partial-item forward operation to a text round. |
| Fix the sequence of text requests already routed to D and fill its EPD waiting table | Text can still enter and existing streams keep producing tokens. Waiting EPD requests contribute zero scheduler entries, peer polls, slots, pages, and forwards on D. Compare text TTFT, inter-token latency, and throughput with the text-only baseline. |
| With attention TP=8 on D, delay one P target for A and return duplicate or out-of-order ready replies for B and C | Only the D group's TP0 queries P. A stays pending. All eight D ranks record the same round and order for B and C, with one submission each per rank. Repeat with a delayed manifest target on a later P pipeline stage. |
| Let the last item land at 150 s with D already present and other time budgets available | Status reads create no unclaimed PD room. D promotes once after P-ready and early prefill starts after the complete manifest. |
| Fill D and repeatedly reuse a small P receive pool, including a request with more items than slots | Reserved plus live tensor bytes stay within each rank's limit. An over-limit attempt exposes no address, rolls back on every rank, and leaves text admissible. Record P round time, publish work, query rate, peak bytes, and time waiting for D. |
| Race a cancel or restart with partial item publication, a late rank reply, or partial manifest fanout | One terminal result per attempt, no reuse before the applicable write fence, and no promotion from another generation or DP group. |

[encode-scheduling]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/tokenspeed-engine/crates/ts-control/src/encode.rs
[encoder-cache]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/python/tokenspeed/runtime/epd/encode_host.py
[receive-pool]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/python/tokenspeed/runtime/epd/recv_pool.py
[embedding-publisher]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/python/tokenspeed/runtime/epd/prefill_receive.py
[event-loop-source]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/tokenspeed-engine/crates/ts-control/src/event_loop.rs
[server-args]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/python/tokenspeed/runtime/utils/server_args.py
[prefill-peer]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/tokenspeed-engine/crates/ts-pd/src/prefill.rs
[decode-peer]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/tokenspeed-engine/crates/ts-pd/src/decode.rs
[admission-gate]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/tokenspeed-engine/crates/ts-control/src/epd_admission.rs
[readiness-protocol]: https://github.com/lightseekorg/tokenspeed/blob/8934a94d59469a3127db9b9a95d502d42598ed00/tokenspeed-engine/crates/ts-pd/src/readiness.rs
