# Ready preparation retirement

A Description allows its target to reserve native request resources before the
source receives an exclusive Claim. The source records a preparation lease
before publishing the Description. This dependency survives removal of its
local request record. A complete source retirement certificate waits for every
described target, including a winning executor that continues after source-local
handoff. Normal source completion revokes only non-winners; cancellation or
failure may also revoke the winner through ordinary native cancellation.

The lease binds the request generation, source incarnation and admission,
Ready generation, target incarnation, query epoch and original deadline.
Envelope version 2 requires this identity on Description and Claim, and each
node advertises its actual replica rank roster. Every returned proof must match
the exact lease, peer and roster. A positive exclusive grant upgrades only the
winning target's frontend retirement enrollment. A successful Copied receipt
establishes the same grant fact; an unsuccessful receipt does not. Every Ready
notice preserves the original frontend retirement nonce independently of this
publisher eligibility.

Before any reservation attempt, every rank agrees a no-allocation rejection.
Once any rank attempts reservation, the exact target admission is enrolled
before its capacity guard can drop. Only the ordinary all-rank native observer
may then produce its NativeRetired proof, including partial-rank reservation
failure. Neither Copied(false), the handoff Released message, enqueue success,
a request deadline nor an expired query proves native resource retirement.

Exact active operations are checked before live-query and closed-epoch gates.
A duplicate Description cannot allocate another admission or downgrade an
allocated target into NoAllocation. Monotonic closed-query watermarks reject
new late Descriptions without removing an existing operation. After a completed
proof has been received and confirmed, its target may discard that proof.
For an unknown closed lease, all ranks may instead certify Quiescent: no current
owner exists and the closed epoch prevents future allocation. This does not
claim that the lease never allocated historically. It cannot replace an active
admission or a retained NativeRetired proof.

The source closes leases and queues revocation before waiting for its own final
certificate. The native observer must not be required to publish that
certificate first. Target proof metadata does not block its physical resource
fence. The existing replicated Ready round sends and retries revocations and
completed proofs until the source confirms receipt. local_send_ok remains a
local socket result, not delivery acknowledgment. Active ownership is never
cleared by age; unresolved peers retain the dependency and fail retirement or
drain explicitly instead of certifying zero resources.

## Query progress and round timing

A query's 300 ms reply window schedules a retry after bounded backoff. Each
replica processes its already-collected control inbox before that decision.
A slow control round must not invalidate a reply that arrived while the thread
was busy. Selecting an Available offer starts a separate wait for its
Description.

The round clock is collected before replica synchronization and control sends,
so it cannot timestamp a later Probe or Describe. The first subsequent shared
round clock arms that send's 300 ms window. This can defer the start of an
unanswered query's timer by one control round, and avoids another collective
just to timestamp a send. Receiving a matching Available clears the old window;
its Description wait is armed from the next post-send clock too.

Scheduling a retry retains the current epoch, peer and offer until the next
Probe is actually sent. An idle target can poll faster than a healthy source's
control rounds: discarding that binding at 300 ms would reject valid replies
during the backoff, even though no replacement query exists yet. A scheduled
retry does not repeatedly increase backoff on every empty round. When capacity
and peer availability permit the next Probe, it replaces the binding and
advances the epoch. A bounded scan containing only self or unavailable peers
advances its cursor without replacing the binding or epoch; the next round
continues scanning. A genuinely unanswered query therefore still retries;
replies of a superseded epoch cannot reopen it. This retained query metadata
does not allocate or certify retirement of native resources.

Only the live epoch and selected peer/offer may start an import. Pause, idle,
drain, the original request deadline, capacity checks and closed-epoch fences
still apply before allocation. Query progress never proves resource retirement
or extends the request's execution or retirement deadline.

## Closed frontend admission sessions

A positive Busy reply describes only one native submission attempt. It cannot
certify that a later retry, whose result the frontend did not receive, acquired
no resources. The frontend therefore keeps an independent, bounded observation
of the complete admission session when a request ends before admission.

The separate admission-session seal protocol binds the original RID, request
generation, role-bound retirement nonce, and immutable execution deadline. The
native input relay orders it after prior submissions on the selected DP route.
Every physical replica member closes future bootstrap and import admissions for
that session and agrees its history and actual resource census before the leader
publishes NotSubmitted. A delayed peer Description cannot reopen the session.
Unknown transfer ownership, inconsistent rank reports, missing identity, exhausted
metadata bounds, or missing history are explicit failures, never evidence of
absence. The seal remains available while service admission is paused or draining.

A session that installed any native admission returns an actual admission history
witness instead. That witness is not a resource retirement certificate. A rejected
grammar preparation may retry under another native admission before the session
is sealed; the ordinary retirement tracker still owns every physical attempt.
The session remembers that allocation occurred and can never return NotSubmitted.
Already admitted requests retain the original v1 native retirement contract.

Session identity metadata has independent explicit Ready limits:
max_admission_sessions bounds retained identities and max_admission_session_bytes
bounds their RID and nonce payload. Neither has a default. The existing
max_pending_requests and max_pending_bytes continue to bound concurrent control
work. History occupancy grows with requests per second multiplied by the original
maximum lifetime plus two seconds, so configure its count and payload budgets
for that load and burst allowance. Exhaustion rejects new sessions explicitly;
valid closed records cannot be evicted to accept new work. Records
expire after the original execution deadline and a fixed two-second resource
observation tail. A nondecreasing replica clock floor prevents late inputs from
reopening expired sessions after a clock rollback. This tail does not extend the
request's execution deadline or renew native work.

The frontend validates the exact native incarnation and full physical rank roster.
It accepts the distinct unsubmitted proof only for a cancelled or failed, unclaimed
decode request, together with the independent real P retirement certificate and
each role's completed TCP response stream. Its own monotonic two-second retirement
budget remains authoritative. Neither publication enqueue success nor output
completion supplies a resource ACK. Ready service capability version 2 negotiates
this additional evidence branch; the original v1 admitted receipt is unchanged.


## Ordinary P refusals

The same CPU SessionBook belongs to the event loop, independently of the D Ready
coordinator. Ordinary P Add carries a separate RequestAdmissionSession with the
original RID, generation, :prefill nonce and deadline. It never acquires a D Ready
generation. A negotiated request_admission_session_add_v1 capability requires the
exact Add layout and request_admission_seal_v1 support. Unsupported peers reject
scoped Add explicitly; unscoped ordinary PD retains its existing contract.

P enables this component with --request-admission-session-config. Its version 1
JSON requires max_admission_sessions, max_admission_session_bytes and
request_timeout_ms; all are positive and have no defaults. D reuses the exact
bounds from its Ready config; supplying a disagreeing second config is an error.
Every physical replica rank agrees these bounds before registering. CPU history
owns no cache, slot, tensor or transfer allocation and cannot itself delay drain.
An observed backward clock fails explicitly while retaining the previous floor.

Only a positively matched native pre-admission refusal in a scoped P publication
job can request the independent P closure proof. The same route seals late Add
before checking the original all-rank resource census. Installed admission
history requires ordinary NativeRetired, including any earlier retired owner;
unknown sends or DMA never yield absence evidence. A retained RID also rejects
unscoped resubmission that strips its identity. A new generation must supply its
own complete valid identity and cannot overwrite the sealed old generation.

The P proof is a distinct version 3 receipt; D NotSubmitted stays version 2 and
admitted NativeRetired stays version 1. A new FE negotiates the separate
P capability before dispatch and records each role independently. Each required
role supplies exactly one actual retired receipt or its permitted absence proof,
with its original native incarnation, engine and complete rank roster. Conflicts,
role crossing and incompatible versions fail. Identical repeated proofs preserve
the first observation time. Proof bytes alone do not complete a role: its original
TCP writer, Sentinel and EOF must also complete. The same FE first-terminal
monotonic two-second budget remains unchanged. Legacy FE/P lack this P proof
branch and cannot silently advertise it.


## Synchronous profiler exclusion

A peer-consumption Decode engine, or any Prefill/local Decode engine configured
with native admission sessions, refuses profiling initialization before any
profiler state changes. Torch STOP, trace export and host-span merge run on the
forward thread, where they can delay the device fences needed by native
retirement. Their duration has no bound compatible with the existing two-second
resource acknowledgement. This restriction covers immediate, scheduled and
by-stage profiling, including MEM snapshot export, through the same initialization
entry. The memory release/resume API remains separate from profiling. It does not change
the retirement deadline or make waiting for ACK a user-side workaround. An
asynchronous profiling lifecycle needs its own implementation and validation
before this combination can be enabled.


## Cache groups before the first decode

Ready transfers use ordinary PD manifest semantics: retained history (including
sliding windows and sinks) and a state group's live endpoint snapshot. The
manifest's exact logical slot count is checked without enumerating a prompt-sized
range, then the ordinary planner validates bounds and builds copies. This keeps
small malformed manifests from causing large temporary allocations. Source and
target still require matching group semantics, field shapes and TP shards.
Cyclic KVP ownership remains excluded until its owner filtering is implemented
in the Ready path. A replayable sliding group transfers its complete retained
endpoint window using ordinary PD's manifest rules. Ready requires prefix length
zero and no cached input state, so this transfer never needs prefix-hit replay;
it copies the endpoint already produced by Prefill. The replayable policy and
all byte geometry must still match between peers.

State groups arrive in the target's live slot, as for ordinary remote prefill;
the backend's first decode reads that slot when its input checkpoint is null.
Backend-private slot state is separate: its retraction exporter alone does not
prove that the required endpoint state was transferred or rebuilt. A backend
with such state must satisfy the remote-prefill preparation/hydration contract
before Ready can enable it. Native transfer retirement and the target device
fence still precede execution, and source resources remain protected until all
preparation responsibilities have closed.


Ready continuation carries the normalized request and complete prompt token ids;
the importer checks their exact equality before native admission. The ordinary
remote-prefill history owner then seeds a new admission's first local decode,
including when a previously used slot or public RID is reused. Token-derived
history is rebuilt through that path, rather than being copied from an old
slot or a retraction exporter. Ready registration checks that declared history
use agrees with actual RuntimeStates storage, and includes history use/lookback
in peer compatibility. HF load-location and library-version metadata are omitted
from the configuration facts; immutable checkpoint identity, semantic model
configuration, cache/precision/kernel choices and rank geometry are retained.

### Backend endpoint hydration

A private slot exporter is not implicitly transferred by Ready. An attention
node can declare that its bound PD endpoint cache reconstructs its own private
rows; every child node is checked separately. Ordinary PD preparation clears
stale hydration markers before destinations are published, and its completion
callback arms hydration only after the complete transfer fence. Ready uses the
same completion callback before first decode.

Inkling ShortConv meets this contract with bound latest-snapshot checkpoint
groups and single-token decoding. Its first decode hydrates the endpoint window
once; slot reuse clears an old pending marker. An unbound backend, speculative
rewind ring, or backend without an endpoint hydration contract remains rejected.
The retraction image is a separate contract and is not copied by this path.

### Decode implementation compatibility

Backend class names alone do not identify a numerical implementation: a paged
MHA leaf can select fa3 or fa4. Each configurable leaf reports the decode
choices it actually dispatches, resolving registry overrides with the normal
precedence. MHA and MLA choices join the existing Ready compatibility facts.
Defaults and aliases that resolve to the same choice remain compatible; an
override is distinct from a normally filtered solution. This is a CPU query
and adds no per-request state or GPU allocation.


Decode numerical compatibility describes the operations each bound owner actually
uses. The model collector visits real modules, including independent sparse
indexers; a fused main attention prologue does not hide an indexer's rotation.
Prologue facts resolve the registry against the bound cache format, dtype, head
steps and legal decode sizes, without constructing GPU request tensors or launching
kernels. Composite sub-operations count only when that solution is reachable.
Native latent storage does not use FP8 latent quantization, and the ShortConv
ring kernels have no registry selector. A prepared DeepSeek fused query
projection selects its model-owned attention entry; ordinary cache backends do
not invent that preparation. No new persistent device storage is introduced.

Rotary metadata uses an empty CPU position vector: long-context readers may
compute a position offset even at startup. No GPU operation or persistent
storage is needed to resolve their static prologue traits.
