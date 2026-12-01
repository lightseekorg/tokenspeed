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
Control envelope version 3 requires this identity on Description and Claim, and each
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
