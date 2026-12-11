# PD transport

Use this reference to configure prefill/decode (P/D) transport, decode receive
capacity, admission, and failed-receive retirement.

## Mooncake transport

Mooncake key-value (KV) transfer selects `ascend_direct` on Ascend NPU and
`rdma` on GPU platforms. Install a Mooncake build that supports the selected
transport and provides the TokenSpeed C entry points in
`libtokenspeed_transfer_engine.so`, including `ts_mooncake_write_pages` for
page transfers. Both Prefill and Decode engines select their transport from the
detected platform. Startup settings pass this protocol to the Rust transfer
peer, which keeps it when recreating a session after a memory resume. Every PD
timeout rejects a negative, malformed (non-integer, non-finite, or empty), or
out-of-range value at startup rather than clamping it to zero or falling back
to the default. The heartbeat settings are the exception: the interval is
parsed as a float (so 2.5 is kept) and raised to at least 2 seconds, and the
max-failure count is raised to at least 1.

Importing `tokenspeed` defaults `MC_MAX_MR_SIZE` to `4294967296` bytes (4 GiB).
Normal server and shared-L2 provider entry points import it before Mooncake initializes.
This splits large CPU and GPU memory registrations without reducing cache
capacity. It avoids silent RDMA address wrapping on kernels affected by the
[RDMA/umem block-offset overflow](https://github.com/torvalds/linux/commit/15fe76e23615f502d051ef0768f86babaf08746c).
An explicit `MC_MAX_MR_SIZE` is preserved; set it before startup if overriding
the default on a system with the kernel fix. The setting applies to Mooncake,
not other RDMA libraries or separately launched Mooncake services.

Upgrade Prefill and Decode nodes together: cache registrations carry a separate
cache identity in a ninth frame, and requests name that identity. Older peers
without this field are incompatible. Each Decode cache resume gets a new
identity even if its transport IP and port are reused. The sender refreshes
cached remote memory keys on address reuse without changing the public address
used by EPD.

## Stalled transfers and pinned pages

A Prefill rank sends a chunk's KV through synchronous native calls on a
transfer worker (one per destination, or per layerwise interval), sharded by
destination. Those calls have no timeout of their own, so a transport that
never returns from one would silently lose that worker, the request's
retirement and every cancellation acknowledgment the rank owes for it, while
the destinations that worker shards with queue behind it.
`TOKENSPEED_DISAGGREGATION_WRITE_TIMEOUT` (seconds, default 300) bounds one
write task, once its worker holds the cache sender, through creating or
registering the engine, the copy calls and releasing the engine; each copy
call that returns restarts the budget, and waiting for another writer to
replace the shared sender is not part of the task. Past it the rank logs
`ts_prefill_write_stalled` and exports how many
writes are stalled in `tokenspeed:kv_transfer_stalled_writes`. This code
cannot bound the task itself; a Mooncake build may impose its own transfer
timeout, and a failure below it stays invisible here. Zero disables the bound;
a negative value is rejected at startup. A Prefill rank whose cancellation
acknowledgment is still withheld also names the side that blocks it at `warn`
(`ts_prefill_cancellation_withheld`, once per room per reason per stall
interval), so both peers' logs line up on the room. A cancellation naming no
cache this rank knows about (registered, pending or rejected) cannot be
acknowledged at all: it logs `ts_prefill_cancellation_unroutable` at `error`,
throttled once per stall interval (unknown rooms share one throttle slot so
the map stays bounded), and the room's pages stay pinned.
A write that failed before submitting anything (creating or registering its
engine, or validating its arguments before the batch's first native call) does
not withhold the room's cancellation: this failure leaves nothing for a fence
to retire, though the room's other queued writes still do.

A Decode rank releases a failed receive's destination pages only when every
Prefill target acknowledged the cancellation, or when a revocation with a real
write fence retired them; deregistration fences remote writes on `rdma` only,
and a revocation that failed, could not start, or hung leaves the same state
there. A failed deregistration unfences only the rooms whose manifests named
the engine it left registered; rooms registered under a later engine can still
be retired by a later revocation. On `ascend_direct` a room whose cancellation
is never acknowledged can therefore never be reused, and the rank keeps
refusing cache release, weight replacement and sleep. `TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT` (seconds; unset is
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` plus 600, so 900 at the default
waiting timeout) bounds how long such a room may wait for the first
acknowledgment from each of its targets: a room whose targets are still
acknowledging keeps resetting its clock (a target's first acknowledgment
restarts it; retransmissions add nothing), while traffic on other rooms does
not. Past the bound the rank exports
`tokenspeed:kv_transfer_pinned_rooms` (0 while the bound is off); it logs
`ts_decode_pinned_pages` with the rooms only when no fence can retire them, so
a revocation still running inside its own budget delays that log by its
remaining budget — unless an earlier attempt failed to install a fence and no
later one has replaced the transport, in which case the rooms are logged until
one does. A revocation whose native calls never return is bounded by
the same value even when no room is left: it logs
`ts_decode_revocation_hung` and exports
`tokenspeed:kv_transfer_hung_revocations`. Zero disables both bounds and
leaves such pages pinned for the process lifetime, unless the separate opt-in
`TOKENSPEED_UNSAFE_RETIREMENT_TIMEOUT_SECS` makes the Prefill rank acknowledge
the room (it is not a write fence, and never applies to a write that unwound);
negative values are rejected at startup, and on `rdma` a nonzero bound must exceed
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` (rejected at startup otherwise).
The protocol and the per-room clock are described in
`docs/design/event-loop.md` ("PD receive revocation" and "PD unreclaimable
pages").

Neither bound stops the rank: tokenspeed reports the condition and keeps
serving. Withdrawing or restarting the instance is the supervisor's decision,
weighing the gauges above together: on `rdma` the pinned gauge can be nonzero
while a revocation that may still retire the rooms is running, so restarting
on the first nonzero sample can end a rank that is about to finish its fence.
Enable the Prometheus reporter
(`--enable-metrics --metrics-reporters prometheus`) wherever a supervisor acts
on them, because with metrics disabled the only evidence left is the
throttled events. A restart ends **every rank of the launcher's rank
tree**, not only the affected one, and is a writer fence only as far as the
driver drops outstanding remote writes when the process exits, which the
transport contracts do not promise. Until a supervisor acts, a pinned room
keeps the rank from releasing its cache, so sleep and weight replacement stay
refused.

## Decode receive capacity

On a decode node, `--disaggregation-decode-extra-slots` adds shared resident
request slots per attention DP rank. If omitted, it defaults to `max-num-seqs`
divided by the attention DP size (integer division). Prefill, fused, and
encode nodes default to zero and reject positive values. Explicit values
are preserved; zero disables the extra capacity.

If the rank-local execution limit is `B = max-num-seqs // attention DP size`
and the extra count is `E`, the resident pool has `C = B + E` real request rows.
By default, `E=B` and `C=2B`. For example, `max-num-seqs=48` with two attention
DP ranks gives `B=24`, `E=24`, and `C=48` on each rank. Setting `E=16` instead
gives `C=40`. TP replicas use the same rank-local limits.

The `E=B` default enables the extra capacity even when the flag is omitted.
It targets workloads where a performant execution batch leaves KV headroom,
such as long-input, short-output agent traffic: receiving and ready requests
can overlap that batch. It does not guarantee a full batch when prefill
supplies too little ready work.

### Capacity and memory effects

A decode engine registers `max-num-seqs + E × attention DP size` as its
request window with the SMG gateway, so P/D admission keeps up to `C`
requests on each rank.

Extra slots increase residency, not KV memory. Receiving, ready, and decoding
requests share the same LCM KV pool; `E` has no separate KV partition. The
execution batch, CUDA graph ladder, and single-forward scratch remain sized
by `B`. Request-indexed persistent state grows with `C`, which can leave less
GPU memory for the KV arena. The capacity model also charges `C` residents'
working sets, including state slots, tails, and protected windows. Depending
on the model and cache layout, this can reduce the reported token capacity
for the same arena. Receiving all `C` requests at their maximum context length
is not guaranteed.

### Ready-wait metrics

A ready request that waits for an execution permit is a time-to-first-token
cost, not a decode cost. The decode role's first-token boundary is its first
local decode output, so the wait measured by
`tokenspeed:decode_ready_wait_seconds` and the `RequestStats` field
`decode_wait_ms` falls inside `ttft_ms` and outside the window used by
`decode_tps` and TPOT. Compare TPOT across different `E` values together with
those waits and the `tokenspeed:num_decode_ready_waiting_reqs` gauge.

### Capacity-model example

For a concrete capacity-model example, fix `B=32` and 4,096 usable LCM blocks
on a D rank. Use one full-history group with 64-token pages and one State
group, both with one child block per LCM block; prefix caching and
speculation are disabled, decode width and overlap depth are both 1, and
the context limit is 65,536. The model charges `ceil(T/64)+C` history pages
and `2C` State blocks for a concurrent token budget `T`. The following table
compares explicit `E=0` with the default `E=B` under these conditions:

| Capacity-model metric | Explicit `E=0` | Default `E=B` |
| --- | ---: | ---: |
| Resident requests `C` | 32 | 64 |
| Physical request rows, including null and padding | 34 | 66 |
| Usable LCM blocks | 4,096 | 4,096 |
| Maximum concurrent token budget `T` | 256,000 | 249,856 |

The token budget decreases by 6,144 (2.4%) in this example, with the same
arena and execution limit. These are sizing-model results, not GPU benchmark
measurements; they exclude the additional persistent tensors' memory cost.
Other cache layouts have different costs.

### Snapshot behavior

Use an explicit extra count when measuring the feature. Set `E=0` at startup
to retain `C=B`; shrinking a live request pool is not supported. A request
keeps its original slot when reception completes and waits for an execution
permit before its first decode. The default snapshot request limit also
grows to `C`; an explicit positive limit is preserved. For more information
about its Host-memory cost and independent image-storage limits, see
[Retraction snapshot pool](runtime.md#retraction-snapshot-pool).

### Version compatibility

This capacity API requires matching TokenSpeed runtime and native components,
even when `E=0`. Do not mix runtime or scheduler builds from before this API
change with builds that include it. For source deployments, rebuild and install
`tokenspeed-engine` and any standalone `tokenspeed-scheduler` from the same
revision as the Python runtime. The serving host uses the scheduler embedded
in `tokenspeed-engine`; upgrading the standalone scheduler wheel alone does
not update that embedded copy.

<a id="pd-admission"></a>
## P/D admission

`--disaggregation-decode-allocation-policy` sets what a request's Decode
allocation gates on a prefill server; the other roles refuse the flag. The
following policies are available:

- `early` (default): Admits the prefill once every Decode rank of the request
  has allocated its destination, so the KV can stream layer by layer during
  the forward. **Deprecated:** `early` will be removed once `deferred`
  supports the layouts that still need it.
- `deferred` (experimental): Defers the Decode allocation until the prefill
  server holds every page of the prompt. The prefill server computes the
  prompt without waiting for the allocation and holds only its KV transfer.
  A computed prompt keeps its pages until the destination is allocated.

The `deferred` policy requires all of the following conditions:

- Attention TP is `1`.
- You set `--kv-parallel-size 1`.
- You set `--pipeline-parallel-size 1`.
- You omit `--enable-external-encoder`.
- You explicitly set `--disaggregation-layerwise-interval 0`.
- The model has no multimodal input, or you set `--language-model-only`.

Startup rejects any other configuration.

### Deferred allocation behavior

Under `deferred`, computed prompts waiting for their destination hold
prefill pages. New prompts are admitted meanwhile as under `early`, so on a
tight prefill pool smaller prompts that keep fitting can delay a larger one.

The two servers keep one order under `deferred`: a request takes every page
it needs on the prefill server before its Decode server allocates its
destination, so neither holds pages the other waits for. The Decode server
announces each request independently of prefill admission. The prefill server
can compute before that announcement and tells the Decode server when the
request's last chunk is admitted; only then may the Decode server allocate.
An announcement arriving later receives this notice immediately. The Decode
server's scheduler sees every request whose notice arrived and chooses among
them as it chooses among the requests of `early` prefill servers. Every Decode
server of a prefill server that runs `deferred` must understand the
announcement: an older one sends its manifest unannounced and fails each
request at once.

On the Decode server, an admission that reaches the remote prefill before its
route has attached has nowhere to send its manifest. That room fails instead
of recording an admission no Prefill rank can serve: the request ends with
`PdFailed` (the scheduler does not retry it), and the Decode log carries
`event=ts_decode_admission_without_route`.

### Admission timeouts

`TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT` (120 s by default) bounds what a
request waits for from its Decode server on the prefill server. Under
`deferred`, the clock starts when the request holds all its prompt pages,
whether or not Decode has announced it. The request fails if the destination
is not allocated within that timeout. On the Decode server
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` bounds the wait for the prefill
server's notice, which covers the prefill server's queue and computation, and
then again the wait for the allocation. A negative value is rejected at
startup; zero expires every wait at once.

### Deferred allocation limits

The `deferred` policy has the following known limits:

- **Prefill pool pressure:** With a tight prefill pool, `deferred` is slower
  than `early` even when every Decode server is healthy because prompts wait
  for destinations with their pages.
- **Independent prefill computation:** The prefill server computes requests
  without waiting for Decode, whether or not that server announces or
  allocates.
- **Unavailable Decode allocation:** A Decode server that does not allocate
  keeps its computed prompts' pages on the prefill server until each fails,
  one timeout after it held its pages. Prompts for other Decode servers wait
  for those pages meanwhile.
- **Timeout coverage:** Before a request holds all prompt pages, only its
  Decode server's waiting timeout bounds the wait. If that server is gone,
  the prefill-side timeout starts once the request holds its pages.
- **Prefix-cache publication:** A computed prompt waiting for its destination
  publishes its last chunk to the prefix cache only with its transfer. A
  prompt with the same prefix admitted meanwhile computes that chunk again.
- **Full Decode server:** Later smaller requests can be allocated ahead of a
  larger one, whose prompt keeps its pages on the prefill server until it is
  allocated or one of the two timeouts fails it.
- **Prefill failure after notice:** If a prefill server stops after its
  notice, the Decode server fails the request at its waiting timeout. Pages
  it had already allocated go back only when the prefill ranks acknowledge
  the cancellation, which a dead prefill process never does, as under `early`.

## Failed decode receive retirement

After a receive fails or is cancelled, its destination KV pages stay pinned
until every writer acknowledges cancellation or the transport establishes a
remote-write fence. A request error alone does not permit reuse. RDMA can
revoke a registration; TCP cannot currently provide that guarantee when a
Prefill process dies before acknowledging.

You can set `--disaggregation-retirement-timeout SECONDS` on Decode servers
to fail the engine if a cancelled receive remains unfenced for that long. The
deadline starts at cancellation or failure, not at request arrival. The
timeout never releases unfenced pages, and every member of the attention
replica agrees to fail. The existing launcher cleans up the engine's ranks;
an external supervisor must restart that complete engine. Other requests on
that engine can fail as well, so configure routing, retry behavior, and
restart budgets together. If you rely on RDMA revocation first, allow more
time than `TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` plus transport cleanup.

Omitting this option preserves the existing wait-for-fence behavior. It does
not change fused or Prefill serving, normal request timeouts, or successful
cancellation. A `ts_decode_retirement_timeout` error identifies this recovery
cause; it is not a successful cancellation acknowledgement.
