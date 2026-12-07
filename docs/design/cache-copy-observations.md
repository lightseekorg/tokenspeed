# Cache-copy completion observations

Cache diagnostics preserve the existing ownership of cache operations. Scheduler
metadata describes an admission and a scheduled operation. The Python executor
adds local physical-copy counts to the operation's existing completion
acknowledgment (ACK). It does not infer completion from prefix-hit counters or
timestamps.

## Operation identity

The scheduler adapter freezes request and admission identity, operation
generation, and slot and frontier metadata into immutable transfer objects
before submission. Setting `record_observations=True` opts in to observations
and requires those native fields. Specifically, an observed restore gets its
identity from the captured native admission, not from a later lookup of a
reusable request ID. Disabling observations leaves the ordinary adapter
unchanged.

## Observation capture

Setting `TOKENSPEED_CACHE_EVENT_LOG=1` at startup explicitly enables diagnostics
with a capacity of 4096 records. If the variable is absent or `0`, diagnostics
are disabled. The builder captures this setting once in plain `DeviceSpecs` and
passes the same choice to the executor and plan adapter. The
`HostCacheExecutor` class also accepts an explicitly configured observation
capacity.

For each observed prefix load or restore, the executor counts rows after the
existing ownership translation and sums the field payload bytes for those rows.
Counts are local to the physical owner. A replica that owns no prefix rows
acknowledges the operation as before and reports zero copied rows and bytes.
The executor records the slot-state image span separately from copied bytes: an
exporter with an unprepared image may import its marker without copying its
state rows.

For activation steps and record fields, see
[Cache ownership and physical-copy observations](cache-observations.md).

## Completion and resource release

The immutable observations travel on the same `_Ack` object as the operation. A
prefix load's final copy event and a restore's event after both Host tiers and
slot-state imports are the only completion witnesses.
`CompletionQueue.pop_ready()` releases the ACK and its observations together.
The implementation adds no extra device synchronization, stream, allocation,
request-ID map, or completion callback. Copy and import failures do not queue a
successful observation. Shutdown drops pending payloads and undrained
observations. A physical copy can finish after its request is cancelled, but
its ACK must still release held resources. That physical completion does not
claim that the admission resumed successfully.

## Observation polling and loss reporting

After the normal ACK poll, `HostDataPlane.poll_cache_observations()` delegates
through `DeviceHandle` and drains already-completed CPU dictionaries and a
dropped-record count. It issues no device queries, submits no work, and performs
no serialization, logging, or admission lookup. The completed queue is bounded;
overflow and overlong request identities report loss without dropping scheduler
ACKs. The implementation never truncates request identities into ambiguous join
keys. The host must propagate loss rather than certify incomplete evidence.

## Control-plane correlation

Python reads no instance label. The host supplies and validates the explicit
public instance option. The control-plane owner adds engine, role,
scheduler-replica, and physical-rank context, owns bounded nonblocking export,
and distinguishes a local copy from replica-wide ACK agreement. Scheduled and
completed records join by operation kind, wrap generation, and operation ID
within that context, then match the frozen request and admission identity.
Admission cancellation and actual client-visible progress remain native owner
facts. A restore's accepted-token frontier is not client-delivery proof, and a
slot allocation is not itself proof of a GPU write.

For more information about these ownership boundaries, see
[the event-loop boundary](event-loop.md) and
[the scheduler's restore ownership](scheduler.md#4-suspend-and-resume).

<a id="bounding-debug-injection"></a>
## Debug injection bounds

The optional `--debug-force-retraction-max-per-request N` flag limits
successfully imaged **forced** retractions per admission. If you omit the flag
(`None`), the legacy unlimited behavior remains. When supplied, the value must
be an integer in `[1, INT32_MAX]` and requires a nonzero forcing interval and a
retracting role with a snapshot pool. Explicit `0` is invalid and is never
treated as omission. Both positive decode and negative mid-prefill intervals use
the same bound.

Waits and refused or failed image attempts do not consume the bound. Reusing an
external request ID creates a new admission with a fresh counter. Ordinary
capacity-triggered recovery neither consumes nor consults the forced budget, so
you must still check a final scored tail after the last actual restore. Stopping
debug injection does not itself prove completed copies or output progress.
Python passes the exact optional value to the native scheduler. The native
request owns the counter and scheduling policy.
