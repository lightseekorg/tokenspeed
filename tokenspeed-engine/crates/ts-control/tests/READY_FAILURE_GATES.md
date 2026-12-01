# Decode Ready failure admission validation

The production_gate and production_evidence regressions in
support/ready_serving.rs and ../../ts-pd/tests/ready.rs cover native writer
reservation before exclusive claims and admission while native retirement is
unconfirmed.

Run from tokenspeed-engine:

```sh
cargo test --locked -p tokenspeed-pd --test ready production_ -- --nocapture --test-threads=1
cargo test --locked -p tokenspeed-control --test serving production_gate_ -- --nocapture --test-threads=1
```

The PD tests execute real DecodePeer instances, authenticated descriptors,
bootstrap sockets and native transfer calls against the owned CPU library.
The writer-capacity test submits 17 transfers with enough byte budget for all
17. Sources share an immutable prompt snapshot; every target has separate
pages. It holds native writes, observes the actual task limit, releases only
its own barrier, retries the refused transfer and compares every destination
against the prompt bytes. All threads and sockets belong to the fixture.

The unknown-retirement tests first observe a native write error with no
retirement fence and verify that cache release remains blocked. They then
require new Bootstrap registration and import reservation to fail closed
until a matching retirement receipt. The EventLoop case also checks that
confirmed retirement reopens admission. The stronger production admission gate is intentional:
pinning the failed request alone does not satisfy it. Both tests retain their
failing expectations if the current implementation continues accepting work.

The control tests execute real EventLoop and native Scheduler instances.
Only GPU/network operations use the existing fixture. Writer exhaustion is
injected at the native writer-reservation boundary with the error independently
observed in the native PD test; it is not a native RDMA saturation test.
The protocol must not confirm an exclusive claim without writer capacity,
and restored capacity must leave the original request retryable. A separate
test injects an unknown-retirement receipt, observes the failure stage and
then checks whether a fresh Bootstrap causes another landing.

These tests establish CPU protocol behavior. They do not establish NIC DMA
fencing, GPU zero occupancy, CUDA graph correctness or cross-host recovery.
The control crate needs Linux because its io-uring dependency does not build
on macOS. Native PD tests need permission to bind fixture localhost sockets.

The explicit pool setting max_write_tasks replaces the fixed native limit.
Unsubmitted reservations drop on failed rank agreement; submitted guards stay
with the write job, including an unfenced result. A capacity refusal leaves the
source unclaimed and the target reservation pending under its existing retry
and cancellation protocol. This avoids claiming the source before capacity is
available and avoids a stale retry after an unsafe non-submission receipt.

A pending service Drain permits profiler STOP so an existing recording can be
exported even when DMA retirement prevents a drain acknowledgement. START,
unknown profiler operations and serving-state changes remain refused. The
production_gate_pending_dma_drain_allows_profile_stop_only regression executes
that sequence on real event loops after an unknown-retirement receipt, then
checks that new Bootstrap, memory release and aborting pause remain rejected
and the failed transfer's ownership remains retained. Profiler controls preserve
the client's existing broadcast order across DP ranks; cleanup does not reopen
admission or acknowledge the pending drain.

The three production_gate_unknown_dma_without_service_drain regressions cover
the earlier control boundary too. After a real Ready failure receipt they cancel
unrelated fixture residents, query GetAdmission on each native scheduler, and
keep exactly the quarantined source/import slot and its non-reclaimable blocks.
Separate cases issue aborting pause, direct KV/weights release, or the scheduler
stop signal, without issuing a service Drain command. All three attempt cache
flush and verify refusal, no successful pause/release/exit, and unchanged exact
allocator ownership plus Ready retirement/writer counts. GPU and network remain
the existing owned fixtures; these are native state-machine tests, not hardware
DMA fencing tests.
