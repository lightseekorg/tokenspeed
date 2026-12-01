# Ready peer endpoint retirement

A native replica must not close its control endpoint while another live peer can still probe it or send a preparation confirmation. Request output completion and an empty local scheduler do not establish this property.

The control envelope is version 3. The native shard descriptor retains its independent version. Mixed control versions cannot participate in Ready transfers. One bounded membership record per configured address stores the exact incarnation and replica rank roster. A configured address participates even before its first frame: an unknown peer cannot be omitted to make Drain succeed.

Native Drain stops new pulls and offers. Each known live peer participates in four positive control messages:

1. Draining stops new queries to that incarnation. Existing request, DMA and preparation owners keep their ordinary completion path.
2. Quiescent is sent only when that peer has no remaining request or preparation owners and no queued or in-flight control sends. New work is stopped; existing preparation proofs and cancellations can still finish. If such cleanup reopens a quiescent peer, NeedsCleanup requires a fresh Quiescent before Closing can succeed.
3. Closing follows the retiring replica's local resource fence and the peer's Quiescent. FIFO ordering places its last confirmations before this marker.
4. Closed is the peer's last response. Native Drain consumes this positive acknowledgement and waits for its own control sends to finish before allowing endpoint shutdown. Simultaneous drains consume both final acknowledgements when both Closing messages were already sent.

The actual queued message owns a RAII pending-control guard and completion ticket through socket I/O. Counters are shared across live connection generations for the same address, so replacing a connection cannot hide an older write. A dropped or failed send completes with an error. The leader broadcasts these actual results, and every replica rank enters the same resource-idle votes. An empty counter alone does not prove a successful send; a local successful write does not prove remote delivery. Missing positive acknowledgements keep Drain pending; a timer cannot replace them. Final acknowledgements also wait for a subsequent agreed round with no newly queued write. Duplicate Closing messages do not enqueue another terminal response after the peer can exit.

A fresh incarnation at a reused address answers a new challenge before it replaces the current member. Old request and preparation owners and connection writes must already be absent. A positive challenge response is retained while that fence is busy. This discovers a live process; it does not certify retirement of any previous request. A delayed old frame cannot reopen a retired member by itself. Unknown or failed owners are never erased by membership changes or expiry. An unreachable configured peer therefore prevents a positive Drain acknowledgement rather than fabricating one.

Membership and control metadata remain on the CPU. No GPU storage is allocated by this protocol. Per-request resource certificates remain the separate all-rank native retirement fence.
