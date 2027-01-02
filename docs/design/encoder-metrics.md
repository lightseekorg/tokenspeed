# EPD encode metrics

Encode/prefill/decode (EPD) encode mode runs a TokenSpeed encode loop instead
of the language-model scheduler. The loop owns admissions, cache decisions,
batching, ring-slot leases, and copy completion; the EPD sender owns physical
writes to prefill ranks. Those owners emit through the same `ts-metrics`
`Metric` exporter, bounded relay, and selected reporter as ordinary engine
metrics.

The attention tensor-parallel (TP) group's first rank reports logical requests,
image items, queues, cache decisions, batching, and copy-complete outcomes.
Each dispatched item counts as one cache lookup. A hit requires either a local
hit on every rank or a complete shared restore on every rank.
`tokenspeed:encoder_l3_hits_total` counts the latter subset at dispatch.
Every encode TP rank reports its physical writes with a `tp_rank` label. A write
timeout is counted as a transfer failure. Vision and ring-copy failures belong
to the logical failed-item counter and do not increment transfer failures.
The Python bootstrap exposes that group-local rank as the position of its
global rank in the ordered attention-TP group; the native host consumes the
same value when constructing transfer metrics.

`tokenspeed:encoder_image_count` counts image items in a decoded encode request. The token offset
ranges within one image are not separate images. Encode wire requests usually
carry one item; an original HTTP request with multiple images can create
multiple encode items.

`tokenspeed:encoder_overloaded_requests_total` counts media requests
refused by the encoder input limits. A frontend that reserves inputs
reports local refusals to its caller before the encoder sees them.
Requests refused by the encoder count towards
arrivals and image counts and skip cache lookup and encoding. `tokenspeed:encoder_pending_items`
and `tokenspeed:encoder_pending_bytes` report the first rank's charged
inputs, including running items and those awaiting forward-thread release.
The byte count includes serialized frames and shared tensor data. Other
TP ranks may still hold inputs that the first rank has released.

Queue snapshots refresh on state changes and at most once per second while
unchanged. Oldest age reads the head of the admission queue. Queue time
runs from insertion into that queue until batch submission. Python
admission runs asynchronously and can overlap this interval. Execution
timing runs from batch submission to device-copy completion and
includes time queued on the forward thread. Transfer timing covers the
successful room-write worker and excludes the wait for the full peer fanout.

Model plugins can provide `EncoderSpec.make_metrics_observer`. The optional
factory receives the standard metric labels, enabled flag, reporter selection,
and event sink, and returns a nonblocking `(phase, items)` callback. The forward
thread constructs it once when metrics are enabled on the first TP rank.
Callbacks receive `start`, `admit` (before the TP cache decision), and
`encoded`. A callback failure disables that observer without failing encoding.
Model counters, metadata formats, and metric definitions belong in the model
plugin. The core never interprets model-specific cache fields or private
metadata.

Core observations use the same `Metric` exporter and relay as language-model
serving. External metric names, aggregation, and delivery belong to reporters.
