# EPD encode metrics

Encode/prefill/decode (EPD) encode mode runs a TokenSpeed encode loop instead
of the language-model scheduler. The loop owns admissions, cache decisions,
batching, ring-slot leases, and copy completion; the EPD sender owns physical
writes to prefill ranks. Those owners emit through the same `ts-metrics`
`Metric` exporter, bounded relay, and selected reporter as ordinary engine
metrics.

The attention tensor-parallel (TP) group's first rank reports logical requests,
image items, queues, cache decisions, batching, and copy-complete outcomes.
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

## Embedding cache

Scrape the encode worker's `/metrics` endpoint with `--enable-metrics`.
The first TP rank counts each dispatched item once in
`tokenspeed:encoder_cache_lookups_total`. Items dropped before dispatch
do not count. These counters share the base labels and count items.

| Counter | When it increases |
| --- | --- |
| `tokenspeed:encoder_cache_hits_total` | All ranks have a local hit or all restore the complete embedding from L3. |
| `tokenspeed:encoder_l2_hits_total` | All ranks hit locally and at least one needs a Host copy. A device hit takes precedence over its Host mirror. |
| `tokenspeed:encoder_l3_hits_total` | Every rank uses the shared restore, even if a rank also had a local copy. |
| `tokenspeed:encoder_l3_fallbacks_total` | An item eligible for shared storage goes to the vision tower after a failed or bypassed lookup. |

L2 and L3 hits are disjoint subsets of cache hits. Two items dispatched
together from the same GET count as two L3 hits. To measure the fraction of dispatched items
restored from L3, divide the rate of L3 hits by the rate of cache lookups.

The fallback counter's additional `reason` label distinguishes an incomplete or
unsuccessful existence check (`query_miss`), an unsuccessful read
(`get_failed`), a page or operation limit (`capacity`), queue pressure
(`pressure`), a lookup deadline (`wait_timeout`), a send-slot deadline
(`ready_timeout`), and a rank with unretired I/O (`quarantined`).
Sum across reasons for the total fallback rate.

`tokenspeed:encoder_l3_lookup_seconds` measures each started lookup through
the first agreed success or failure. It excludes the subsequent wait for a
send slot. A ready item can still expire or be dropped before dispatch.
Bypasses before lookup and cancellations before a decision have no sample.

For physical I/O, filter the `tokenspeed:l3_io_*` and
`tokenspeed:l3_backend_*` series by `engine_role="encode"` and `tp_rank`.
Each rank samples its executor once per second and at shutdown. TP0 issues
queries and writes. Every rank reads. Adapter bytes count successful page
payloads, including existing PUT objects. The `encoder_transfer_*` series
measure the separate transfer to prefill.

## Model observers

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
