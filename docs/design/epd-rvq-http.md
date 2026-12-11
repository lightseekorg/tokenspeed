# Native EPD RVQ over HTTP

RVQ-based VLMs can enable `TOKENSPEED_EPD_RVQ_TRANSPORT=http` on the native Encoder
and Prefill ranks in an isolated routing group. An unset setting preserves
the previous Mooncake path. Both native hosts and their Python packages
must support the same RVQ HTTP wire version. Keep old and new Encoder/Prefill
ranks in separate routing groups when switching transports.
The original Python bootstrap settings remain valid with a new native host
in the Mooncake mode, including during a rollback.
Decode and the P→D KV handoff keep their existing transport.

The Encoder still prepares, batches, caches and quantizes the inputs as
before. The Prefill scheduler still waits for every image and every
attention-TP rank, including empty shards, before admitting the request.
The same per-image room and row ranges identify results across Encoders.
Prefill reconstructs row-sharded items with the existing intra-TP collectives
and invokes the language-side Bridge.

The HTTP data plane sends a bounded binary body per nonempty rank shard over
a re-used connection. The Prefill rank accepts a body only for a published
lease of that room and incarnation with exactly the expected byte count.
The body has no remote memory address. A timed-out or cancelled receive
revokes the lease before returning its local credit. A body in flight when
the lease is revoked can therefore never overwrite a later slot occupant.
The existing control messages carry success, failure and cancellation.
Clients address only the advertised rank IP and verify a successful HTTP reply.

HTTP mode supports native int32 RVQ without deepstack. Each rank's body and
each Encoder send slot are capped at 1 MiB. The configured slot counts
still bound the in-flight items; an item uses a slot until its copy completes.
Host staging uses pinned memory on accelerators. This replaces the EPD
receive-pool reservation in device memory. An A/B run that compares latency
should pin the same logical KV cache capacity in both modes.

During HTTP-mode Prefill startup, all ranks initialize their KV peers before
starting the EPD listeners. This allows the transfer library to finish
selecting and binding its ports before the listeners request their ports.

The sender's `PushFull` measurement covers the physical fanout after the
send worker dequeues a job. It remains distinct from image preparation,
Encoder queuing, device output copy, and Prefill scheduling. Setting
`TS_HOST_LOG=info,ts_pd::epd::sender=trace` on a candidate Encoder also logs
each completed fanout with room, shard count, payload size and elapsed
milliseconds.
