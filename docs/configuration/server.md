# Server parameters

Use this categorized index to find the server configuration reference for your
task. Each topic has a focused page with the complete parameters, constraints,
and operational details. The original section anchors remain available here.
TokenSpeed uses familiar serving parameter names where the semantics match and
keeps TokenSpeed-specific knobs for runtime features with different meaning.

For a compact compatibility table, see
[Compatible parameters](./compatible-parameters.md).

## Model loading

- [Model loading](model-loading.md)
- <a id="checkpoint-prefetch-and-tp-shards"></a>[Checkpoint prefetch and TP shards](model-loading.md#checkpoint-prefetch-and-tp-shards)

## Plugin server arguments

- [Plugin server arguments](plugins.md)

## Sparse KV offloading

- [Sparse KV offloading](kv-offloading.md)

## Precision and quantization

- [Precision and quantization](precision.md)
- <a id="qwen-fp8-attention-projections"></a>[Qwen FP8 attention projections](precision.md#qwen-fp8-attention-projections)
- <a id="projection-fusion"></a>[Projection fusion](precision.md#projection-fusion)

## Numerics

- [Numerics](numerics.md)

## API surface

- [API surface](api.md)
- <a id="weight-versions"></a>[Weight versions](weight-updates.md#weight-versions)
- <a id="npu-top-p-sampling"></a>[NPU top-p sampling](api.md#npu-top-p-sampling)
- <a id="logprobs"></a>[Logprobs](api.md#logprobs)
- <a id="rl-weight-updates"></a>[RL weight updates](weight-updates.md#rl-weight-updates)
- <a id="releasing-gpu-memory---enable-memory-saver"></a><a id="releasing-gpu-memory-enable-memory-saver"></a>[Release GPU memory](weight-updates.md#releasing-gpu-memory---enable-memory-saver)
- <a id="weight-updates-under-attention-dp"></a>[Weight updates under attention DP](weight-updates.md#weight-updates-under-attention-dp)
- <a id="mooncake-weight-updates"></a>[Mooncake weight updates](weight-updates.md#mooncake-weight-updates)

## Scheduler and memory

- [Scheduler and memory](scheduler-memory.md)

## Parallelism

- [Parallelism](parallelism.md)
- <a id="expert-placement"></a>[Expert placement](parallelism.md#expert-placement)

## Backend selection

- [Backend selection](backends.md)

## Reasoning and tool calling

- [Reasoning and tool calling](reasoning-tools.md)
- <a id="thinking-budget"></a>[Thinking budget](reasoning-tools.md#thinking-budget)

## Speculative decoding

- [Speculative decoding](speculative-decoding.md)
- <a id="draft-graph-overlap"></a>[Draft graph overlap](speculative-decoding.md#draft-graph-overlap)
- <a id="synthetic-acceptance-length"></a>[Synthetic acceptance length](speculative-decoding.md#synthetic-acceptance-length)
- <a id="eagle-4"></a>[EAGLE-4](speculative-decoding.md#eagle-4)
- <a id="draft-prob-rejection-sampling"></a>[Draft-prob rejection sampling](speculative-decoding.md#draft-prob-rejection-sampling)
- <a id="dflash-with-a-base-draft"></a>[DFLASH with a base draft](speculative-decoding.md#dflash-with-a-base-draft)
- <a id="dflash-with-a-dflash2-draft"></a>[DFLASH with a DFlash2 draft](speculative-decoding.md#dflash-with-a-dflash2-draft)

## PD transport

- [PD transport](pd-transport.md)
- <a id="decode-receive-capacity"></a>[Decode receive capacity](pd-transport.md#decode-receive-capacity)
- <a id="pd-admission"></a><a id="p-d-admission"></a>[P/D admission](pd-transport.md#pd-admission)
- <a id="failed-decode-receive-retirement"></a>[Failed decode receive retirement](pd-transport.md#failed-decode-receive-retirement)

## Observability

- [Observability](observability.md)
- <a id="serving-health"></a>[Serving health](observability.md#serving-health)
- <a id="prometheus-metrics"></a>[Prometheus metrics](observability.md#prometheus-metrics)
- <a id="request-metrics"></a>[Request metrics](observability.md#request-metrics)
- <a id="otlp-tracing"></a>[OTLP tracing](observability.md#otlp-tracing)
- <a id="request-lifecycle-logs"></a>[Request lifecycle logs](observability.md#request-lifecycle-logs)
- <a id="pd-phase-metrics"></a>[PD phase metrics](observability.md#pd-phase-metrics)
- <a id="per-request-stats"></a>[Per-request stats](observability.md#per-request-stats)
- <a id="kv-cache-events"></a>[KV cache events](observability.md#kv-cache-events)
- <a id="pd-kv-transfer-metrics"></a>[PD KV transfer metrics](observability.md#pd-kv-transfer-metrics)

## TokenSpeed-specific runtime knobs

- [Runtime knobs](runtime.md)
- <a id="retraction-snapshot-pool"></a>[Retraction snapshot pool](runtime.md#retraction-snapshot-pool)
- <a id="host-l2-and-mooncake-store-l3"></a>[Host L2 and Mooncake Store L3](cache-tiers.md#host-l2-and-mooncake-store-l3)
- <a id="shared-l2-pool"></a>[Shared L2 pool](cache-tiers.md#shared-l2-pool)
- <a id="peer-prefix-sharing"></a>[Peer prefix sharing](cache-tiers.md#peer-prefix-sharing)
- <a id="local-disk-tier"></a>[Local Disk tier](cache-tiers.md#local-disk-tier)
- <a id="block-verification-experimental"></a>[Block verification (experimental)](speculative-decoding.md#block-verification-experimental)
