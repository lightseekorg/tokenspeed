# Server parameters

Use this index to find the server configuration reference for your task. Each
page lists the complete parameters, constraints, and operational details for
one topic. TokenSpeed uses familiar serving parameter names where the semantics
match and keeps TokenSpeed-specific knobs for runtime features with different
meaning. If you are adapting a launch command from another serving engine,
start with [Compatible parameters](compatible-parameters.md).

## Model and precision

- [Model loading](model-loading.md): model and tokenizer sources, remote code,
  checkpoint prefetch, and rank-sharded loading.
- [Precision and quantization](precision.md): weight, activation, and KV-cache
  precision, and model-specific quantization paths.
- [FP8 block storage with BF16 computation](w8a16-fp8-block.md): the
  `w8a16_fp8_block` quantization mode.
- [Numerics](numerics.md): numerical contracts, reproducibility, reduction
  order, and logprob computation.

## Execution and parallelism

- [Backend selection](backends.md): attention, MoE, communication, and sampling
  kernels.
- [Parallelism parameters](parallelism.md): attention, dense-layer, MoE, pipeline, and
  data parallelism, distributed launch geometry, and expert placement.
- [PD transport](pd-transport.md): prefill/decode transport, decode receive
  capacity, and admission.
- [Speculative decoding](speculative-decoding.md): draft models, draft trees,
  and rejection sampling.

## Memory and KV cache

- [Scheduler and memory](scheduler-memory.md): scheduler limits, Host memory
  allocation, and prefill graph capacity.
- [Runtime knobs](runtime.md): the TokenSpeed-specific parameters and the
  retraction snapshot pool.
- [KV cache tiers](cache-tiers.md): prefix reuse across Host L2, Mooncake Store
  L3, a shared L2 pool, peer replicas, and local Disk.
- [Sparse KV offloading](kv-offloading.md): sparse KV offload, its
  memory-pressure behavior, and the client retry contract.

## API and operations

- [API surface](api.md): HTTP binding, model naming, streaming, and logprob
  responses.
- [Reasoning and tool calling](reasoning-tools.md): reasoning and tool-call
  parsers and the thinking budget.
- [Weight updates](weight-updates.md): weight versions, checkpoint and
  distributed weight updates, and GPU memory release.
- [Observability](observability.md): [serving health](observability.md#serving-health),
  logs, metrics, traces, and KV cache events.
- [Plugin server arguments](plugins.md): typed configuration for installed
  plugins.
