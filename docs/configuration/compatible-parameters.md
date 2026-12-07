# Compatible parameters

Use this reference to adapt familiar serving parameters to `tokenspeed serve`.
A matching parameter name does not guarantee identical accepted values or
behavior. For defaults, accepted values, constraints, and TokenSpeed-specific
options, see [Server parameters](./server.md).

## Directly aligned

The following table lists parameters that keep their familiar names and
operational meaning.

| Parameter | TokenSpeed behavior |
| --- | --- |
| positional `model` | Model path or Hugging Face repo ID. |
| `--model` | Equivalent to positional `model`. |
| `--tokenizer` | Tokenizer path. |
| `--tokenizer-mode` | Tokenizer implementation mode. |
| `--load-format` | Weight loading format. |
| `--trust-remote-code` | Allow custom model code from the model repository. |
| `--dtype` | Weight and activation dtype. |
| `--kv-cache-dtype` | KV cache storage dtype. |
| `--quantization` | Weight quantization method. |
| `--max-model-len` | Maximum sequence length. |
| `--device` | Device type: `cuda` (default) or `npu`. |
| `--served-model-name` | OpenAI-compatible served model name. |
| `--revision` | Model revision. |
| `--download-dir` | Model download directory. |
| `--hf-overrides` | JSON model configuration overrides. |
| `--host` | HTTP bind host. |
| `--port` | HTTP bind port. |
| `--api-key` | SMG gateway API key for authorization with upstream workers. |
| `--chat-template` | Chat template name or path. |
| `--gpu-memory-utilization` | GPU memory fraction used for weights and KV cache. |
| `--max-num-seqs` | Maximum concurrent sequences. |
| `--enable-prefix-caching` | Enable prefix cache reuse. |
| `--disable-prefix-caching` | Disable prefix cache reuse. |
| `--enforce-eager` | Disable device-graph execution (CUDA Graph on CUDA, ACL Graph on NPU). |
| `--max-cudagraph-capture-size` | Largest decode device-graph capture size. |
| `--data-parallel-size` | Data parallel size. |
| `--mm-encoder-tp-mode` | Select multimodal encoder weight tensor parallelism (`weights`) or item data parallelism (`data`). |
| `--enable-expert-parallel` | Enable expert parallelism. |
| `--speculative-config` | JSON speculative decoding configuration. |
| `--kv-events-config` | JSON KV cache event publisher configuration; the vLLM-style `enable_kv_cache_events` field is accepted and the publisher defaults to `zmq` when events are enabled. |
| `--tool-call-parser` | OpenAI-compatible tool-call parser. |
| `--reasoning-parser` | Reasoning-output parser. |

## Similar but not identical

The following table shows the mappings to check before you reuse a recipe
value. A matching name can still have TokenSpeed-specific behavior.

| Recipe parameter | TokenSpeed parameter | Difference |
| --- | --- | --- |
| `--max-num-batched-tokens` | `--chunked-prefill-size` | Use this parameter for the scheduler's per-iteration issue budget. |
| `--max-num-batched-tokens` | `--max-total-tokens` | Use this parameter to override the global token pool size. |
| `--tensor-parallel-size`, `--tp` | `--attn-tp-size` | The familiar alias maps to attention TP. TokenSpeed can split attention, dense, and MoE TP. |
| `--expert-parallel-size` | `--expert-parallel-size`, `--ep-size` | TokenSpeed supports the familiar name and its existing short form. |
| `--attention-backend` | `--attention-backend` | Name is aligned; available backend values are TokenSpeed-specific. |
| `--moe-backend` | `--moe-backend` | Name is aligned; available backend values are TokenSpeed-specific. |
| `--quantization-param-path` | `--quantization-param-path` | TokenSpeed reads this file only for an FP8 KV cache, and every factor must be `1.0`. Checkpoint KV-cache scales are handled separately: an FP8 cache can use non-unit per-tensor scales only when the attention backend reads them; other cache dtypes ignore them. |
| `--mamba-ssm-cache-dtype` | `--mamba-ssm-dtype` | Accepts `float32` (default) or `bfloat16`; there is no `auto` that follows the checkpoint. |

For scheduling and token-pool details, see
[Scheduler and memory](./server.md#scheduler-and-memory). For split tensor
parallelism, see [Parallelism](./server.md#parallelism). For precision
constraints, see [Precision and quantization](./server.md#precision-and-quantization).

## Recipe translation notes

When you adapt a serving recipe, apply the following checks:

- Replace the launcher with `tokenspeed serve`, and pass the model path
  positionally. [Launching a server](../guides/launching.md) provides a complete
  launch example.
- Keep `--trust-remote-code`, `--max-model-len`, `--kv-cache-dtype`,
  `--gpu-memory-utilization`, `--max-num-seqs`, `--tensor-parallel-size`,
  `--reasoning-parser`, and `--tool-call-parser` when the model needs them.
- Review the [`--max-num-batched-tokens` mappings](#similar-but-not-identical)
  in the preceding section before copying that parameter. For per-iteration
  scheduling, use `--chunked-prefill-size`.
- Check `--attention-backend` and `--moe-backend` values against
  [Backend selection](./server.md#backend-selection).
- Keep TokenSpeed-specific `--attn-tp-size`, `--moe-tp-size`,
  `--disaggregation-*`, and `--kvstore-*` only when the deployment needs those
  features. For their runtime behavior, see
  [TokenSpeed-specific runtime knobs](./server.md#tokenspeed-specific-runtime-knobs).
