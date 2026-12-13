<a id="muse-spark-open"></a>
# Muse Spark Open

Serve [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
with MXFP4 on eight AMD MI355X GPUs or four AMD MI350X GPUs, or NVFP4 on four
NVIDIA B300 GPUs, and tune the serving configuration for your workload.

## Prerequisites

Before you start, complete the following prerequisites:

- Complete the [Getting started](../guides/getting-started.md) setup so that the
  `ts` command is available. Install `curl` for the verification steps.
- A checkpoint that exposes the model type `muse_spark` and the architecture
  `MuseSparkForConditionalGeneration`. The runtime reads the sliding-attention
  and no-RoPE schedule from this configuration.
- To use the automatic Muse parser and grammar-backend defaults, a
  `tokenspeed-smg` build with smg's Muse Spark support (smg main from
  2026-10-16 on). Explicit parser and grammar-backend flags override these
  defaults.
- One of the following hardware and checkpoint combinations:
  - Eight MI355X GPUs (gfx950), the
    [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4),
    and the [DFlash2 draft checkpoint](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2).
  - Four MI350X GPUs (gfx950) with the same MXFP4 and DFlash2 checkpoints, for
    the EP4 launch.
  - Four B300 GPUs and the
    `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` checkpoint.

## Launch the server

Select your hardware. On MI355X, also select a configuration, 8 GPUs or 4 GPUs.
The 8-GPU configuration also has an option for the concurrency of your agentic
workload. The builder prints the launch command and the request that verifies the
server. Hardware without a command for this model is unavailable.

<RecipeBuilder :models="['muse-spark-open']" />

If you use local checkpoints, replace the `--model` and
`--speculative-draft-model-path` values with your local paths. A successful
readiness request returns an HTTP success status, and `curl` exits with status
`0`. If you changed the host or port, replace `127.0.0.1:8000` with your
gateway address.

## Model defaults and input handling

### Numerics and checkpoint processing

Muse Spark Open runs on the shared model path: vendor-neutral Triton kernels
with capability-gated NVIDIA fast paths that keep the same numerics. The
residual stream, the layer boundaries, and the final norm run in FP32; the
attention and MoE branch outputs and the final-norm output are BF16.

The gateway loads the checkpoint's `chat_template.jinja`; pass
`--chat-template` only to override it.

### Parsing and sampling defaults

`ts serve` selects the `muse` reasoning and tool parsers: the `self` channel
becomes `reasoning_content`, `user` and `commentary` stay visible, `<|eom|>`
closes a channel, and `<|eot|>` closes the turn. The bundled gateway reads them
with its Symphony parser, which `ts serve` selects with `--parser symphony`.
Forced tool calls and JSON answers run through the engine's xgrammar backend,
which `ts serve` turns on for this model (`--grammar-backend xgrammar`).

Sample with the checkpoint's `generation_config.json` defaults
(`temperature=1.0`, `top_p=1.0`, `top_k=64`); greedy decoding is loop-prone
for this checkpoint. The checkpoint's `chat_template.jinja` renders
`reasoning_effort` (`minimal`, `low`, `medium`, `high`, `xhigh`) as a
reasoning-strength line and defaults to `medium`. The OpenAI
`reasoning_effort` field and `chat_template_kwargs.reasoning_effort` both
reach the template. `chat_template_kwargs.force_nonempty_content=true`
promotes an unterminated `self` channel to visible content.

### Multimodal inputs

Images and video use the chat template's `<image>` and `<video>` anchors and
the checkpoint's vision tower. Audio uses the `<audio>` anchor: one `<|audio|>`
token per 1,920 samples of mono 24 kHz, encoded by the checkpoint's audio
tower. SMG performs the preprocessing and anchor expansion.

## Serve on eight MI355X GPUs with MXFP4

The AMD Quark MXFP4 checkpoint quantizes the routed-expert weights and
activations of all but the first and last layers to MXFP4 and keeps everything
else in BF16. With MoE TP8 and EP1, TokenSpeed shards every expert over its
intermediate dimension, so each GPU holds all 256 experts and no tokens are
dispatched between GPUs. This configuration adds the DFlash2 draft and an FP8
KV cache. The draft proposes seven tokens per step, and
`--enable-speculative-sampling` verifies them by rejection sampling, so sampled
requests keep the target model's output distribution.

### MXFP4 context, draft, and memory behavior

`--max-model-len 1048576` keeps the checkpoint's native context, which agentic
workloads with long cached prefixes need; prefix caching is on by default.

`--speculative-draft-model-quantization fp8_weight_only` streams the draft's
MLP, `o_proj`, and LM-head weights in FP8 with one scale per output row, which
shortens each draft step at unchanged acceptance.

With MXFP4 experts at MoE TP8 and EP1, startup also builds a column-split copy
of the expert down-projection weights for prefill. The copy holds one more set
of those weights on each GPU, which leaves less memory for the KV cache. While
the copy exists, TokenSpeed refuses live weight updates.

### HIP runtime and graph capture settings

The two HIP runtime settings are needed for speed; TokenSpeed does not set them
itself. `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` matters most for the two-stream
speculative decode graph. The extra capture sizes (3, 5, 6, 12) cut padding at
the small batch sizes that speculative decoding runs at.

### Tune concurrency and prefill scheduling

For multi-turn agentic traffic, choose `--max-num-seqs` and
`--prefill-decode-interval` by concurrency, as listed in the following table.
The **Agentic concurrency** option in the builder applies these rows, and the
default command uses the row for a concurrency of 2:

| Concurrency | `--max-num-seqs` | `--prefill-decode-interval` |
| ----------- | ---------------- | --------------------------- |
| 1           | 1                | 0                           |
| 2           | 2                | 192                         |
| 4           | 2                | 96                          |
| 8           | 2                | 256                         |
| 16          | 3                | 384                         |

A `--max-num-seqs` below the concurrency queues the extra requests. With an
interval of N, the scheduler runs N decode rounds after each prefill chunk
before the next one. Both keep decode batches small and uninterrupted, which
lowers TPOT, but queued and deferred prompts wait longer for their first token.
At a concurrency of 8, time-to-first-token is noticeably higher. If
time-to-first-token matters more, raise `--max-num-seqs` and lower the
interval.

`--prefill-decode-interval` needs a `tokenspeed-scheduler` release that
includes the prefill/decode interval. With an older scheduler, leave it at 0.

## Serve on four MI350X GPUs with MXFP4 and EP4

This launch serves the same AMD Quark MXFP4 checkpoint on four GPUs. Attention
runs with TP4, and `--moe-tp-size 1 --ep-size 4` places 64 of the 256 routed
experts on each GPU with every expert's intermediate dimension kept whole,
instead of sharding every expert over its intermediate dimension as the
eight-GPU launch does. It keeps the DFlash2 draft, the rejection-sampling
verification, and the FP8 KV cache of the eight-GPU launch.

### Why EP4 on four GPUs

Muse Spark normalizes each routed expert's output before it sums the eight
routes of a token. With MoE TP4 and EP1, each GPU holds only a slice of every
route's intermediate dimension, so the launch must reduce all eight partial
routes of every token across the GPUs before it can normalize them. With
`--moe-tp-size 1 --ep-size 4`, each GPU computes complete outputs for the
routes of its own experts, normalizes and sums them locally, and reduces only
the one summed vector per token across the four GPUs. Every GPU still handles
every token; the saving is in the reduction, not in token dispatch.

On four MI350X GPUs, an ABBA comparison against `--moe-tp-size 4 --ep-size 1`
showed a shorter time to first token for prompts of about 1,000 to 8,000 tokens
and a higher per-request decode rate at concurrency 16 and above. Concurrency 1
was about 2% slower per request. Check both on your own workload.

### EP4 prefill graph and context length

Unlike the eight-GPU launch, this one does not pass `--disable-prefill-graph`,
so the prefill graph captures padded prefill buckets. On four MI350X GPUs with
GSM8K requests, leaving it on raised the mean per-request decode rate at
concurrency 16 to 128 and left concurrency 1 unchanged. Check the effect on
your own workload before relying on it.

`--max-model-len 32768` is the length the launch was validated at. The
checkpoint's native 1,048,576-token context was not validated on four GPUs.

`--max-num-seqs 256` suits throughput testing at many concurrent requests. The
agentic concurrency settings above were chosen for the eight-GPU launch and
were not validated for this layout.

## Serve on four B300 GPUs with NVFP4

The NVFP4 checkpoint quantizes the experts of all but the first and last layers
and keeps everything else in BF16. On a four-GPU B300 node, the decode path
pairs TRT-LLM attention with the TRT-LLM FP4 MoE kernels.

### NVFP4 execution behavior

Overlap scheduling and the prefill graph stay on: the graph serves text and
multimodal prefills up to its largest bucket, where it cuts short-prompt
time-to-first-token by several times. Decode is weight-stream bound, so the
layer fuses its norms, residual gate, expert-input quantization, and the
sharded pre-expert and post-expert projection gathers into few launches, all
under programmatic dependent launch. At decode batch sizes, the top-k kernel
also writes the expert GEMMs' routing metadata, so the experts launch without a
routing kernel of their own.

Expert inputs are scaled by the checkpoint's calibrated static input scales,
folded into the MoE kernel's dequantization scalars.

### Optional: Reduce KV cache memory with FP8

Turn on **FP8 KV cache** in the builder to add `--kv-cache-dtype fp8_e4m3` to
the GB300 launch command, which halves the KV cache on the same decode path. The RoPE kernel writes K/V in FP8 directly.
