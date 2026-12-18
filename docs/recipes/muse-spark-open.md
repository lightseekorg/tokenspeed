<a id="muse-spark-open"></a>
# Muse Spark Open

Serve [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
with MXFP4 on four or eight AMD MI355X GPUs or NVFP4 on four NVIDIA B300 GPUs, and
tune the serving configuration for your workload.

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
  - Four or eight MI355X GPUs (gfx950), the
    [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4),
    and the [DFlash2 draft checkpoint](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2).
  - Four B300 GPUs and the
    `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` checkpoint.

## Launch the server

Select your hardware. On MI355X, also select the GPU count and the concurrency
of your agentic workload. The builder prints the launch command and the request that verifies the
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
with the `muse_spark` Symphony format selected by `ts serve`.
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

## Serve on MI355X GPUs with MXFP4

The AMD Quark MXFP4 checkpoint quantizes the routed-expert weights and
activations of all but the first and last layers to MXFP4 and keeps everything
else in BF16. On eight GPUs with MoE TP8 and EP1, TokenSpeed shards every
expert over its intermediate dimension, so each GPU holds all 256 experts and
no tokens are dispatched between GPUs. On four GPUs, attention runs TP4 with
EP4, which places 64 experts on each GPU. Both configurations follow the
[InferenceX Muse Spark Open MI355X recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/musespark/tokenspeed/mi355x-fp4)
and add the DFlash2 draft, served in BF16 as it ships, and an FP8 KV cache.
The draft proposes seven tokens per step, and
`--enable-speculative-sampling` verifies them by rejection sampling, so sampled
requests keep the target model's output distribution.

### MXFP4 context, draft, and memory behavior

`--max-model-len 1048576` keeps the checkpoint's native context, which agentic
workloads with long cached prefixes need; prefix caching is on by default.

`--enable-startup-requests` has the engine serve a few requests of its own
before it reports ready, so the kernels the first live batches select are
compiled at startup.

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

For multi-turn agentic traffic, choose the layout, `--max-num-seqs`, and the
prefill scheduling flags by concurrency, as listed in the following table. The
**Agentic concurrency** option in the builder applies these rows:

| Layout | Concurrency | `--max-num-seqs` | `--prefill-decode-interval` | `--max-consecutive-prefill-rounds` | `--prefill-interval-min-decoding` | `--stream-interval` | Decode monokernel | Host KV tier |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| TP8 / EP1 | 1 | 1 | 0 | default | default | default | on | off |
| TP8 / EP1 | 2, 4, 8, 16 | 2 | 384 | default | default | default | on | off |
| TP8 / EP1 | 6 | 1 | 384 | default | default | 50 | on | off |
| TP8 / EP1 | 10 | 2 | 384 | default | default | 40 | on | off |
| TP8 / EP1 | 28 | 8 | 256 | 1 | 5 | 20 | on | off |
| TP4 / EP4 | 28 | 13 | 96 | 1 | 7 | 20 | off | 360 GB per GPU |
| TP4 / EP4 | 36 | 20 | 80 | 1 | 6 | 20 | off | 360 GB per GPU |
| TP4 / EP4 | 40 | 80 | 48 | 1 | 2 | 20 | off | 360 GB per GPU |

On eight GPUs, `--decode-monokernel` runs each decoder layer's decode step, and
the DFlash2 draft's, as one persistent kernel launch. The monokernel serves up
to two requests per launch; steps with more running requests keep the regular
path. From a concurrency of 2 to 16, the running cap is 2, so every decode step
takes the monokernel and the other sessions queue, which lowers TPOT at the
cost of time to first token. A cap of 1 at a concurrency of 6 gives the lowest
time per token. A concurrency of 28 runs up to eight requests and takes the
monokernel only while one or two are running.

The four-GPU commands use the regular decode path. They admit the shortest
uncached prompt first (`--enable-short-prefill-first`), prefill in 24K chunks,
and keep a host KV tier (`--kvstore-size 360`, in GB per GPU). In owned-row
prefill, each GPU's attention heads go to the rows' owners by all-to-all
(`--owned-attention-output all-to-all`) instead of a reduce-scatter. With
`--dense-fp8-small-m qkv`, the QKV projection runs as an FP8 GEMM in decode
steps of 33 to 128 rows.

With an interval of N, the scheduler runs up to N decode rounds after each
prefill chunk. When a prompt has waited a full interval, prefill rounds may run
back to back; `--max-consecutive-prefill-rounds` bounds how many before the
decodes get the interval again. With `--prefill-interval-min-decoding` M, a
prompt waits for the interval only while at least M requests are ready to
decode; below that, it prefills at once. If time to first token matters more,
raise `--max-num-seqs` and lower the interval. With `--stream-interval` N, the
server streams tokens to the client N at a time.

The prefill interval flags need a `tokenspeed-scheduler` release that includes
them. With an older scheduler, leave `--prefill-decode-interval` at 0 and omit
the other two flags.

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
