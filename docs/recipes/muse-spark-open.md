# Muse Spark Open

This recipe serves
[Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
with MXFP4 on four or eight AMD MI355X GPUs, or with NVFP4 on four NVIDIA B300
GPUs.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- To use the automatic Muse parser and grammar-backend defaults, install a
  `tokenspeed-smg` build with SMG's Muse Spark support (SMG main from
  2026-10-16 on). Explicit parser and
  grammar-backend flags override these defaults.
- Use one of the following hardware and checkpoint configurations:
  - AMD: four or eight MI355X (gfx950) GPUs, the
    [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4),
    and the
    [DFlash2 draft checkpoint](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2).
  - NVIDIA: four B300 GPUs and the
    `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` checkpoint.

The checkpoint must declare the model type `muse_spark` and the architecture
`MuseSparkForConditionalGeneration`. The runtime reads the sliding-attention
and no-RoPE schedule from this configuration.

## Launch the server

Select your hardware. On MI355X, also select the GPU count and the concurrency
of your agentic workload.

<RecipeBuilder :models="['muse-spark-open']" />

## Send requests

- **Chat template**: The gateway loads the checkpoint's `chat_template.jinja`.
  Pass `--chat-template` only to override it.
- **Parsers**: `ts serve` selects the `muse` reasoning and tool-call parsers.
  The `self` channel becomes `reasoning_content`, `user` and `commentary` stay
  visible, `<|eom|>` closes a channel, and `<|eot|>` closes the turn. Forced
  tool calls and JSON answers run through the xgrammar backend, which
  `ts serve` turns on for this model (`--grammar-backend xgrammar`).
- **Sampling**: Sample with the checkpoint's `generation_config.json` defaults
  (`temperature=1.0`, `top_p=1.0`, `top_k=64`). Greedy decoding is loop-prone
  for this checkpoint.
- **Reasoning effort**: The chat template renders `reasoning_effort`
  (`minimal`, `low`, `medium`, `high`, or `xhigh`; default `medium`). Both the
  OpenAI `reasoning_effort` field and `chat_template_kwargs.reasoning_effort`
  reach the template. `chat_template_kwargs.force_nonempty_content=true`
  promotes an unterminated `self` channel to visible content.
- **Multimodal inputs**: Images and video use the chat template's `<image>`
  and `<video>` anchors. Audio uses the `<audio>` anchor, with one `<|audio|>`
  token per 1,920 samples of mono 24 kHz audio. SMG performs the preprocessing
  and anchor expansion.

## Serve on AMD GPUs

The AMD Quark checkpoint quantizes the routed-expert weights and activations
of all but the first and last layers to MXFP4 and keeps everything else in
BF16. On eight GPUs with MoE TP8 and EP1, each GPU holds all 256 experts,
sharded over their intermediate dimension, and no tokens are dispatched
between GPUs. On four GPUs, attention runs TP4 with EP4, which places 64
experts on each GPU.

The commands are [agentic configurations](models.md#agentic-configurations)
from the
[InferenceX Muse Spark Open recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/musespark/tokenspeed/mi355x-fp4).
They add the DFlash2 draft, served in BF16 as it ships, and an FP8 KV cache:

- The draft proposes seven tokens per step, and
  `--enable-speculative-sampling` verifies them by rejection sampling, so
  sampled requests keep the target model's output distribution.
- `--max-model-len 1048576` keeps the checkpoint's native context.
- `--enable-startup-requests` serves a few requests before the engine reports
  ready, so the kernels that the first live batches select are compiled at
  startup.
- With MoE TP8 and EP1, startup also builds a column-split copy of the expert
  down-projection weights for prefill. The copy takes memory from the KV
  cache, and while it exists, TokenSpeed refuses live weight updates.
- The two HIP runtime settings are needed for speed, and TokenSpeed doesn't
  set them itself. `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` matters most for the
  two-stream speculative decode graph. The extra capture sizes (3, 5, 6, and
  12) cut padding at the small batch sizes that speculative decoding runs at.

The **Agentic concurrency** option applies the rows of the following table:

| Layout | Concurrency | `--max-num-seqs` | `--prefill-decode-interval` | `--max-consecutive-prefill-rounds` | `--prefill-interval-min-decoding` | `--stream-interval` | Decode monokernel | Host KV cache |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| TP8 / EP1 | 1 | 1 | 0 | default | default | default | on | off |
| TP8 / EP1 | 2, 4, 8, 16 | 2 | 384 | default | default | default | on | off |
| TP8 / EP1 | 6 | 1 | 384 | default | default | 50 | on | off |
| TP8 / EP1 | 10 | 2 | 384 | default | default | 40 | on | off |
| TP8 / EP1 | 28 | 8 | 256 | 1 | 5 | 20 | on | off |
| TP4 / EP4 | 28 | 13 | 96 | 1 | 7 | 20 | off | 360 GB per GPU |
| TP4 / EP4 | 36 | 20 | 80 | 1 | 6 | 20 | off | 360 GB per GPU |
| TP4 / EP4 | 40 | 80 | 48 | 1 | 2 | 20 | off | 360 GB per GPU |

- On eight GPUs, the decode monokernel also runs the draft's decode step and
  serves up to two requests per launch. Steps with more running requests use
  the regular path. A running cap of 1 at a concurrency of 6 gives the lowest
  time per token.
- The four-GPU commands prefill in 24K chunks. In owned-row prefill, each
  GPU's attention heads go to the rows' owners by all-to-all
  (`--owned-attention-output all-to-all`) instead of a reduce-scatter. With
  `--dense-fp8-small-m qkv`, the QKV projection runs as an FP8 GEMM in decode
  steps of 33 to 128 rows.
- If time to first token matters more, raise `--max-num-seqs` and lower the
  interval.

## Serve on NVIDIA GPUs

The NVFP4 checkpoint quantizes the experts of all but the first and last
layers and keeps everything else in BF16. On four B300 GPUs, the command pairs
TRT-LLM attention with the TRT-LLM FP4 MoE kernels. Overlap scheduling and the
prefill graph stay on. The graph serves text and multimodal prefills up to
its largest bucket. Expert inputs use the checkpoint's calibrated static input
scales.

To halve the KV cache, turn on **FP8 KV cache**, which adds
`--kv-cache-dtype fp8_e4m3`.
