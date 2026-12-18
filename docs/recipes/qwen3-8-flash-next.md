# Qwen3.8-Flash-Next

Qwen3.8-Flash-Next is a multimodal MoE model and an early preview of the
Qwen4 architecture, playing for Qwen4 the role Qwen3-Next played for Qwen3.5.
It pairs a 125B-parameter main model with 51B of N-gram embeddings (6B
activated per token), supports 262,144 tokens of context natively and 1M with
YaRN, and upgrades four axes of the hybrid design:

- GDN + QSA hybrid attention
- 4-branch Gated Residual
- N-gram (predictive latent) embeddings
- Muon optimization

In TokenSpeed, the model runs as a hybrid linear-attention (GDN) and
full-attention model with optional predictive latent embeddings (PLE), optional
QSA sparse attention, and a one-layer MTP draft. Dense and MoE checkpoints
share the same launch command.

## Prerequisites

Before you start, prepare the following resources:

- A TokenSpeed environment with the `ts` command available. For installation
  instructions, see [Getting started](../guides/getting-started.md).
- On NVIDIA GB200, B200, or Vera Rubin, four GPUs and access to the
  `Qwen/Qwen3.8-Flash-Next-FP8` checkpoint. On GB300 and B300, one GPU per
  replica and access to the `nvidia/Qwen3.8-Flash-Next-NVFP4` checkpoint.
- On AMD, one MI350X/MI355X (gfx950) GPU per replica and access to the
  `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` checkpoint.

## Launch the server

Select your hardware, a configuration, and the features you need.

<RecipeBuilder :models="['qwen3-8-flash-next']" />

## Start on NVIDIA

On GB200, B200, and Vera Rubin, the NVIDIA command starts the FP8 checkpoint
with tensor parallelism across four GPUs and three MTP speculative steps.

### Serve agentic traffic on GB300 and B300

On GB300 and B300, the **NVFP4** configuration serves one replica per GPU. It
follows the
[InferenceX Qwen3.8-Flash-Next B300 recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/qwen3.8next/tokenspeed/b300-fp4/agentx),
which InferenceX also runs on GB300, for multi-turn agentic traffic with long
cached prefixes. It is an
[NVIDIA agentic configuration](models.md#nvidia-agentic-configurations). The
command serves `nvidia/Qwen3.8-Flash-Next-NVFP4`, whose MTP draft takes its own
quantization from the checkpoint (`--speculative-draft-model-quantization
modelopt_mixed`), with a 262,144-token context, TRT-LLM attention and MoE
kernels for the target and the draft, an FP8 E4M3 KV cache, BF16 SSM state,
and three MTP steps. Select your **Agentic concurrency** in the builder to apply
the matching row of the following table:

| Concurrency | `--max-num-seqs` |
| ---: | ---: |
| 1-4 | 104 |
| 8 | 2 |
| 20 | 6 |
| 36 | 12 |
| 56 | 35 |
| 80 | 72 |
| 108 | 104 |

- The PLE table stays in pinned host memory
  (`--hf-overrides '{"ple_offload_embedding":true}'`), and each GPU keeps a
  236 GB Host KV cache with `write_back` and a 4 GB retraction snapshot pool.
  The Host KV cache works as described for AMD in
  [Start on AMD](#start-on-amd); size it for your host's memory per GPU.
- `TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_SPARSE_ATTENTION=cute_dsl_blackwell_qsa_sparse_attention`
  runs the FP8 QSA prefill calls outside the BF16 scratch
  (`--enable-qsa-prefill-bf16-scratch`) on the CuTe DSL kernel instead of
  FlashInfer FA2.

### Tune MoE routing on SM107

On Vera Rubin (SM107), turn on **Fused MoE routing kernel** in the builder. The
option sets `FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN=0` (FlashInfer 0.7.4) in
the server's environment. It changes which routing kernels FlashInfer
runs for this model's routes (512 experts, top-10, softmax). By default, from
32 to 256 tokens per MoE call, FlashInfer splits routing into a
block-per-token top-k kernel and a permutation kernel; with the variable set,
it runs one fused single-cluster kernel. With the variable set, from 257 to
1024 tokens it uses the warp-per-token top-k kernel instead of the
block-per-token one. Calls below 32 or above 1024 tokens are unchanged, and
the routed experts and weights are bit-identical either way. With MTP 3 steps,
the target's MoE calls route 4 tokens per request, so a batch of 8 requests
makes 32-token calls.

FlashInfer's default for this route comes from a routing-only sweep that
covered SM100 and SM103 as well, and FlashInfer labels the variable a
benchmarking override. The following timings were measured only on SM107, with
the NVFP4 checkpoint at TP1 (BF16 router logits), so they are not a measurement
of the FP8 command in this document. The token ranges, which depend only on the
expert count, top-k, and token count, are the same for the FP8 command.
FlashInfer reads the variable once per process for all of its custom
(non-grouped) routing, whose default was tuned across expert counts and top-k,
so set it only for this model.

The following table compares routing and decode-step timings with FlashInfer's
default routing and the override. In the routing column, the first value uses
the default and the second uses the override. Routing per MoE layer runs from
the end of the hyper-connection mix to the start of FC1:

| Decode batch | Routing per MoE layer | Decode step |
| --- | --- | --- |
| 1 | 4.4 -> 4.4 us | -0.6% (noise) |
| 8 | 13.3 -> 9.2 us | -3.5% (median of 3 runs) |
| 32 | 15.7 -> 12.0 us | -2.9% |
| 64 | 18.3 -> 15.3 us | -1.3% |
| 128 | 21.0 -> 20.7 us | -0.1% |

A 16k-token prefill chunk is unchanged.

### Tune the 288-row GDN verify projection on SM107

Single-GPU workers that capture a 72-request verify graph with four rows per
request can use the read-only BF16 projection profile shipped in the kernel package.
It applies to the merged projection with the matching Torch and cuBLASLt versions.

### GSM8K CI validation

The GSM8K CI task serves the NVFP4 checkpoint on two B200 GPUs with MTP3 and
BF16 recurrent state. It enables `--enable-deferred-gdn-state` and requires at
least 96% accuracy on the GSM8K test split. For the launch and evaluation
settings, see the
[GSM8K CI task configuration](https://github.com/lightseekorg/tokenspeed/blob/main/test/ci/eval/qwen3.8-flash-next-nvfp4-deferred-gdn-evalscope-gsm8k.yaml).

## Start on AMD

On AMD MI350X/MI355X (gfx950), serve the
[AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8),
which stores the MoE experts in MXFP4 and the attention projections and the
PLE table in FP8.

Serve one replica per GPU at TP1. The command is an
[MI355X agentic configuration](models.md#mi355x-agentic-configurations) from the
[InferenceX Qwen3.8-Flash-Next recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/qwen3.8next/tokenspeed/mi355x-fp4/agentx).
It serves the AttnFP8-PLEFP8 checkpoint with a 262,144-token context,
16384-token prefill chunks, an FP8 E4M3 KV cache, BF16 SSM state, and three
MTP steps. Select your **Agentic concurrency** in the builder to apply the
matching row of the following table:

| Concurrency | `--max-num-seqs` | Decode monokernel | PLE table | `--kvstore-size` |
| ---: | ---: | --- | --- | ---: |
| 1-8 | 1 | on | GPU | 200 |
| 4-8 | 2 | on | GPU | 200 |
| 20 | 6 | off | GPU | 200 |
| 36 | 12 | off | pinned host | 200 |
| 56 | 35 | off | pinned host | 200 |
| 80 | 72 | off | pinned host | 200 |
| 108 | 104 | off | pinned host | 300 |

- With a running cap of 1, every decode step serves one request on the decode
  monokernel at the single-request rate while the other sessions wait. With a
  cap of 2, queued sessions reach their first token sooner, at a lower
  per-user decode rate.
- From a concurrency of 36, `--hf-overrides '{"ple_offload_embedding":true}'`
  keeps the 51.2 GB FP8 PLE table in pinned host memory, so device memory
  holds more KV cache.
- The Host KV cache, not device kernels, decides throughput here: the next
  turn of a conversation reuses its earlier prompt after the Device cache has
  evicted it. `write_back` copies only evicted pages to Host, and
  `--checkpoint-retention-requests 0` evicts State checkpoints by
  their own last use. Size `--kvstore-size` so that it, the retraction
  snapshot pool (`--retraction-snapshot-host-gb`), and the offloaded PLE table
  fit in the host memory per GPU with headroom. A Host KV cache keeps that
  memory mapped for the GPU, and while the Linux kernel compacts memory and
  migrates those pages, the GPU stalls. On hosts with fragmented memory,
  disabling proactive compaction (`sysctl vm.compaction_proactiveness=0`)
  removes the background trigger.
- `TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB=2048` gives QSA prefill top-k a 2 GB
  score budget, which keeps it on the single-pass logits path.
- Prefill graphs cost device memory per capture bucket rather than per token,
  mostly HIP driver memory held by each instantiated graph. Setting
  `DEBUG_HIP_FORCE_GRAPH_QUEUES=0` in the server environment drops the graph
  queues' per-graph kernel-argument pools and returns that memory to the KV
  cache without a measured speed cost. It is a HIP runtime debug setting, so
  recheck it after a ROCm upgrade. `--disable-prefill-graph` frees more but
  costs prefill throughput; a shorter `--prefill-graph-capture-token-sizes`
  ladder sits between the two.

## Optional: Override model configuration

All keys are optional and can be combined in a single `--hf-overrides` JSON
object:

```bash
--hf-overrides \
  '{"ple_embed_dtype":"float8_e4m3fn","index_share_for_mtp_iteration":true}'
```

- `ple_embed_dtype: "float8_e4m3fn"`: store the PLE n-gram embedding table in
  FP8 to save memory. A BF16 checkpoint uses one BF16 scale for the whole
  table, including across ranks. For a split BF16 table, the prescan requires
  a standard safetensors checkpoint. Each rank scans its own rows for the
  absolute maximum. The ranks reduce these maxima and use the resulting scale
  to quantize each shard during normal weight loading. When omitted, the table
  keeps the checkpoint's format: checkpoints that ship it in FP8, such as
  `Qwen/Qwen3.8-Flash-Next-FP8` and `nvidia/Qwen3.8-Flash-Next-NVFP4`, keep it
  in FP8, and other checkpoints store it in the model's compute dtype.
- `ple_offload_embedding`: keep the PLE table in pinned host memory when `true`
  or GPU memory when `false`. When omitted, TokenSpeed enables offloading on
  NVIDIA CUDA and disables it on other platforms.
- `index_share_for_mtp_iteration: true`: reuse the QSA top-k selection across
  MTP steps. Checkpoints that already set
  `text_config.index_share_for_mtp_iteration=true` do not need this flag.

## Optional: Cache PLE table rows in HBM

Pass `--enable-ple-hot-cache` to cache recently read PLE table rows in HBM.
The cache defaults to off and applies only to offloaded BF16 or scalar-scaled
FP8 tables with 16 n-gram heads and head dimension 160 or 512 on supported
NVIDIA GPUs. `TOKENSPEED_PLE_HOST_CACHE_SLOTS` sets the capacity per shard when
the flag is enabled (default 524288 slots; must be a power of two greater than
one). At head dimension 160, the cache uses 84 MiB for FP8 or 164 MiB for BF16
per shard. At head dimension 512, it uses 260 MiB or 516 MiB, respectively.
Miss staging is temporary and adds to those amounts.

Enabling the flag requires a Qwen4-Exp target with PLE layers and offloading.
Unsupported model, cache geometry, dtype, or GPU configurations fail at startup.
CUDA library loading errors propagate directly. Online-quantized and checkpoint
FP8 tables both use the table-wide scale for hot-cache lookups. Small lookups
(fewer than 256 tokens) and CUDA graph capture/replay also use regular host
gather.

## FlatKV cache

Qwen4-Exp uses FlatKV by default, putting target and draft KV, GDN, PLE, and QSA
fields on one shared physical plane while preserving their logical groups.
Qwen3.8-Flash-Next has five groups, with all GDN layers in one group. Each group
packs pages according to its payload and alignment. Full-history K/V and
compressed QSA use translated atom-page IDs; state and recent windows retain
explicit strides. No KV gather is introduced.

This layout requires uniform K/V heads within each compute view. QSA supports
BF16, FP8 and NVFP4 KV formats. Under pipeline parallelism, each prefill stage
owns its local FlatKV plane. Set `TOKENSPEED_QWEN_FLAT_KV=0` before startup
to select the plane-based layout. L3 compatibility follows the selected layout.
