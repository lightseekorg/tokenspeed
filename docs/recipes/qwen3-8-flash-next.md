# Qwen3.8-Flash-Next

This recipe serves Qwen3.8-Flash-Next on NVIDIA or AMD GPUs. Qwen3.8-Flash-Next
is a multimodal MoE model and an early preview of the Qwen4 architecture. It
pairs a 125B-parameter main model with 51B of N-gram embeddings (6B activated
per token), and supports 262,144 tokens of context natively and 1M with YaRN.

In TokenSpeed, the model runs as a hybrid linear-attention (GDN) and
full-attention model with optional predictive latent embeddings (PLE),
optional QSA sparse attention, and a one-layer MTP draft. Dense and MoE
checkpoints share the same launch command.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use one of the following hardware and checkpoint configurations:
  - GB200, B200, or Vera Rubin: four GPUs and access to
    `Qwen/Qwen3.8-Flash-Next-FP8`.
  - GB300 or B300: one GPU per replica and access to
    `nvidia/Qwen3.8-Flash-Next-NVFP4`.
  - MI350X or MI355X (gfx950): one GPU per replica and access to
    `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`.

## Launch the server

Select your hardware, a configuration, and the features you need.

<RecipeBuilder :models="['qwen3-8-flash-next']" />

## Serve on NVIDIA GPUs

On GB200, B200, and Vera Rubin, the command starts the FP8 checkpoint with
tensor parallelism across four GPUs and three MTP speculative steps.

### Serve agentic traffic on GB300 and B300

On GB300 and B300, the **NVFP4** configuration serves one replica per GPU. It
is an [agentic configuration](models.md#agentic-configurations) from the
[InferenceX Qwen3.8-Flash-Next B300 recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/qwen3.8next/tokenspeed/b300-fp4/agentx),
which InferenceX also runs on GB300. The command serves a 262,144-token
context with TRT-LLM MoE kernels for the target and the draft and TRT-LLM
attention for the draft (the target's QSA layers always use the `qsa` backend),
an FP8 E4M3 KV cache, BF16 SSM state, and three MTP steps. The MTP draft takes
its own quantization from the checkpoint
(`--speculative-draft-model-quantization modelopt_mixed`).

The **Agentic concurrency** option applies the matching row of the following
table:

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
  236 GB host KV cache with `write_back` and a 4 GB retraction snapshot pool.
  Size the host KV cache for your host's memory per GPU, as
  [Serve on AMD GPUs](#serve-on-amd-gpus) describes.
- `TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_SPARSE_ATTENTION=cute_dsl_blackwell_qsa_sparse_attention`
  runs the FP8 QSA prefill calls outside the BF16 scratch
  (`--enable-qsa-prefill-bf16-scratch`) on the CuTe DSL kernel instead of
  FlashInfer FA2.

### Tune Vera Rubin options

On Vera Rubin (SM107), you can tune MoE routing and the GDN verify
projection:

- **Fused MoE routing kernel** sets
  `FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN=0` (FlashInfer 0.7.4). For this
  model's routes (512 experts, top-10, softmax), FlashInfer then runs one fused
  single-cluster kernel from 32 to 256 tokens per MoE call, and the
  warp-per-token top-k kernel from 257 to 1,024 tokens. The routed experts and
  weights are bit-identical either way. FlashInfer reads the variable once per
  process for all of its custom routing, so set it only for this model.
- Without a builder option, single-GPU workers that capture a 72-request verify graph with four rows per
  request can use the read-only BF16 projection profile for the 288-row GDN
  verify projection that ships in the kernel package. It applies with the
  matching Torch and cuBLASLt versions.

The following timings were measured on SM107 with the NVFP4 checkpoint at TP1
(BF16 router logits), not with the FP8 command. With MTP 3 steps, the target's
MoE calls route 4 tokens per request, so a batch of 8 requests makes 32-token
calls. Routing runs from the end of the hyper-connection mix to the start of
FC1:

| Decode batch | Routing per MoE layer (default → override) | Decode step |
| --- | --- | --- |
| 1 | 4.4 → 4.4 µs | -0.6% (noise) |
| 8 | 13.3 → 9.2 µs | -3.5% (median of 3 runs) |
| 32 | 15.7 → 12.0 µs | -2.9% |
| 64 | 18.3 → 15.3 µs | -1.3% |
| 128 | 21.0 → 20.7 µs | -0.1% |

A 16K-token prefill chunk is unchanged.

### Experiment with FP8 inputs for large prefills

Set `TOKENSPEED_QWEN4_EXP_FP8_PREFILL=1` (off by default) to use FP8 for
target GDN and QKV input projections on pure eager prefills above 8,192 rows.
Mixed batches, decode, verification, MTP and cache formats stay unchanged.
Per-channel weight and per-token activation scaling change numerics. Check
quality on your workload. With NVFP4 at TP1 the extra weights reduce available
cache space by about 1.8 GiB.

Requires FlashInfer FP8 linear on SM100, SM103 or SM107, merged bias-free
BF16 input projections and `--numerics auto`. Disable deterministic algorithms
and `--batch-invariant-collectives`. Shared caches are isolated from BF16
deployments. Restart the server to change weights.

## Serve on AMD GPUs

The
[AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8)
stores the MoE experts in MXFP4 and the attention projections and the PLE
table in FP8. The command serves one replica per GPU at TP1. It is an
[agentic configuration](models.md#agentic-configurations) from the
[InferenceX Qwen3.8-Flash-Next recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/qwen3.8next/tokenspeed/mi355x-fp4/agentx),
with a 262,144-token context, 16,384-token prefill chunks, an FP8 E4M3 KV
cache, BF16 SSM state, and three MTP steps.

The **Agentic concurrency** option applies the matching row of the following
table:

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
  monokernel while the other sessions wait. With a cap of 2, queued sessions
  reach their first token sooner, at a lower per-user decode rate.
- From a concurrency of 36,
  `--hf-overrides '{"ple_offload_embedding":true}'` keeps the 51.2 GB FP8 PLE
  table in pinned host memory, so device memory holds more KV cache.
- The host KV cache decides throughput: the next turn of a conversation
  reuses its earlier prompt after the GPU cache has evicted it. `write_back`
  copies only evicted pages to the host, and
  `--checkpoint-retention-requests 0` evicts state checkpoints by their own
  last use. Size `--kvstore-size` so that it, the retraction snapshot pool
  (`--retraction-snapshot-host-gb`), and the offloaded PLE table fit in the
  host memory per GPU with headroom. While the Linux kernel compacts memory
  and migrates the host KV cache's pages, the GPU stalls. On hosts with
  fragmented memory, disable proactive compaction
  (`sysctl vm.compaction_proactiveness=0`).
- `TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB=2048` gives QSA prefill top-k a 2 GB
  score budget, which keeps it on the single-pass logits path.
- Prefill graphs cost device memory per capture bucket, mostly HIP driver
  memory held by each graph. The command sets none of the following, which
  return some of it to the KV cache. `DEBUG_HIP_FORCE_GRAPH_QUEUES=0` returns
  the graph queues' kernel-argument pools without a measured speed cost. It
  is a HIP runtime debug setting, so recheck it after a ROCm upgrade.
  `--disable-prefill-graph` frees more but costs prefill throughput, and a
  shorter `--prefill-graph-capture-token-sizes` ladder sits between the two.

## Override the model configuration

You can combine the following optional keys in one `--hf-overrides` JSON
object:

```bash
--hf-overrides \
  '{"ple_embed_dtype":"float8_e4m3fn","index_share_for_mtp_iteration":true}'
```

- `ple_embed_dtype: "float8_e4m3fn"`: store the PLE n-gram embedding table in
  FP8 to save memory. A BF16 checkpoint's table is quantized with one scale
  for the whole table, across ranks. A split BF16 table needs a standard
  safetensors checkpoint. When omitted, checkpoints that ship the table in
  FP8, such as `Qwen/Qwen3.8-Flash-Next-FP8` and
  `nvidia/Qwen3.8-Flash-Next-NVFP4`, keep it in FP8, and other checkpoints
  store it in the model's compute dtype.
- `ple_offload_embedding`: keep the PLE table in pinned host memory (`true`)
  or GPU memory (`false`). When omitted, offloading is on for NVIDIA CUDA and
  off on other platforms. Set it to `true` on a GPU that cannot hold the
  table.
- `index_share_for_mtp_iteration: true`: reuse the QSA top-k selection across
  MTP steps. Checkpoints that set
  `text_config.index_share_for_mtp_iteration=true` don't need it.

## Cache PLE table rows in HBM

To cache recently read rows of an offloaded PLE table in HBM, pass
`--enable-ple-hot-cache`. The cache is off by default. It requires a Qwen4-Exp
target with PLE layers and offloading, a BF16 or scalar-scaled FP8 table with
16 n-gram heads and head dimension 160 or 512, and a supported NVIDIA GPU.
Unsupported configurations fail at startup.

`TOKENSPEED_PLE_HOST_CACHE_SLOTS` sets the capacity per shard, a power of two
greater than one (default 524,288 slots). At head dimension 160, the cache
uses 84 MiB for FP8 or 164 MiB for BF16 per shard. At head dimension 512, it
uses 260 MiB or 516 MiB. Miss staging adds temporary memory. Lookups of fewer
than 256 tokens and CUDA graph capture and replay use the regular host
gather.

## Use the FlatKV cache layout

Qwen4-Exp uses FlatKV by default, which puts the target and draft KV, GDN,
PLE, and QSA fields on one shared physical plane while keeping their logical
groups. The layout requires uniform K/V heads within each compute view. QSA
supports BF16, FP8, and NVFP4 KV formats. Under pipeline parallelism, each
prefill stage owns its local FlatKV plane. To select the plane-based layout
instead, set `TOKENSPEED_QWEN_FLAT_KV=0` before startup. L3 compatibility
follows the selected layout.

## Validation

The GSM8K CI task serves the NVFP4 checkpoint on two B200 GPUs with MTP3, BF16
recurrent state, and `--enable-deferred-gdn-state`, and requires at least 96%
accuracy on the GSM8K test split. For the launch and evaluation settings, see
the
[GSM8K CI task configuration](https://github.com/lightseekorg/tokenspeed/blob/main/test/ci/eval/qwen3.8-flash-next-nvfp4-deferred-gdn-evalscope-gsm8k.yaml).
