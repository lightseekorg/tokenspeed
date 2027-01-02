# Kimi K3.1 Pro

This recipe serves Kimi K3.1 Pro (`KimiK31ForConditionalGeneration`) with a
DSpark or DFlash2 draft. Kimi K3.1 is Kimi K3 with a DSA lightning indexer on
each of its 24 MLA layers: every MLA layer attends only to the 2,048 history
tokens (`index_topk`) that its indexer selects. The KDA layers, the MoE, the
vision encoder, the parsers, and the cache layout are Kimi K3's, so the
[Kimi K3 recipe](kimi-k3.md) applies unless this page says otherwise.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Get access to the `moonshotai/Kimi-K3.1-Pro` target and the
  `Inferact/Kimi-K3.1-Pro-DSpark` draft. The AMD DFlash2 configuration uses
  the `RadixArk/Kimi-K3.1-Dflash2-Preview-v2` draft instead.
- Use one of the following hardware configurations:
  - NVIDIA Blackwell: one B200 or B300 node, or two GB200 or GB300 trays.
  - NVIDIA GB300 prefill/decode disaggregation: eight trays with RDMA between
    them.
  - NVIDIA Vera Rubin: two trays.
  - AMD: one node with eight MI350X or MI355X (gfx950) GPUs, or prefill and
    decode nodes with eight GPUs each and RDMA between them.
- On NVIDIA, install `flash-linear-attention` for the KDA layers. The builder
  prints the installation command.

## Launch the server

Select your hardware and a configuration.

<RecipeBuilder :models="['kimi-k3-1-pro']" />

Leave `--attention-backend` unset, or pass `dsa`. The MLA layers then run the
`dsa` sparse-MLA backend inside the KDA hybrid wrapper. The dense MLA backends
don't run the indexer.

## Serve on NVIDIA GPUs

On NVIDIA, the context length is the checkpoint's 1,048,576 tokens. To serve
without the draft, turn off **Speculative decoding**. On two trays, the
command is a [multi-node deployment](models.md#multi-node-deployments).

On two Vera Rubin trays, the command also adds
`--kv-parallel-size 8 --decode-context-parallel-size 8`. Its
`--cudagraph-capture-sizes` list captures a decode graph for each batch of 1
to 16 requests, so batches such as 3, 5 to 7, and 9 to 15 requests run at
their own verify-row counts instead of padding to a larger graph.

### Tune prefill graphs

Prefill CUDA graphs replay with the DSA attention at eager breaks on the
aggregated role and on the PD prefill role with
`--disaggregation-layerwise-interval 0`. Elsewhere, prefill runs eager.

- On the aggregated role, the default bucket ladder takes about 7.5 GB more
  per GPU out of the KV cache and adds about 7 minutes to startup. To capture
  fewer buckets, use `--prefill-graph-capture-token-sizes`. To turn the graphs
  off, use `--disable-prefill-graph`.
- `--prefill-graph-capture-batch-sizes 1 64` captures each bucket for 1 and
  for up to 64 requests, so a prefill of several requests also runs its KDA
  layers inside the graph. On two GB300 trays, this cut the time to first
  token (TTFT) of 2 to 64 concurrent short prompts by 40% to 55%, for about
  0.7 GB less KV cache per GPU and 2 to 3 more minutes of startup.

### Tune Vera Rubin options

On two Vera Rubin trays, two builder options trade throughput for latency:

- **Mixed MoE TP and EP** adds `--ep-size 2 --moe-tp-size 4`
  ([mixed MoE TP and EP](../serving/parallelism.md#mixed-moe-tp-and-ep)). It
  cut the decode step by 3% to 5% at 16 to 64 concurrent requests and the TTFT
  of 8K- and 16K-token prompts by about 3.5%. It turns off the Kimi K3 decode
  chain, which needs MoE EP 1, so 8 concurrent requests decode about 8%
  slower.
- **16k prefill chunks** adds
  `--chunked-prefill-size 16384 --max-prefill-tokens 16384`, so a
  16K-token prompt runs as one forward instead of two. It cut the TTFT of 16K-
  and 32K-token prompts by about 8%, and the decode stall they cause by about
  as much. The KV cache shrinks by about 0.56 GiB per GPU. Chunks above 8,192
  tokens run eager. With `--prefill-decode-interval`, a 16K chunk stalls the
  running decodes for one longer forward, about 0.44 s instead of about
  0.25 s.

### Serve with prefill/decode disaggregation on GB300

The GB300 PD configurations are
[agentic configurations](models.md#agentic-configurations) from the InferenceX
Kimi K3.1 Pro
[GB300 recipes](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokenspeed/gb300-fp4/agentx).
To start one, follow
[Prefill/decode deployments](models.md#prefill-decode-deployments).
`MC_MAX_MR_SIZE=4294967296` sets Mooncake's largest memory region.

**DSpark draft, PD disaggregation** runs one prefill engine and three decode
engines, each over two trays:

- The gateway routes prefill by load (`--prefill-policy least_load`) and
  decode by resident tokens, and parses reasoning and tool calls with
  `kimi_k3`.
- Both roles run attention, dense layers, and the LM head at TP8, split every
  request's KV pages over the eight GPUs (`--kv-parallel-size 8`), and publish
  KV cache events for the gateway (`--kv-events-config`). They serve text
  requests (`--language-model-only`) with the 1,048,576-token context and an
  FP8 KV cache.
- The prefill engine runs MoE EP8, eager and without overlap scheduling, in
  16,384-token chunks, and keeps a 170 GB host KV cache per GPU.
- A decode engine runs MoE TP8 with decode context parallelism 8, captures a
  decode graph for each batch of 1 to 32 requests, and verifies drafts with
  speculative sampling and block verification.
- DSpark drafts 6 tokens per step for 32 to 64 sessions, and 8 for 8
  sessions.

**DSpark draft, PD with DWDP16 prefill** runs one prefill engine and one
decode engine, each over four trays:

- The prefill engine runs attention DP16 and shares the expert and dense
  weights over its 16 GPUs (`--moe-weight-sharing-size 16`,
  `--dense-weight-sharing-size 16`; see
  [Store expert weights across prefill workers](../serving/parallelism/expert-weight-sharing.md)).
  Its KV pages go to a host L2 pool shared across trays
  (`--shared-l2-config`) instead of a per-GPU host KV cache.
- The decode engine runs attention DP16 with EP16 on the `mega_moe` MoE
  backend and captures a decode graph for each batch of 1 to 40 requests.
- The prefill engine projects QKV, attention output, and the shared expert at
  TP1, and the decode engine at TP4 (`TOKENSPEED_KIMI_K3_*_TP_SIZE`).

Before you start the DWDP16 prefill engine, start the shared L2 pool's owner
and a provider on each tray as
[Shared L2 pool](../configuration/cache-tiers.md#owner-and-provider-services)
describes. Replace `<l2-owner-host>` with the owner's address. The RDMA
devices in the commands are those of each GPU on a GB300 tray; replace them
with your trays' devices.

## Serve on AMD GPUs

The MI355X commands are
[agentic configurations](models.md#agentic-configurations) from the InferenceX
Kimi K3.1 Pro MI355X recipes for
[one node](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/kimik3.1/tokenspeed/mi355x-fp4)
and
[prefill/decode disaggregation](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokenspeed/mi355x-fp4/agentx).
Single-node commands enable multimodal requests by default; prefill/decode
commands serve text requests (`--language-model-only`). All commands use eight
GPUs per node with attention and MoE TP8 and EP1, so every GPU holds all
experts. The context is 1,048,560 tokens, the KV cache is FP8, and speculative
sampling verifies drafts with block verification. Every command also sets the
following:

- `--dsa-index-k-format mxfp4` stores the indexer keys as MXFP4, 68 bytes per
  token per layer instead of FP8's 132, and scores them against MXFP4
  queries.
- `--kv-parallel-size 8 --decode-context-parallel-size 8` stores one eighth
  of every request's full-attention pages on each GPU. For more information,
  see [KV parallelism](../serving/parallelism.md#kv-parallelism).
- `--drafter-attention-backend mha` runs the DSpark draft; see
  [Choose a DSpark draft](#choose-a-dspark-draft). The DFlash2 draft is a
  five-layer MLA stack that runs on `--drafter-attention-backend mla`.
- `--prefill-graph-max-tokens 3072` captures only chunks of up to 3,072 new
  tokens, because longer chunks run faster eager.
  `--prefill-graph-capture-token-sizes` captures 6 buckets instead of the
  default 44, which would reserve about 10 GB per GPU and leave too few KV
  cache blocks at a 1M-token context.

### Serve on one node

Select the **DSpark draft** or **DFlash2 draft** configuration, and then your
**Agentic concurrency**. Both use 8,192-token prefill chunks.
**Multimodal requests** defaults to **On**, which adds
`--mm-encoder-tp-mode data` to run the vision encoder at TP1 on each rank while
the language model stays at TP8. Select **Off** for text-only serving with
`--language-model-only`. Static images need no `ffmpeg`; video and some audio
formats require it. The concurrency option applies the rows of the following
table:

| Concurrency | KVP / DCP | `--max-num-seqs` | DSpark drafts | DFlash2 drafts | `--prefill-decode-interval` | `--prefill-decode-min-interval` | Other |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 1 | 7 | 7 | 0 | 0 | no prefill graphs, no host KV cache |
| 4 | 1 | 2 | 7 | 7 | 0 | 0 | no prefill graphs, no host KV cache |
| 8 | 8 | 8 | 7 | 5 | 64 | 0 | |
| 16 | 8 | 8 | 5 | 5 | 80 | 8 | |
| 24 | 8 | 12 | 5 | 5 | 64 | 24 | short prefill first |
| 32 | 8 | 16 | 5 | 4 | 64 | 24 | short prefill first, mixed batches |
| 48 | 8 | 48 | 5 | 5 | 80 | 4 | mixed batches |

- From a concurrency of 8, the host KV cache holds 128 GB per GPU
  (`--kvstore-size 128`). At a concurrency of 1 or 4, the GPU KV pool already
  holds the sessions' prefixes, so the commands pass `--disable-kvstore`.
- The DFlash2 commands use `--gpu-memory-utilization 0.92`, and 0.95 at a
  concurrency of 1 or 4.
- Consider adding `--enable-eager-prefill-padding`. It pads an eager prefill
  chunk to the next multiple of 256 tokens from 4,096 tokens (of 2,048 below),
  when the filler stays within an eighth of the chunk, so the chunk keeps the
  row-sharded MoE and the KDA projection that overlaps the TP gather. Agentic
  chunks rarely land on such a multiple, so this shortens the time to first
  token of such chunks over a cached prefix. Mixed prefill and decode batches
  (`--enable-mixed-batch`) are not padded.

### Serve with prefill/decode disaggregation

Select the **DSpark draft, PD disaggregation** configuration, and follow
[Prefill/decode deployments](models.md#prefill-decode-deployments). Each node
runs one engine on its eight GPUs. Replace `<gateway-host>` with an address
that the engine nodes can reach, `<rdma-devices>` with each node's RDMA
devices, and `<worker-port>` with the port of the node's `--prefill` or
`--decode` URL.

The **Node layout and concurrency** option applies the rows of the following
table:

| Layout | Concurrency | Prefill `--max-num-seqs` | Decode `--max-num-seqs` | Decode extra slots | Decode KVP / DCP | DSpark drafts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 prefill + 3 decode | 24 | 8 | 1 | 7 | 1 | 7 |
| 1 prefill + 3 decode | 32 | 8 | 2 | 6 | 1 | 7 |
| 1 prefill + 3 decode | 48 | 8 | 6 | 2 | 1 | 7 |
| 1 prefill + 2 decode | 64 | 24 | 16 | 4 | 8 | 7 |
| 2 prefill + 3 decode | 264 | 24 | 96 | 8 | 8 | 4 |

- **Gateway**: With `--pd-admission-wait-secs 3600`, sessions wait at the
  gateway for a decode slot instead of queueing on a decode engine. For two
  prefill and three decode nodes, the command also passes
  `--max-tree-size 268435456 --balance-prefix-margin-tokens 1024`: the default
  prefix tree evicts idle sessions at that concurrency, and the margin keeps a
  long session on the prefill node that holds its prefix.
- **Prefill nodes**: A prefill node splits every request's KV pages over its
  GPUs (`--kv-parallel-size 8`), prefills in 16,384-token chunks at
  `--gpu-memory-utilization 0.88`, and keeps a host KV cache of 176 GB per GPU
  that takes only the pages the GPU evicts (`--kvstore-write-policy
  write_back`). `--enable-eager-prefill-padding` pads eager prefill steps to
  whole 256-row tiles from 4,096 rows (2,048-row tiles below).
- **Prefill scheduling**: `--prefill-scheduling-policy short-prefill-first`
  admits short prompts first, and a long prompt yields to waiting short ones
  every `--prefill-chunk-yield-tokens` tokens. From a concurrency of 64,
  `--short-prefill-aging wait-rounds` moves a waiting prompt up without
  letting it overtake shorter ones. `--checkpoint-retention-requests 2112` is
  about 16 times the 132 sessions that each prefill node serves at a
  concurrency of 264.
- **Decode nodes**: A decode node runs without prefill graphs and without a
  host KV cache at `--gpu-memory-utilization 0.95`, with extra slots
  (`--disaggregation-decode-extra-slots`) for requests whose KV is still
  arriving. Decode is plain TP8 at batches of up to 6, and splits each
  request's KV over its eight GPUs at 16 and 96.
- **Mooncake**: `MC_DISABLE_HIP=1` and `MOONCAKE_DISABLE_HIP_DMABUF=1`
  register the KV pools through the NICs' GPU peer-memory path, because a
  dma-buf registration counts them twice against the driver's memory limit.
  `MC_MAX_MR_SIZE=2147483648` keeps each memory region below the NICs'
  per-region limit.
- **Cluster settings**: InferenceX also sets values for its own cluster that
  you might need on yours: the RDMA GID index (`MC_GID_INDEX`), the socket
  interface for RCCL and Gloo (`NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`),
  and, on nodes whose MEC firmware is older than 177,
  `HSA_NO_SCRATCH_RECLAIM=1`.

## Review DSA and MoE behavior

The following constraints apply across deployment topologies:

- **Throwaway top-k** is opt-in on NVIDIA SM100 and SM103. Both flags
  require non-bitwise numerics and `--dsa-slot-order selection`. In a
  disaggregated deployment, set each flag only on the corresponding worker
  and use the same index-K format on both workers.
  - **Prefill** with `--enable-prefill-throwaway` uses selective top-k at
    every KV length that needs scoring on unsharded or gathered keys.
    If all rows have at most 2,048 candidates, prefill returns them
    directly. Batches with more than
    8,388,608 packed keys split at request boundaries. With KV parallelism,
    only the gathered-history path uses throwaway. Row-sharded prefill
    gathers at most 48 history tokens per new token across the batch and
    reserves up to 128K tokens. If a request would exceed the workspace
    after page-owner padding, the batch keeps sharded KV. Use FP8 index
    Q/K with FP32 logits or MXFP4 index Q/K with BF16 logits.
    CuTeDSL is the default.
    Set `TOKENSPEED_THROWAWAY_PRIMSTS=1` to use PrimsTS on
    [eligible tiles](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/README.md).
  - **Decode** with `--enable-decode-throwaway` requires unsharded index
    keys (KVP1), `--dsa-index-k-format mxfp4 --indexer-logits-dtype bfloat16`
    and six-token DSpark verification (`--speculative-algorithm DSPARK`
    with `--speculative-num-draft-tokens 6`). Use it on a decode or combined
    worker. Other query widths use the ordinary decode path.
- **MegaMoE**: Under attention DP with MoE EP, use
  `--moe-backend mega_moe --all2all-backend none` to run the MXFP4 routed
  experts through FlashInfer's Kimi K3 MegaMoE.
- **Indexer keys**: The indexer keys live beside each MLA layer's latent rows
  in the full-attention cache group, so prefix caching and PD transfer treat
  them together. By default, they are FP8 with one FP32 scale per 128
  channels, whatever `--kv-cache-dtype` sets for the latent.
- **Checkpoint validation**: The checkpoint ships no modeling code. The
  indexer follows DeepSeek-V3.2, and loading fails on a `dsa_config` or
  indexer tensor that doesn't match it.
- **Verify rows**: Speculative verification takes up to 8 query rows per
  request on Blackwell and on gfx950.
- **Tensor parallelism**: The DSA layers run attention TP only. TokenSpeed
  refuses the Kimi K3 QKV and output projection TP subgroups at startup.
- **Layerwise PD prefill**: A PD prefill server that streams KV layer by layer
  (the default `--disaggregation-layerwise-interval 1`) runs prefill eager
  unless you pass `--enable-layerwise-prefill-graph`. The graphs take their
  memory out of the KV cache. A replay of 1,024 or more rows can round
  differently from eager prefill.

## Choose a DSpark draft

The commands use the released DSpark draft, `Inferact/Kimi-K3.1-Pro-DSpark`.
TokenSpeed converts its `speculators` configuration to the DFlash layout at
load time, and other `speculators` DSpark drafts load the same way. Its five
GQA layers slide over a 2,048-token window and attend causally within the
block, so serve it with `--drafter-attention-backend mha`, which also runs it
under KV parallelism. Its `block_size` of 7 is the number of drafted tokens,
so the verify window is one larger (`--speculative-num-draft-tokens 8`).

TokenSpeed also supports the earlier MLA preview draft,
`Inferact/Kimi-K3.1-Pro-DSpark-preview`. It proposes up to 7 tokens per step
by default, and explicit widths draft fewer, for example
`--speculative-num-steps 3 --speculative-num-draft-tokens 4`. It attends
causally within its block, so it needs `--drafter-attention-backend`
`tokenspeed_mla`, `mla`, or `gluon`. Only `mla` and `gluon` also run it under
KV parallelism.

## Send requests with an XTML encoder

If your checkpoint has a Python XTML encoder and no Jinja chat template, use
its tokenizer's `apply_chat_template` to encode messages. Pass the token IDs
as `input_ids` to the native `/generate` endpoint.
