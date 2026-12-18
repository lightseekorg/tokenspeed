# Kimi K3.1 Pro {#kimi-k3-1-pro}

Kimi K3.1 (`KimiK31ForConditionalGeneration`) is Kimi K3 with a DSA lightning
indexer on each of its 24 MLA layers: every MLA layer attends only the 2048
history tokens (`index_topk`) its own indexer selects. The KDA layers, the
MoE, the vision encoder, the parsers, and the cache family are Kimi K3's, so
the [Kimi K3 recipe notes](kimi-k3.md) apply unless a note in this
recipe says otherwise.

## Prerequisites

Before you start, prepare the following resources:

- Use the `moonshotai/Kimi-K3.1-Pro` target checkpoint. The launch commands
  also use the released `Inferact/Kimi-K3.1-Pro-DSpark` draft checkpoint,
  except the AMD DFlash2 configuration, which uses
  `RadixArk/Kimi-K3.1-Dflash2-Preview-v2`.
- Choose a supported hardware topology:
  - NVIDIA Blackwell: 8 GPUs in one B200 or B300 node, or 2 GB200 or GB300
    trays with 4 GPUs each. Both use 8 GPUs, but the trays take one launch
    command each, with the distributed-launch flags.
  - NVIDIA GB300 prefill/decode disaggregation: 8 trays with 4 GPUs each and
    RDMA between them.
  - NVIDIA Vera Rubin (SM107): 2 trays with 4 GPUs each.
  - AMD: 8x MI350X/MI355X GPUs (gfx950) on one node, or prefill and decode
    nodes with 8 GPUs each and RDMA between them.
- For NVIDIA, install `flash-linear-attention` for the KDA layers, as for
  Kimi K3. The builder prints the installation command.
- Leave `--attention-backend` unset, or pass `dsa`. The MLA layers then run
  the `dsa` sparse-MLA backend inside the KDA hybrid wrapper. The dense MLA
  backends do not run the indexer.

## Launch the server

Select your hardware and a configuration.

<RecipeBuilder :models="['kimi-k3-1-pro']" />

## Serve on NVIDIA GPUs

On NVIDIA, the context length is the checkpoint's 1,048,576 tokens. To serve
without the draft, turn off **Speculative decoding** in the builder. The option
drops the four speculative flags: `--speculative-algorithm`,
`--speculative-draft-model-path`, `--speculative-num-draft-tokens`, and
`--drafter-attention-backend`.

For a deployment on 2 trays with 4 GPUs each, the command adds the
distributed-launch flags `--nnodes`, `--node-rank`, and `--dist-init-addr`.
Replace `<first-node>:<port>` with the first node's address and a free port on
it. On 2 trays of 4 Vera Rubin (SM107) GPUs, the command also adds
`--kv-parallel-size 8 --decode-context-parallel-size 8`. Its
`--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 24 32 40 48 56 64`
captures a decode graph for each of 1 to 16 requests, so the Kimi K3 decode
chain runs 3 and 5 to 7 concurrent requests at their own 24 to 56 verify rows,
and 9 to 15 requests run at their own 72 to 120 rows, instead of padding them
to a larger graph.

### Tune NVIDIA prefill graphs

On NVIDIA, prefill CUDA graphs replay with the DSA attention at eager breaks
on the PD prefill role (with `--disaggregation-layerwise-interval 0`) and on
the aggregated role, mixed rounds included; elsewhere prefill runs eager.
`--disable-prefill-graph` turns them off. On the aggregated role, the default
bucket ladder takes about 7.5 GB more per GPU, out of the KV cache, and adds
about 7 minutes to startup. Use `--prefill-graph-capture-token-sizes` to
capture fewer buckets.

The NVIDIA command captures each prefill bucket for 1 and for up to 64
requests (`--prefill-graph-capture-batch-sizes 1 64`), so a prefill of several
requests also runs its KDA layers inside the graph instead of at eager
breaks. On 2 GB300 trays with the MLA preview draft, this cut the
time-to-first-token of 2 to 64 concurrent short prompts by 40% to 55%, for
about 0.7 GB less KV cache per GPU and 2 to 3 more minutes of startup.

### Optional: Tune multi-node MoE parallelism

On 2 trays of 4 Vera Rubin (SM107) GPUs, the **Mixed MoE TP and EP** option
in the builder adds `--ep-size 2 --moe-tp-size 4`. This layout
([mixed MoE TP and EP](../serving/parallelism.md#mixed-moe-tp-and-ep)) cut the
decode step by 3 to 5% at 16 to 64 concurrent requests and the time to first
token of 8k- and 16k-token prompts by about 3.5%. However, this layout turns
off the Kimi K3 decode chain, which needs MoE EP 1, so 8 concurrent requests
decode about 8% slower.

### Optional: Prefill up to 16k tokens per forward

On 2 trays of 4 Vera Rubin (SM107) GPUs, the **16k prefill chunks** option in
the builder adds `--chunked-prefill-size 16384 --max-prefill-tokens 16384`. It
prefills up to 16,384 tokens per forward instead of the default 8,192, so a
16k-token prompt runs as one forward instead of two. This cut the time to
first token of 16k- and 32k-token prompts by about 8%, and the decode stall
they cause by about as much. Prompts of up to 8k tokens and the decode step
were unchanged, and the KV cache shrinks by about 0.56 GiB per GPU. Chunks above
8,192 tokens run eager; the prefill graph buckets stop at 8,192 tokens either
way.

With `--prefill-decode-interval`, decode rounds can run between the chunks of
a prompt, so a 16k chunk stalls the running decodes for one long forward
instead of two short ones: about 0.44 s instead of about 0.25 s for a
16k-token prompt, while that prompt's time to first token drops by 40 to 55%.

### Serve with prefill/decode disaggregation on GB300

The **DSpark draft, PD disaggregation** configuration on GB300 follows the
InferenceX Kimi K3.1 Pro
[GB300 DCP8 recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokenspeed/gb300-fp4/agentx)
for multi-turn agentic traffic with long cached prefixes. It is an
[NVIDIA agentic configuration](models.md#nvidia-agentic-configurations). One
prefill engine and three decode engines each span two trays (8 GPUs), and one
SMG gateway serves clients. KV pages move from prefill to decode trays over
RDMA with Mooncake.

1. On the gateway host, select the **Gateway** role and run its command. It
   registers one `--prefill` URL and three `--decode` URLs, routes prefill by
   load (`--prefill-policy least_load`) and decode by resident tokens, and
   parses reasoning and tool calls with `kimi_k3`.
2. On both trays of the prefill engine, select the **Prefill engine** role and
   run its command.
3. On both trays of each decode engine, select the **Decode engine** role and
   run its command.
4. On the gateway host, run the readiness request.

For 32 to 64 concurrent sessions, DSpark drafts 6 tokens per step; for 8, the
**Agentic concurrency** option raises it to 8.

- Both roles run attention, dense layers, and the LM head at TP8, and split
  every request's KV pages over the 8 GPUs (`--kv-parallel-size 8`). They serve
  text requests (`--language-model-only`) with the 1,048,576-token context and
  an FP8 KV cache, and publish KV cache events for the gateway
  (`--kv-events-config`).
- The prefill engine runs MoE EP8, eager and without overlap scheduling, in
  16384-token chunks, and keeps a 170 GB Host KV cache per GPU.
- A decode engine runs MoE TP8 with decode context parallelism 8, captures a
  decode graph for each batch of 1 to 32 requests, and verifies drafts with
  speculative sampling and block verification.
- `MC_MAX_MR_SIZE=4294967296` sets Mooncake's largest memory region.

### Serve with DWDP16 prefill and DEP16 decode on GB300

The **DSpark draft, PD with DWDP16 prefill** configuration follows the
InferenceX Kimi K3.1 Pro GB300 DWDP16 + DEP16 recipe in the same directory.
One prefill engine and one decode engine each span four trays (16 GPUs), and
the gateway registers one `--prefill` and one `--decode` URL:

- The prefill engine runs attention DP16 and shares the expert and dense
  weights over its 16 GPUs (`--moe-weight-sharing-size 16`,
  `--dense-weight-sharing-size 16`; see
  [Store expert weights across prefill workers](../serving/parallelism/expert-weight-sharing.md)).
  Its KV pages go to a Host L2 pool shared across trays
  (`--shared-l2-config`) instead of a per-GPU Host KV cache.
- The decode engine runs attention DP16 with EP16 on the `mega_moe` MoE
  backend and captures a decode graph for each batch of 1 to 40 requests.
- The prefill engine projects QKV, attention output, and the shared expert at
  TP1, the decode engine at TP4 (`TOKENSPEED_KIMI_K3_*_TP_SIZE`).

Before you start the prefill engine, set up the shared L2 pool: start its
owner and a provider on each tray as
[Shared L2 pool](../configuration/cache-tiers.md#owner-and-provider-services)
describes, and replace `<l2-owner-host>` in `--shared-l2-config` with the
owner's address. The RDMA devices in the configuration are those of each local
GPU on a GB300 tray; replace them with your trays' devices.

## Serve on AMD GPUs

The MI355X commands follow the InferenceX Kimi K3.1 Pro MI355X recipes for
multi-turn agentic traffic with long cached prefixes:
[one node](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/kimik3.1/tokenspeed/mi355x-fp4)
and
[prefill/decode disaggregation](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokenspeed/mi355x-fp4/agentx).
They are [MI355X agentic configurations](models.md#mi355x-agentic-configurations). Every command serves text
requests (`--language-model-only`) on 8x MI350X/MI355X GPUs (gfx950) per node
with attention and MoE TP8 and EP1, so every GPU holds all experts. The
context is 1,048,560 tokens, the KV cache is FP8, and speculative sampling
verifies drafts with block verification.

### Review AMD defaults and constraints

The following settings apply to every AMD launch:

- `--dsa-index-k-format mxfp4` stores the indexer keys as MXFP4 (68 bytes per
  token per layer instead of FP8's 132) and scores them against MXFP4
  queries.
- `--kv-parallel-size 8 --decode-context-parallel-size 8`: each GPU stores
  one eighth of every request's full-attention pages, and decode attends each
  GPU's share of the selected keys. For more information, see
  [KV parallelism](../serving/parallelism.md#kv-parallelism).
- `--drafter-attention-backend mha` runs the released DSpark draft's
  sliding-window GQA layers, causally within the block and under KVP. For more
  information, see [Use the released DSpark draft](#use-the-released-dspark-draft).
  The DFlash2 draft is a five-layer MLA stack served through
  `--drafter-attention-backend mla`.
- Prefill CUDA graphs replay under KV parallelism too, with the DSA attention
  and the KV history gather at eager breaks. `--prefill-graph-max-tokens 3072`
  captures only chunks of up to 3072 new tokens; longer chunks run faster
  eager. `--prefill-graph-capture-token-sizes` captures 6 buckets
  instead of the default ladder's 44, which reserves about 10 GB per GPU at
  startup and leaves too few KV cache blocks with KV parallelism at a
  1M-token context.

### Serve on one node

Select the **DSpark draft** or **DFlash2 draft** configuration in the builder,
and then your **Agentic concurrency**. The option applies the rows of the
following table. Both use 8192-token prefill chunks.

| Concurrency | KVP / DCP | `--max-num-seqs` | DSpark drafts | DFlash2 drafts | `--prefill-decode-interval` | `--prefill-decode-min-interval` | Other |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 1 | 7 | 7 | 0 | 0 | no prefill graphs, no host KV tier |
| 4 | 1 | 2 | 7 | 7 | 0 | 0 | no prefill graphs, no host KV tier |
| 8 | 8 | 8 | 7 | 5 | 64 | 0 | |
| 16 | 8 | 8 | 5 | 5 | 80 | 8 | |
| 24 | 8 | 12 | 5 | 5 | 64 | 24 | short prefill first |
| 32 | 8 | 16 | 5 | 4 | 64 | 24 | short prefill first, mixed batches |
| 48 | 8 | 48 | 5 | 5 | 80 | 4 | mixed batches |

- From a concurrency of 8, the host KV tier holds 128 GB per GPU
  (`--kvstore-size 128`). At a concurrency of 1 or 4, the GPU KV pool already
  holds the sessions' prefixes, so the commands pass `--disable-kvstore`.
- The DFlash2 commands use `--gpu-memory-utilization 0.92`, and 0.95 at a
  concurrency of 1 or 4.

### Serve with prefill/decode disaggregation

Select the **DSpark draft, PD disaggregation** configuration in the builder,
and then the **Role** and the **Node layout and concurrency**. Each prefill
or decode node runs one headless engine on its eight GPUs, and one SMG gateway
serves clients. KV pages move from prefill to decode nodes over RDMA with
Mooncake. For the worker addresses, handshake ports, and transport
requirements, see [Disaggregated serving](../serving/disaggregation.md) and
[PD transport](../configuration/pd-transport.md).

1. On the gateway host, select the **Gateway** role and run its command. It
   registers one `--prefill` URL per prefill node and one `--decode` URL per
   decode node, each with its own port. Replace `<gateway-host>` with an
   address that the engine nodes can reach.

   With `--pd-admission-wait-secs 3600`, sessions wait at the gateway for a
   decode slot instead of queueing on a decode engine. For two prefill and
   three decode nodes at a concurrency of 264, the command also passes
   `--max-tree-size 268435456 --balance-prefix-margin-tokens 1024`: the
   default prefix tree evicts idle sessions at that concurrency, and the
   margin keeps a long session on the prefill node that holds its prefix.

2. On each prefill node, select the **Prefill node** role and run its command.
   Replace `<rdma-devices>` with the node's RDMA devices, and `<worker-port>`
   with the port of this node's `--prefill` URL.

3. On each decode node, select the **Decode node** role and run its command
   with the port of this node's `--decode` URL.

4. On the gateway host, run the readiness request.

The **Node layout and concurrency** option applies the rows of the following
table:

| Layout | Concurrency | Prefill `--max-num-seqs` | Decode `--max-num-seqs` | Decode extra slots | Decode KVP / DCP | DSpark drafts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 prefill + 3 decode | 24 | 8 | 1 | 7 | 1 | 7 |
| 1 prefill + 3 decode | 32 | 8 | 2 | 6 | 1 | 7 |
| 1 prefill + 3 decode | 48 | 8 | 6 | 2 | 1 | 7 |
| 1 prefill + 2 decode | 64 | 24 | 16 | 4 | 8 | 7 |
| 2 prefill + 3 decode | 264 | 24 | 96 | 8 | 8 | 4 |

- A prefill node stores one eighth of every request's KV pages on each GPU
  (`--kv-parallel-size 8`), prefills in 16384-token chunks at
  `--gpu-memory-utilization 0.88`, and keeps a host KV tier of 176 GB per GPU.
  With `--kvstore-write-policy write_back`, the host tier takes only the pages
  the GPU evicts. `--enable-eager-prefill-padding` pads eager prefill steps to
  whole 2048-row tiles.
- `--prefill-scheduling-policy short-prefill-first` admits short prompts
  first, and a long prompt yields to waiting short ones every
  `--prefill-chunk-yield-tokens` tokens. From a concurrency of 64,
  `--short-prefill-aging wait-rounds` moves a waiting prompt up without
  letting it overtake shorter ones.
- `--checkpoint-retention-requests 2112` is about 16 times the 132 sessions
  that each prefill node serves at a concurrency of 264.
- A decode node runs without prefill graphs and without a host KV tier at
  `--gpu-memory-utilization 0.95`. `--disaggregation-decode-extra-slots`
  adds slots for requests whose KV is still arriving. Decode is plain TP8 at
  batches of up to 6; at 16 and 96 it splits each request's KV over its eight
  GPUs, as prefill does.
- `MC_DISABLE_HIP=1` and `MOONCAKE_DISABLE_HIP_DMABUF=1` make Mooncake
  register the KV pools through the NICs' GPU peer-memory path, because a
  dma-buf registration counts them twice against the driver's memory limit.
  `MC_MAX_MR_SIZE=2147483648` keeps each memory region below the NICs'
  per-region limit. The two `TOKENSPEED_DISAGGREGATION_*_TIMEOUT` values bound
  the engines' own waits for long prompts behind deep queues.
- InferenceX also sets values for its own cluster that you may need on yours:
  the RDMA GID index (`MC_GID_INDEX`), the socket interface for RCCL and Gloo
  (`NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`), and, on nodes whose MEC
  firmware is older than 177, `HSA_NO_SCRATCH_RECLAIM=1`.
- A PD prefill server with layerwise KV transfer (the default
  `--disaggregation-layerwise-interval 1`) replays prefill graphs only with
  `--enable-layerwise-prefill-graph`. See
  [Review DSA and MoE behavior](#review-dsa-and-moe-behavior).

## Review DSA and MoE behavior

On NVIDIA SM100 and SM103, `--enable-prefill-throwaway` enables selective
top-k for Kimi-K3.1-Pro prefill. For an ordinary scoring batch or a gathered
KV-parallel history group, Throwaway runs when any query sees at least
65,536 keys and the packed group holds at most 1,048,576 keys. Other
batches keep the ordinary scorer. Decode is unchanged.

With row-sharded KV parallelism, the server first decides whether to gather
history. It keeps the ordinary distributed scorer if total history exceeds
48 tokens per new query row across the batch, or if any request’s history
after padding for uneven page ownership exceeds the gather workspace.
The workspace covers up to the smaller of the model context length and
128K tokens. For example, an 8K extend with 256K of history exceeds this
workspace even though it meets both scoring thresholds.

The feature is off by default. It requires selection-order slots and
non-bitwise numerics. Use FP8 index Q/K with FP32 logits or set
`--dsa-index-k-format mxfp4 --indexer-logits-dtype bfloat16`. With KV
parallelism, the selector runs on gathered histories. For DWDP16 prefill
with DEP16 decode, add the flag only to the prefill command and use the
same index-K cache format on both workers.

CuTeDSL is the default backend. Set `TOKENSPEED_THROWAWAY_PRIMSTS=1`
before starting the server to use PrimsTS on
[eligible tiles](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/README.md).

The following constraints apply across deployment topologies:

- Under attention DP with MoE EP, use
  `--moe-backend mega_moe --all2all-backend none` to run the MXFP4 routed
  experts through FlashInfer's Kimi K3 MegaMoE instead of the all-to-all
  transport and the TRT-LLM kernel.
- The indexer keys live in an index-K plane beside each MLA layer's latent
  plane in the full-attention cache group, so prefix caching, PD transfer,
  and frees treat them with the latent rows. The plane stores the keys as
  FP8 with one FP32 scale per 128 channels, 132 bytes per token per layer,
  whatever `--kv-cache-dtype` sets for the latent.
- The checkpoint ships no modeling code. The indexer follows DeepSeek-V3.2:
  queries from the normalized MLA q latent, LayerNorm keys without RoPE, and
  per-head ReLU scores weighted by `weights_proj`. Loading validates
  `dsa_config` against that and fails on anything else, on an indexer tensor
  without a parameter, and on an indexer parameter the checkpoint does not
  fill.
- Speculative verify takes up to 8 query rows per request on Blackwell and
  up to 6 on gfx950.
- The DSA layers run attention TP only; TokenSpeed refuses the Kimi K3 QKV
  and output projection TP subgroups at startup.
- A PD prefill server that streams KV layer by layer (the default
  `--disaggregation-layerwise-interval 1`) runs prefill eager unless you pass
  `--enable-layerwise-prefill-graph`. With it, prefill graphs replay with the
  DSA and KDA attention at eager breaks, which still mark each layer's KV
  ready for transfer, and the draft's prefill-round graphs replay as well.
  The graphs take their memory out of the KV cache. A replay of 1,024 or more
  rows keeps the residual stream replicated where eager prefill may shard it
  by rows, so its outputs can round differently from eager.

## Choose a DSpark draft

The launch commands use the released DSpark draft. TokenSpeed also supports
the earlier MLA preview draft, with different attention and width settings.

### Use the released DSpark draft

The released Kimi K3.1 DSpark draft (`Inferact/Kimi-K3.1-Pro-DSpark`) is
saved by the `speculators` library. TokenSpeed converts its configuration to
the DFlash layout at load time: draft layers from `transformer_layer_config`,
target taps one below each `aux_hidden_state_layer_ids` entry, and the mask
token, whose trained embedding row replaces the target's. Its five GQA
layers slide over a 2048-token window and attend causally within the block,
so serve it with `--drafter-attention-backend mha`, which also runs it under
KVP. Its `block_size` of 7 is the number of drafted tokens, so the verify
window is one larger (`--speculative-num-draft-tokens 8`). Other
`speculators` DSpark drafts load the same way.

### Use the earlier MLA preview draft

The earlier MLA preview draft (`Inferact/Kimi-K3.1-Pro-DSpark-preview`)
proposes up to 7 tokens per step: its checkpoint sets 7 drafts with
`--speculative-num-draft-tokens 8` by default, and explicit widths draft
fewer (`--speculative-num-steps 3 --speculative-num-draft-tokens 4`). Unlike
Kimi K3's draft, it attends causally within its block (its configuration sets
`dflash_config.causal`). `--drafter-attention-backend tokenspeed_mla`, `mla`,
and `gluon` run causal blocks; `mla` and `gluon` also run them under KVP. The
other MLA drafter backends refuse the draft at startup.

## Send requests with an XTML encoder

If your checkpoint has a Python XTML encoder and no Jinja chat template, use
its tokenizer's `apply_chat_template` to encode messages. Pass the token IDs
as `input_ids` to the native `/generate` endpoint.
