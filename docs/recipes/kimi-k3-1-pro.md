# Kimi K3.1 Pro {#kimi-k3-1-pro}

Kimi-K3.1 (`KimiK31ForConditionalGeneration`) is Kimi-K3 with a DSA lightning
indexer on each of its 24 MLA layers: every MLA layer attends only the 2048
history tokens (`index_topk`) its own indexer selects. The KDA layers, the
MoE, the vision encoder, the parsers, and the cache family are Kimi-K3's, so
the [Kimi K3 recipe notes](kimi-k3.md) apply unless a note in this
recipe says otherwise.

## Prerequisites

Before you start, prepare the following resources:

- Use the `moonshotai/Kimi-K3.1-Pro` target checkpoint. The launch commands
  also use the released `Inferact/Kimi-K3.1-Pro-DSpark` draft checkpoint,
  except the AMD DFlash2 configuration, which uses
  `RadixArk/Kimi-K3.1-Dflash2-Preview-v2`.
- Choose a supported hardware topology:
  - NVIDIA Blackwell (GB200 or GB300): 8 GPUs on one node, or 2 nodes with 4
    GPUs each.
  - NVIDIA Vera Rubin (SM107): 2 nodes with 4 GPUs each.
  - AMD: 8x MI350X/MI355X GPUs (gfx950).
- For NVIDIA, install `flash-linear-attention` for the KDA layers, as for
  Kimi K3. The builder prints the installation command.
- Leave `--attention-backend` unset, or pass `dsa`. The MLA layers then run
  the `dsa` sparse-MLA backend inside the KDA hybrid wrapper. The dense MLA
  backends do not run the indexer.

## Launch the server

Select your hardware and a configuration. For a 2-node configuration, also
select the node: only `--node-rank` differs between the nodes. The builder
prints the commands to prepare, launch, and verify the server. Hardware
without a command for this model is unavailable.

<RecipeBuilder :models="['kimi-k3-1-pro']" />

Every command serves the target with the released DSpark draft, exposes the
model as `kimi-k3.1`, and listens on port `8000`. Change `--host` and `--port`
if your deployment needs a different HTTP address. After the launch,
[verify that the server is ready](#verify-the-server).

## Serve on NVIDIA GPUs

On NVIDIA, the context length is the checkpoint's 1,048,576 tokens. To serve
without the draft, turn off **Speculative decoding** in the builder. The option
drops the four speculative flags: `--speculative-algorithm`,
`--speculative-draft-model-path`, `--speculative-num-draft-tokens`, and
`--drafter-attention-backend`.

For a deployment on 2 nodes with 4 GPUs each, the command adds the
distributed-launch flags `--nnodes`, `--node-rank`, and `--dist-init-addr`.
Replace `<first-node>:<port>` with the first node's address and a free port on
it. On 2 nodes of 4 Vera Rubin (SM107) GPUs, the command also adds
`--kv-parallel-size 8 --decode-context-parallel-size 8`. Its
`--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 24 32 40 48 56 64`
captures a decode graph for each of 1 to 16 requests, so the Kimi-K3 decode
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
breaks. On 2 GB300 nodes with the MLA preview draft, this cut the
time-to-first-token of 2 to 64 concurrent short prompts by 40% to 55%, for
about 0.7 GB less KV cache per GPU and 2 to 3 more minutes of startup.

### Optional: Tune multi-node MoE parallelism

On 2 nodes of 4 Vera Rubin (SM107) GPUs, the **Mixed MoE TP and EP** option
in the builder adds `--ep-size 2 --moe-tp-size 4`. This layout
([mixed MoE TP and EP](../serving/parallelism.md#mixed-moe-tp-and-ep)) cut the
decode step by 3 to 5% at 16 to 64 concurrent requests and the time to first
token of 8k- and 16k-token prompts by about 3.5%. However, this layout turns
off the Kimi-K3 decode chain, which needs MoE EP 1, so 8 concurrent requests
decode about 8% slower.

### Optional: Prefill up to 16k tokens per forward

On 2 nodes of 4 Vera Rubin (SM107) GPUs, the **16k prefill chunks** option in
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

## Serve on AMD GPUs

The MI355X command serves TP8 with KV parallelism 8 and the released Kimi-K3.1
DSpark draft on 8x MI350X/MI355X GPUs (gfx950).

CI's Kimi-K3.1 AMD accuracy and performance jobs serve this same command, and
`test/ci_system/test_eval_configs.py` fails if the two drift apart.

### Review AMD defaults and constraints

The following defaults, limits, and tuning options apply to the AMD launch:

- Options not shown in the command use the defaults: TP8 without expert
  parallelism, automatic MoE selection, the `dsa` attention backend, an
  8192-token prefill budget, `--gpu-memory-utilization 0.95`, prefix caching,
  and CUDA graph capture sizes up to the speculative `--max-num-seqs`
  default.
- `--max-model-len 131072` caps requests at 128K tokens. Raise it for longer
  prompts; at the checkpoint's full 1M context, the speculative verify
  padding runs past the RoPE tables, and the server warns at startup.
- `--mm-encoder-tp-mode data`: the vision encoder's 12 heads don't split 8
  ways, so each GPU keeps a copy of the encoder and encodes whole images.
- `--kv-parallel-size 8 --decode-context-parallel-size 8`: each GPU stores
  one eighth of every request's full-attention pages, and decode attends each
  GPU's share of the selected keys. For more information, see
  [KV parallelism](../serving/parallelism.md#kv-parallelism).
- `--dsa-index-k-format mxfp4` stores the indexer keys as MXFP4 (68 bytes per
  token per layer instead of FP8's 132) and scores them against MXFP4
  queries.
- `--speculative-num-steps 5` drafts 5 tokens per step (a 6-token verify
  window) instead of the draft checkpoint's 7, which suits many concurrent
  requests better than a single one. A step count equal to the default of 3
  doesn't override the checkpoint; pass `--speculative-num-draft-tokens 4`
  with it.
- `--drafter-attention-backend mha` runs the released draft's sliding-window
  GQA layers, causally within the block and under KVP. For more information,
  see [Use the released DSpark draft](#use-the-released-dspark-draft).
- Prefill CUDA graphs replay under KV parallelism too, with the DSA attention
  and the KV history gather at eager breaks. `--prefill-graph-max-tokens 3072`
  captures only chunks of up to 3072 new tokens; longer chunks run faster
  eager. `--prefill-graph-capture-token-sizes` captures 6 buckets
  instead of the default ladder's 44, which reserves about 10 GB per GPU at
  startup and leaves too few KV cache blocks with KV parallelism at a
  1M-token context.
- A PD prefill server with layerwise KV transfer (the default
  `--disaggregation-layerwise-interval 1`) replays these graphs only with
  `--enable-layerwise-prefill-graph`. On MI355X with TP8 and KVP8, it cut
  prefill steps of 800 to 2,048 new tokens by 23% to 48%. The graphs reserve
  about 2.8 GB per GPU out of the KV cache, which was about 9% of a prefill
  server's KV cache at `--gpu-memory-utilization 0.88`. See
  [Review DSA and MoE behavior](#review-dsa-and-moe-behavior).
- `GPU_MAX_HW_QUEUES=2` gives each stream priority one hardware queue per
  compute pipe. With ROCm's default of 4, two queues share a pipe, so
  prefill's high-priority side kernels can wait behind the forward's GEMMs.
- `--enable-startup-requests` has the engine serve a few requests of its own
  before it reports ready, so eager prefill and the request bookkeeping are
  compiled before the first client request instead of during it.
- `--disable-kvstore` turns off the host-memory KV tier; prefix caching on
  the GPU stays on.
- The Kimi-K3 AMD note on greedy sampling applies.

### Tune AMD serving for agentic concurrency

For multi-turn agentic traffic with long cached prefixes, select the
**DSpark draft, agentic** or **DFlash2 draft, agentic** configuration in the
builder, and then your **Agentic concurrency**. These commands follow the
[InferenceX Kimi K3.1 Pro MI355X recipes](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/kimik3.1/tokenspeed/mi355x-fp4).
They serve text requests (`--language-model-only`) with attention and MoE TP8
and EP1, a 1,048,560-token context, 8192-token prefill chunks, and real
verification: the `triton` sampler with speculative sampling and block
verification.

| Concurrency | KVP / DCP | `--max-num-seqs` | DSpark drafts | DFlash2 drafts | `--prefill-decode-interval` | `--prefill-decode-min-interval` | Other |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 1 | 7 | 7 | 0 | 0 | no prefill graphs, no host KV tier |
| 4 | 1 | 2 | 7 | 7 | 0 | 0 | no prefill graphs, no host KV tier |
| 8 | 8 | 8 | 7 | 5 | 64 | 0 | |
| 16 | 8 | 8 | 5 | 5 | 80 | 8 | |
| 24 | 8 | 12 | 5 | 5 | 64 | 24 | short prefill first |
| 32 | 8 | 16 | 5 | 4 | 64 | 24 | short prefill first, mixed batches |
| 48 | 8 | 48 | 5 | 5 | 80 | 4 | mixed batches |

- Decode graphs are captured up to `--max-num-seqs`, and a cap below the
  concurrency queues the extra sessions.
- From a concurrency of 8, the host KV tier holds 128 GB per GPU
  (`--kvstore-size 128`). `HSA_USERPTR_FOR_PAGED_MEM=0` makes `hipHostMalloc`
  take that pinned memory from the amdgpu GTT pool instead of registering
  pageable memory page by page, which can take longer than the distributed
  startup timeout. The GTT pool is about half the node's memory, so keep the
  eight GPUs' host tier below it. At a concurrency of 1 or 4, the GPU KV pool
  already holds the sessions' prefixes, so the commands pass
  `--disable-kvstore`.
- With an interval of N, the scheduler runs up to N decode rounds after each
  prefill chunk. `--prefill-decode-min-interval` keeps at least that many
  decode rounds after every chunk, also for a prompt that has waited the full
  interval. `--enable-short-prefill-first` admits prompts with less uncached
  work first, and `--enable-mixed-batch` lets prefill and decode share an
  iteration. The caps keep decode batches small and the intervals keep prefill
  from interrupting decode; both lower TPOT at the cost of time to first
  token.
- The DFlash2 draft is a five-layer MLA stack served through
  `--drafter-attention-backend mla`. Its commands use
  `--gpu-memory-utilization 0.92`, and 0.95 at a concurrency of 1 or 4.

For prefill/decode disaggregation across MI355X nodes with Mooncake KV
transfer, see the
[InferenceX multi-node recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokenspeed/mi355x-fp4/agentx),
which lists the prefill and decode server flags for each node layout.

## Review DSA and MoE behavior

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
- The DSA layers run attention TP only; TokenSpeed refuses the Kimi-K3 QKV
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

The released Kimi-K3.1 DSpark draft (`Inferact/Kimi-K3.1-Pro-DSpark`) is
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
Kimi-K3's draft, it attends causally within its block (its configuration sets
`dflash_config.causal`). `--drafter-attention-backend tokenspeed_mla`, `mla`,
and `gluon` run causal blocks; `mla` and `gluon` also run them under KVP. The
other MLA drafter backends refuse the draft at startup.

## Send requests with an XTML encoder

If your checkpoint has a Python XTML encoder and no Jinja chat template, use
its tokenizer's `apply_chat_template` to encode messages. Pass the token IDs
as `input_ids` to the native `/generate` endpoint.

## Verify the server

After any launch, run the builder's verification request, which queries the
gateway's readiness endpoint. If you changed the HTTP address, replace
`127.0.0.1:8000` with your server's address.

The endpoint returns HTTP `200 OK` after the engine registers, and
`curl --fail` exits with status `0`. The startup log also prints
`ts serve ready on ...`. For API requests that take a model name, use
`kimi-k3.1`.
