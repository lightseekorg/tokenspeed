# DeepSeek-V4.1-Flash

This recipe serves DeepSeek-V4.1-Flash (`deepseek_v41`) and covers its MoE,
speculative decoding, and Engram table settings.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- Use one of the following hardware and checkpoint configurations:
  - GB300, B300, or MI355X: eight GPUs for the baseline
    `--tensor-parallel-size 8` command and access to
    `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
  - GB200: the [agentic configurations](#serve-agentic-traffic-on-gb200) and
    access to `deepseek-ai/DeepSeek-V4.1-Flash`. Prefill/decode
    disaggregation also needs RDMA between the trays and Mooncake on every
    tray.
  - Vera Rubin: one tray for the
    [agentic configuration](#serve-agentic-traffic-on-vera-rubin) and access
    to `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
  - MI355X: four GPUs for the
    [agentic configuration](#serve-agentic-traffic-on-mi355x) and access to
    `deepseek-ai/DeepSeek-V4.1-Flash`.

## Launch the server

Select your hardware and the features you need.

<RecipeBuilder :models="['deepseek-v4-1-flash']" />

The target LM head masks BOS, PAD, and the image control and placeholder
token IDs `0, 2, 129262..129264` to `-inf` before sampling, fused argmax,
speculative verification, and target-side logprob scoring. Draft proposals
are unchanged. To allow these tokens, turn on **Allow masked token IDs**,
which passes `--disable-deepseek-v41-token-blacklist`.

## Serve agentic traffic on GB200

The GB200 commands are
[agentic configurations](models.md#agentic-configurations) from the InferenceX
DeepSeek-V4.1-Flash
[GB200 recipes](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/dsv41flash/tokenspeed/gb200-fp4/agentx).
Every command serves text requests (`--language-model-only`) with a
1,048,576-token context, same-checkpoint DSpark, and the Engram tables in
host memory on the engines that prefill (`--engram-host-table`).
`TOKENSPEED_DSV41_MQA_REDUCE_DTYPE=bfloat16` and
`TOKENSPEED_PREFILL_INDEX_LOGITS_MB=2048` set the indexer's reduction dtype
and its prefill logits budget.

### Serve on one tray

The **DSpark, Engram tables in host memory** configuration serves one TP4
engine on a GB200 tray with up to four running requests, mixed prefill and
decode batches, and no host KV cache. The gateway runs one in four of the
concurrent sessions at a time (`--max-concurrent-requests` 1, 2, or 3 for 4,
8, or 12 sessions) and queues the rest.

### Serve with prefill/decode disaggregation

The **DSpark, PD disaggregation** configuration is a
[prefill/decode deployment](models.md#prefill-decode-deployments). Each
prefill engine runs on one tray with attention DP4 and EP4, and one decode
engine spans four or eight trays with attention DP and EP over all of their
GPUs. With `--prefill-policy manual`, the gateway keeps a request that carries
a routing key on one prefill rank. SMG reads the key from `x-smg-routing-key`
by default. InferenceX's client sends it in `x-dynamo-parent-session-id` and
`x-correlation-id`, which the gateway reads with `--routing-key-headers`.

The **Node layout and concurrency** option applies the rows of the following
table:

| Layout | Concurrency | Decode DP and EP | Decode `--max-num-seqs` | Decode extra slots | DSpark steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 prefill + 8 decode trays | 3,456 | 32 | 576 | 18 | 5 |
| 3 prefill + 4 decode trays | 3,456 | 16 | 768 | 48 | 5 |
| 4 prefill + 4 decode trays | 4,992 | 16 | 1,280 | 80 | 4 |
| 5 prefill + 4 decode trays | 6,720 | 16 | 2,048 | 128 | 3 |

- A prefill engine prefills in 32,768-token chunks, captures prefill graphs
  up to 8,192 tokens, and keeps a 120 GB host KV cache per GPU with
  `write_back`.
- A decode engine runs the `mega_moe` MoE backend with expert load balancing
  (`--enable-eplb`) and one redundant expert per GPU, without prefill graphs,
  a prefix cache, or a host KV cache. Its GPUs share the Engram tables
  through `--engram-group-store`; see
  [Share Engram tables](#share-engram-tables). It captures decode graphs up
  to the extra slots (`--disaggregation-decode-extra-slots`) that hold
  requests whose KV is still arriving.
- At 4,992 and 6,720 sessions, both roles run fewer DSpark steps and set the
  DSpark block size to match (`--hf-overrides '{"dspark_block_size":N}'`).
- To select RDMA devices explicitly, set `DISAGGREGATION_IB_DEVICE`, for
  example to `mlx5_0,mlx5_1,mlx5_2,mlx5_3` to keep transfers on the
  InfiniBand fabric. Automatic discovery also includes Ethernet RNICs, which
  can pair RoCE and InfiniBand endpoints that can't connect.

## Serve agentic traffic on Vera Rubin

The **DSpark, Engram tables in HBM** configuration serves one TP4 engine on a
Vera Rubin tray with up to 16 running requests, mixed prefill and decode
batches, and no host KV cache. Its settings are tuned on SWE-smith multi-turn
sessions with 50,000-token first turns, at 1 to 16 concurrent requests.

- The Engram tables stay in HBM, which is faster than `--engram-host-table`
  at one request.
- 32,768-token prefill chunks. A 65,536-token chunk runs out of HBM.
- With `--prefill-decode-interval 8`, up to 8 decode rounds run after each
  prefill chunk. An interval of 24 is about 5% faster at 16 concurrent
  requests and slower at 4.
- DSpark runs 7 steps with a matching block size
  (`--hf-overrides '{"dspark_block_size":7}'`). Longer blocks are slower.

The command samples greedily, so requests' `temperature`, `top_p`, and `top_k`
are ignored. To sample with them, turn on **Sampling parameters**, which
passes `--sampling-backend flashinfer` and is 2% to 8% slower at one or two
requests.

## Serve agentic traffic on MI355X

The **DSpark, decode monokernel** configuration serves one TP4 engine on four
MI355X GPUs. Its settings are tuned on the InferenceX AgentX benchmark at 64
concurrent sessions:

- Up to 64 running requests, with a decode graph for each batch size from 1 to
  32 and for 48 and 64.
- `--decode-monokernel` runs each decoder layer as persistent kernels on
  gfx950 in decode steps of up to 12 token rows (2 requests of 6 DSpark verify
  rows). Larger steps take the regular path, which is faster from 3 requests
  on at TP4.
- `--deepseek-v41-indexer-query-parallel-size 4` splits the long-prefill
  indexer's query projections and scoring over the four attention ranks. The
  KV cache stays replicated.
- 16,384-token prefill chunks. `--chunk-prefill-kv-size 1310720` caps the KV,
  cached prefixes included, that one prefill batch reads.
- With `--prefill-decode-interval 48`, up to 48 decode rounds run after each
  prefill chunk. A longer interval raises the running requests' tokens per
  second at the cost of a later first token for new requests.

The command samples greedily, the AMD default, so requests' `temperature`,
`top_p`, and `top_k` are ignored.

### FP8 prefill attention on MI355X

On MI355X, a rank that holds 64 or 128 query heads, as each rank does with
attention data parallelism, runs prefill attention with FP8 matrix multiplies:
it keeps an E4M3 copy of its prefill KV workspace, rounds each query head and
the softmax weights to E4M3, and accumulates in FP32. At a 32,768-token prefill
step of 8 requests, the attention takes 0.61 of the BF16 attention's time on
compressed layers and 0.52 on window-only layers. The copy adds half the BF16
workspace's bytes, 2 GiB per GPU at a 1,048,576-token context with 8,192-token
prefill chunks, which the KV cache gives up. Ranks with fewer heads, such as
the TP4 configuration above with 16, keep BF16. To keep BF16 attention and
drop the copy, set `TOKENSPEED_DSV41_PREFILL_FP8=0`.

## Prefix replay and prefill graphs

DeepSeek-V4.1 runs on its own FlatKV attention backend with a four-group KV
cache: the global KV chains, the SWA rows, and the compressor tails. The SWA
and compressor-tail groups never enter the prefix cache. A prefix hit
re-feeds the cached prefix's last 128 tokens, so the model regenerates them
into the request's own pages. For more information, see
[bounded replay](../design/scheduler.md#13-bounded-replay).

The scheduler requires `--chunked-prefill-size` of at least that 128-token
window plus one prefix page. `usage.prompt_tokens_details.cached_tokens`
reports the hit through the end of the replayed window. Under prefill/decode
disaggregation, the prefill node replays on its own prefix hits and ships each
group's retained tail. Even on one machine, let Mooncake pick an RDMA
transport rather than forcing the intra-node NVLink one.

The encoder and the CED decoder (layers 20 to 39) use separate prefill
graphs:

- `--prefill-graph-capture-token-sizes` sets the encoder buckets in input
  tokens. All encoder sizes share one set of decoder buckets.
- `--prefill-graph-decoder-capture-token-sizes` sets exact retained-row
  capacities for the decoder.
- `--disable-prefill-graph` disables both.

For more information, see
[prefill graphs around a row narrowing](../design/unified_path.md#prefill-graphs-around-a-row-narrowing).

## Tune Hopper MXFP4 MoE kernels

On Hopper, `auto` runs the routed MXFP4 experts on FlashInfer's CUTLASS
mixed-input grouped GEMM instead of Marlin, which scales linearly with the
token count. The following times, in microseconds, cover one MoE layer on one
EP8 rank of an H20 with CUDA graph replay:

| Tokens per MoE call | CUTLASS W4A16 | Marlin W4A16 | CUTLASS W4A8 |
| --- | ---: | ---: | ---: |
| 96 | 502 | 656 | 282 |
| 192 | 621 | 1,552 | 338 |
| 576 | 671 | 2,855 | 380 |
| 8,192-token prefill chunk | 4,517 | 7,999 | 2,195 |

- Startup autotunes the kernel, which takes about five minutes on H20.
  `--disable-autotune` loads a matching persistent cache and uses heuristic
  tactics for uncovered shapes, which is fine for bring-up. Prefill and
  decode roles keep separate caches. Pipeline-parallel launches skip tuning
  but can reuse a cache from a full-model run with the same engine role,
  parallel layout, and environment.
- `--moe-mxfp4-fp8-activation` switches to the W4A8 variant with FP8
  activations. It is about 1.8 times faster, at a few percent of relative
  error on the expert outputs. Confirm the served model on GSM8K or a similar
  check before you rely on it.
- `--moe-backend marlin` keeps the previous kernel. DeepEP all-to-all layouts
  and Kimi K3's SiTU experts require it.

## Enable DSpark speculative decoding

Turn on **DSpark speculative decoding** (`--speculative-algorithm DSPARK`)
to use the draft weights in the target checkpoint. The draft seeds its
context windows from the decoder's kept rows and uses the first sampled
token to propose a block when the prompt completes. For PD, run matching
versions and block widths on both roles. The first block travels with its
[proposal distributions](../configuration/speculative-decoding.md#dense-proposals-across-pd)
so Decode can verify it on its first step.

Fixed-width sampling supports attention TP greater than one with
`--sampling-backend` set to `flashinfer`, `flashinfer_full`, or `sonic`.
[Block verification](../configuration/speculative-decoding.md#block-verification-experimental)
requires `flashinfer`.

## Adaptive DSpark verification

This section configures adaptive verification for a supported DeepSeek V4.1
DSpark deployment, estimates its startup costs, and verifies its runtime
behavior. Adaptive verification selects a query budget using draft
confidence and measured graph costs. It keeps the normal token acceptance
checks and can use full verification when shortening is not beneficial.

The controller owns completed N-2 request feedback, in-flight copies and measured
costs keyed by graph replay variant. Slot reuse invalidates feedback; weight
replacement invalidates costs. DP peers agree one physical query capacity using
host metadata, including idle ranks, while each rank allocates its own prefixes.
The CSR layout maps packed input rows to fixed-width candidates; padding earns
no reward. Candidate and accepted-output storage retain their original widths.

The DSpark drafter owns the controller, device budget buffers and verification
allocation graphs in `_verify_budget_graphs`.
The controller contains only host policy, costs and feedback; it retains neither
the drafter nor allocation callbacks. The drafter uploads the selected budget
and publishes its device layout directly. Dropping the last drafter reference
releases these allocation graphs without waiting for cyclic garbage collection.
Pending feedback owns only its copy storage and buffer ring, which never point
back to the drafter or controller.

### Prerequisites

Before enabling adaptive verification, configure the deployment as follows:

- Use a native DeepSeek V4.1 DSpark model with
  `--speculative-algorithm DSPARK`. Other DSpark models don't support adaptive
  verification or DP-local CUDA graphs.
- Enable CUDA graphs and set `--disable-prefill-graph`. Don't use
  `--enforce-eager`.
- Keep pipeline parallelism (PP), KV parallelism (KVP), decode context
  parallelism (DCP), and query context parallelism (QCP) at 1. Disable DP
  sampling and head TP, and set LM-head TP equal to attention TP.
- Use real chain acceptance with TP synchronization. Synthetic acceptance,
  speculative draft trees, and `--full-vocab-top-k` are unsupported.
- For sampled verification, use NVIDIA SM90 or newer and attention TP1. Keep
  `--speculative-rejection-sample-method standard`, which is the default.

### Enable adaptive verification

1. Add the options for your sampling mode to the existing `ts serve` command.
   Keep the existing model, draft, and parallelism arguments. Replace `4` with
   the positive integer local batch threshold that you want, or omit
   `--dsv41-dspark-min-batch-size` to use the default of `32`.

   For greedy sampling, add:

   ```bash
   --speculative-algorithm DSPARK --sampling-backend greedy \
   --disable-prefill-graph --enable-dsv41-adaptive-dspark \
   --dsv41-dspark-min-batch-size 4
   ```

   Greedy sampling uses one-hot proposals and the target argmax.

   For sampled verification, add:

   ```bash
   --speculative-algorithm DSPARK --sampling-backend flashinfer \
   --enable-dsv41-adaptive-dspark \
   --sampling-stream per-request --disable-prefill-graph \
   --dsv41-dspark-min-batch-size 4
   ```

   In a prefill/decode (PD) deployment, add the sampled options to the decode
   worker only. The prefill worker retains its existing configuration.

2. Start the server and wait for CUDA graph capture and startup profiling to
   finish. No calibration dataset is required. Extra graph captures and
   profiling can increase startup time and graph memory use; see
   [Capture and startup overhead](#capture-and-startup-overhead) and
   [Startup costs and cache](#startup-costs-and-cache).

The threshold uses actual local batch size, not client concurrency. With shared
graph capacities, adaptation is permitted when the largest actual local batch
among attention ranks reaches the threshold. With DP-local graphs, each rank
uses its own actual batch size. For balanced DP8, client concurrency 32 gives
local batch size 4. For TP8 with DP1, client concurrency 32 gives local batch
size 32. Reaching the threshold permits adaptation but doesn't guarantee that
the service selects a shorter graph.

### Runtime requirements

Adaptive selection requires a globally decode-or-idle step. Mixed
prefill/decode steps retain the existing full-width path. With shared graph
capacities, DP ranks share a physical graph capacity even when their actual
request counts differ, including empty ranks. The shared V4.1 target-model DP
fixes also apply without adaptive verification; fused EP retains its own
dispatch/count exchange.

Missing confidence feedback or unavailable cost coverage selects full
verification. There is no online exploration or per-step timing calibration.
Confidence feedback is updated asynchronously, and weight reload invalidates
the costs.

#### Sampled verification behavior

With adaptive FlashInfer, the draft applies the request's temperature, top-k,
and top-p filters and records its proposal distributions in `RuntimeStates`.
After a PD handoff, Decode uses these distributions to verify the transferred
block on its first step. If the request needs more tokens and the distributions
are missing, Decode aborts the request. Retraction carries the recorded
distributions with the existing slot state.

Both full-width and packed execution use the same verifier. It accepts a
proposal with probability `min(1, p(token)/q(token))`, samples a rejection from
`max(p - q, 0)`, and samples the final bonus from `p`. A zero residual mass
fails closed to the lowest-index target argmax. Probability preparation uses the existing
FlashInfer temperature and sequential top-k/top-p renormalization. The CuTe
kernels consume packed probability rows without expanding them to the original
fixed-width target tensor.

Random draws use request seeds, positions, and separate Philox namespaces for
draft, acceptance, rejection, and bonus. They don't consume the legacy
per-round coin buffers. The stream is stable under batch reordering, but isn't
bitwise identical to DeepInfer's TileLang RNG or the native FlashInfer stream.
For the counter definition and floating-point sampling contract, see the
[packed probability sampling documentation](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/README.md).

#### Grammar masks and output logprobs

All three adaptive verifiers (greedy, Sonic chain, and sampled FlashInfer)
support `--grammar-backend xgrammar` and `--enable-output-logprobs`, including
attention DP with DP-local CUDA graphs. The grammar mask is applied before
target argmax or probability filtering; ordinary prefill sampling applies the
same mask. Output logprobs are selected-token FP32 log-softmax values over
those grammar-masked target logits. `--enable-output-cumulative-probs` remains
unsupported and is rejected at startup.

### DP-local CUDA graph capacities

By default, attention-DP ranks retain shared-capacity behavior. To let each
rank choose its decode graph capacity from its own request count, add
`--enable-dp-local-cuda-graph` on an aggregated or decode worker:

```bash
--enable-dp-local-cuda-graph
```

This option has the following additional requirements:

- Use the native DeepSeek V4.1 DSpark drafter.
- Set `--moe-backend mega_moe` for the target. Set
  `--draft-moe-backend mega_moe` for the draft, or omit the draft option to
  inherit the target selection. The legacy `deep_gemm_mega_moe` name is also
  accepted for both.
- Set attention, dense, MoE, and LM-head TP to 1. Don't use head TP, PP, KVP,
  DCP, QCP, or DP sampling.
- Enable CUDA graphs. Prefill-only and encode workers reject the option.

Each rank uses its own actual batch size and omits cross-DP budget agreement.
MegaMoE retains expert communication across ranks, including ranks with no
local requests. An idle rank uses the smallest configured capture bucket,
including custom capture-size lists that omit batch size 1.

Fixed-width greedy and Sonic verification can use this flag independently.
Fixed-width FlashInfer supports DP-local graphs with
`--speculative-rejection-sample-method block` or benchmark-only
`--synthetic-acceptance-length`. For the block verification rule and its
costs, see [Block verification](../configuration/speculative-decoding.md#block-verification-experimental).
Adaptive FlashInfer uses the existing requirements above, including
recorded proposals and the per-request sampling stream. With adaptive DSpark
enabled at attention TP1, DP-local graphs evaluate the budget policy directly
on GPU in `finish_round` (`dsv41.select_verify_budget`) using a 3-`int32`
pinned ring transfer and replay the captured `verify_layout` graph against live
`confidence_scores` without score copies or Gloo collectives. The flag does not
enable adaptive verification by itself. Validate
correctness and performance on the intended workload and hardware.

### Capture and startup overhead

For an eligible local batch size `B` and verify width `W`, adaptive capacities
span `B` to `B*W` in steps of `min(B,16)`, including full capacity. For
example, `B=256` and `W=6` add 80 shortened graphs per sampling variant in
addition to the full-capacity graph. DP8 client concurrency 256 normally
corresponds to local `B=32`, not 256.

Extra captures consume startup time and graph memory. Actual time and memory
depend on the model, hardware, and configured capture ladder. Serving, memory,
and CUDA graph limits still apply.

### Startup costs and cache

After graph capture, the service measures each eligible batch size with
synthetic contexts and disjoint cache blocks. Each uncached eligible
`(batch, capacity, context)` tuple uses two warmup replays and eight measured
replays. A compatible cost cache avoids profiling, not graph capture.

Context endpoints are 8K, 32K, 128K, 512K, and the configured limit, clipped
and deduplicated. Shared-capacity serving selects the interval containing the
largest feedback context bound across active attention ranks, including the
existing lookahead margin. DP-local graphs use each rank's own bound. Mixed
lengths use the selected endpoint's costs; they need not all lie in one
interval. A missing interval or an upper bound beyond the configured limit
retains full verification. Uniform endpoint timings are a representative
estimate for a mixed batch, not a bound on its latency or on the benefit of
shortening.

Wall-clock timings run through GPU completion, use the slowest rank, and
include target verification, sampling, and drafting. Shortened verification
also uses the serving budget policy and DP/TP agreement, including host
selection and layout submission. DP-local serving omits cross-DP budget
agreement, but still uses these synchronized, balanced startup measurements as
a cost estimate. The native full-width tier omits budget selection. Metadata
preparation, barriers, cache initialization, and post-graph feedback
collection/publication are excluded, including `finish_round`'s pinned D2H
copies and events. At the position limit, profiling reserves space for the
following draft block.

Costs are cached in the following directory:

```text
$XDG_CACHE_HOME/tokenspeed/adaptive-dspark
```

If `XDG_CACHE_HOME` is unset, the root is `~/.cache`. This is a disk cost
cache, not a prefix/KV cache or a setting for all compiler caches. Compatible
entries are reused; hardware, model, topology, graph, or software changes can
invalidate them. Regions without enough cache capacity or valid samples are
skipped. The identity includes the output-logprob mode and independent draft
checkpoint path, revision, and local weight file metadata. The cache stores an
identity digest and measurements rather than raw runtime or environment
settings. Older cache formats are misses; existing files aren't rewritten or
deleted during loading.

### Verification layout

A captured Triton kernel assigns per-request prefix lengths and builds packed
row indexes and CSR boundaries. Ties preserve request/token order. Under
attention DP, it reads current GPU confidence by request slot and uses
historical scores when a current row is non-finite. A device-resident live
request count excludes padding from draft allocation. Padding keeps one
physical anchor for existing CSR and sampling conventions; its state writes
use the runtime's dummy slot and its outputs are discarded. Budget rewards
count real requests only, while costs use the selected physical graph
capacity.

The packed row indexes also gather the request-major xgrammar bitmask into the
target-logit order before sampling. Acceptance indexes retain the normal flat
`request * width + column` layout. To score an emitted token's output logprob,
the sampler subtracts that request base and adds the request's CSR start; it
never indexes the packed tensor with the flat acceptance index directly. An
unused `-1` tail entry scores against the request's anchor and is excluded
from the emitted output by its accepted length.

Shared-capacity graphs require all ranks, including idle ranks, to participate
in the same host budget agreement. DP-local graphs select independently.

The kernel requires:

- GPU inputs with unit column stride for confidence scores.
- `local_batch_size * (draft_width + 1) <= 4096`.

With five draft tokens, the layout supports up to 682 requests per attention
rank. Larger capture buckets retain native full-width verification and skip
adaptive layout capture; smaller supported buckets remain adaptive. Direct
unsupported layout calls raise an error; there is no production PyTorch
fallback. A PyTorch reference is retained only in tests.

### Verify adaptive behavior

1. Inspect the startup logs. For regions reusing a compatible cost cache,
   confirm that the log reports `Adaptive DSpark loaded` and
   `calibration regions`. For regions that require profiling, confirm that
   `Adaptive DSpark startup profile complete` reports the `local_bs`, `context`,
   `full_ms`, and `adaptive_ms` fields.
   `Adaptive DSpark startup profile unavailable` means that the affected region
   retains full verification.

2. Generate decode-only traffic that reaches the configured local batch
   threshold, and then inspect the `Adaptive DSpark budget decisions` log on
   the lead verification rank. The log appears every 1024 eligible decisions
   and keys counts by `(request_capacity, query_capacity, reason)`:

   - `packed` confirms selection of a shortened graph.
   - `full` confirms selection of full verification with available feedback
     and calibration.
   - `feedback_unavailable` indicates missing confidence feedback.
   - `uncalibrated` indicates unavailable cost coverage.

   `context_bounds` spans the available feedback seen so far. Startup clears
   these counters before serving. Steps below admission thresholds aren't
   counted, and the last log can omit up to 1023 trailing decisions. These
   host-only counters don't read GPU tensors or add collectives. With DP-local
   graphs, each rank records its own decisions.

3. Compare paired application measurements with adaptive verification enabled
   and disabled on the intended workload and hardware. Validate both
   correctness and performance. Synthetic startup timings don't reproduce
   every workload's routing, acceptance, or memory locality, so startup logs
   alone don't demonstrate a serving benefit.

## Share Engram tables

DeepSeek-V4.1 instances in one NVLink domain can share the two immutable
Engram tables through CUDA FABRIC handles. All workers need access to the
same IMEX channel. Sharing requires PP1 and resident weights for the group's
lifetime.

Start every instance with the same checkpoint, revision, Engram table layout,
`--engram-group-size` (the total number of participating GPUs), and an
`--engram-group-store` rendezvous. Choose the rendezvous that fits your
hosts:

- If all hosts share a file system, set `--engram-group-store` to a fresh
  directory on it. For example, two separately launched two-GPU instances
  both take `--engram-group-size 4 --engram-group-store /shared/run-42/engram`.
- Otherwise, use a TCP store server. Before each group launch, start a fresh
  server on the store host, and keep it running until all instances have
  loaded. The store has no authentication and exchanges raw CUDA FABRIC
  handles, so bind it only to a cluster-internal address:

  ```bash
  python -m tokenspeed.runtime.models.engram_group_store --serve 10.0.0.1:29600
  ```

  Then start each instance with
  `--engram-group-store tcp://10.0.0.1:29600`. Replace `10.0.0.1:29600` with
  the store server's address and port.

By default, the table rows occupy HBM. To place each GPU's slice in its host
NUMA memory instead, add `--engram-host-table` on every instance. Each GPU
loads only its own rows from the checkpoint. With
`--load-format runai_streamer`, it range-reads only those rows from a `gs://`
or `s3://` checkpoint.

For both HBM and host NUMA tables, each GPU converts its own rows in place
to the MXFP8 activation format before publication when all instances use
MXFP8 for that layer's WKV input. Lookups then copy the codes and scales
directly. If any instance needs BF16 rows, the group keeps the original
checkpoint representation for that layer.

A store that has admitted a full group rejects later workers. To replace a
worker or reload weights, restart the whole group with a fresh store.

On a multi-node CUDA engine, `--engram-group-size` may also divide the engine
world size (for example, `--engram-group-size 4` on four nodes with four GPUs
each, 16 ranks total) to partition the engine into disjoint contiguous shard
groups. Groups stay within one node when `--engram-group-size` divides the
number of contiguous ranks per node, avoiding cross-node Engram gathers when
GPU HBM fits the smaller shard count. Each subgroup uses its own namespace
inside `--engram-group-store`, so all nodes of one engine can share a single
store server or directory; in sub-engine mode, give each separate engine its
own `--engram-group-store`.

## Serve on Ascend 950

On Ascend 950, the dense target head writes FP32 logits with DeepGEMM, and
each vocabulary shard keeps that precision through masking. The following
settings are specific to Ascend 950:

- **DSpark**: For three proposals per request, use
  `--speculative-algorithm DSPARK --speculative-num-steps 3
  --speculative-num-draft-tokens 4`. Without the widths, the trained
  checkpoint block is the default.
- **Decode attention**: With the
  [Ascend decode wheels](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel-npu/README.md#deepseek-v41-on-ascend-950),
  `TOKENSPEED_DSV41_ASCEND_DECODE_MEGA_ATTN=1` selects page-planar decode
  attention. It requires MXFP8 SWA, NVFP4 compressed KV, unsharded queries,
  head TP 1, and KV parallelism 1.
  `TOKENSPEED_DSV41_ASCEND_DECODE_FUSED_OUTPUT=1` adds the native grouped
  output projection on a supported 32-core partition.
- **Throughput runs**: For accuracy runs, leave
  `TOKENSPEED_DSV41_DECODE_RANDOM_MEGA_GATE` unset to use the model's router.
  For balanced-routing throughput runs, set it to `1`, and calculate output
  throughput from the accepted tokens in the timed window.
- **Engram tables in HBM**: With DeepEP-Ascend, one engine can publish Engram
  row shards to its world HCCL group when all ranks share a scale-up domain.
  Set `--engram-group-size` to the engine world size, for example 8 on one
  host or 64 across eight hosts in one domain. Restart the engine to replace
  the weights.
- **Engram tables in host memory**: Use
  `--engram-host-table --engram-host-table-layout shared`, and omit the HBM
  sharing option. The ranks on a host map one copy of each table. If the
  default shared-memory file system is too small, set
  `--engram-host-table-dir` to a file system with room for the packed
  tables.

## Validation

The CI jobs serve the earlier `deepseek-ai/DeepSeek-V4.1-Flash-1017`
checkpoint: the B200 and AMD GSM8K jobs, the GB300 Slurm 1P1D GSM8K job, and
the manual 1P1D smoke test.

The
[GB300 Slurm 1P1D EvalScope configuration](https://github.com/lightseekorg/tokenspeed/blob/main/test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml)
runs one TP4 prefill engine and one TP4 decode engine on two four-GPU nodes,
with same-checkpoint DSpark, `mega_moe` with expert parallelism,
host-resident Engram tables, and Mooncake transfer after the completed
prompt. It requires a GSM8K accuracy of at least 0.90 on 100 samples with
greedy decoding and runs in the GB300 Slurm per-commit workflow. To run only
this case, select its YAML in **Slurm Dispatch**, choose cluster `gb300`, and
optionally provide a pull request number.
