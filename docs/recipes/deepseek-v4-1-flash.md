# DeepSeek-V4.1-Flash

This recipe serves DeepSeek-V4.1-Flash (`deepseek_v41`) and covers its MoE,
speculative decoding, and Engram table settings.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Getting started](../guides/getting-started.md).
- Use one of the following hardware and checkpoint configurations:
  - GB300, B300, or MI355X: eight GPUs for the baseline
    `--tensor-parallel-size 8` command and access to
    `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
  - GB200: the [agentic configurations](#serve-agentic-traffic-on-gb200) and
    access to `deepseek-ai/DeepSeek-V4.1-Flash`. Prefill/decode
    disaggregation also needs RDMA between the trays and Mooncake on every
    tray.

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

To use same-checkpoint DSpark decoding, turn on **DSpark speculative
decoding**, which adds `--speculative-algorithm DSPARK`. No draft checkpoint
is needed. The draft seeds its context windows from the decoder's kept rows.
For adaptive verification, see
[Adaptive DSpark verification](../guides/dsv41-adaptive-dspark.md).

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

A store that has admitted a full group rejects later workers. To replace a
worker or reload weights, restart the whole group with a fresh store.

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
