# Qwen3.8-Flash-Next NVFP4 agentic benchmark

Run [NVIDIA's NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)
with attention TP4, MoE EP4, three-step MTP, and GPU prefix caching on four Blackwell
GPUs. TokenSpeed must already be installed in the active environment or the
repository's `.venv` / `venv`. Port 8000 must be free.
The launcher requires `ts`, `curl`, and `setsid` in `PATH` and reports missing
commands before preparing assets.

Use the server script and cache settings for the CI run you want to reproduce.

| CI run | Server script | KV cache | Host KVStore |
| --- | --- | --- | --- |
| GB300 manual (launcher default) | [attn_tp4_moe_ep4.sh](tokenspeed/configs/attn_tp4_moe_ep4.sh) | BF16 | Disabled |
| GB200 PR and manual | [attn_tp4_moe_ep4_fp8kv.sh](tokenspeed/configs/attn_tp4_moe_ep4_fp8kv.sh) | FP8 E4M3 | 64 GB per rank, kernel transfers, write-back policy |

The GB300 script shares the sparse indexer's top-k selection across MTP draft
iterations with `index_share_for_mtp_iteration`, uses the ReplaySSM default, and
leaves `--sampling-backend` on the NVIDIA default (`deepinfer`).
The GB200 script also reserves a separate 4 GB per rank for retraction snapshots
and pins `--sampling-backend greedy` because the SWE-Smith replay sends `top_k=1`
greedy requests, avoiding DeepInfer's large-vocabulary (`V=248,320`) single-CTA
low-batch overhead on the GB200 gate.

The checkpoint mixes NVFP4 main-model experts with FP8 MTP experts and PLE
embeddings. The server reads that precision layout from checkpoint metadata;
forcing `--quantization nvfp4` would select the wrong loader.

Run the default GB300 benchmark from the repository root with

```bash
bash test/agentic_benchmark/Qwen3.8-Flash-Next/tokenspeed/agentic_bench.sh
```

The script installs EvalScope in a separate `.venv-evalscope` at the same commit
as the Kimi-K3 benchmark (`acd09b44384d53174768bb1063f675420f76fae9`), downloads
the existing CI SWE-Smith dataset at revision
`2779acd48a05c211f2f82eee71bdbdf688d984ca`, rebuilds its input budgets with
the tested Qwen checkpoint's tokenizer, starts the server, waits for
`/readiness`, warms up, benchmarks, and writes `summary.csv`. It stops the server
and its workers on success, error, or interruption. Dataset downloads are cached.

`tokenspeed/model_config.sh` pins the checkpoint and tokenizer to the same
revision. Preparation downloads tokenizer assets into
`tokenspeed/data/tokenizer/<revision>/`. The engine (`--tokenizer`), gateway
(`--tokenizer-path`), and both EvalScope phases (`--tokenizer-path`) use that
local directory. The model's `--revision` is pinned too.

Conversation order and turn counts match the shared CI dataset. Each source
turn is trimmed using `nvidia/Qwen3.8-Flash-Next-NVFP4` tokenizer revision
`fc694b54fb0174e0913e6adf86691ef85a4ead47`: the first prompt fits 50,000
tokens including the chat template, and later user turns grow that prompt by
at most 800 tokens. Generated assistant history is added during replay.
`prompt_tokens` is recomputed with that tokenizer; runtime input/output counts
come from the server's usage. If usage is unavailable, EvalScope uses the same
local Qwen tokenizer for input/output counting. The original data stays in
`data/source/`.
Cached data is rebuilt when the source, tokenizer, or token budgets change.

## Replay workload

Both configurations warm up on conversations 68–69. EvalScope then advances
the dataset offset by the conversation count at each concurrency level.

Each entry in a sweep pairs a concurrency level with a conversation count and a starting dataset offset.

| Sweep | Concurrency (`BENCH_PARALLELS`) | Conversations (`BENCH_NUMBERS`) | Dataset offsets |
| --- | --- | --- | --- |
| GB300 (default) | 1 / 2 / 4 / 8 / 16 / 32 | 4 / 4 / 4 / 8 / 16 / 32 | 0 / 4 / 8 / 12 / 20 / 36 |
| GB200 | 1 / 8 / 16 / 32 | 4 / 8 / 16 / 32 | 0 / 4 / 12 / 28 |

Each sweep runs once. EvalScope pairs the two lists by position and replays
each conversation with `--multi-turn`, generating 500 tokens per turn with
`ignore_eos=true`. Both servers allow up to 32 sequences, use a 16,384-token
prefill budget and chunk size, and set `TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB=2048`
for the QSA logits workspace.

The launch config leaves reasoning and tool-call parser flags unset. For this
model, `ts serve` defaults the gateway's reasoning parser to `passthrough`,
while the engine's reasoning parser stays unset. Tool-call parsing follows the
gateway default. The benchmark replays conversations and does not execute
generated tool calls.

## Run the GB200 sweep

From the repository root, prepare the assets and start the FP8 KV server in one terminal.

```bash
BENCH_DIR="$PWD/test/agentic_benchmark/Qwen3.8-Flash-Next/tokenspeed"
bash "$BENCH_DIR/prepare.sh"
bash "$BENCH_DIR/configs/attn_tp4_moe_ep4_fp8kv.sh"
```

Once `/readiness` succeeds, run the replay from the repository root in a second terminal.

```bash
BENCH_DIR="$PWD/test/agentic_benchmark/Qwen3.8-Flash-Next/tokenspeed"
SWEEP_DIR=$(mktemp -d "$BENCH_DIR/outputs/reuse_XXXXXX")
BENCH_NAME=attn_tp4_moe_ep4_fp8kv \
BENCH_PARALLELS="1 8 16 32" \
BENCH_NUMBERS="4 8 16 32" \
bash "$BENCH_DIR/run_benchmark.sh" \
    "$BENCH_DIR/.venv-evalscope/bin/evalscope" \
    "$BENCH_DIR/data/agentic_dataset.json" "$SWEEP_DIR"
```

`BENCH_NAME` labels the results and selects the subdirectory that the collector
reads under `$SWEEP_DIR`. The server script determines the KV cache settings.
To replay against a running GB300 server, omit all three `BENCH_*` overrides.

The replay rejects datasets with a different tokenizer revision or token
budgets before sending requests. The replay script leaves the service running.

## Results

The default launcher saves results under `tokenspeed/outputs/<UTC timestamp>_<suffix>/`, including
`server.log`, `warmup.log`, `benchmark.log`, the hidden `.warmup/` directory,
per-concurrency EvalScope JSON/SQLite artifacts, and `summary.csv`.

| CSV column | Definition |
| --- | --- |
| `config` | `BENCH_NAME`, defaulting to `attn_tp4_moe_ep4` |
| `Conc.` | Request concurrency |
| `Latency (tps/user)` | `1000 / TPOT (ms)`; accepts `Avg TPOT (ms)` too |
| `Output Throughput (tok/min/gpu)` | EvalScope **Output Throughput (tok/s)** multiplied by **60** and divided by **4**; output tokens only |
| `Approx Cache Hit` | EvalScope `KV Cache Hit Rate (%)` |
| `Decoded Tok/Iter` | `sum(completion_tokens - 1) / sum(streaming gaps)` over successful requests; `-1` if unavailable |

Output throughput is `sum(completion_tokens) / test_wall_time_seconds * 60 / 4`.
The wall time covers the first request's start through the last completion at
each concurrency level. Input tokens, including cached history, are excluded.

Missing required metrics (including `Failed Requests`), failed requests,
invalid TPOT, or missing concurrency results fail the run.

To rebuild the CSV for [the GB200 sweep](#run-the-gb200-sweep), pass the
original result directory, configuration name, and concurrency levels to the collector.

```bash
python3 "$BENCH_DIR/collect_outputs.py" "$SWEEP_DIR" \
    --config attn_tp4_moe_ep4_fp8kv \
    --expected-concurrencies 1 8 16 32 -o "$SWEEP_DIR/summary.csv"
```

For a default GB300 sweep, set `SWEEP_DIR` to its output directory, omit
`--config`, and use `--expected-concurrencies 1 2 4 8 16 32`.

## CI thresholds

At each configured concurrency, both decode tokens/s/user and output
tokens/min/GPU must reach 90% of their respective `perf_reference` values.

- [GB200 CI](../../ci/perf/qwen3.8-flash-next-nvfp4-tp4ep4-fp8kv-evalscope-agentic-gb200.yaml)
  checks four levels. Its references are the means from three six-level sweeps.
  The [replay workload table](#replay-workload) shows how the four-level sweep
  changes the conversation offsets at concurrency 8, 16, and 32.
- [GB300 CI](../../ci/perf/qwen3.8-flash-next-nvfp4-tp4ep4-evalscope-agentic.yaml)
  checks all six levels. Its initial references use the four-GPU SM103 measurements in
  [#2216](https://github.com/lightseekorg/tokenspeed/pull/2216), with throughput
  converted to tokens per minute per GPU.
