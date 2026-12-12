# Kimi K3 AgentX with InferenceX

Runs the full AgentX trace (`weka-062126-full`) through InferenceX and its
AgentX client on two four-GPU GB300 nodes. Server and client run as Slurm steps
in the same named container and use its existing Python environment.

## Prepare

Run preparation from the TokenSpeed repository root inside the compute container.
Use shared, absolute paths without spaces for the repository, client and Hugging
Face cache, and mount them at the same paths on both nodes. The container must
already provide TokenSpeed.

```bash
BENCH_ROOT=/path/to/shared/benchmark
CLIENT_ROOT="$BENCH_ROOT/agentx-client"
mkdir -p "$CLIENT_ROOT"
git clone https://github.com/SemiAnalysisAI/InferenceX.git "$CLIENT_ROOT/inferencex"
git -C "$CLIENT_ROOT/inferencex" checkout 8a4399800362674881c466f5e3cd32218d3c9181
python3 -m pip install 'agentx-harness==1.0.14'
python3 -m pip install 'prometheus-client==0.26.0'

HF_HUB_CACHE="$BENCH_ROOT/hf-cache/hub"
hf download nvidia/Kimi-K3-NVFP4 --cache-dir "$HF_HUB_CACHE"
hf download lightseekorg/kimi-k3-eagle3-mla --cache-dir "$HF_HUB_CACHE"
hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 --cache-dir "$HF_HUB_CACHE"
```

The pinned InferenceX revision includes native TokenSpeed server-metrics support.
The launcher uses the installed `agentx` CLI, then InferenceX's reporting and
validation commands to generate `inferencex_result.json`; no source patches or
client venv are required.

AgentX 1.0.14 declares `prometheus-client~=0.23.1`, while current TokenSpeed
requires `>=0.26,<0.27`. The second install command retains TokenSpeed's required
version, as used in the completed sanity runs. `pip check` will report the AgentX
metadata mismatch.

Reuse these package pins and the same model and dataset revisions across runs.
The launcher installs no packages.

## Run

Edit `CONFIGS`, `CONCURRENCIES`, `DURATION` and `WARMUP_REQUESTS_PER_LANE` near the
top of `agentx.slurm`. The default sweeps TP8/MoE TP8 and TP8/MoE EP8 at
C1/C2/C4/C8/C16 for 3600 seconds per point, with ten warmup requests per lane.
For a short smoke run, select one config, C1, duration 180 and one warmup request.

From the repository root, launch against a held allocation with at least two
four-GPU nodes. The launcher selects the first two nodes for the server and runs
the client on the first selected node:

```bash
SLURM_JOB_ID=YOUR_HELD_JOB_ID \
CONTAINER_IMAGE="$BENCH_ROOT/server.sqsh" CONTAINER_NAME=ts \
CONTAINER_MOUNTS="$BENCH_ROOT:$BENCH_ROOT,$HF_HUB_CACHE:$HF_HUB_CACHE" \
CLIENT_ROOT="$CLIENT_ROOT" HF_HUB_CACHE="$HF_HUB_CACHE" \
bash test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm
```

To submit a new allocation, export the container, client and cache settings and use:

```bash
sbatch --nodes=2 --ntasks-per-node=1 --gpus-per-node=4 --cpus-per-task=64 \
  --exclusive --partition=YOUR_PARTITION --time=16:00:00 --no-requeue --export=ALL \
  --wrap "bash $PWD/test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm"
```

The wrapper preserves the script's repository path when Slurm creates its spool copy.
The mounts must include the repository, client and cache. The prepared client
packages must be installed in the compute container's Python environment.

## Recipe and outputs

Server settings live in `configs/attn_tp8_moe_{tp8,ep8}.sh`. They use EAGLE3
with synthetic acceptance length 3.7, text-only serving, and ports 8000 (API)
and 8010 (metrics). Both configs explicitly capture every decode batch size from
1 through 64 with graph padding disabled. Synthetic output is for performance
measurement.

InferenceX replays recorded assistant responses. Concurrency counts root lanes;
child agents can add concurrent HTTP requests. The server stays alive across
points, and the launcher waits for running and waiting requests to drain between
them. Readiness, replay and draining have timeouts; failures stop the sweep and
clean up its Slurm steps. Power collection is disabled.

Outputs are written under `outputs/agentx_<timestamp>/<config>/`:

- `server.log`: server output and expanded launch command.
- `c<N>/client.log`: client output.
- `c<N>/client/`: native InferenceX/AIPerf artifacts, plots and `inferencex_result.json`.

Native reporting counts one aggregate eight-GPU worker, even though it spans
two physical nodes. DRAM offloading is reported as TokenSpeed Host L2, with total
capacity taken from the ranks' startup allocation logs and rounded to whole GB.

For a request-level cache-hit ratio restricted to the scored window, filter
`profile_export.jsonl` to `metadata.benchmark_phase == "profiling"`, then divide
the sum of `metrics.usage_prompt_cache_read_tokens.value` by the sum of
`metrics.usage_prompt_tokens.value`. The native TokenSpeed adapter reports Device
and Host cache hits separately when the corresponding counters are available.
