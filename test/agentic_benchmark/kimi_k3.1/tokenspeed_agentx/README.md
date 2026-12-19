# Kimi K3.1 Pro AgentX benchmarks

Replays the full AgentX trace against either deployment below, using the same
`agentx_client.sh` and `bench_agentx.sh`. Use four-GPU GB300 nodes in one NVLink
domain.

| Deployment | Server launcher | GPUs / nodes | Default concurrency |
| --- | --- | --- | --- |
| DWDP16 prefill + DEP16 decode | `serve_dwdp16_dep16.sh` | 32 / first eight nodes | 512 |
| Standalone DCP8 | `serve_dcp8.sh` | 8 / first two nodes | 64 |

For more deployment options and the latest performance-tuned configurations, see
[TokenSpeed’s Kimi K3.1 AgentX recipes on InferenceX](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokenspeed/gb300-fp4/agentx).
For the corresponding concurrency settings, search for `kimik3.1-fp4-gb300-tokenspeed`
in [`nvidia-master.yaml`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/configs/nvidia-master.yaml).

The PD deployment has 16 attention-DP prefill workers with dense and routed-expert
weight sharing, followed by 16 attention-DP / MoE EP16 decode workers. Decode
uses TP4 for the LM head, QKV/output projections and shared experts. The
standalone deployment is one TP8/KVP8/DCP8 worker with MoE TP8/EP1 and DP1;
it is not a separate prefill engine plus multiple decode engines.

| Setting | DWDP16 + DEP16 | Standalone DCP8 |
| --- | --- | --- |
| Prefill budget / chunk yield | 32K / 8K tokens | 16K-token prefill chunks |
| Maximum sequences | P: 512 global (32/rank); D: 640 global (40/rank) | 128 |
| Extra decode resident slots | 4 per attention-DP rank | Not a disaggregated decoder |
| Decode graph sizes | 1–40 per attention-DP rank | 1–128, explicit capture cap 128 |
| GPU memory utilization | P: 0.90; D: 0.945 | 0.90 |
| Host cache | Shared L2, 16 providers, 6,180 GB total | Local L2, 170 GB/rank, 1,360 GB nominal total |
| Retraction snapshot reserve | 8 GB of host memory per decode GPU | N/A |
| Throwaway top-k | CuTeDSL on eligible prefill batches | Disabled |

DCP8 disables graph padding. Both use DSA with MXFP4 index keys and BF16 logits,
FP32 KDA state, and K3.1 decode history capacity 16. Sampled DSpark is
**5/1/6** (steps / top-k / verify width), with forced acceptance length **3.671**
for performance measurement. Requests use temperature 1.0, top-p 0.95 and
top-k −1. Servers choose random startup seeds. The client trace seed stays at 42.

PD startup runs the shared-L2 owner and gateway first, then the engines. Only
after target/draft weights and decode graphs finish loading does the launcher
release clean checkpoint file pages from the page cache and start the providers.
It then waits for provider joins, scheduler initialization and a chat smoke
request. DCP8 starts no shared-L2 services. Its reported Host capacity comes
from actual rank allocation logs; nominal pool sizes are rounded to cache blocks.

## Revisions

| Component | Source / pin |
| --- | --- |
| TokenSpeed and server dependencies | This checkout; install its runtime, kernel and engine packages |
| InferenceX | [SemiAnalysisAI/InferenceX](https://github.com/SemiAnalysisAI/InferenceX) `8a4399800362674881c466f5e3cd32218d3c9181` |
| Client | `agentx-harness==1.0.14` |
| Target | `moonshotai/Kimi-K3.1-Pro` `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| Draft | `Inferact/Kimi-K3.1-Pro-DSpark` `46ea9cb020652016de0d6e60ee6e4510fd6ec986` |
| Trace | `semianalysisai/cc-traces-weka-062126` `23f152f6f0f9399a85901b89a6458def0ef16729` |

## Prepare the image and data

Use an existing allocation. Run installation inside a compute container and
use shared, absolute paths without spaces, mounted identically on all selected
nodes. Start from the runner image named by this checkout's
[`docker/Dockerfile.nvidia`](../../../../docker/Dockerfile.nvidia), then save the
prepared image for every node:

```bash
export SOURCE_ROOT=/path/to/tokenspeed SHARED=/path/to/shared
RUNNER_BASE_IMAGE=$(awk '$1 == "FROM" {print $2; exit}' "$SOURCE_ROOT/docker/Dockerfile.nvidia")
srun --jobid=YOUR_HELD_JOB_ID --overlap --nodes=1 --ntasks=1 --pty \
  --container-image="$RUNNER_BASE_IMAGE" \
  --container-mounts="$SOURCE_ROOT:$SOURCE_ROOT,$SHARED:$SHARED" \
  --container-workdir="$SOURCE_ROOT" --container-remap-root --no-container-mount-home \
  --container-writable --container-save="$SHARED/kimi-k3.1-agentx.sqsh" bash
```

Inside that container, install from the checkout using the existing Python
environment. Keep the Rust toolchain on shared storage:

```bash
BUILD_ROOT="$SHARED/build"
export PIP_BREAK_SYSTEM_PACKAGES=1
apt-get update && apt-get install -y --no-install-recommends \
  libssl-dev libopenmpi-dev libnuma1 pkg-config
export RUSTUP_HOME="$BUILD_ROOT/rustup" CARGO_HOME="$BUILD_ROOT/cargo"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
source "$CARGO_HOME/env"
python3 -m pip install cmake ninja
MAX_JOBS=16 FLASHINFER_CUDA_ARCH_LIST=10.3a TOKENSPEED_KERNEL_BACKEND=cuda \
  python3 -m pip install "$SOURCE_ROOT/tokenspeed-kernel/python/" --no-build-isolation
WORKSPACE="$SOURCE_ROOT" bash "$SOURCE_ROOT/test/ci_system/install_tokenspeed_engine.sh"
python3 -m pip install "$SOURCE_ROOT/python" --no-build-isolation

CLIENT_ROOT="$SHARED/agentx-client"
mkdir -p "$CLIENT_ROOT"
git clone https://github.com/SemiAnalysisAI/InferenceX.git "$CLIENT_ROOT/inferencex"
git -C "$CLIENT_ROOT/inferencex" checkout 8a4399800362674881c466f5e3cd32218d3c9181
python3 -m pip uninstall -y aiperf
python3 -m pip install 'agentx-harness==1.0.14'
python3 -m pip install 'prometheus-client==0.26.0'
```

`agentx-harness` supplies the `aiperf` Python package, so do not retain the
separate upstream `aiperf` distribution. No client venv or source patches are
used. AgentX 1.0.14 declares `prometheus-client~=0.23.1`, while TokenSpeed needs
`>=0.26,<0.27`; retain 0.26.0 for TokenSpeed. `pip check` reports this metadata
mismatch. The client invokes the installed `agentx` CLI and the pinned
InferenceX reporting modules directly, avoiding InferenceX runtime bootstrap.

In the same container, download the pinned snapshots and populate the offline
trace cache:

```bash
MODEL_CACHE="$SHARED/hf-cache/hub"
hf download moonshotai/Kimi-K3.1-Pro \
  --revision d9e99b0792a5e93b78ea9bea62a68167e36ddd9e --cache-dir "$MODEL_CACHE"
hf download Inferact/Kimi-K3.1-Pro-DSpark \
  --revision 46ea9cb020652016de0d6e60ee6e4510fd6ec986 --cache-dir "$MODEL_CACHE"
MODEL_PATH="$MODEL_CACHE/models--moonshotai--Kimi-K3.1-Pro/snapshots/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e"
DRAFT_MODEL_PATH="$MODEL_CACHE/models--Inferact--Kimi-K3.1-Pro-DSpark/snapshots/46ea9cb020652016de0d6e60ee6e4510fd6ec986"
TOKENIZER_PATH="$SHARED/kimi-k3.1-tokenizer"
mkdir -p "$TOKENIZER_PATH"
cp -L "$MODEL_PATH"/*.py "$MODEL_PATH"/*.json "$MODEL_PATH"/tiktoken.model "$TOKENIZER_PATH/"

CLIENT_CACHE="$SHARED/client-cache"
hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 \
  --revision 23f152f6f0f9399a85901b89a6458def0ef16729 --cache-dir "$CLIENT_CACHE/hub"
HF_HUB_CACHE="$CLIENT_CACHE/hub" HF_DATASETS_CACHE="$CLIENT_CACHE/datasets" python3 -c \
  "import datasets; datasets.load_dataset('semianalysisai/cc-traces-weka-062126', revision='23f152f6f0f9399a85901b89a6458def0ef16729')"
```

The tokenizer copy must contain real files: its custom code imports sibling
modules, which cannot be resolved through Hub-cache blob symlinks. Exit the
container to save the image. Reuse these same model, tokenizer and client-cache
paths in the launch shells below.

## Serve, then benchmark

From this directory, choose one server launcher and keep it in the foreground:

```bash
SERVER_SCRIPT=serve_dwdp16_dep16.sh # or serve_dcp8.sh
SLURM_JOB_ID=YOUR_HELD_JOB_ID \
CONTAINER_IMAGE=/path/to/shared/kimi-k3.1-agentx.sqsh CONTAINER_NAME=k31-agentx \
CONTAINER_MOUNTS="/path/to/tokenspeed:/path/to/tokenspeed,/path/to/shared:/path/to/shared" \
MODEL_PATH=/path/to/pinned/target/snapshot \
DRAFT_MODEL_PATH=/path/to/pinned/draft/snapshot \
TOKENIZER_PATH=/path/to/shared/kimi-k3.1-tokenizer \
bash "$SERVER_SCRIPT"
```

The launcher prints a run directory containing `endpoints.env`, which supplies
the served model, API and metrics URLs, deployment geometry and Host-cache
capacity. Interrupting the launcher stops only its own Slurm steps. Pyxis
reuses a named container even if `CONTAINER_IMAGE` changes; use a new container
name after rebuilding the image.

The PD launcher starts two shared L2 providers per node on separate CPU and
NIC pairs. The owner uses `--headroom-lcm-blocks 0`. The head node also runs
the gateway and client, so it contributes less host memory.

| Node role | Nodes | GB per provider | Total GB |
| --- | ---: | ---: | ---: |
| Prefill head | 1 | 350 | 700 |
| Other prefill | 3 | 415 | 2,490 |
| Decode | 4 | 373.75 | 2,990 |

These are decimal GB. Adjust `PROVIDER_BYTES` in `serve_dwdp16_dep16.sh` to
fit the host memory available on each node. The launcher uses those same
budgets to report `KV_OFFLOAD_DRAM_SIZE`. Placement assumes 144 CPU cores and
four NICs per node. `DISAGGREGATION_IB_DEVICE` selects the P/D transfer NICs.

From another shell in this directory, run the shared benchmark command:

```bash
SLURM_JOB_ID=YOUR_HELD_JOB_ID \
CONTAINER_IMAGE=/path/to/shared/kimi-k3.1-agentx.sqsh CONTAINER_NAME=k31-agentx \
CONTAINER_MOUNTS="/path/to/tokenspeed:/path/to/tokenspeed,/path/to/shared:/path/to/shared" \
SERVE_DIR=/path/printed/by/server \
CLIENT_ROOT=/path/to/shared/agentx-client CLIENT_CACHE=/path/to/shared/client-cache \
bash bench_agentx.sh
```

Each point uses **3,600 seconds of scoring**, **10 warmup requests per lane**,
client seed **42**, a 300-second inter-turn idle cap, a 1,800-second warmup grace
period and a **900-second benchmark grace period**. Edit the deployment's
concurrency list in `bench_agentx.sh` to change the sweep. Before every point,
the runner waits for idle engines and flushes Device/local Host caches; PD also
clears shared L2. It waits up to 1,800 seconds for drain after each point. The
client step uses eight CPU cores and an 8,400-second outer timeout. Power
collection is disabled, and launchers install no packages.

## Outputs and reporting

Server logs, startup/readiness records and `endpoints.env` are under
`outputs/serve_*/`. Benchmark results are under
`outputs/agentx_<timestamp>/c<N>/`: `inferencex_result.json` is the native report,
`aiperf_artifacts/` holds client exports, and `client-command.txt` records the
replay arguments.

Both deployments collect server metrics through the native TokenSpeed adapter.
PD scrapes all prefill nodes on port 19090 and decode nodes on 19091, with role
labels; DCP8 scrapes its head on port 8010. Official output TPS/GPU divides by
**32 serving GPUs for PD or eight for standalone DCP8** and includes response
drain. P90 user TPS is `1000 / P90(full-response ITL in ms)`, excluding TTFT.
For request cache hits over scoring only, filter `profile_export.jsonl` to
`metadata.benchmark_phase == "profiling"` and divide summed cache-read prompt
tokens by summed prompt tokens.
