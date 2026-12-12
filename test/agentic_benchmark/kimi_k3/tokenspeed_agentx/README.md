# Kimi K3 AgentX benchmarks

Replays the full AgentX trace with one shared client and sweep runner. Choose
one of these server deployments on four-GPU GB300 nodes in one NVLink domain:

| Deployment | Server launcher | GPUs / nodes | Default concurrency |
| --- | --- | --- | --- |
| DWDP16 prefill + DEP16 decode | `serve_dwdp16_dep16.sh` | 32 / first eight nodes | 512 |
| Standalone DCP8 | `serve_dcp8.sh` | 8 / first two nodes | 64 |

The PD server uses 16 attention-DP prefill ranks with routed-expert weight
sharing and a shared Host L2 pool, plus 16 attention-DP / MoE EP16 decode
ranks with TP4 projections and shared experts. The gateway exposes each DP
rank as a worker: 16 prefill and 16 decode workers.

The standalone server uses TP8 / KVP8 / DCP8 with MoE TP8 / EP1 and DP1. It
has one logical worker across two physical nodes and uses local Host L2.
DCP8 allows 128 sequences and captures every decode batch size from 1–128.
DEP16 captures 1–64 per attention-DP rank. Graph padding is disabled in both.

| Deployment | EAGLE3 steps / top-k / slots | Forced AL | Request temperature | Maximum grace period |
| --- | --- | --- | --- | --- |
| DWDP16 + DEP16 | 3 / 1 / 4 | 3.0 | 0.0 | 900 seconds |
| DCP8 | 3 / 1 / 4 | 3.0 | 0.0 | 900 seconds |

Both deployments use greedy server sampling and the same forced AL of 3.0.
Cached KDA state is BF16, decode history capacity is 4, and checkpoint retention
leaf distance is 1. Servers use random startup seeds; the separate AgentX trace
seed remains fixed at 42.
Synthetic acceptance makes generated text suitable only for performance
measurement. Configurations live in `configs/`.

## Results

Recorded DWDP16 + DEP16 result at concurrency 512. Output throughput is InferenceX's
`request_metrics.throughput.per_gpu.output_tput_tps` over 32 GPUs; in-window
counts the output of requests that finished within the scored hour;
interactivity is InferenceX's per-user output speed (1/ITL).

| Output tokens/s/GPU | In-window | Interactivity p50 / p90 (tokens/s) | TTFT mean (s) |
| ---: | ---: | --- | ---: |
| 338.57 | 353.85 | 53.9 / 39.3 | 12.75 |

The recorded results predate the client upgrade to `agentx-harness==1.0.14`.

## Pinned revisions

| Component | Revision |
| --- | --- |
| TokenSpeed | measured at `bb58198f6` with #3854 |
| Base image | `lightseekorg/tokenspeed-runner:cu130-torch-2.14.0-flashinfer-0.6.18` |
| FlashInfer, SMG gateway, Mooncake, MLA | as pinned by TokenSpeed at that commit |
| InferenceX | [SemiAnalysisAI/InferenceX](https://github.com/SemiAnalysisAI/InferenceX) `8a4399800362674881c466f5e3cd32218d3c9181` |
| AgentX client | `agentx-harness==1.0.14` |
| Model | `nvidia/Kimi-K3-NVFP4` `b2428a0b83a8b712ff2e1a8448a103d4175341f1` |
| Draft model | `lightseekorg/kimi-k3-eagle3-mla` `4c48d2bb72134094340067e3012ebe0e822fac37` |
| Trace | `semianalysisai/cc-traces-weka-062126` `23f152f6f0f9399a85901b89a6458def0ef16729` |

## Prepare

Use a held allocation with at least two four-GPU nodes for DCP8 or eight for
PD. Run preparation in a compute container. Use shared, absolute paths without
spaces for the repository, models, client and cache, mounted identically on
all selected nodes.

Run the preparation steps in one shell, then save the prepared container as
the image used on every node:

```bash
SHARED=/path/to/shared
srun --jobid=YOUR_HELD_JOB_ID --overlap --nodes=1 --ntasks=1 --pty \
  --container-image=lightseekorg/tokenspeed-runner:cu130-torch-2.14.0-flashinfer-0.6.18 \
  --container-mounts="$SHARED:$SHARED" --container-remap-root --no-container-mount-home \
  --container-save="$SHARED/tokenspeed-agentx.sqsh" bash
```

### Server

Install TokenSpeed from this checkout for GB300 as `docker/Dockerfile.nvidia`
does. The engine build needs cargo; rustup defaults to `$HOME`, which is not
shared, so keep the toolchain under `BUILD_ROOT`:

```bash
SOURCE_ROOT=/path/to/this/checkout
BUILD_ROOT=/path/to/shared/build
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
```

The `python` package installs the pinned SMG gateway (`tokenspeed-smg`), which
the recipe runs as `python3 -m smg`.

### Client

Install the released harness in the container's existing Python environment.
The pinned InferenceX checkout supplies native TokenSpeed reporting; no client
venv or source patches are needed.

```bash
CLIENT_ROOT=/path/to/shared/agentx-client
mkdir -p "$CLIENT_ROOT"
git clone https://github.com/SemiAnalysisAI/InferenceX.git "$CLIENT_ROOT/inferencex"
git -C "$CLIENT_ROOT/inferencex" checkout 8a4399800362674881c466f5e3cd32218d3c9181
python3 -m pip install 'agentx-harness==1.0.14'
python3 -m pip install 'prometheus-client==0.26.0'
```

AgentX 1.0.14 declares `prometheus-client~=0.23.1`, while current TokenSpeed
requires `>=0.26,<0.27`. Retain 0.26.0 for TokenSpeed; `pip check` will report
the AgentX metadata mismatch.

### Models and trace

In the same container, using the installed `hf` command:

```bash
MODEL_CACHE=/path/to/shared/hf-cache/hub
hf download nvidia/Kimi-K3-NVFP4 --revision b2428a0b83a8b712ff2e1a8448a103d4175341f1 --cache-dir "$MODEL_CACHE"
hf download lightseekorg/kimi-k3-eagle3-mla --revision 4c48d2bb72134094340067e3012ebe0e822fac37 --cache-dir "$MODEL_CACHE"
MODEL_PATH="$MODEL_CACHE/models--nvidia--Kimi-K3-NVFP4/snapshots/b2428a0b83a8b712ff2e1a8448a103d4175341f1"
DRAFT_MODEL_PATH="$MODEL_CACHE/models--lightseekorg--kimi-k3-eagle3-mla/snapshots/4c48d2bb72134094340067e3012ebe0e822fac37"

# The tokenizer must load from real files: its code imports a sibling module,
# which transformers cannot resolve through the cache's blob symlinks.
TOKENIZER_PATH=/path/to/shared/kimi-k3-tokenizer
mkdir -p "$TOKENIZER_PATH"
cp -L "$MODEL_PATH"/*.py "$MODEL_PATH"/*.json "$MODEL_PATH"/tiktoken.model "$TOKENIZER_PATH"/

CLIENT_CACHE=/path/to/shared/client-cache
hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 \
  --revision 23f152f6f0f9399a85901b89a6458def0ef16729 --cache-dir "$CLIENT_CACHE/hub"
# The client reads the trace offline; build its datasets cache once, pinned.
HF_HUB_CACHE="$CLIENT_CACHE/hub" HF_DATASETS_CACHE="$CLIENT_CACHE/datasets" python -c \
  "import datasets; datasets.load_dataset('semianalysisai/cc-traces-weka-062126', revision='23f152f6f0f9399a85901b89a6458def0ef16729')"
```

Then exit the shell; pyxis saves the image to
`$SHARED/tokenspeed-agentx.sqsh`.

## Run

From this directory, start one server deployment and keep it in the foreground:

```bash
SERVER_SCRIPT=serve_dwdp16_dep16.sh # or serve_dcp8.sh
SLURM_JOB_ID=YOUR_HELD_JOB_ID \
CONTAINER_IMAGE=/path/to/shared/tokenspeed-agentx.sqsh CONTAINER_NAME=ts \
CONTAINER_MOUNTS="/path/to/shared:/path/to/shared" \
MODEL_PATH="$MODEL_PATH" TOKENIZER_PATH="$TOKENIZER_PATH" DRAFT_MODEL_PATH="$DRAFT_MODEL_PATH" \
bash "$SERVER_SCRIPT"
```

The launcher selects the required nodes from the held allocation, waits for
readiness and a short chat request, then prints a run directory containing
`endpoints.env`. That file supplies the deployment type, model, URL, topology
selection and Host-cache capacity to the shared benchmark runner. Interrupting
the server launcher stops only its own Slurm steps.

The PD launcher also starts the shared L2 owner and 16 providers. Its
`DISAGGREGATION_IB_DEVICE` override defaults to `mlx5_0,mlx5_1,mlx5_2,mlx5_3`;
`DECODE_GPU_MEMORY_UTILIZATION` overrides the decode servers' 0.95. Provider
byte budgets are set in `serve_dwdp16_dep16.sh`; provider CPU/NIC placement
assumes 144 cores and two NIC pairs per node, in `configs/shared_l2_services.sh`.
DCP8 does not launch shared-L2 services.

`CONTAINER_NAME` identifies a persistent container. Pyxis reuses an existing
container of that name and ignores `CONTAINER_IMAGE`, so use a new name after
rebuilding the saved image.

From another shell, run the same benchmark command for either deployment:

```bash
SLURM_JOB_ID=YOUR_HELD_JOB_ID \
CONTAINER_IMAGE=/path/to/shared/tokenspeed-agentx.sqsh CONTAINER_NAME=ts \
CONTAINER_MOUNTS="/path/to/shared:/path/to/shared" \
SERVE_DIR=/path/printed/by/server CLIENT_ROOT="$CLIENT_ROOT" CLIENT_CACHE="$CLIENT_CACHE" \
bash bench_agentx.sh
```

Edit the deployment's `CONCURRENCIES` list in `bench_agentx.sh` to change the
sweep. `DURATION` and `WARMUP_REQUESTS_PER_LANE` are shared: defaults are a
3,600-second scored window and ten warmup requests per lane. Both use the full
trace, random seed 42, a 300-second inter-turn idle cap and a 1,800-second
warmup grace period. A duration below 900 seconds enables the harness's unsafe
smoke mode and is not a submission result.

Before each point, the runner requires idle engines and flushes their Device
and local Host caches. PD additionally empties the shared L2 pool. The same
client then replays the workload and generates the native InferenceX report.
The runner waits up to 1,800 seconds for engines to drain after each point;
the client step has an 8,400-second outer timeout and eight CPU cores. These
limits are configurable in `bench_agentx.sh`. The launcher installs no packages,
and power collection is disabled.

## Outputs

- `outputs/serve_*/`: server logs, readiness result and `endpoints.env`;
  PD directories additionally contain gateway and shared-L2 logs.
- `outputs/agentx_<timestamp>/c<N>/inferencex_result.json`: native InferenceX
  report; `aiperf_artifacts/` contains the harness exports and
  `client-command.txt` records the exact replay command.

Throughput is normalized by the deployment's actual allocation: 32 GPUs for
PD, eight for DCP8. Official output throughput includes response drain after
the scored hour. P90 user TPS is `1000 / P90(full-response ITL in ms)`.

Both deployments collect server metrics and report Device/Host cache hits through
InferenceX's native TokenSpeed adapter. PD scrapes all four prefill nodes on port
19090 and all four decode nodes on port 19091, with endpoint role labels for
reporting. DCP8 scrapes its head node on port 8010. To compute request cache hits
over scoring only, filter `profile_export.jsonl` to `metadata.benchmark_phase == "profiling"`
and divide summed cache-read prompt tokens by summed prompt tokens.
