# DeepSeek-V4.1-Flash FP4 AgentX benchmarks

Replays the full 3,600-second AgentX coding trace against disaggregated
prefill/decode deployments of `deepseek-ai/DeepSeek-V4.1-Flash` behind SMG
(`tokenspeed-smg`) using four-GPU GB300 nodes in one NVLink domain.

## Deployments

All deployments share one launcher (`serve_pd.sh`), one benchmark runner
(`bench_agentx.sh`), and one geometry table (`configs/deployments.sh`). Select
the target operating point with `DEPLOYMENT` and the speculative decoding mode
with `SPEC_MODE`:

| `DEPLOYMENT` | Topology | Serving GPUs / nodes | DSpark (`k` / golden acceptance length) | Decode max batch / extra slots | Default concurrency |
| --- | --- | --- | --- | --- | --- |
| `4p1d_dep4_dep16_ds3` | 4x DEP4 prefill + DEP16 decode | 32 / 8 (+1 frontend) | `k=3` / 2.90 | 160 / 256 | 7600 |
| `7p1d_dep2_dep16_ds3` | 7x DEP2 prefill + DEP16 decode | 30 / 8 (+1 frontend) | `k=3` / 2.90 | 128 / 256 | 6800 |
| `7p1d_dep4_dep32_ds3` | 7x DEP4 prefill + DEP32 decode | 60 / 15 (+1 frontend) | `k=3` / 2.90 | 96 / 256 | 13200 |
| `9p1d_dep2_dep32_ds5` | 9x DEP2 prefill + DEP32 decode | 50 / 13 (+1 frontend) | `k=5` / 3.51 | 48 / 192 | 8800 |
| `4p1d_dep4_dep32_ds5` | 4x DEP4 prefill + DEP32 decode | 48 / 12 (+1 frontend) | `k=5` / 3.51 | 38 / 192 | 7200 |
| `3p1d_dep4_dep32_ds5` | 3x DEP4 prefill + DEP32 decode | 44 / 11 (+1 frontend) | `k=5` / 3.51 | 22 / 192 | 4600 |

### Reference 3,600-second GB300 NVL72 results (`SPEC_MODE=synthetic`)

| `DEPLOYMENT` | Total tok/s/GPU | Output tok/s/GPU | Output tok/s/decode GPU | P90 interactivity (tok/s/user) | Valid requests / errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| `4p1d_dep4_dep16_ds3` | 1,254,275 | 9,078.8 | 18,157.6 | 125.69 | 1,028,697 / 0 |
| `7p1d_dep2_dep16_ds3` | 1,221,307 | 8,822.4 | 16,541.9 | 146.27 | 933,782 / 0 |
| `7p1d_dep4_dep32_ds3` | 1,175,289 | 8,508.6 | 15,953.6 | 176.53 | 1,789,998 / 425 |
| `9p1d_dep2_dep32_ds5` | 970,826 | 7,029.7 | 10,983.9 | 246.42 | 1,223,379 / 5 |
| `4p1d_dep4_dep32_ds5` | 876,949 | 6,286.3 | 9,429.5 | 265.54 | 1,050,025 / 0 |
| `3p1d_dep4_dep32_ds5` | 661,133 | 4,659.2 | 6,406.4 | 316.40 | 714,989 / 2 |

### Key runtime settings

* **Prefill**: shared HBM Engram across all prefill ranks (`--engram-group-store`
  on shared storage), write-through local host KVStore with the `kernel` I/O
  backend (`195 GB/rank` for DEP4, `185 GB/rank` for DEP2),
  `--kvstore-release-checkpoint-cache`, serialized 16 GiB host-memory
  registration chunks, 32K chunked prefill budget, and 8,192-token prefill CUDA
  graphs.
* **Decode**: MegaMoE (`--deepseek-v4-mega-moe-max-num-tokens 2560`), EPLB
  with draft balancing and window size 3,000, DP-local CUDA graphs with dense
  capture sizes `1..DECODE_MAX_CG`, shared HBM Engram across all decode ranks,
  and `--stream-interval 32`.
* **Router (SMG)**: `--prefill-policy manual`, `--assignment-mode min_load`,
  `--decode-policy power_of_two`, `--power-of-two-load-metric least_requests`,
  `--disable-load-monitoring`, `--reasoning-parser deepseek_v41`,
  `--tool-call-parser deepseek_v41`, and L0/L1 tokenizer caches enabled.
* **Speculative decoding (`SPEC_MODE`)**:
  * `synthetic`: forces the InferenceX `thinking_on` golden acceptance length
    (`2.90` for `k=3`, `3.26` for `k=4`, `3.51` for `k=5`) with
    `--sampling-backend greedy` and `--speculative-rejection-sample-method synthetic`
    for reproducible throughput measurement.
  * `probabilistic`: runs live probabilistic speculative sampling with
    `--sampling-backend sonic --enable-speculative-sampling`.

## Revisions

| Component | Source / pin |
| --- | --- |
| TokenSpeed | This checkout (`tokenspeed`, `tokenspeed-kernel`, `tokenspeed-engine`) |
| SMG router | `tokenspeed-smg` (`>=1.16.0.post20261204`) |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash` `314113f8a7dadb388215396ba5fbee2c610a04d6` |
| Trace | `semianalysisai/cc-traces-weka-062126` `23f152f6f0f9399a85901b89a6458def0ef16729` |
| Client | `agentx-harness==1.0.14` + [SemiAnalysisAI/InferenceX](https://github.com/SemiAnalysisAI/InferenceX) reporting modules |

## Prepare the image and data

Use a shared absolute path mounted identically on all nodes in the allocation.
Start from the runner base image in [`docker/Dockerfile.nvidia`](../../../../docker/Dockerfile.nvidia)
and install TokenSpeed, `tokenspeed-smg`, and the AgentX client inside a
saved container image:

```bash
export SOURCE_ROOT=/path/to/tokenspeed SHARED=/path/to/shared
RUNNER_BASE_IMAGE=$(awk '$1 == "FROM" {print $2; exit}' "$SOURCE_ROOT/docker/Dockerfile.nvidia")
srun --jobid=YOUR_HELD_JOB_ID --overlap --nodes=1 --ntasks=1 --pty \
  --container-image="$RUNNER_BASE_IMAGE" \
  --container-mounts="$SOURCE_ROOT:$SOURCE_ROOT,$SHARED:$SHARED" \
  --container-workdir="$SOURCE_ROOT" --container-remap-root --no-container-mount-home \
  --container-writable --container-save="$SHARED/dsv41-agentx.sqsh" bash
```

Replace the placeholders before running:

* `/path/to/tokenspeed` (`SOURCE_ROOT`): absolute path to this TokenSpeed checkout on shared storage.
* `/path/to/shared` (`SHARED`): absolute path to shared storage mounted identically on every node for the saved container image, Hugging Face caches, and client checkout.
* `YOUR_HELD_JOB_ID`: Slurm job ID of an existing held multi-node GB300 allocation.

Inside the container, build from the checkout and download the pinned model and
trace snapshots:

```bash
export PIP_BREAK_SYSTEM_PACKAGES=1
MAX_JOBS=16 FLASHINFER_CUDA_ARCH_LIST=10.3a TOKENSPEED_KERNEL_BACKEND=cuda \
  python3 -m pip install "$SOURCE_ROOT/tokenspeed-kernel/python/" --no-build-isolation
WORKSPACE="$SOURCE_ROOT" bash "$SOURCE_ROOT/test/ci_system/install_tokenspeed_engine.sh"
python3 -m pip install "$SOURCE_ROOT/python" --no-build-isolation
python3 -m pip install 'tokenspeed-smg>=1.16.0.post20261204'

CLIENT_ROOT="$SHARED/agentx-client"
mkdir -p "$CLIENT_ROOT"
git clone https://github.com/SemiAnalysisAI/InferenceX.git "$CLIENT_ROOT/inferencex"
python3 -m pip uninstall -y aiperf
python3 -m pip install 'agentx-harness==1.0.14' 'prometheus-client==0.26.0'

MODEL_CACHE="$SHARED/hf-cache/hub"
hf download deepseek-ai/DeepSeek-V4.1-Flash \
  --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --cache-dir "$MODEL_CACHE"
CLIENT_CACHE="$SHARED/client-cache"
hf download --repo-type dataset semianalysisai/cc-traces-weka-062126 \
  --revision 23f152f6f0f9399a85901b89a6458def0ef16729 --cache-dir "$CLIENT_CACHE/hub"
```

## Serve, then benchmark

From this directory, start one deployment in the foreground (requires
`PREFILL_NODES + DECODE_NODES + 1` nodes in `SLURM_JOB_ID`):

```bash
SLURM_JOB_ID=YOUR_HELD_JOB_ID \
CONTAINER_IMAGE=/path/to/shared/dsv41-agentx.sqsh CONTAINER_NAME=dsv41-agentx \
CONTAINER_MOUNTS="/path/to/tokenspeed:/path/to/tokenspeed,/path/to/shared:/path/to/shared" \
MODEL_PATH=/path/to/shared/hf-cache/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6 \
DEPLOYMENT=4p1d_dep4_dep16_ds3 \
SPEC_MODE=synthetic \
bash serve_pd.sh
```

Once `serve_pd.sh` prints `Ready: ...` and writes `endpoints.env`, launch the
3,600-second replay from a second shell:

```bash
SLURM_JOB_ID=YOUR_HELD_JOB_ID \
CONTAINER_IMAGE=/path/to/shared/dsv41-agentx.sqsh CONTAINER_NAME=dsv41-agentx \
CONTAINER_MOUNTS="/path/to/tokenspeed:/path/to/tokenspeed,/path/to/shared:/path/to/shared" \
SERVE_DIR=/path/printed/by/serve_pd \
CLIENT_ROOT=/path/to/shared/agentx-client \
CLIENT_CACHE=/path/to/shared/client-cache \
bash bench_agentx.sh
```

Set `CONCURRENCIES_CSV=6600,7000` to override the deployment's default
concurrency, or `DURATION=600` for a shorter smoke check.

## Outputs and reporting

* Server logs, readiness probes, and `endpoints.env` are written under
  `outputs/serve_<deployment>_<timestamp>/`.
* Benchmark results are written under
  `outputs/agentx_<deployment>_<timestamp>/c<N>/`, including
  `inferencex_result.json`, `aiperf_artifacts/`, and `client-command.txt`.
* Total and output throughput per GPU divide by all serving GPUs
  (`PREFILL_GPUS + DECODE_GPUS`). P90 interactivity is
  `1000 / P90(full-response ITL in milliseconds)`, excluding TTFT.
