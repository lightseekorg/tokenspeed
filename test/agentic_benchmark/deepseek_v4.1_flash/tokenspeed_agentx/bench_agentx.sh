#!/usr/bin/env bash
# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Runs the full 3,600-second AgentX trace against a DeepSeek-V4.1-Flash PD deployment.
set -euo pipefail

DURATION="${DURATION:-3600}"
DRAIN_TIMEOUT=1800
CLIENT_TIMEOUT="${CLIENT_TIMEOUT:-$((DURATION + 4800))}"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
JOBID="${SLURM_JOB_ID:?use the Slurm allocation the server runs in}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:?set the TokenSpeed container image}"
CONTAINER_NAME="${CONTAINER_NAME:-ts-dsv41}"
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:?mount the repository, model, client, and cache}"
SERVE_DIR="${SERVE_DIR:?run directory printed by serve_pd.sh}"
export CLIENT_ROOT="${CLIENT_ROOT:?prepared AgentX client directory}"
export CLIENT_CACHE="${CLIENT_CACHE:?Hugging Face cache holding the AgentX trace}"

set -a
source "$SERVE_DIR/endpoints.env"
set +a
: "${DEPLOYMENT:?}" "${AGENTX_HEAD:?}" "${GATEWAY_URL:?}"
: "${MODEL_PATH:?}" "${SERVED_MODEL_NAME:?}" "${SERVER_METRICS_URLS:?}"
: "${KV_OFFLOAD_DRAM_SIZE:?}" "${PREFILL_WORKERS:?}" "${PREFILL_GPUS_PER_WORKER:?}"
: "${PREFILL_GPUS:?}" "${DECODE_GPUS:?}" "${TOTAL_GPUS:?}" "${DEFAULT_CONCURRENCY:?}"

if [[ -n "${CONCURRENCIES_CSV:-}" ]]; then
    IFS=, read -r -a CONCURRENCIES <<< "$CONCURRENCIES_CSV"
else
    CONCURRENCIES=("$DEFAULT_CONCURRENCY")
fi

export DURATION
export WARMUP_REQUESTS_PER_LANE="${WARMUP_REQUESTS_PER_LANE:-}"
export NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
SWEEP_DIR="$SCRIPT_DIR/outputs/agentx_${DEPLOYMENT}_$(date +%Y%m%d_%H%M%S)"

SRUN=(srun --jobid="$JOBID" --overlap --nodes=1 --ntasks=1 --nodelist="$AGENTX_HEAD")
SRUN_ARGS=(
    --container-image="$CONTAINER_IMAGE"
    --container-name="$CONTAINER_NAME"
    --container-mounts="$CONTAINER_MOUNTS"
    --container-workdir="$SCRIPT_DIR"
    --container-env=NVIDIA_VISIBLE_DEVICES,NVIDIA_DRIVER_CAPABILITIES,DEPLOYMENT,AGENTX_HEAD,GATEWAY_URL,MODEL_PATH,SERVED_MODEL_NAME,SERVER_METRICS_URLS,KV_OFFLOAD_DRAM_SIZE,PREFILL_WORKERS,PREFILL_GPUS_PER_WORKER,PREFILL_GPUS,DECODE_GPUS,TOTAL_GPUS,SRT_PREFILL_ENDPOINTS,SRT_DECODE_ENDPOINTS,CLIENT_ROOT,CLIENT_CACHE,DURATION,WARMUP_REQUESTS_PER_LANE,CONCURRENCY,RESULT_DIR
    --container-remap-root
    --no-container-mount-home
    --container-writable
)

mkdir -p "$SWEEP_DIR"
echo "Sweep outputs: $SWEEP_DIR"
for CONCURRENCY in "${CONCURRENCIES[@]}"; do
    export CONCURRENCY RESULT_DIR="$SWEEP_DIR/c$CONCURRENCY"
    # Every point starts with empty Device and local Host KV caches.
    "${SRUN[@]}" "${SRUN_ARGS[@]}" python3 engine_control.py reset \
        --gateway "$GATEWAY_URL" \
        --prefill-ranks "$PREFILL_GPUS" \
        --decode-ranks "$DECODE_GPUS" \
        --timeout-s "$DRAIN_TIMEOUT" \
        > "$SWEEP_DIR/reset-c$CONCURRENCY.log" 2>&1
    "${SRUN[@]}" "${SRUN_ARGS[@]}" --cpus-per-task=16 \
        timeout --signal=INT --kill-after=45 "$CLIENT_TIMEOUT" bash agentx_client.sh \
        > "$SWEEP_DIR/client-c$CONCURRENCY.log" 2>&1
    "${SRUN[@]}" "${SRUN_ARGS[@]}" python3 engine_control.py wait-idle \
        --gateway "$GATEWAY_URL" \
        --prefill-ranks "$PREFILL_GPUS" \
        --decode-ranks "$DECODE_GPUS" \
        --timeout-s "$DRAIN_TIMEOUT" \
        > "$SWEEP_DIR/drain-c$CONCURRENCY.log" 2>&1
done
