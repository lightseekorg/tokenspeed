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

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
JOBID="${SLURM_JOB_ID:?use an existing allocation}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:?set the TokenSpeed container image}"
CONTAINER_NAME="${CONTAINER_NAME:-ts}"
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:?mount the repository and local model paths}"
export MODEL_PATH="${MODEL_PATH:?local moonshotai/Kimi-K3.1-Pro snapshot}"
export TOKENIZER_PATH="${TOKENIZER_PATH:?local real-file tokenizer directory}"
export DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:?local Inferact/Kimi-K3.1-Pro-DSpark snapshot}"
export NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility

mapfile -t NODES < <(scontrol show hostnames "$(squeue -h -j "$JOBID" -o '%N')")
(( ${#NODES[@]} >= 2 )) || { echo 'DCP8 requires two four-GPU nodes' >&2; exit 2; }
NODES=("${NODES[@]:0:2}")
NODELIST="${NODES[0]},${NODES[1]}"
export AGENTX_HEAD="${NODES[0]}"
GATEWAY_URL="http://$AGENTX_HEAD:8000"
SERVED_MODEL_NAME=kimi-k3.1-agentx-dcp8
SERVER_METRICS_URLS="http://$AGENTX_HEAD:8010/metrics"
RUN_DIR="$SCRIPT_DIR/outputs/serve_dcp8_$(date +%Y%m%d_%H%M%S)"
SERVER_STEP="agentx_k31_dcp8_${JOBID}_$$_server"
READY_STEP="agentx_k31_dcp8_${JOBID}_$$_ready"
SERVER_PID=
READY_PID=

SRUN=(srun --jobid="$JOBID" --overlap --kill-on-bad-exit=1)
SRUN_ARGS=(
    --container-image="$CONTAINER_IMAGE"
    --container-name="$CONTAINER_NAME"
    --container-mounts="$CONTAINER_MOUNTS"
    --container-workdir="$SCRIPT_DIR"
    --container-env=NVIDIA_VISIBLE_DEVICES,NVIDIA_DRIVER_CAPABILITIES,MODEL_PATH,TOKENIZER_PATH,DRAFT_MODEL_PATH,AGENTX_HEAD
    --container-remap-root
    --no-container-mount-home
    --container-writable
)

stop_steps() {
    local pid step name
    for pid in "$READY_PID" "$SERVER_PID"; do
        if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    while read -r step name; do
        if [[ "$name" == "$SERVER_STEP" || "$name" == "$READY_STEP" ]]; then
            scancel "$step" || true
        fi
    done < <(squeue -h -s -j "$JOBID" -o '%i %j')
    for pid in "$READY_PID" "$SERVER_PID"; do
        if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
    done
}

wait_for_ready() {
    local start=$SECONDS
    until curl --fail --silent --max-time 5 --output /dev/null "$GATEWAY_URL/readiness"; do
        kill -0 "$SERVER_PID" 2>/dev/null || { echo 'Server exited before readiness' >&2; return 1; }
        (( SECONDS - start < 14400 )) || { echo 'Server readiness timeout' >&2; return 1; }
        sleep 5
    done
    "${SRUN[@]}" --nodes=1 --ntasks=1 --nodelist="$AGENTX_HEAD" --cpus-per-task=1 \
        --job-name="$READY_STEP" "${SRUN_ARGS[@]}" \
        python3 engine_control.py wait-ready --deployment dcp8 --gateway "$GATEWAY_URL" \
        --model "$SERVED_MODEL_NAME" --timeout-s 14400 > "$RUN_DIR/readiness.log" 2>&1 &
    READY_PID=$!
    while kill -0 "$READY_PID" 2>/dev/null; do
        kill -0 "$SERVER_PID" 2>/dev/null || { echo 'Server exited during smoke' >&2; return 1; }
        sleep 5
    done
    wait "$READY_PID"
    READY_PID=
}

trap stop_steps EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$RUN_DIR"
echo "Serving DCP8 on $NODELIST; logs in $RUN_DIR"
"${SRUN[@]}" --nodes=2 --ntasks=2 --ntasks-per-node=1 --nodelist="$NODELIST" \
    --cpus-per-task=64 --gpus-per-node=4 --mpi=pmix --job-name="$SERVER_STEP" \
    "${SRUN_ARGS[@]}" bash configs/agg_dcp8.sh > "$RUN_DIR/server.log" 2>&1 &
SERVER_PID=$!
wait_for_ready

KV_OFFLOAD_DRAM_SIZE=$(awk '
    /Allocated [0-9.]+ GB compact Host L2 / {
        value=$0
        sub(/^.*Allocated /, "", value)
        total += value + 0
        count++
    }
    END {
        if (count != 8 || total <= 0) {
            print "Expected Host L2 allocations for all eight ranks" > "/dev/stderr"
            exit 1
        }
        printf "%dGB", int(total) + (total > int(total))
    }
' "$RUN_DIR/server.log")

{
    printf 'DEPLOYMENT=%q\n' dcp8
    printf 'AGENTX_HEAD=%q\n' "$AGENTX_HEAD"
    printf 'GATEWAY_URL=%q\n' "$GATEWAY_URL"
    printf 'SHARED_L2_OWNER=\n'
    printf 'SRT_PREFILL_ENDPOINTS=\n'
    printf 'SRT_DECODE_ENDPOINTS=\n'
    printf 'MODEL_PATH=%q\n' "$MODEL_PATH"
    printf 'TOKENIZER_PATH=%q\n' "$TOKENIZER_PATH"
    printf 'SERVED_MODEL_NAME=%q\n' "$SERVED_MODEL_NAME"
    printf 'SERVER_METRICS_URLS=%q\n' "$SERVER_METRICS_URLS"
    printf 'KV_OFFLOAD_DRAM_SIZE=%q\n' "$KV_OFFLOAD_DRAM_SIZE"
} > "$RUN_DIR/endpoints.env"
echo "Ready: $GATEWAY_URL; run bench_agentx.sh with SERVE_DIR=$RUN_DIR"
wait "$SERVER_PID"
echo 'Server step exited' >&2
exit 1
