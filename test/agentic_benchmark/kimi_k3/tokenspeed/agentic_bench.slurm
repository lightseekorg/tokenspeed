#!/usr/bin/bash
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# agentic_bench.sh as a Slurm sweep: dataset prep, the server, and evalscope
# run as job steps in the same named container (the world-size-8 configs span
# nodes on 4-GPU machines).
#
#   sbatch -N 2 --gres=gpu:4 --time=12:00:00 [-A <account> -p <partition>] \
#       --export=ALL,CONTAINER_IMAGE=<sqsh-or-ref> \
#       --wrap "bash test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm"
#
#   SLURM_JOB_ID=<jobid> CONTAINER_IMAGE=<sqsh-or-ref> bash agentic_bench.slurm

set -euo pipefail

# Sweep configs
CONFIGS=(
    attn_tp8_moe_tp8
    attn_tp8_moe_ep8
)

# Passing this file to sbatch directly runs a spool copy and loses this
# directory; the usage above wraps it so the real path is used in both modes.
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SERVER_PID=
SERVER_LOG=
STEP_NAME=agentic_server

JOBID="${SLURM_JOB_ID:?run via sbatch, or export SLURM_JOB_ID=<id> of a held allocation}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:?set CONTAINER_IMAGE to an enroot image with tokenspeed + evalscope}"
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:-/data:/data}"
CONTAINER_NAME="${CONTAINER_NAME:-ts}"

# Without these the enroot nvidia hook mounts no driver into the container.
export NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility

mapfile -t NODES < <(scontrol show hostnames "$(squeue -j "$JOBID" -h -o '%N')")
NNODES="${#NODES[@]}"
# srun places task 0 -- the gateway rank -- on the first node of the list.
HEAD="${NODES[0]}"
BASE_URL="http://${HEAD}:8000"

SRUN=(srun --jobid="$JOBID" --overlap)
SRUN_ARGS=(
    --container-image="$CONTAINER_IMAGE"
    --container-name="$CONTAINER_NAME"
    --container-mounts="$CONTAINER_MOUNTS"
    --container-workdir="$SCRIPT_DIR"
    --container-remap-root
    --no-container-mount-home
    --container-writable
)

# Prepare dataset
"${SRUN[@]}" --nodes=1 --ntasks=1 "${SRUN_ARGS[@]}" bash -c '
set -euo pipefail

EVALSCOPE_COMMIT=40395b16ba51731bfda6f099c1ded902303b56c0
pip install "evalscope[perf] @ git+https://github.com/modelscope/evalscope.git@${EVALSCOPE_COMMIT}"

[ -f build_swe_smith_dataset.py ] || wget https://raw.githubusercontent.com/modelscope/evalscope/${EVALSCOPE_COMMIT}/examples/perf/build_swe_smith_dataset.py \
    -O build_swe_smith_dataset.py

# Replicated 69 conversations x 128 -> 8832
[ -f agentic_dataset_x128.json ] || python3 build_swe_smith_dataset.py \
    --model-path moonshotai/Kimi-K3 \
    --first-turn-length 4000 \
    --subsequent-turn-length 800 \
    --min-turns 30 \
    --max-turns 50 \
    --number 128 \
    --replicas 128 \
    --output-path agentic_dataset_x128.json \
    --num-workers 32
'

server_steps() {
    squeue -h -s -j "$JOBID" -o '%i %j' 2>/dev/null \
        | awk -v n="$STEP_NAME" '$2 == n {print $1}'
}

launch_server() {
    local config=$1
    SERVER_LOG=/tmp/tokenspeed_server_${config}.log
    "${SRUN[@]}" --job-name="$STEP_NAME" \
        --nodes="$NNODES" --ntasks-per-node=1 --mpi=pmix "${SRUN_ARGS[@]}" \
        "${SCRIPT_DIR}/configs/${config}.sh" > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
}

wait_for_ready() {
    local TIMEOUT=7200  # >= the configs' --engine-startup-timeout
    local START=$SECONDS
    until curl -sf -o /dev/null "${BASE_URL}/readiness"; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Server died early. Last log lines:" >&2
            tail -100 "$SERVER_LOG" >&2
            return 1
        fi
        if grep -qE "CUDA out of memory|OutOfMemory|RuntimeError|Killed" "$SERVER_LOG"; then
            echo "Server hit a fatal error:" >&2
            tail -100 "$SERVER_LOG" >&2
            return 1
        fi
        if (( SECONDS - START > TIMEOUT )); then
            echo "Timeout after ${TIMEOUT}s waiting for server" >&2
            return 1
        fi
        sleep 5
    done
    echo "Server ready after $((SECONDS - START))s"
}

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Stopping ts serve (srun pid $SERVER_PID)..."
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in {1..20}; do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        # KILL on the srun client would orphan the remote step; cancel the
        # step itself instead.
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            scancel $(server_steps) 2>/dev/null || true
            wait "$SERVER_PID" 2>/dev/null || true
        fi
    fi
    SERVER_PID=
}

wait_for_port_free() {
    local timeout=${1:-90}
    local start=$SECONDS
    while curl -sf -m 3 -o /dev/null "${BASE_URL}/readiness" 2>/dev/null; do
        if (( SECONDS - start > timeout )); then
            echo "${BASE_URL} still answering after ${timeout}s" >&2
            return 1
        fi
        sleep 1
    done
}

trap stop_server EXIT  # safety net for Ctrl-C / errors

# Preflight: bail out if something already serves on the port
wait_for_port_free

SWEEP_TS=$(date +%Y%m%d_%H%M%S)
SWEEP_DIR="${SCRIPT_DIR}/outputs/${SWEEP_TS}"
echo "Sweep outputs: ${SWEEP_DIR}"

for CONFIG in "${CONFIGS[@]}"; do
    echo "=== Running $CONFIG ==="
    launch_server "$CONFIG"

    if ! wait_for_ready; then
        stop_server
        exit 1
    fi

    echo "Warmup..."
    "${SRUN[@]}" --nodes=1 --ntasks=1 "${SRUN_ARGS[@]}" \
        evalscope perf \
        --model nvidia/Kimi-K3-NVFP4 \
        --url ${BASE_URL}/v1/chat/completions \
        --api openai \
        --dataset swe_smith \
        --dataset-path agentic_dataset_x128.json \
        --max-tokens 500 \
        --multi-turn \
        --number 2 \
        --parallel 2 \
        --extra-args '{"ignore_eos": true}' \
        --dataset-offset 2048 \
        --outputs-dir /tmp/outputs

    echo "Benchmark..."
    "${SRUN[@]}" --nodes=1 --ntasks=1 "${SRUN_ARGS[@]}" \
        evalscope perf \
        --model nvidia/Kimi-K3-NVFP4 \
        --url ${BASE_URL}/v1/chat/completions \
        --api openai \
        --dataset swe_smith \
        --dataset-path agentic_dataset_x128.json \
        --max-tokens 500 \
        --multi-turn \
        --number 4 8 8 16 32 64 128 \
        --parallel 1 2 4 8 16 32 64 \
        --extra-args '{"ignore_eos": true}' \
        --name $CONFIG \
        --outputs-dir $SWEEP_DIR \
        --no-timestamp

    stop_server
    wait_for_port_free
done
