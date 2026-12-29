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

# Serves DeepSeek-V4.1-Flash FP4 PD disaggregation on four-GPU GB300 nodes.
# Runs in the foreground until interrupted. See README.md for usage.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/configs/deployments.sh"

JOBID="${SLURM_JOB_ID:?use an existing Slurm allocation}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:?set the TokenSpeed container image}"
CONTAINER_NAME="${CONTAINER_NAME:-ts-dsv41}"
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:?mount the repository, model, and shared storage}"
export DEPLOYMENT="${DEPLOYMENT:?choose a deployment from configs/deployments.sh}"
export SPEC_MODE="${SPEC_MODE:?choose synthetic or probabilistic}"
export MODEL_PATH="${MODEL_PATH:?local deepseek-ai/DeepSeek-V4.1-Flash snapshot}"
export DISAGGREGATION_IB_DEVICE="${DISAGGREGATION_IB_DEVICE:-mlx5_0,mlx5_1,mlx5_2,mlx5_3}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-ai/DeepSeek-V4.1-Flash}"
export NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
export GATEWAY_PORT="${GATEWAY_PORT:-8002}"
export GATEWAY_METRICS_PORT="${GATEWAY_METRICS_PORT:-29002}"
export PREFILL_RPC_PORT_BASE="${PREFILL_RPC_PORT_BASE:-31000}"
export DECODE_RPC_PORT="${DECODE_RPC_PORT:-31100}"

load_deployment_config "$DEPLOYMENT"

RUN_DIR="$SCRIPT_DIR/outputs/serve_${DEPLOYMENT}_$(date +%Y%m%d_%H%M%S)"
export ENGRAM_PREFILL_STORE="$RUN_DIR/engram-prefill"
export ENGRAM_DECODE_STORE="$RUN_DIR/engram-decode"

mapfile -t ALL_NODES < <(scontrol show hostnames "$(squeue -h -j "$JOBID" -o '%N')")
NEEDED_NODES=$((TOTAL_NODES + 1))
if (( ${#ALL_NODES[@]} < NEEDED_NODES )); then
    echo "Deployment $DEPLOYMENT requires $NEEDED_NODES nodes ($PREFILL_NODES prefill + $DECODE_NODES decode + 1 frontend/client); got ${#ALL_NODES[@]}" >&2
    exit 2
fi

PREFILL_NODE_ARR=("${ALL_NODES[@]:0:$PREFILL_NODES}")
DECODE_NODE_ARR=("${ALL_NODES[@]:$PREFILL_NODES:$DECODE_NODES}")
FRONTEND_NODE="${ALL_NODES[$TOTAL_NODES]}"
USED_NODES=("${PREFILL_NODE_ARR[@]}" "${DECODE_NODE_ARR[@]}" "$FRONTEND_NODE")

NODELIST=$(IFS=,; echo "${USED_NODES[*]}")
DECODE_NODELIST=$(IFS=,; echo "${DECODE_NODE_ARR[*]}")
export AGENTX_HEAD="$FRONTEND_NODE"
export DECODE_HEAD="${DECODE_NODE_ARR[0]}"

GATEWAY_ADDR=$(getent ahostsv4 "$AGENTX_HEAD" | awk 'NR==1{print $1}')
DECODE_HEAD_ADDR=$(getent ahostsv4 "$DECODE_HEAD" | awk 'NR==1{print $1}')
[[ -n "$GATEWAY_ADDR" && -n "$DECODE_HEAD_ADDR" ]] || {
    echo "Cannot resolve IPv4 addresses for $AGENTX_HEAD / $DECODE_HEAD" >&2
    exit 2
}
export GATEWAY_ADDR DECODE_HEAD_ADDR

STEP_PREFIX="agentx_dsv41_${JOBID}_$$"
STEP_PIDS=()

SRUN=(srun --jobid="$JOBID" --overlap --kill-on-bad-exit=1)
BASE_ENV=(
    NVIDIA_VISIBLE_DEVICES NVIDIA_DRIVER_CAPABILITIES
    DEPLOYMENT SPEC_MODE MODEL_PATH SERVED_MODEL_NAME DISAGGREGATION_IB_DEVICE
    AGENTX_HEAD GATEWAY_ADDR GATEWAY_PORT GATEWAY_METRICS_PORT
    DECODE_HEAD DECODE_HEAD_ADDR
    PREFILL_WORKERS PREFILL_GPUS_PER_WORKER PREFILL_NODES PREFILL_GPUS
    DECODE_NODES DECODE_GPUS TOTAL_GPUS TOTAL_NODES
    DSPARK_BLOCK_SIZE SPEC_NUM_STEPS SPEC_NUM_DRAFT_TOKENS SYNTHETIC_AL
    DECODE_MAX_NUM_SEQS DECODE_MAX_CG DECODE_EXTRA_SLOTS KVSTORE_GB
    PREFILL_RPC_PORT_BASE DECODE_RPC_PORT
    ENGRAM_PREFILL_STORE ENGRAM_DECODE_STORE
)
BASE_ENV_CSV=$(IFS=,; echo "${BASE_ENV[*]}")

SRUN_ARGS=(
    --container-image="$CONTAINER_IMAGE"
    --container-name="$CONTAINER_NAME"
    --container-mounts="$CONTAINER_MOUNTS"
    --container-workdir="$SCRIPT_DIR"
    --container-remap-root
    --no-container-mount-home
    --container-writable
)

stop_steps() {
    local pid step name
    for pid in "${STEP_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    while read -r step name; do
        if [[ "$name" == "$STEP_PREFIX"_* ]]; then scancel "$step" || true; fi
    done < <(squeue -h -s -j "$JOBID" -o '%i %j')
    for pid in "${STEP_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
}

trap stop_steps EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$RUN_DIR" "$ENGRAM_PREFILL_STORE" "$ENGRAM_DECODE_STORE"
echo "Serving $DEPLOYMENT ($PREFILL_GPUS P + $DECODE_GPUS D = $TOTAL_GPUS GPUs, SPEC_MODE=$SPEC_MODE) on $NODELIST"
echo "Logs in $RUN_DIR"

# Create the named container once on every node before overlapping steps attach.
"${SRUN[@]}" --nodes="$NEEDED_NODES" --ntasks="$NEEDED_NODES" --ntasks-per-node=1 \
    --nodelist="$NODELIST" --job-name="${STEP_PREFIX}_init" \
    --container-env="$BASE_ENV_CSV" "${SRUN_ARGS[@]}" true

# Start the SMG router on the dedicated frontend node.
"${SRUN[@]}" --nodes=1 --ntasks=1 --nodelist="$FRONTEND_NODE" \
    --job-name="${STEP_PREFIX}_gateway" --output="$RUN_DIR/gateway.log" \
    --container-env="$BASE_ENV_CSV" "${SRUN_ARGS[@]}" \
    bash configs/gateway.sh &
STEP_PIDS+=($!)
sleep 10

# Start prefill workers (1 per node for DEP4; up to 2 per node for DEP2).
prefill_metrics=()
metrics_urls=()
workers_per_node=$((4 / PREFILL_GPUS_PER_WORKER))
for ((w = 0; w < PREFILL_WORKERS; w++)); do
    node_idx=$((w / workers_per_node))
    sub_idx=$((w % workers_per_node))
    pnode="${PREFILL_NODE_ARR[$node_idx]}"
    p_base_gpu=$((sub_idx * PREFILL_GPUS_PER_WORKER))
    p_rpc_port=$((PREFILL_RPC_PORT_BASE + w))
    p_port=$((18450 + sub_idx * 10))
    p_metrics_port=$((19090 + sub_idx))
    p_bs_port=$((8998 + sub_idx))
    p_dist_port=$((29400 + sub_idx * 20))
    prefill_metrics+=("$pnode:$p_metrics_port")
    metrics_urls+=("http://$pnode:$p_metrics_port/metrics")
    PREFILL_WORKER_IDX="$w" \
        PREFILL_BASE_GPU_ID="$p_base_gpu" \
        PREFILL_RPC_PORT="$p_rpc_port" \
        PREFILL_PORT="$p_port" \
        PREFILL_METRICS_PORT="$p_metrics_port" \
        PREFILL_BOOTSTRAP_PORT="$p_bs_port" \
        PREFILL_DIST_PORT="$p_dist_port" \
        "${SRUN[@]}" --nodes=1 --ntasks=1 --nodelist="$pnode" \
        --job-name="${STEP_PREFIX}_prefill_${w}" \
        --output="$RUN_DIR/prefill-${w}-${pnode}.log" \
        --container-env="${BASE_ENV_CSV},PREFILL_WORKER_IDX,PREFILL_BASE_GPU_ID,PREFILL_RPC_PORT,PREFILL_PORT,PREFILL_METRICS_PORT,PREFILL_BOOTSTRAP_PORT,PREFILL_DIST_PORT" \
        "${SRUN_ARGS[@]}" bash configs/prefill.sh &
    STEP_PIDS+=($!)
done

# Start the multi-node decode engine.
"${SRUN[@]}" --nodes="$DECODE_NODES" --ntasks="$DECODE_NODES" --ntasks-per-node=1 \
    --nodelist="$DECODE_NODELIST" --job-name="${STEP_PREFIX}_decode" \
    --output="$RUN_DIR/decode-%N.log" \
    --container-env="$BASE_ENV_CSV" "${SRUN_ARGS[@]}" \
    bash configs/decode.sh &
STEP_PIDS+=($!)

# Wait until every prefill and decode attention-DP rank is healthy and answers a smoke turn.
"${SRUN[@]}" --nodes=1 --ntasks=1 --nodelist="$FRONTEND_NODE" \
    --job-name="${STEP_PREFIX}_ready" --output="$RUN_DIR/ready.log" \
    --container-env="$BASE_ENV_CSV" "${SRUN_ARGS[@]}" \
    python3 engine_control.py wait-ready \
    --gateway "http://$GATEWAY_ADDR:$GATEWAY_PORT" \
    --prefill-ranks "$PREFILL_GPUS" \
    --decode-ranks "$DECODE_GPUS" \
    --model "$SERVED_MODEL_NAME" \
    --timeout-s 3600 &
ready_pid=$!
while kill -0 "$ready_pid" 2>/dev/null; do
    for pid in "${STEP_PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "A server step exited before readiness; inspect $RUN_DIR" >&2
            exit 1
        fi
    done
    sleep 10
done
wait "$ready_pid"

decode_metrics=()
for dnode in "${DECODE_NODE_ARR[@]}"; do
    decode_metrics+=("$dnode:19091")
    metrics_urls+=("http://$dnode:19091/metrics")
done

SRT_PREFILL_ENDPOINTS=$(IFS=,; echo "${prefill_metrics[*]}")
SRT_DECODE_ENDPOINTS=$(IFS=,; echo "${decode_metrics[*]}")
SERVER_METRICS_URLS=$(IFS=,; echo "${metrics_urls[*]}")

cat > "$RUN_DIR/endpoints.env" <<ENDPOINTS
DEPLOYMENT=$DEPLOYMENT
SPEC_MODE=$SPEC_MODE
AGENTX_HEAD=$AGENTX_HEAD
GATEWAY_URL=http://$GATEWAY_ADDR:$GATEWAY_PORT
MODEL_PATH=$MODEL_PATH
SERVED_MODEL_NAME=$SERVED_MODEL_NAME
PREFILL_WORKERS=$PREFILL_WORKERS
PREFILL_GPUS_PER_WORKER=$PREFILL_GPUS_PER_WORKER
PREFILL_GPUS=$PREFILL_GPUS
DECODE_GPUS=$DECODE_GPUS
TOTAL_GPUS=$TOTAL_GPUS
DEFAULT_CONCURRENCY=$DEFAULT_CONCURRENCY
SERVER_METRICS_URLS=$SERVER_METRICS_URLS
SRT_PREFILL_ENDPOINTS=$SRT_PREFILL_ENDPOINTS
SRT_DECODE_ENDPOINTS=$SRT_DECODE_ENDPOINTS
KV_OFFLOAD_DRAM_SIZE=${KV_OFFLOAD_DRAM_GB}GB
ENDPOINTS

echo "Ready: http://$GATEWAY_ADDR:$GATEWAY_PORT; run bench_agentx.sh with SERVE_DIR=$RUN_DIR"
wait -n "${STEP_PIDS[@]}"
echo "A server step exited unexpectedly" >&2
exit 1
