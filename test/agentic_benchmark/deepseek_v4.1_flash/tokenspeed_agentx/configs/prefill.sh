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

# Launches one DeepSeek-V4.1-Flash prefill worker (DEP4 on 4 GPUs or DEP2 on 2 GPUs).
set -euo pipefail
: "${MODEL_PATH:?local deepseek-ai/DeepSeek-V4.1-Flash snapshot}"
: "${SERVED_MODEL_NAME:?}" "${GATEWAY_ADDR:?}" "${DISAGGREGATION_IB_DEVICE:?}"
: "${PREFILL_WORKER_IDX:?}" "${PREFILL_GPUS_PER_WORKER:?}" "${PREFILL_GPUS:?}"
: "${PREFILL_BASE_GPU_ID:?}" "${PREFILL_RPC_PORT:?}"
: "${PREFILL_PORT:?}" "${PREFILL_METRICS_PORT:?}" "${PREFILL_BOOTSTRAP_PORT:?}"
: "${PREFILL_DIST_PORT:?}" "${ENGRAM_PREFILL_STORE:?}"
: "${KVSTORE_GB:?}" "${DSPARK_BLOCK_SIZE:?}" "${SPEC_NUM_STEPS:?}"
: "${SPEC_NUM_DRAFT_TOKENS:?}" "${SPEC_MODE:?choose synthetic or probabilistic}"

[[ "$MODEL_PATH" == /* && -d "$MODEL_PATH" ]] || {
    echo "MODEL_PATH must be an existing absolute directory: $MODEL_PATH" >&2
    exit 2
}

export PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.95
export TOKENSPEED_DSV41_MQA_REDUCE_DTYPE=bfloat16
export TOKENSPEED_PREFILL_INDEX_LOGITS_MB=2048
export TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT=180
export TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT=300
export TOKENSPEED_HOST_CACHE_NUMA_BIND=1
export TOKENSPEED_JIT_COMPILE_CHECK=error
export NCCL_MNNVL_ENABLE=1
export NCCL_CUMEM_ENABLE=1
export NO_PROXY='*' no_proxy='*'
export MOONCAKE_LOCAL_HOSTNAME="$(hostname -s)"
export OMP_NUM_THREADS=4 MAX_JOBS=8
ulimit -c 0

WORKER_HOST=$(hostname -i | awk '{print $1}')
EXTRA_ARGS=()
if (( DSPARK_BLOCK_SIZE != 5 )); then
    EXTRA_ARGS+=(--hf-overrides "{\"dspark_block_size\":$DSPARK_BLOCK_SIZE}")
fi
case "$SPEC_MODE" in
    synthetic)
        EXTRA_ARGS+=(--sampling-backend greedy)
        ;;
    probabilistic)
        EXTRA_ARGS+=(--sampling-backend sonic)
        ;;
    *)
        echo "Invalid SPEC_MODE: $SPEC_MODE (expected synthetic or probabilistic)" >&2
        exit 2
        ;;
esac

exec python3 -m tokenspeed.cli serve --headless \
    --model "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --language-model-only \
    --reasoning-parser deepseek_v41 \
    --max-model-len 1048576 \
    --host "$WORKER_HOST" \
    --port "$PREFILL_PORT" \
    --dist-init-addr "$WORKER_HOST:$PREFILL_DIST_PORT" \
    --nnodes 1 \
    --node-rank 0 \
    --base-gpu-id "$PREFILL_BASE_GPU_ID" \
    --gpu-id-step 1 \
    --attn-tp-size 1 \
    --pipeline-parallel-size 1 \
    --data-parallel-size "$PREFILL_GPUS_PER_WORKER" \
    --ep-size "$PREFILL_GPUS_PER_WORKER" \
    --moe-backend mega_moe \
    --disaggregation-mode prefill \
    --disaggregation-bootstrap-port "$PREFILL_BOOTSTRAP_PORT" \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "$DISAGGREGATION_IB_DEVICE" \
    --disaggregation-layerwise-interval 0 \
    --data-parallel-address "$GATEWAY_ADDR" \
    --data-parallel-rpc-port "$PREFILL_RPC_PORT" \
    --zmq-engine-index 0 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 512 \
    --chunked-prefill-size 32768 \
    --max-prefill-tokens 32768 \
    --prefill-graph-max-tokens 8192 \
    --prefill-graph-decoder-capture-token-sizes \
    6 12 18 24 30 36 48 60 72 96 120 144 192 240 288 384 480 576 768 1020 1536 2048 \
    --kvstore-size "$KVSTORE_GB" \
    --kvstore-io-backend kernel \
    --kvstore-write-policy write_through \
    --kvstore-release-checkpoint-cache \
    --kvstore-host-register-chunk-size 16 \
    --kvstore-host-register-serialize \
    --engram-group-size "$PREFILL_GPUS" \
    --engram-group-store "$ENGRAM_PREFILL_STORE" \
    --speculative-algorithm DSPARK \
    --speculative-num-steps "$SPEC_NUM_STEPS" \
    --speculative-num-draft-tokens "$SPEC_NUM_DRAFT_TOKENS" \
    --speculative-eagle-topk 1 \
    --stream-interval 32 \
    --enable-metrics \
    --metrics-host 0.0.0.0 \
    --metrics-port "$PREFILL_METRICS_PORT" \
    "${EXTRA_ARGS[@]}"
