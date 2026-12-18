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

# Launches one node of a multi-node DeepSeek-V4.1-Flash DEP16 or DEP32 decode engine.
set -euo pipefail
: "${MODEL_PATH:?local deepseek-ai/DeepSeek-V4.1-Flash snapshot}"
: "${SERVED_MODEL_NAME:?}" "${GATEWAY_ADDR:?}" "${DECODE_HEAD_ADDR:?}"
: "${DISAGGREGATION_IB_DEVICE:?}" "${SLURM_NODEID:?}"
: "${DECODE_NODES:?}" "${DECODE_GPUS:?}" "${ENGRAM_DECODE_STORE:?}"
: "${DECODE_MAX_NUM_SEQS:?}" "${DECODE_MAX_CG:?}" "${DECODE_EXTRA_SLOTS:?}"
: "${DSPARK_BLOCK_SIZE:?}" "${SPEC_NUM_STEPS:?}" "${SPEC_NUM_DRAFT_TOKENS:?}"
: "${SYNTHETIC_AL:?}" "${SPEC_MODE:?choose synthetic or probabilistic}"
: "${DECODE_RPC_PORT:=31100}" "${DECODE_PORT:=18447}"
: "${DECODE_METRICS_PORT:=19091}" "${DECODE_DIST_PORT:=29601}"

[[ "$MODEL_PATH" == /* && -d "$MODEL_PATH" ]] || {
    echo "MODEL_PATH must be an existing absolute directory: $MODEL_PATH" >&2
    exit 2
}

export PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:0.95
export TOKENSPEED_DSV41_MQA_REDUCE_DTYPE=bfloat16
export TOKENSPEED_PREFILL_INDEX_LOGITS_MB=2048
export TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT=180
export TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT=300
export TOKENSPEED_JIT_COMPILE_CHECK=error
export NCCL_MNNVL_ENABLE=1
export NCCL_CUMEM_ENABLE=1
export NO_PROXY='*' no_proxy='*'
export MOONCAKE_LOCAL_HOSTNAME="$(hostname -s)"
export OMP_NUM_THREADS=4 MAX_JOBS=8
ulimit -c 0

WORKER_HOST=$(hostname -i | awk '{print $1}')
CG_SIZES=()
for ((bs = 1; bs <= DECODE_MAX_CG; bs++)); do
    CG_SIZES+=("$bs")
done

EXTRA_ARGS=()
if (( DSPARK_BLOCK_SIZE != 5 )); then
    EXTRA_ARGS+=(--hf-overrides "{\"dspark_block_size\":$DSPARK_BLOCK_SIZE}")
fi
case "$SPEC_MODE" in
    synthetic)
        # Throughput leaderboard mode: force the model's golden acceptance
        # length without speculative sampling overhead, matching InferenceX.
        EXTRA_ARGS+=(
            --sampling-backend greedy
            --speculative-rejection-sample-method synthetic
            --synthetic-acceptance-length "$SYNTHETIC_AL"
        )
        ;;
    probabilistic)
        EXTRA_ARGS+=(
            --sampling-backend sonic
            --enable-speculative-sampling
        )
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
    --port "$DECODE_PORT" \
    --dist-init-addr "$DECODE_HEAD_ADDR:$DECODE_DIST_PORT" \
    --nnodes "$DECODE_NODES" \
    --node-rank "$SLURM_NODEID" \
    --base-gpu-id 0 \
    --gpu-id-step 1 \
    --attn-tp-size 1 \
    --pipeline-parallel-size 1 \
    --data-parallel-size "$DECODE_GPUS" \
    --ep-size "$DECODE_GPUS" \
    --moe-backend mega_moe \
    --deepseek-v4-mega-moe-max-num-tokens 2560 \
    --chunked-prefill-size 2560 \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "$DISAGGREGATION_IB_DEVICE" \
    --disaggregation-layerwise-interval 0 \
    --disaggregation-decode-extra-slots "$DECODE_EXTRA_SLOTS" \
    --data-parallel-address "$GATEWAY_ADDR" \
    --data-parallel-rpc-port "$DECODE_RPC_PORT" \
    --zmq-engine-index 0 \
    --gpu-memory-utilization 0.88 \
    --max-num-seqs "$DECODE_MAX_NUM_SEQS" \
    --max-cudagraph-capture-size "$DECODE_MAX_CG" \
    --cudagraph-capture-sizes "${CG_SIZES[@]}" \
    --enable-dp-local-cuda-graph \
    --disable-kvstore \
    --disable-prefill-graph \
    --disable-prefix-caching \
    --enable-eplb \
    --eplb-balance-draft \
    --ep-num-redundant-experts "$DECODE_GPUS" \
    --expert-distribution-recorder-mode stat \
    --ep-dispatch-algorithm static \
    --eplb-window-size 3000 \
    --eplb-rebalance-num-iterations 15000 \
    --eplb-rebalance-layers-per-chunk 8 \
    --engram-group-size "$DECODE_GPUS" \
    --engram-group-store "$ENGRAM_DECODE_STORE" \
    --speculative-algorithm DSPARK \
    --speculative-num-steps "$SPEC_NUM_STEPS" \
    --speculative-num-draft-tokens "$SPEC_NUM_DRAFT_TOKENS" \
    --speculative-eagle-topk 1 \
    --stream-interval 32 \
    --enable-metrics \
    --metrics-host 0.0.0.0 \
    --metrics-port "$DECODE_METRICS_PORT" \
    "${EXTRA_ARGS[@]}"
