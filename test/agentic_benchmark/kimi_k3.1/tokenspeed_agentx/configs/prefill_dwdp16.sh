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
: "${MODEL_PATH:?local moonshotai/Kimi-K3.1-Pro snapshot}"
: "${TOKENIZER_PATH:?local real-file tokenizer directory}"
: "${DRAFT_MODEL_PATH:?local Inferact/Kimi-K3.1-Pro-DSpark snapshot}"
: "${GATEWAY_ADDR:?}" "${SLURM_NODEID:?}" "${DISAGGREGATION_IB_DEVICE:?}"

for model_dir in "$MODEL_PATH" "$TOKENIZER_PATH" "$DRAFT_MODEL_PATH"; do
    [[ "$model_dir" == /* && -d "$model_dir" ]] || {
        echo "Model paths must be existing absolute directories: $model_dir" >&2
        exit 2
    }
done
export TOKENSPEED_STARTUP_TIMING=1
export TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT=14400
export TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT=3600
export TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_PREFILL=flashinfer_prims_dsa_prefill
export TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_DECODE=flashinfer_prims_dsa_decode
export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024
unset PYTORCH_CUDA_ALLOC_CONF TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN
export LD_LIBRARY_PATH=/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export NO_PROXY='*' no_proxy='*'
export MOONCAKE_LOCAL_HOSTNAME="$(hostname -s)"
export OMP_NUM_THREADS=4 MAX_JOBS=8
ulimit -c 0

: "${AGENTX_HEAD:?}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
shared_l2_config=$(sed "s/@HEAD@/$AGENTX_HEAD/" "$SCRIPT_DIR/shared_l2.json")
unset TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE
unset TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE
unset TOKENSPEED_THROWAWAY_PRIMSTS TOKENSPEED_THROWAWAY_TOPK_CAPTURE_DIR

exec python3 -m tokenspeed.runtime.entrypoints.engine \
    --model "$MODEL_PATH" \
    --tokenizer "$TOKENIZER_PATH" \
    --served-model-name kimi-k3.1-agentx-pd \
    --trust-remote-code \
    --language-model-only \
    --world-size 16 \
    --nprocs-per-node 4 \
    --base-gpu-id 0 \
    --gpu-id-step 1 \
    --attn-tp-size 1 \
    --data-parallel-size 16 \
    --moe-tp-size 1 \
    --moe-backend flashinfer_cutedsl \
    --kv-cache-dtype fp8 \
    --mamba-ssm-dtype float32 \
    --dsa-index-k-format mxfp4 \
    --indexer-logits-dtype bfloat16 \
    --enable-prefill-throwaway \
    --max-model-len 1048576 \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-layerwise-interval 0 \
    --disaggregation-ib-device "$DISAGGREGATION_IB_DEVICE" \
    --speculative-algorithm DSPARK \
    --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
    --speculative-num-draft-tokens 6 \
    --drafter-attention-backend mha \
    --sampling-backend flashinfer \
    --enable-metrics \
    --metrics-host 0.0.0.0 \
    --enable-log-request-stats \
    --data-parallel-address "$GATEWAY_ADDR" \
    --zmq-engine-index 0 \
    --kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:20300"}' \
    --ep-size 1 \
    --moe-weight-sharing-size 16 \
    --all2all-backend none \
    --disaggregation-mode prefill \
    --disaggregation-bootstrap-port 8998 \
    --dist-init-addr "$AGENTX_HEAD:29401" \
    --port 18446 \
    --metrics-port 19090 \
    --data-parallel-rpc-port 31000 \
    --enforce-eager \
    --disable-prefill-graph \
    --prefill-graph-max-tokens 0 \
    --max-num-seqs 512 \
    --gpu-memory-utilization 0.90 \
    --max-prefill-tokens 32768 \
    --chunked-prefill-size 32768 \
    --enable-nvtx \
    --disable-kvstore \
    --shared-l2-config "$shared_l2_config" \
    --disable-overlap-schedule \
    --disable-autotune \
    --disaggregation-decode-allocation-policy deferred \
    --checkpoint-retention-leaf-distance 1 \
    --deepseek-v4-indexer-prefill-max-logits-mb 2048 \
    --prefill-chunk-yield-tokens 8192 \
    --dense-weight-sharing-size 16 \
    --checkpoint-retention-requests 512 \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --nnodes 4 \
    --node-rank "$SLURM_NODEID" \
    --host 0.0.0.0 \
    --attention-backend dsa \
    --kda-backend auto
