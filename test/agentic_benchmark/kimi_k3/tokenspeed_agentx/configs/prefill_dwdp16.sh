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

# One node of the DWDP16 prefill role (all four GPUs of the first four nodes).
# Launched on every prefill node by serve_dwdp16_dep16.sh.
set -euo pipefail
: "${AGENTX_HEAD:?}" "${GATEWAY_ADDR:?}" "${MODEL_PATH:?}" "${TOKENIZER_PATH:?}" "${DRAFT_MODEL_PATH:?}"
: "${DISAGGREGATION_IB_DEVICE:?}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
shared_l2_config=$(sed "s/@HEAD@/$AGENTX_HEAD/" "$SCRIPT_DIR/shared_l2.json")

export TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE=1
export TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE=1
export TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE=1
export TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT=3600
export TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600
export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024
unset PYTORCH_CUDA_ALLOC_CONF TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN
export LD_LIBRARY_PATH=/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export NO_PROXY='*' no_proxy='*'
export MOONCAKE_LOCAL_HOSTNAME="$(hostname -s)"
export OMP_NUM_THREADS=4
# Bounds FlashInfer's JIT builds at first start, which otherwise run one compiler
# per core beside the shared L2 pool's host memory.
export MAX_JOBS=8
ulimit -c 0

# --max-num-seqs is global: 64 request slots per attention-DP rank. Every rank
# dials the gateway's prefill handshake at GATEWAY_ADDR:31000. Memory
# utilization 0.88 leaves room for the MLA prefix loop at multiplier 4.
exec python3 -m tokenspeed.runtime.entrypoints.engine \
    --model "$MODEL_PATH" \
    --tokenizer "$TOKENIZER_PATH" \
    --served-model-name kimi-k3-agentx-pd \
    --world-size 16 --nprocs-per-node 4 --nnodes 4 --node-rank "$SLURM_NODEID" --base-gpu-id 0 --gpu-id-step 1 \
    --dist-init-addr "$AGENTX_HEAD:29401" \
    --data-parallel-address "$GATEWAY_ADDR" --data-parallel-rpc-port 31000 --zmq-engine-index 0 \
    --attn-tp-size 1 --data-parallel-size 16 --moe-tp-size 1 \
    --ep-size 1 --moe-weight-sharing-size 16 --all2all-backend none \
    --max-model-len 1048576 --max-num-seqs 1024 --gpu-memory-utilization 0.88 \
    --max-prefill-tokens 24576 --chunked-prefill-size 24576 --prefill-chunk-yield-tokens 12288 \
    --enforce-eager --disable-prefill-graph --prefill-graph-max-tokens 0 \
    --disable-overlap-schedule \
    --disable-kvstore --mamba-ssm-dtype bfloat16 \
    --linear-attn-history-capacity 4 \
    --shared-l2-config "$shared_l2_config" \
    --checkpoint-retention-leaf-distance 1 \
    --trust-remote-code --language-model-only --mm-encoder-tp-mode weights \
    --attention-backend tokenspeed_mla --kda-backend cutedsl_kda \
    --moe-backend flashinfer_cutedsl \
    --kv-cache-dtype fp8 --min-kv-split 8 --mla-chunk-multiplier 4 \
    --kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:20300"}' \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-decode-allocation-policy deferred \
    --disaggregation-layerwise-interval 0 \
    --disaggregation-ib-device "$DISAGGREGATION_IB_DEVICE" \
    --disaggregation-bootstrap-port 8998 \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
    --speculative-num-steps 3 --speculative-num-draft-tokens 4 --speculative-eagle-topk 1 \
    --drafter-attention-backend tokenspeed_mla --sampling-backend greedy \
    --host 0.0.0.0 --port 18446 \
    --enable-metrics --metrics-host 0.0.0.0 --metrics-port 19090 --enable-nvtx \
    --enable-log-request-stats
