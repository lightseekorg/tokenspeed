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
: "${MODEL_PATH:?local nvidia/Kimi-K3-NVFP4 snapshot}"
: "${TOKENIZER_PATH:?local real-file tokenizer directory}"
: "${DRAFT_MODEL_PATH:?local lightseekorg/kimi-k3-eagle3-mla snapshot}"
: "${AGENTX_HEAD:?}" "${SLURM_NODEID:?}"

for model_dir in "$MODEL_PATH" "$TOKENIZER_PATH" "$DRAFT_MODEL_PATH"; do
    [[ "$model_dir" == /* && -d "$model_dir" ]] || {
        echo "Model paths must be existing absolute directories: $model_dir" >&2
        exit 2
    }
done
unset TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE
unset TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN
export NO_PROXY='*' no_proxy='*'

exec ts serve \
    --model "$MODEL_PATH" \
    --tokenizer "$TOKENIZER_PATH" \
    --served-model-name kimi-k3-agentx-dcp8 \
    --world-size 8 --nprocs-per-node 4 --nnodes 2 --node-rank "$SLURM_NODEID" \
    --dist-init-addr "$AGENTX_HEAD:29500" \
    --disaggregation-mode null \
    --attn-tp-size 8 --dense-tp-size 8 --moe-tp-size 8 \
    --ep-size 1 --data-parallel-size 1 --all2all-backend none \
    --kv-parallel-size 8 --query-context-parallel-size 1 --decode-context-parallel-size 8 \
    --lm-head-tp-size 8 \
    --max-model-len 1048576 \
    --max-num-seqs 128 \
    --gpu-memory-utilization 0.9 \
    --disable-cuda-graph-padding \
    --max-cudagraph-capture-size 128 \
    --cudagraph-capture-sizes {1..128} \
    --trust-remote-code \
    --attention-backend tokenspeed_mla \
    --kda-backend cudnn \
    --moe-backend flashinfer_trtllm \
    --dense-gemm-backend trtllm_cutedsl \
    --kv-cache-dtype fp8 --mamba-ssm-dtype bfloat16 \
    --linear-attn-history-capacity 4 \
    --checkpoint-retention-leaf-distance 1 \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
    --speculative-num-steps 3 \
    --speculative-num-draft-tokens 4 \
    --speculative-eagle-topk 1 \
    --drafter-attention-backend tokenspeed_mla \
    --sampling-backend greedy \
    --synthetic-acceptance-length 3.0 \
    --language-model-only \
    --disable-health-check \
    --enable-metrics \
    --metrics-host 0.0.0.0 \
    --metrics-port 8010 \
    --reasoning-parser passthrough \
    --tool-call-parser passthrough \
    --host 0.0.0.0 \
    --port 8000 \
    --engine-startup-timeout 7200
