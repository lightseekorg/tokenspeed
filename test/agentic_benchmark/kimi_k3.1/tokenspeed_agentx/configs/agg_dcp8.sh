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
: "${AGENTX_HEAD:?}" "${SLURM_NODEID:?}"

for model_dir in "$MODEL_PATH" "$TOKENIZER_PATH" "$DRAFT_MODEL_PATH"; do
    [[ "$model_dir" == /* && -d "$model_dir" ]] || {
        echo "Model paths must be existing absolute directories: $model_dir" >&2
        exit 2
    }
done
unset TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE
unset TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN
unset TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_PREFILL TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_DSA_DECODE
export TOKENSPEED_STARTUP_TIMING=1
export NO_PROXY='*' no_proxy='*'
export OMP_NUM_THREADS=4 MAX_JOBS=8

exec ts serve \
    --model "$MODEL_PATH" \
    --tokenizer "$TOKENIZER_PATH" \
    --served-model-name kimi-k3.1-agentx-dcp8 \
    --world-size 8 --nprocs-per-node 4 --nnodes 2 --node-rank "$SLURM_NODEID" \
    --dist-init-addr "$AGENTX_HEAD:29500" \
    --disaggregation-mode null \
    --attn-tp-size 8 --dense-tp-size 8 --moe-tp-size 8 \
    --ep-size 1 --data-parallel-size 1 --all2all-backend none \
    --kv-parallel-size 8 --query-context-parallel-size 1 --decode-context-parallel-size 8 \
    --lm-head-tp-size 8 \
    --max-model-len 1048576 --max-num-seqs 128 --gpu-memory-utilization 0.9 \
    --max-prefill-tokens 16384 --chunked-prefill-size 16384 \
    --disable-cuda-graph-padding --max-cudagraph-capture-size 128 \
    --cudagraph-capture-sizes {1..128} \
    --trust-remote-code --language-model-only \
    --attention-backend dsa --kda-backend auto \
    --moe-backend flashinfer_trtllm \
    --kv-cache-dtype fp8 --mamba-ssm-dtype bfloat16 \
    --dsa-index-k-format mxfp4 --indexer-logits-dtype bfloat16 \
    --linear-attn-history-capacity 16 \
    --kvstore-size 170 --kvstore-release-checkpoint-cache \
    --checkpoint-retention-leaf-distance 1 --checkpoint-retention-requests 512 \
    --speculative-algorithm DSPARK \
    --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
    --speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-eagle-topk 1 \
    --drafter-attention-backend mha --sampling-backend flashinfer \
    --enable-speculative-sampling --speculative-rejection-sample-method synthetic \
    --synthetic-acceptance-length 3.671 \
    --disable-health-check --enable-log-request-stats \
    --enable-metrics --metrics-host 0.0.0.0 --metrics-port 8010 \
    --reasoning-parser passthrough --tool-call-parser passthrough \
    --host 0.0.0.0 --port 8000 \
    --engine-startup-timeout 14400 --gateway-startup-timeout 14400
