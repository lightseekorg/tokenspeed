#!/usr/bin/env bash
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

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../model_config.sh"

export TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH=auto
export TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB=2048
# FP8 QSA prefill calls outside the BF16 scratch use the CuTe DSL kernel instead of FlashInfer FA2.
export TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_SPARSE_ATTENTION=cute_dsl_blackwell_qsa_sparse_attention

# Aligned with InferenceX Qwen3.8-Flash-Next FP4 AgentX recipe, using TP4 + EP4 + FP8 KV.
# Pins --sampling-backend greedy because the benchmark sends top_k=1 greedy requests
# and avoids DeepInfer's single-CTA V=248k low-batch overhead on this greedy gate.
exec ts serve \
    --model "$QWEN_MODEL_ID" \
    --revision "$QWEN_MODEL_REVISION" \
    --tokenizer "$QWEN_TOKENIZER_PATH" \
    --tokenizer-path "$QWEN_TOKENIZER_PATH" \
    --trust-remote-code \
    --speculative-draft-model-quantization modelopt_mixed \
    --attn-tp-size 4 \
    --ep-size 4 \
    --attention-backend trtllm \
    --drafter-attention-backend trtllm \
    --sampling-backend greedy \
    --moe-backend flashinfer_trtllm \
    --draft-moe-backend flashinfer_trtllm \
    --mamba-ssm-dtype bfloat16 \
    --kv-cache-dtype fp8_e4m3 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 32 \
    --chunked-prefill-size 16384 \
    --max-prefill-tokens 16384 \
    --speculative-algorithm MTP \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --enable-state-checkpoint-in-forward \
    --checkpoint-retention-requests 0 \
    --hf-overrides '{"ple_offload_embedding":true}' \
    --prefill-graph-max-tokens 8192 \
    --enable-qsa-prefill-bf16-scratch \
    --disable-cudagraph-memory-reserve \
    --max-cudagraph-capture-size 32 \
    --cudagraph-capture-sizes 1 2 4 8 16 24 32 \
    --enable-prefix-caching \
    --kvstore-size 64 \
    --retraction-snapshot-host-gb 4 \
    --kvstore-io-backend kernel \
    --kvstore-write-policy write_back \
    --engine-startup-timeout 7200 \
    --host 127.0.0.1 \
    --port 8000 \
    "$@"
