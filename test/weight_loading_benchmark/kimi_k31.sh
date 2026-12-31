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

nodes=${SLURM_STEP_NUM_NODES:?}
ranks=$((nodes * 4))
case "$ranks" in
  8)
    layout=(--attn-tp-size 8 --data-parallel-size 1 --kv-parallel-size 8
            --decode-context-parallel-size 8 --lm-head-tp-size 8
            --moe-backend flashinfer_trtllm --moe-tp-size 8 --ep-size 1)
    ;;
  16|24|32|48)
    layout=(--moe-tp-size 1 --ep-size "$ranks" --lm-head-tp-size 4 --moe-backend mega_moe)
    if (( ranks == 24 || ranks == 48 )); then
      # 896 experts plus 16 replicas divide evenly across both groups.
      layout+=(--ep-num-redundant-experts 16)
    fi
    if (( ranks == 48 )); then
      layout+=(--attn-tp-size 4 --data-parallel-size 12 --kv-parallel-size 4
               --decode-context-parallel-size 4 --dp-sampling)
    else
      layout+=(--attn-tp-size 1 --data-parallel-size "$ranks")
      export TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE=4
      export TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE=4
      export TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE=4
    fi
    ;;
  *)
    echo "Expected 2, 4, 6, 8 or 12 nodes with four GPUs each" >&2
    exit 1
    ;;
esac

exec python3 -m test.weight_loading_benchmark.benchmark \
  --model "${MODEL:?}" --output "${RESULTS:?}/$ranks" --rounds 3 \
  --timeout "${TIMEOUT_SECONDS:-1200}" \
  --nnodes "$nodes" --node-rank "${SLURM_PROCID:?}" --nprocs-per-node 4 \
  --rendezvous "${HEAD:?}:29500" --formats safetensors futuretensor mooncake \
  -- --dist-init-addr "$HEAD:29551" --language-model-only --attention-backend dsa \
  --kv-cache-dtype fp8 --mamba-ssm-dtype float32 --dsa-index-k-format mxfp4 \
  --indexer-logits-dtype bfloat16 --all2all-backend none --disable-kvstore \
  --enforce-eager --disable-prefill-graph --disable-autotune --seed 42 \
  --max-model-len 65536 --max-num-seqs 96 "${layout[@]}"
