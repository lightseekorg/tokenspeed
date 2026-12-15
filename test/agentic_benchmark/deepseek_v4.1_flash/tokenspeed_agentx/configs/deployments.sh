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

# Single source of truth for DeepSeek-V4.1-Flash FP4 GB300 PD deployments.
# Source this file after setting DEPLOYMENT to populate topology, DSpark,
# host-KVStore, CUDA-graph, and default concurrency parameters.

load_deployment_config() {
    local deployment="${1:?deployment name required}"
    case "$deployment" in
        4p1d_dep4_dep16_ds3)
            # 16P + 16D (32 GPUs, 8 nodes): max throughput point.
            PREFILL_WORKERS=4
            PREFILL_GPUS_PER_WORKER=4
            PREFILL_NODES=4
            DECODE_NODES=4
            DECODE_GPUS=16
            DSPARK_BLOCK_SIZE=3
            SPEC_NUM_STEPS=3
            SPEC_NUM_DRAFT_TOKENS=4
            SYNTHETIC_AL=2.90
            DECODE_MAX_NUM_SEQS=2560
            DECODE_MAX_CG=160
            DECODE_EXTRA_SLOTS=256
            KVSTORE_GB=195
            DEFAULT_CONCURRENCY=7600
            ;;
        7p1d_dep2_dep16_ds3)
            # 14P + 16D (30 GPUs, 8 nodes): mid-high throughput DEP16 point.
            PREFILL_WORKERS=7
            PREFILL_GPUS_PER_WORKER=2
            PREFILL_NODES=4
            DECODE_NODES=4
            DECODE_GPUS=16
            DSPARK_BLOCK_SIZE=3
            SPEC_NUM_STEPS=3
            SPEC_NUM_DRAFT_TOKENS=4
            SYNTHETIC_AL=2.90
            DECODE_MAX_NUM_SEQS=2048
            DECODE_MAX_CG=128
            DECODE_EXTRA_SLOTS=256
            KVSTORE_GB=185
            DEFAULT_CONCURRENCY=6800
            ;;
        7p1d_dep4_dep32_ds3)
            # 28P + 32D (60 GPUs, 15 nodes): mid-interactivity DEP32 knee point.
            PREFILL_WORKERS=7
            PREFILL_GPUS_PER_WORKER=4
            PREFILL_NODES=7
            DECODE_NODES=8
            DECODE_GPUS=32
            DSPARK_BLOCK_SIZE=3
            SPEC_NUM_STEPS=3
            SPEC_NUM_DRAFT_TOKENS=4
            SYNTHETIC_AL=2.90
            DECODE_MAX_NUM_SEQS=3072
            DECODE_MAX_CG=96
            DECODE_EXTRA_SLOTS=256
            KVSTORE_GB=195
            DEFAULT_CONCURRENCY=13200
            ;;
        9p1d_dep2_dep32_ds5)
            # 18P + 32D (50 GPUs, 13 nodes): mid-high interactivity DEP32 point.
            PREFILL_WORKERS=9
            PREFILL_GPUS_PER_WORKER=2
            PREFILL_NODES=5
            DECODE_NODES=8
            DECODE_GPUS=32
            DSPARK_BLOCK_SIZE=5
            SPEC_NUM_STEPS=5
            SPEC_NUM_DRAFT_TOKENS=6
            SYNTHETIC_AL=3.51
            DECODE_MAX_NUM_SEQS=1536
            DECODE_MAX_CG=48
            DECODE_EXTRA_SLOTS=192
            KVSTORE_GB=185
            DEFAULT_CONCURRENCY=8800
            ;;
        4p1d_dep4_dep32_ds5)
            # 16P + 32D (48 GPUs, 12 nodes): high-interactivity DEP32 point.
            PREFILL_WORKERS=4
            PREFILL_GPUS_PER_WORKER=4
            PREFILL_NODES=4
            DECODE_NODES=8
            DECODE_GPUS=32
            DSPARK_BLOCK_SIZE=5
            SPEC_NUM_STEPS=5
            SPEC_NUM_DRAFT_TOKENS=6
            SYNTHETIC_AL=3.51
            DECODE_MAX_NUM_SEQS=1216
            DECODE_MAX_CG=38
            DECODE_EXTRA_SLOTS=192
            KVSTORE_GB=195
            DEFAULT_CONCURRENCY=7200
            ;;
        3p1d_dep4_dep32_ds5)
            # 12P + 32D (44 GPUs, 11 nodes): low-latency DEP32 point.
            PREFILL_WORKERS=3
            PREFILL_GPUS_PER_WORKER=4
            PREFILL_NODES=3
            DECODE_NODES=8
            DECODE_GPUS=32
            DSPARK_BLOCK_SIZE=5
            SPEC_NUM_STEPS=5
            SPEC_NUM_DRAFT_TOKENS=6
            SYNTHETIC_AL=3.51
            DECODE_MAX_NUM_SEQS=704
            DECODE_MAX_CG=22
            DECODE_EXTRA_SLOTS=192
            KVSTORE_GB=195
            DEFAULT_CONCURRENCY=4600
            ;;
        *)
            echo "Unknown DEPLOYMENT: $deployment" >&2
            echo "Valid deployments: 4p1d_dep4_dep16_ds3 7p1d_dep2_dep16_ds3 7p1d_dep4_dep32_ds3 9p1d_dep2_dep32_ds5 4p1d_dep4_dep32_ds5 3p1d_dep4_dep32_ds5" >&2
            return 2
            ;;
    esac

    PREFILL_GPUS=$((PREFILL_WORKERS * PREFILL_GPUS_PER_WORKER))
    TOTAL_GPUS=$((PREFILL_GPUS + DECODE_GPUS))
    TOTAL_NODES=$((PREFILL_NODES + DECODE_NODES))
    KV_OFFLOAD_DRAM_GB=$((PREFILL_GPUS * KVSTORE_GB))
    export PREFILL_WORKERS PREFILL_GPUS_PER_WORKER PREFILL_NODES PREFILL_GPUS
    export DECODE_NODES DECODE_GPUS TOTAL_GPUS TOTAL_NODES
    export DSPARK_BLOCK_SIZE SPEC_NUM_STEPS SPEC_NUM_DRAFT_TOKENS SYNTHETIC_AL
    export DECODE_MAX_NUM_SEQS DECODE_MAX_CG DECODE_EXTRA_SLOTS
    export KVSTORE_GB KV_OFFLOAD_DRAM_GB DEFAULT_CONCURRENCY
}
