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

# One AgentX point against the deployment recorded by its server launcher.
set -euo pipefail
: "${CLIENT_ROOT:?}" "${CLIENT_CACHE:?}" "${GATEWAY_URL:?}" "${TOKENIZER_PATH:?}"
: "${RESULT_DIR:?}" "${CONCURRENCY:?}" "${DURATION:?}" "${WARMUP_REQUESTS_PER_LANE:?}"
: "${DEPLOYMENT:?}" "${SERVED_MODEL_NAME:?}" "${KV_OFFLOAD_DRAM_SIZE:?}" "${SERVER_METRICS_URLS?}"

mkdir "$RESULT_DIR"
unset PYTHONPATH AIPERF_CLIENT_SOURCE_ROOT
export PYTHONPATH="$CLIENT_ROOT/inferencex/inferencex-e2e"
export MODEL=nvidia/Kimi-K3-NVFP4 MODEL_PREFIX=kimik3 FRAMEWORK=tokenspeed
export RUNNER_TYPE=gb300 PRECISION=fp4 SPEC_DECODING=eagle3
export CONC="$CONCURRENCY" DURATION SERVED_MODEL_NAME
export PP_SIZE=1 PCP_SIZE=1 KV_OFFLOADING=dram KV_OFFLOAD_DRAM_SIZE
case "$DEPLOYMENT" in
    dwdp16_dep16)
        export IS_MULTINODE=true DISAGG=true GPU_COUNT=32
        export TP=16 EP_SIZE=16 DCP_SIZE=1 DP_ATTENTION=true
        export PREFILL_NUM_WORKERS=1 PREFILL_GPUS_PER_WORKER=16
        export PREFILL_TP=1 PREFILL_EP=1 PREFILL_DP_ATTN=false PREFILL_DWDP_SIZE=16
        export DECODE_NUM_WORKERS=1 DECODE_GPUS_PER_WORKER=16
        export DECODE_TP=16 DECODE_EP=16 DECODE_DP_ATTN=true
        export PREFILL_PP_SIZE=1 PREFILL_PCP_SIZE=1 PREFILL_DCP_SIZE=1
        export DECODE_PP_SIZE=1 DECODE_PCP_SIZE=1 DECODE_DCP_SIZE=1
        export KV_OFFLOAD_BACKEND=native KV_OFFLOAD_BACKEND_METADATA='{"name":"native"}'
        extra_inputs='{"ignore_eos":true,"temperature":0.0,"top_p":0.95,"top_k":20}'
        grace_seconds=900
        ;;
    dcp8)
        export IS_MULTINODE=false DISAGG=false GPU_COUNT=8
        export TP=8 EP_SIZE=1 DCP_SIZE=8 DP_ATTENTION=false
        export KV_OFFLOAD_BACKEND=kvstore KV_OFFLOAD_BACKEND_METADATA='{"name":"kvstore"}'
        extra_inputs='{"ignore_eos":true,"temperature":1.0,"top_p":0.95,"top_k":20}'
        grace_seconds=30
        ;;
    *) echo "unknown deployment: $DEPLOYMENT" >&2; exit 2 ;;
esac

export AIPERF_HTTP_KEEPALIVE_TIMEOUT=60
export AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true
export AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID=false
export AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=false
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=false
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0
export ENABLE_AGENTX_POWER=0 REQUIRE_POWER=0 EVAL_ONLY=false
export WEKA_LOADER_OVERRIDE=semianalysis_cc_traces_weka_062126
export AGENTIC_OUTPUT_DIR="$RESULT_DIR" RESULT_FILENAME=inferencex_result
export AIPERF_DATASET_WEKA_PARALLEL_WORKERS=2 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_CACHE="$CLIENT_CACHE/hub" HF_DATASETS_CACHE="$CLIENT_CACHE/datasets" HF_MODULES_CACHE="$CLIENT_CACHE/modules"
export HF_DATASETS_OFFLINE=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE MAX_MODEL_LEN AIPERF_MAX_CONTEXT_LENGTH

REPLAY_CMD=(
    agentx profile --url "$GATEWAY_URL" --endpoint /v1/chat/completions
    --model "$SERVED_MODEL_NAME" --tokenizer "$TOKENIZER_PATH" --tokenizer-trust-remote-code
    --public-dataset semianalysis_cc_traces_weka_062126
    --concurrency "$CONC" --benchmark-duration "$DURATION"
    --warmup-requests-per-lane "$WARMUP_REQUESTS_PER_LANE"
    --warmup-grace-period 1800 --trace-idle-gap-cap-seconds 300
    --benchmark-grace-period "$grace_seconds" --request-timeout-seconds 21600
    --failed-request-threshold 0.1 --random-seed 42
    --extra-inputs "$extra_inputs" --output-artifact-dir "$RESULT_DIR/aiperf_artifacts"
)
if [[ -n "$SERVER_METRICS_URLS" ]]; then
    IFS=, read -r -a metrics_urls <<< "$SERVER_METRICS_URLS"
    REPLAY_CMD+=(--server-metrics "${metrics_urls[@]}")
else
    REPLAY_CMD+=(--no-server-metrics)
fi
if (( DURATION < 900 )); then REPLAY_CMD+=(--unsafe-override); fi
printf '%q ' "${REPLAY_CMD[@]}" > "$RESULT_DIR/client-command.txt"
printf '\n' >> "$RESULT_DIR/client-command.txt"
replay_status=0
"${REPLAY_CMD[@]}" || replay_status=$?
python3 -m infx.results.agentic.process_agentic_result
python3 -m infx.results.agentic.analyze_benchmark_distributions \
    "$RESULT_DIR/aiperf_artifacts" -o "$RESULT_DIR" || true
python3 -m infx.results.agentic.validate_agentic_result \
    "$RESULT_DIR/aiperf_artifacts" --failed-request-threshold 0.1
if [[ -n "$SERVER_METRICS_URLS" ]]; then
    test -s "$RESULT_DIR/aiperf_artifacts/server_metrics_export.json"
    test -s "$RESULT_DIR/aiperf_artifacts/server_metrics_export.csv"
    grep -q '"tokenspeed:' "$RESULT_DIR/aiperf_artifacts/server_metrics_export.json"
fi
exit "$replay_status"
