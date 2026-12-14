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

# Runs one AgentX replay point against a running DeepSeek-V4.1-Flash PD deployment.
set -euo pipefail
: "${CLIENT_ROOT:?}" "${CLIENT_CACHE:?}" "${GATEWAY_URL:?}" "${MODEL_PATH:?}"
: "${RESULT_DIR:?}" "${CONCURRENCY:?}" "${DURATION:?}"
: "${DEPLOYMENT:?}" "${SERVED_MODEL_NAME:?}" "${KV_OFFLOAD_DRAM_SIZE:?}"
: "${SERVER_METRICS_URLS:?}" "${PREFILL_WORKERS:?}" "${PREFILL_GPUS_PER_WORKER:?}"
: "${DECODE_GPUS:?}" "${TOTAL_GPUS:?}"

mkdir -p "$RESULT_DIR"
unset PYTHONPATH AIPERF_CLIENT_SOURCE_ROOT
export PYTHONPATH="$CLIENT_ROOT/inferencex/inferencex-e2e"
export MODEL=deepseek-ai/DeepSeek-V4.1-Flash MODEL_PREFIX=dsv41flash FRAMEWORK=tokenspeed
export RUNNER_TYPE=gb300 PRECISION=fp4 SPEC_DECODING=dspark
export CONC="$CONCURRENCY" DURATION SERVED_MODEL_NAME
export IS_MULTINODE=true DISAGG=true GPU_COUNT="$TOTAL_GPUS"
export TP="$DECODE_GPUS" EP_SIZE="$DECODE_GPUS" DCP_SIZE=1 DP_ATTENTION=true
export PP_SIZE=1 PCP_SIZE=1 KV_OFFLOADING=dram KV_OFFLOAD_DRAM_SIZE
export KV_OFFLOAD_BACKEND=native KV_OFFLOAD_BACKEND_METADATA='{"name":"native"}'
export PREFILL_NUM_WORKERS="$PREFILL_WORKERS"
export PREFILL_GPUS_PER_WORKER="$PREFILL_GPUS_PER_WORKER"
export PREFILL_TP="$PREFILL_GPUS_PER_WORKER" PREFILL_EP="$PREFILL_GPUS_PER_WORKER"
export PREFILL_DP_ATTN=true PREFILL_PP_SIZE=1 PREFILL_PCP_SIZE=1 PREFILL_DCP_SIZE=1
export DECODE_NUM_WORKERS=1 DECODE_GPUS_PER_WORKER="$DECODE_GPUS"
export DECODE_TP="$DECODE_GPUS" DECODE_EP="$DECODE_GPUS"
export DECODE_DP_ATTN=true DECODE_PP_SIZE=1 DECODE_PCP_SIZE=1 DECODE_DCP_SIZE=1

extra_inputs='{"chat_template_kwargs":{"reasoning_effort":"high","thinking":true},"temperature":1.0}'

export AIPERF_REQUIRED_SERVER_METRIC_PREFIX='tokenspeed:'
export AIPERF_HTTP_KEEPALIVE_TIMEOUT=60
export AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true
export AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0
export ENABLE_AGENTX_POWER=0 REQUIRE_POWER=0 EVAL_ONLY=false
export WEKA_LOADER_OVERRIDE=semianalysis_cc_traces_weka_062126
export AGENTIC_OUTPUT_DIR="$RESULT_DIR" RESULT_FILENAME=inferencex_result
export AIPERF_DATASET_WEKA_PARALLEL_WORKERS=2 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_CACHE="$CLIENT_CACHE/hub"
export HF_DATASETS_CACHE="$CLIENT_CACHE/datasets"
export HF_MODULES_CACHE="$CLIENT_CACHE/modules"
export HF_DATASETS_OFFLINE=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE MAX_MODEL_LEN AIPERF_MAX_CONTEXT_LENGTH

REPLAY_CMD=(
    agentx profile --url "$GATEWAY_URL" --endpoint /v1/chat/completions
    --model "$SERVED_MODEL_NAME" --tokenizer "$MODEL_PATH" --tokenizer-trust-remote-code
    --public-dataset semianalysis_cc_traces_weka_062126
    --concurrency "$CONC" --benchmark-duration "$DURATION"
    --trace-idle-gap-cap-seconds 300
    --benchmark-grace-period 900 --request-timeout-seconds 21600
    --failed-request-threshold 0.1 --random-seed 42
    --extra-inputs "$extra_inputs" --output-artifact-dir "$RESULT_DIR/aiperf_artifacts"
)
if [[ -n "${WARMUP_REQUESTS_PER_LANE:-}" ]]; then
    REPLAY_CMD+=(--warmup-requests-per-lane "$WARMUP_REQUESTS_PER_LANE")
fi
IFS=, read -r -a metrics_urls <<< "$SERVER_METRICS_URLS"
REPLAY_CMD+=(--server-metrics "${metrics_urls[@]}")
if (( DURATION < 900 )); then
    REPLAY_CMD+=(--unsafe-override)
fi

printf '%q ' "${REPLAY_CMD[@]}" > "$RESULT_DIR/client-command.txt"
printf '\n' >> "$RESULT_DIR/client-command.txt"
replay_status=0
"${REPLAY_CMD[@]}" || replay_status=$?

python3 -m infx.results.agentic.process_agentic_result
python3 -m infx.results.agentic.analyze_benchmark_distributions \
    "$RESULT_DIR/aiperf_artifacts" -o "$RESULT_DIR" || true
python3 -m infx.results.agentic.validate_agentic_result \
    "$RESULT_DIR/aiperf_artifacts" --failed-request-threshold 0.1
test -s "$RESULT_DIR/aiperf_artifacts/server_metrics_export.json"
test -s "$RESULT_DIR/aiperf_artifacts/server_metrics_export.csv"
grep -q '"tokenspeed:' "$RESULT_DIR/aiperf_artifacts/server_metrics_export.json"
exit "$replay_status"
