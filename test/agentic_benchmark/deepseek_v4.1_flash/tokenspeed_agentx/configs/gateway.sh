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

# Launches the SMG router for DeepSeek-V4.1-Flash PD disaggregation.
set -euo pipefail
: "${GATEWAY_ADDR:?}" "${MODEL_PATH:?local deepseek-ai/DeepSeek-V4.1-Flash snapshot}"
: "${SERVED_MODEL_NAME:?}" "${PREFILL_WORKERS:?}"
: "${PREFILL_RPC_PORT_BASE:=31000}" "${DECODE_RPC_PORT:=31100}"
: "${GATEWAY_PORT:=8002}" "${GATEWAY_METRICS_PORT:=29002}"

ulimit -n 1048576 2>/dev/null || ulimit -n 131072 2>/dev/null || ulimit -n 65536 || true
export NO_PROXY='*' no_proxy='*'

PREFILL_ARGS=()
for ((idx = 0; idx < PREFILL_WORKERS; idx++)); do
    PREFILL_ARGS+=(--prefill "tcp://$GATEWAY_ADDR:$((PREFILL_RPC_PORT_BASE + idx))")
done

exec python3 -m smg launch \
    --pd-disaggregation \
    --backend tokenspeed \
    "${PREFILL_ARGS[@]}" \
    --decode "tcp://$GATEWAY_ADDR:$DECODE_RPC_PORT" \
    --host 0.0.0.0 \
    --port "$GATEWAY_PORT" \
    --prometheus-port "$GATEWAY_METRICS_PORT" \
    --model-path "$MODEL_PATH" \
    --tokenizer-path "$MODEL_PATH" \
    --model-alias "$SERVED_MODEL_NAME=$MODEL_PATH" \
    --reasoning-parser deepseek_v4.1 \
    --tool-call-parser deepseek_v4.1 \
    --prefill-policy manual \
    --assignment-mode min_load \
    --decode-policy power_of_two \
    --power-of-two-load-metric least_requests \
    --disable-load-monitoring \
    --disable-circuit-breaker \
    --disable-retries \
    --disable-worker-overload-protection \
    --disable-health-check \
    --tokenizer-cache-enable-l0 \
    --tokenizer-cache-enable-l1 \
    --routing-key-headers x-dynamo-parent-session-id x-correlation-id \
    --dp-aware \
    --prefill-dp-aware true \
    --decode-dp-aware true \
    --worker-wedge-secs 600 \
    --pd-admission-wait-secs 3600 \
    --worker-startup-timeout-secs 3600 \
    --zmq-startup-timeout-secs 3600 \
    --max-concurrent-requests 16384 \
    --queue-size 32768 \
    --queue-timeout-secs 3600 \
    --request-timeout-secs 3600 \
    --idle-connection-timeout-secs 3600 \
    --sse-keepalive-secs 15 \
    --log-level warn
