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

"""Reject incomplete serving evidence in the MiniMax execution-path checks."""

import io
import json
from test.ci_system.minimax_amd_paths import (
    check_usage,
    inflight_requests,
    stream_events,
)

import pytest


def test_stream_retains_content_and_usage_until_done():
    chunks = [
        {"choices": [{"text": "hello", "finish_reason": None}]},
        {"choices": [{"text": "", "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
    ]
    wire = (
        b": heartbeat\n\n"
        + b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
        + b"data: [DONE]\n\n"
    )
    assert list(stream_events(io.BytesIO(wire))) == chunks


@pytest.mark.parametrize("wire", [b"", b'data: {"choices": []}\n\n'])
def test_truncated_stream_fails(wire):
    with pytest.raises(ValueError, match="without"):
        list(stream_events(io.BytesIO(wire)))


def test_stream_error_is_not_a_successful_completion():
    with pytest.raises(ValueError, match="request failed"):
        list(
            stream_events(io.BytesIO(b'data: {"error": "cancelled"}\n\ndata: [DONE]\n'))
        )


@pytest.mark.parametrize("prompt,generated", [(8, 16), (8192, 1), (2048, 32)])
def test_exact_token_budget(prompt, generated):
    check_usage(
        {"prompt_tokens": prompt, "completion_tokens": generated},
        prompt_tokens=prompt,
        output_tokens=generated,
    )


@pytest.mark.parametrize(
    "actual",
    [
        {"prompt_tokens": 7, "completion_tokens": 16},
        {"prompt_tokens": 8, "completion_tokens": 15},
    ],
)
def test_wrong_prompt_or_early_stop_fails(actual):
    with pytest.raises(ValueError, match="token counts"):
        check_usage(actual, prompt_tokens=8, output_tokens=16)


def test_inflight_counts_all_engine_series():
    metrics = 'tokenspeed:num_requests_inflight{dp_rank="0"} 2\n'
    metrics += 'tokenspeed:num_requests_inflight{dp_rank="1"} 3\n'
    metrics += 'tokenspeed:num_requests_running{dp_rank="0"} 1\n'
    assert inflight_requests(metrics) == 5


@pytest.mark.parametrize("value", ["NaN", "Inf", "-1"])
def test_invalid_inflight_metric_fails(value):
    with pytest.raises(ValueError, match="invalid"):
        inflight_requests(f"tokenspeed:num_requests_inflight {value}\n")


def test_missing_inflight_metric_is_not_idle():
    with pytest.raises(ValueError, match="Missing"):
        inflight_requests("tokenspeed:num_requests_running 0\n")
