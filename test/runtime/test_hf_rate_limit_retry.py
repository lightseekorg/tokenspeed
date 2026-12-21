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

"""Tests for Hugging Face Hub rate limits and transient failures."""

import os
import sys
from collections.abc import Iterable

import httpx
import pytest
from huggingface_hub.utils import HfHubHTTPError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime import hf_hub_retry
from tokenspeed.runtime.hf_hub_retry import call_with_hf_rate_limit_retry


def _hf_error(status: int, retry_after: str | None = None) -> HfHubHTTPError:
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    request = httpx.Request("GET", "https://huggingface.co/api/models/acme/model")
    response = httpx.Response(status, headers=headers, request=request)
    return HfHubHTTPError(f"{status} error", response=response)


def _flaky(errors: Iterable[Exception], result: str = "ok"):
    queue = list(errors)

    def call() -> str:
        if queue:
            raise queue.pop(0)
        return result

    return call


@pytest.fixture
def recorded_sleeps(monkeypatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(hf_hub_retry.time, "sleep", sleeps.append)
    return sleeps


def test_success_skips_retry(recorded_sleeps) -> None:
    assert call_with_hf_rate_limit_retry("testing", _flaky([])) == "ok"
    assert recorded_sleeps == []


def test_rate_limit_waits_for_retry_after_then_succeeds(recorded_sleeps) -> None:
    errors = [_hf_error(429, "30"), _hf_error(429, "30")]

    assert call_with_hf_rate_limit_retry("testing", _flaky(errors)) == "ok"
    assert len(recorded_sleeps) == 2
    for slept in recorded_sleeps:
        assert 30 <= slept <= 30 * 1.25


def test_transient_server_errors_are_retried(recorded_sleeps) -> None:
    errors = [_hf_error(status) for status in (500, 502, 503, 504)]

    assert call_with_hf_rate_limit_retry("testing", _flaky(errors)) == "ok"
    assert len(recorded_sleeps) == 4


def test_connect_timeout_retries_without_a_response(recorded_sleeps) -> None:
    call = _flaky([httpx.ConnectTimeout("TLS handshake timed out")])

    assert call_with_hf_rate_limit_retry("listing weights", call) == "ok"
    assert len(recorded_sleeps) == 1
    assert 5.0 <= recorded_sleeps[0] <= 5.0 * 1.25


def test_non_retryable_error_propagates_immediately(recorded_sleeps) -> None:
    with pytest.raises(HfHubHTTPError):
        call_with_hf_rate_limit_retry("testing", _flaky([_hf_error(404)]))
    assert recorded_sleeps == []


def test_missing_retry_after_uses_exponential_backoff(recorded_sleeps) -> None:
    errors = [_hf_error(429), _hf_error(429), _hf_error(429)]

    assert call_with_hf_rate_limit_retry("testing", _flaky(errors)) == "ok"
    assert len(recorded_sleeps) == 3
    for slept, base in zip(recorded_sleeps, (5.0, 10.0, 20.0), strict=True):
        assert base <= slept <= base * 1.25


def test_unparseable_retry_after_uses_exponential_backoff(recorded_sleeps) -> None:
    errors = [_hf_error(429, "Thu, 01 Jan 1970 00:00:00 GMT")]

    assert call_with_hf_rate_limit_retry("testing", _flaky(errors)) == "ok"
    assert len(recorded_sleeps) == 1
    assert 5.0 <= recorded_sleeps[0] <= 5.0 * 1.25


@pytest.mark.parametrize("status", [429, 504])
def test_gives_up_once_retry_budget_is_exhausted(
    recorded_sleeps, monkeypatch, status
) -> None:
    monkeypatch.setattr(hf_hub_retry, "HF_RATE_LIMIT_RETRY_BUDGET_S", 40.0)

    error = _hf_error(status, "30")

    def always_fails() -> str:
        raise error

    with pytest.raises(HfHubHTTPError) as caught:
        call_with_hf_rate_limit_retry("testing", always_fails)
    assert caught.value is error
    assert len(recorded_sleeps) == 1
