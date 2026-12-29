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

"""Readiness and cache reset for DeepSeek-V4.1-Flash AgentX PD deployments.

All operations use SMG gateway HTTP endpoints backed by the gateway's ZMQ lane:

* ``wait-ready``: wait until every prefill and decode attention-DP rank is
  healthy and idle, then verify a short chat completion.
* ``wait-idle``: wait until all attention-DP ranks have drained in-flight work.
* ``reset``: wait for idle engines and flush Device and local Host KV caches so
  every benchmark point starts cold.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(
    gateway: str,
    path: str,
    body: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> Any:
    """Send a JSON HTTP request to the SMG gateway and decode the reply.

    Args:
        gateway: Base URL of the SMG gateway (``http://host:port``).
        path: Request path starting with ``/``.
        body: Optional JSON payload; when omitted, sends a GET request.
        timeout: Socket timeout in seconds.

    Returns:
        The JSON-decoded response body (or ``None`` when the body is empty).
    """
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"{gateway}{path}",
        data=data,
        method="GET" if body is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"null")


def check_healthy_workers(
    gateway: str,
    expected_prefill: int,
    expected_decode: int,
) -> None:
    """Verify every expected prefill and decode DP rank is healthy in SMG.

    Args:
        gateway: Base URL of the SMG gateway.
        expected_prefill: Expected number of healthy prefill DP ranks.
        expected_decode: Expected number of healthy decode DP ranks.

    Raises:
        RuntimeError: If the observed healthy prefill or decode rank count
            does not match the expected counts.
    """
    report = http_json(gateway, "/workers")
    workers = [w for w in report.get("workers", []) if w.get("is_healthy") is True]
    prefill = sum(1 for w in workers if w.get("worker_type") == "prefill")
    decode = sum(1 for w in workers if w.get("worker_type") == "decode")
    if prefill != expected_prefill or decode != expected_decode:
        raise RuntimeError(
            f"waiting for healthy workers: prefill={prefill}/{expected_prefill}, "
            f"decode={decode}/{expected_decode}"
        )


def check_idle_ranks(
    gateway: str,
    expected_prefill: int,
    expected_decode: int,
) -> None:
    """Verify all prefill and decode DP ranks report zero active requests.

    Args:
        gateway: Base URL of the SMG gateway.
        expected_prefill: Expected number of prefill DP ranks.
        expected_decode: Expected number of decode DP ranks.

    Raises:
        RuntimeError: If rank telemetry is incomplete or any rank reports
            running or waiting requests.
    """
    report = http_json(gateway, "/get_loads")
    loads = report.get("loads", [])
    expected_total = expected_prefill + expected_decode
    if len(loads) != expected_total:
        raise RuntimeError(f"expected {expected_total} rank loads, got {len(loads)}")
    counts = {"prefill": 0, "decode": 0}
    for row in loads:
        worker_type = row.get("worker_type")
        if worker_type in counts:
            counts[worker_type] += 1
        if row.get("num_running_reqs") or row.get("num_waiting_reqs"):
            raise RuntimeError(
                f"{worker_type} rank {row.get('dp_rank')} still has active requests"
            )
    if counts["prefill"] != expected_prefill or counts["decode"] != expected_decode:
        raise RuntimeError(
            f"incomplete rank telemetry: prefill={counts['prefill']}/{expected_prefill}, "
            f"decode={counts['decode']}/{expected_decode}"
        )


def wait_ready(
    gateway: str,
    expected_prefill: int,
    expected_decode: int,
    model: str,
    timeout_s: float,
) -> None:
    """Wait until all PD workers are healthy and answer a smoke completion.

    Args:
        gateway: Base URL of the SMG gateway.
        expected_prefill: Expected number of healthy prefill DP ranks.
        expected_decode: Expected number of healthy decode DP ranks.
        model: Served model name passed to ``/v1/chat/completions``.
        timeout_s: Maximum wall-clock wait duration in seconds.

    Raises:
        TimeoutError: If the deployment does not become ready before
            ``timeout_s`` elapses.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            check_healthy_workers(gateway, expected_prefill, expected_decode)
            reply = http_json(
                gateway,
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "What is 17*23?"}],
                    "max_tokens": 32,
                    "temperature": 0,
                },
                timeout=120.0,
            )
            completion_tokens = reply["usage"]["completion_tokens"]
            finish_reason = reply["choices"][0]["finish_reason"]
            if completion_tokens <= 0:
                raise RuntimeError(f"smoke request returned empty completion: {reply}")
        except (
            OSError,
            urllib.error.URLError,
            RuntimeError,
            KeyError,
            IndexError,
        ) as error:
            if time.monotonic() > deadline:
                raise TimeoutError(str(error)) from error
            print(json.dumps({"pending": str(error)}), flush=True)
        else:
            print(
                json.dumps(
                    {
                        "ready": True,
                        "completion_tokens": completion_tokens,
                        "finish": finish_reason,
                    }
                ),
                flush=True,
            )
            return
        time.sleep(15)


def wait_idle(
    gateway: str,
    expected_prefill: int,
    expected_decode: int,
    timeout_s: float,
) -> None:
    """Poll SMG until all prefill and decode ranks are idle.

    Args:
        gateway: Base URL of the SMG gateway.
        expected_prefill: Expected number of prefill DP ranks.
        expected_decode: Expected number of decode DP ranks.
        timeout_s: Maximum wall-clock wait duration in seconds.

    Raises:
        TimeoutError: If ranks remain busy after ``timeout_s`` elapses.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            check_idle_ranks(gateway, expected_prefill, expected_decode)
            return
        except (OSError, urllib.error.URLError, RuntimeError) as error:
            if time.monotonic() >= deadline:
                raise TimeoutError(str(error)) from error
            print(json.dumps({"pending": str(error)}), flush=True)
        time.sleep(2)


def reset_caches(
    gateway: str,
    expected_prefill: int,
    expected_decode: int,
    timeout_s: float,
) -> None:
    """Wait for idle engines and flush Device and local Host KV caches.

    Args:
        gateway: Base URL of the SMG gateway.
        expected_prefill: Expected number of prefill DP ranks.
        expected_decode: Expected number of decode DP ranks.
        timeout_s: Maximum wait duration in seconds for engines to drain.

    Raises:
        TimeoutError: If engines do not drain within ``timeout_s``.
        RuntimeError: If ``/flush_cache`` does not confirm every expected
            worker flushed its cache.
    """
    wait_idle(gateway, expected_prefill, expected_decode, timeout_s)
    reply = http_json(gateway, "/flush_cache", {}, timeout=120.0)
    print(json.dumps({"flush_cache": reply}), flush=True)
    expected_total = expected_prefill + expected_decode
    if (
        reply.get("status") != "success"
        or reply.get("workers_flushed") != expected_total
        or reply.get("total_workers") != expected_total
        or reply.get("total_zmq_workers_skipped", 0) != 0
    ):
        raise RuntimeError(f"not every engine cache was flushed: {reply}")
    time.sleep(3)
    check_idle_ranks(gateway, expected_prefill, expected_decode)


def main() -> None:
    """Parse CLI arguments and run the requested engine control action."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("action", choices=["wait-ready", "wait-idle", "reset"])
    parser.add_argument(
        "--gateway", required=True, help="gateway URL, http://host:port"
    )
    parser.add_argument(
        "--prefill-ranks",
        type=int,
        required=True,
        help="total prefill attention-DP ranks",
    )
    parser.add_argument(
        "--decode-ranks",
        type=int,
        required=True,
        help="total decode attention-DP ranks",
    )
    parser.add_argument("--model", help="served model name for wait-ready")
    parser.add_argument(
        "--timeout-s", type=float, required=True, help="wait deadline in seconds"
    )
    args = parser.parse_args()
    if args.action == "wait-ready":
        if not args.model:
            parser.error("wait-ready requires --model")
        wait_ready(
            args.gateway,
            args.prefill_ranks,
            args.decode_ranks,
            args.model,
            args.timeout_s,
        )
    elif args.action == "wait-idle":
        wait_idle(args.gateway, args.prefill_ranks, args.decode_ranks, args.timeout_s)
    else:
        reset_caches(
            args.gateway, args.prefill_ranks, args.decode_ranks, args.timeout_s
        )


if __name__ == "__main__":
    main()
