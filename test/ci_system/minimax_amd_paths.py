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

"""Exercise MiniMax serving paths without collecting a throughput benchmark."""

from __future__ import annotations

import json
import math
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from test.ci_system.minimax_amd_benchmark import cache_counters, cache_hit_percent
from test.ci_system.minimax_amd_smoke import request_json
from typing import Iterable


def stream_events(lines: Iterable[bytes]) -> Iterable[dict]:
    """Decode completion events, rejecting errors and a truncated SSE stream."""
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        if "error" in event:
            raise ValueError(f"Streaming request failed: {event['error']}")
        yield event
    raise ValueError("Stream ended without [DONE]")


def check_usage(usage: dict, *, prompt_tokens: int, output_tokens: int) -> None:
    if (
        usage["prompt_tokens"] != prompt_tokens
        or usage["completion_tokens"] != output_tokens
    ):
        raise ValueError(f"Unexpected generated token counts: {usage}")


def metric_sum(metrics: str, name: str) -> float:
    values = [
        float(value)
        for value in re.findall(
            rf"^{re.escape(name)}(?:\{{[^\n]*\}})?\s+(\S+)",
            metrics,
            re.MULTILINE,
        )
    ]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError(f"Missing or invalid metric: {name}")
    return sum(values)


def inflight_requests(metrics: str) -> float:
    return metric_sum(metrics, "tokenspeed:num_requests_inflight")


def validate_server_paths(
    base: str, output: Path, model_path: Path, *, tp: int, execution_mode: str
) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    allowed = sorted(
        set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    )
    rng = random.Random(73)
    prefix = rng.choices(allowed, k=5734)
    prompt = prefix + rng.choices(allowed, k=8192 - len(prefix))
    report = {
        "tp": tp,
        "execution_mode": execution_mode,
        "scope": "Serving functionality and path validation; no throughput measurement",
        "checks": [],
    }

    def record(name: str, **details) -> None:
        row = {"check": name, "success": True, **details}
        report["checks"].append(row)
        (output / "path-results.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)

    def payload(tokens: list[int], outputs: int) -> dict:
        return {
            "model": "minimax-m3.1-flash",
            "prompt": tokens,
            "temperature": 0,
            "max_tokens": outputs,
            "min_tokens": outputs,
            "ignore_eos": True,
        }

    def complete(tokens: list[int], outputs: int) -> dict:
        response = request_json(
            f"{base}/v1/completions", payload(tokens, outputs), timeout=600
        )
        check_usage(response["usage"], prompt_tokens=len(tokens), output_tokens=outputs)
        if response["choices"][0]["finish_reason"] != "length":
            raise ValueError(
                f"Fixed-length request did not finish at its limit: {response}"
            )
        return response["usage"]

    def metrics() -> str:
        with urllib.request.urlopen(
            "http://127.0.0.1:8081/metrics", timeout=10
        ) as response:
            return response.read().decode()

    def wait_idle(*, admitted_prompt_tokens: float = 0) -> str:
        deadline = time.monotonic() + 60
        while True:
            snapshot = metrics()
            if (
                cache_counters(snapshot)["prompt"] >= admitted_prompt_tokens
                and inflight_requests(snapshot) == 0
            ):
                return snapshot
            if time.monotonic() >= deadline:
                raise TimeoutError("Requests did not retire within 60 seconds")
            time.sleep(1)

    expected_admitted = cache_counters(metrics())["prompt"]
    complete(prefix, 1)
    complete(prompt, 16)
    expected_admitted += len(prefix) + len(prompt)
    before = cache_counters(wait_idle(admitted_prompt_tokens=expected_admitted))
    complete(prompt, 16)
    expected_admitted += len(prompt)
    after = cache_counters(wait_idle(admitted_prompt_tokens=expected_admitted))
    reuse = cache_hit_percent(before, after)
    if reuse < 90:
        raise ValueError(f"Repeated 8K prompt reused only {reuse}% of prefix tokens")
    record("repeated_prefix", actual_cache_hit_percent=reuse)

    body = {
        **payload(prompt, 16),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"{base}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    usage = None
    finished = False
    with urllib.request.urlopen(request, timeout=600) as response:
        for event in stream_events(response):
            if event.get("usage"):
                usage = event["usage"]
            finished |= any(
                choice.get("finish_reason") == "length"
                for choice in event.get("choices", [])
            )
    if usage is None or not finished:
        raise ValueError("Streaming completion omitted usage or the finish event")
    check_usage(usage, prompt_tokens=len(prompt), output_tokens=16)
    expected_admitted += len(prompt)
    wait_idle(admitted_prompt_tokens=expected_admitted)
    record("streaming_completion", usage=usage)

    for concurrency in (8, 64):
        tokens = [
            rng.choices(allowed, k=(512, 2048, 8192)[i % 3]) for i in range(concurrency)
        ]
        barrier = threading.Barrier(concurrency)

        def send(index: int) -> dict:
            barrier.wait(timeout=60)
            return complete(tokens[index], (1, 16, 32)[index % 3])

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            usages = list(pool.map(send, range(concurrency)))
        expected_admitted += sum(map(len, tokens))
        wait_idle(admitted_prompt_tokens=expected_admitted)
        record("mixed_length_batch", concurrency=concurrency, completed=len(usages))

    oversized = payload(prompt + prompt[:2049], 1)
    try:
        request_json(f"{base}/v1/completions", oversized, timeout=30)
    except urllib.error.HTTPError as error:
        if error.code not in (400, 422):
            raise
        record("context_limit_rejected", http_status=error.code)
    else:
        raise ValueError("Server accepted a prompt above its 10,240-token limit")

    # Close a live stream after content arrives, then require scheduler retirement.
    before_disconnect = metrics()
    body = {**payload(prompt, 1024), "stream": True}
    request = urllib.request.Request(
        f"{base}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    received_content = False
    with urllib.request.urlopen(request, timeout=600) as response:
        for event in stream_events(response):
            if any(choice.get("text") for choice in event.get("choices", [])):
                received_content = True
                break
    if not received_content:
        raise ValueError("Cancellation test received no content")
    after_disconnect = wait_idle(
        admitted_prompt_tokens=cache_counters(before_disconnect)["prompt"] + len(prompt)
    )
    completed_tokens = metric_sum(
        after_disconnect, "tokenspeed:completion_tokens_total"
    ) - metric_sum(before_disconnect, "tokenspeed:completion_tokens_total")
    if not 0 < completed_tokens < 1024:
        raise ValueError(
            f"Disconnect did not stop generation early: {completed_tokens} tokens"
        )
    record("client_disconnect_retired", generated_before_abort=completed_tokens)
    complete(prompt, 16)
    wait_idle(
        admitted_prompt_tokens=cache_counters(after_disconnect)["prompt"] + len(prompt)
    )
    record("generation_after_rejection_and_disconnect")

    log = (output / "server.log").read_text()
    if execution_mode == "full_graph":
        if (
            "prefill breakable graph ENGAGED" not in log
            or "prefill graph route first replayed" not in log
        ):
            raise ValueError("The requested prefill graph path did not report replay")
        record("prefill_graph_replayed")
    report["success"] = True
    (output / "path-results.json").write_text(json.dumps(report, indent=2))
