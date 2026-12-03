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

"""Short target-only generation on a freshly started MiniMax MI350X server."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from test.ci_system.minimax_amd_checkpoint import MODEL, REVISION, verify_snapshot


def attention_backend() -> str:
    """Resolve the bring-up backend before loading the full checkpoint."""
    from tokenspeed.runtime.layers.attention.registration import (
        validate_attention_backend_name,
    )

    backend = "triton"
    validate_attention_backend_name(backend, flag="--attention-backend")
    return backend


def request_json(url: str, payload: dict | None, *, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def check_completion(response: dict) -> str:
    """Require real generated text and token usage, retaining content for review."""
    text = response["choices"][0]["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The server returned no generated text")
    usage = response["usage"]
    if usage["prompt_tokens"] <= 0 or usage["completion_tokens"] <= 0:
        raise ValueError("The server returned invalid token usage")
    return text


def check_chat_answer(response: dict, expected: str) -> str:
    """Require the requested short answer, retaining any visible reasoning."""
    text = response["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The chat response contains no answer")
    usage = response["usage"]
    if usage["prompt_tokens"] <= 0 or usage["completion_tokens"] <= 0:
        raise ValueError("The chat response has invalid token usage")
    answer = text.rsplit("</mm:think>", 1)[-1].strip().strip(".!\"'`").casefold()
    if answer != expected.casefold():
        raise ValueError(f"Expected chat answer {expected!r}, got {text!r}")
    return text


def execution_args(mode: str) -> list[str]:
    """Select eager, decode-only, or prefill-and-decode graph execution."""
    if mode == "eager":
        return ["--enforce-eager"]
    if mode in ("decode_graph", "full_graph"):
        prefill = (
            ["--disable-prefill-graph"]
            if mode == "decode_graph"
            else [
                "--prefill-graph-max-tokens",
                "512",
                "--prefill-graph-capture-token-sizes",
                "512",
            ]
        )
        return [
            *prefill,
            "--max-cudagraph-capture-size",
            "64",
            "--cudagraph-capture-sizes",
            "1",
            "2",
            "4",
            "8",
            "16",
            "32",
            "64",
        ]
    raise ValueError(f"Unsupported execution mode: {mode}")


def run_smoke(
    cache: Path,
    output: Path,
    *,
    validation: str,
    execution_mode: str,
    benchmark_concurrencies: tuple[int, ...],
    tp: int,
) -> None:
    mounted_model = os.environ.get("MINIMAX_MODEL_PATH")
    snapshot = (
        Path(mounted_model)
        if mounted_model
        else cache / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REVISION
    )
    checkpoint = verify_snapshot(
        snapshot, expected_revision=None if mounted_model else REVISION
    )
    (output / "smoke-checkpoint.json").write_text(json.dumps(checkpoint, indent=2))
    command = [
        "ts",
        "serve",
        str(snapshot),
        "--served-model-name",
        "minimax-m3.1-flash",
        "--tensor-parallel-size",
        str(tp),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--attention-backend",
        attention_backend(),
        "--moe-backend",
        "aiter_mxfp8",
        "--max-model-len",
        "10240" if validation in ("benchmark", "paths", "profile") else "4096",
        "--max-total-tokens",
        "655360" if validation in ("benchmark", "paths", "profile") else "16384",
        "--max-num-seqs",
        "64" if validation in ("benchmark", "paths", "profile") else "8",
        "--chunked-prefill-size",
        "512",
        *execution_args(execution_mode),
        "--allow-reload-forward",
        "--enable-nan-detection",
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ]
    if validation in ("benchmark", "paths", "profile"):
        command.extend(
            [
                "--enable-prefix-caching",
                "--disable-kvstore",
                "--enable-metrics",
                "--metrics-port",
                "8081",
            ]
        )
    (output / "server-command.json").write_text(json.dumps(command, indent=2))
    started = time.monotonic()
    base = "http://127.0.0.1:8080"
    with (output / "server.log").open("w") as log:
        environment = dict(os.environ)
        if validation == "profile":
            environment["HSA_TOOLS_DISABLE_REGISTER"] = "0"
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )
        try:
            deadline = started + 900
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"Server exited before readiness: {server.returncode}"
                    )
                try:
                    with urllib.request.urlopen(f"{base}/readiness", timeout=3):
                        break
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(5)
            else:
                raise TimeoutError("Server readiness exceeded 15 minutes")

            def complete(prompt: str) -> dict:
                before = time.monotonic()
                response = request_json(
                    f"{base}/v1/completions",
                    {
                        "model": "minimax-m3.1-flash",
                        "prompt": prompt,
                        "max_tokens": 64,
                        "temperature": 0,
                    },
                    timeout=180,
                )
                print(json.dumps({"prompt": prompt, "response": response}), flush=True)
                check_completion(response)
                return {
                    "prompt": prompt,
                    "elapsed_seconds": time.monotonic() - before,
                    "response": response,
                }

            results = [complete("The capital of France is")]
            with ThreadPoolExecutor(max_workers=2) as pool:
                results.extend(
                    pool.map(
                        complete,
                        ["One plus one equals", "A short explanation of gravity:"],
                    )
                )
            report = {
                "validation": "target-only generation smoke; not an accuracy or throughput benchmark",
                "elapsed_seconds": time.monotonic() - started,
                "requests": results,
            }
            (output / "smoke-results.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
            chat_cases = [
                (
                    "What is the capital of France? Answer with only the city name.",
                    "Paris",
                ),
                ("What is 1 + 1? Answer with only the digit.", "2"),
                ("Which planet do humans live on? Answer with only its name.", "Earth"),
            ]

            def chat(case: tuple[str, str]) -> dict:
                prompt, expected = case
                before = time.monotonic()
                response = request_json(
                    f"{base}/v1/chat/completions",
                    {
                        "model": "minimax-m3.1-flash",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 128,
                        "temperature": 0,
                        "chat_template_kwargs": {"reasoning_effort": "low"},
                    },
                    timeout=180,
                )
                result = {
                    "prompt": prompt,
                    "expected": expected,
                    "elapsed_seconds": time.monotonic() - before,
                    "response": response,
                }
                print(json.dumps(result), flush=True)
                return result

            with ThreadPoolExecutor(max_workers=2) as pool:
                chat_results = list(pool.map(chat, chat_cases))
            # Retain wrong answers before failing the gate; token generation
            # alone must not promote garbled output to an accuracy run.
            (output / "chat-results.json").write_text(
                json.dumps(chat_results, indent=2)
            )
            for result in chat_results:
                check_chat_answer(result["response"], result["expected"])
            if validation == "benchmark":
                from test.ci_system.minimax_amd_benchmark import benchmark_server

                benchmark_server(
                    base,
                    output,
                    snapshot,
                    hardware=os.environ["MINIMAX_HARDWARE"],
                    concurrencies=benchmark_concurrencies,
                    execution_mode=execution_mode,
                    tp=tp,
                )
            if validation == "paths":
                from test.ci_system.minimax_amd_paths import validate_server_paths

                validate_server_paths(
                    base, output, snapshot, tp=tp, execution_mode=execution_mode
                )
            if validation == "profile":
                from test.ci_system.minimax_amd_profile import profile_server

                profile_server(
                    base,
                    output,
                    snapshot,
                    hardware=os.environ["MINIMAX_HARDWARE"],
                    tp=tp,
                )
            if validation == "accuracy":
                evaluation = [
                    sys.executable,
                    "test/single_request_benchmark/gsm8k_decode.py",
                    "--base-url",
                    base,
                    "--model",
                    "minimax-m3.1-flash",
                    "--config",
                    f"minimax-{os.environ['MINIMAX_HARDWARE'].lower()}-tp{tp}-target-bf16kv-{execution_mode}",
                    "--num-prompts",
                    "32",
                    "--concurrency",
                    "4",
                    "--max-tokens",
                    "3072",
                    "--chat-template-kwargs",
                    "{}",
                    "--min-accuracy",
                    "0.875",
                    "--num-gpus",
                    str(tp),
                    "--timeout-s",
                    "600",
                    "--output",
                    str(output / "gsm8k-results.jsonl"),
                ]
                (output / "accuracy-command.json").write_text(
                    json.dumps(evaluation, indent=2)
                )
                # The checkpoint mount is read-only. Dataset downloads use the
                # same writable evaluation cache populated during CPU setup.
                environment = dict(os.environ)
                environment["HF_HUB_CACHE"] = "/runner-env/eval-hub-cache"
                with (output / "accuracy.log").open("w") as accuracy_log:
                    subprocess.run(
                        evaluation,
                        env=environment,
                        stdout=accuracy_log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=1800,
                    )
        finally:
            if server.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tensor-parallel-size", type=int, choices=(4, 8), required=True
    )
    parser.add_argument(
        "--execution-mode",
        choices=("eager", "decode_graph", "full_graph"),
        required=True,
    )
    from test.ci_system.minimax_amd_benchmark import parse_concurrencies

    parser.add_argument(
        "--benchmark-concurrencies", type=parse_concurrencies, required=True
    )
    parser.add_argument(
        "--validation",
        choices=("smoke", "accuracy", "benchmark", "paths", "profile"),
        required=True,
    )
    args = parser.parse_args()
    run_smoke(
        args.cache_dir,
        args.output,
        validation=args.validation,
        execution_mode=args.execution_mode,
        benchmark_concurrencies=args.benchmark_concurrencies,
        tp=args.tensor_parallel_size,
    )


if __name__ == "__main__":
    main()
