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

"""Full GSM8K accuracy using a pinned lm-eval harness and task definition."""

import argparse
import hashlib
import json
import math
import os
import site
import subprocess
import sys
import urllib.request
from pathlib import Path

HARNESS_REVISION = "b315ef3b05176acc9732bb7fdec116abe1ecc476"
TASK_REVISION = "a911fbfe43e16ed549f9dcdbbf56b28d93fa6fb0"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
TEST_SIZE = 1319
THRESHOLD = 0.90
EVAL_ROOT = Path("/runner-env/gsm8k-lm-eval")
ASSETS = Path("/results/gsm8k-assets")


def prepare(output: Path) -> None:
    """Install the CPU client separately from the serving environment."""
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(EVAL_ROOT)],
        check=True,
    )
    python = str(EVAL_ROOT / "bin/python")
    purelib = subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        text=True,
    ).strip()
    Path(purelib, "serving-stack.pth").write_text(
        "\n".join(site.getsitepackages()) + "\n"
    )
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--constraint",
            str(output / "runtime-constraints.txt"),
            f"lm-eval[api,hf] @ https://github.com/EleutherAI/lm-evaluation-harness/archive/{HARNESS_REVISION}.tar.gz",
            "huggingface-hub>=1.5,<2",
        ],
        check=True,
    )
    with (output / "evaluation-packages.txt").open("w") as packages:
        subprocess.run([python, "-m", "pip", "freeze"], check=True, stdout=packages)
    ASSETS.mkdir(parents=True, exist_ok=True)
    base = f"https://raw.githubusercontent.com/SemiAnalysisAI/InferenceX/{TASK_REVISION}/inferencex-e2e/infx/evals"
    for remote, local, digest in (
        (
            "gsm8k.yaml",
            "gsm8k.yaml",
            "69f1167a2f7cddeb1f8691bceaa7a72af33e2d01e82de49378d80140dbde80b2",
        ),
        (
            "patches/lm_eval_sitecustomize.py",
            "sitecustomize.py",
            "dc1396da3f3d381f76fb2a0e7a4312f4275abdb00ed872c60f87ba111791cf96",
        ),
    ):
        with urllib.request.urlopen(f"{base}/{remote}", timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Unexpected content for {remote}")
        (ASSETS / local).write_bytes(content)
    # Keep the upstream prompt and filters; pin its otherwise floating dataset.
    with (ASSETS / "gsm8k.yaml").open("a") as task:
        task.write(f"\ndataset_kwargs:\n  revision: {DATASET_REVISION}\n")
    environment = dict(os.environ, HF_HUB_CACHE="/runner-env/eval-hub-cache")
    subprocess.run(
        [
            python,
            "-c",
            "from datasets import load_dataset; "
            f"d=load_dataset('openai/gsm8k', 'main', revision='{DATASET_REVISION}'); "
            f"assert len(d['test']) == {TEST_SIZE}; "
            "print({k: {'rows': len(v), 'fingerprint': v._fingerprint} for k,v in d.items()})",
        ],
        check=True,
        env=environment,
    )
    (output / "accuracy-plan.json").write_text(
        json.dumps(
            {
                "dataset": "openai/gsm8k",
                "dataset_revision": DATASET_REVISION,
                "test_questions": TEST_SIZE,
                "limit": None,
                "harness_revision": HARNESS_REVISION,
                "task_revision": TASK_REVISION,
                "fewshot": 5,
                "seed": [0, 1234, 1234, 1234],
                "temperature": 0,
                "max_tokens": 16384,
                "concurrency": 64,
                "max_model_len": 20480,
                "threshold": THRESHOLD,
                "metrics": ["exact_match,strict-match", "exact_match,flexible-extract"],
            },
            indent=2,
        )
        + "\n"
    )


def validate_report(report: dict, samples: list[dict]) -> dict:
    """Reject partial evaluation, missing outputs, or an incomplete denominator."""
    sizes = report["n-samples"]["gsm8k"]
    if sizes != {"original": TEST_SIZE, "effective": TEST_SIZE}:
        raise ValueError(f"Expected the full {TEST_SIZE}-question test split: {sizes}")
    if report["config"]["limit"] is not None:
        raise ValueError("The full test must not set a sample limit")
    filters = {"strict-match", "flexible-extract"}
    if {sample["filter"] for sample in samples} != filters:
        raise ValueError("Missing or unexpected answer filters")
    metrics = {}
    for metric in ("exact_match,strict-match", "exact_match,flexible-extract"):
        selected = [
            sample for sample in samples if sample["filter"] == metric.split(",")[1]
        ]
        if len(selected) != TEST_SIZE or {s["doc_id"] for s in selected} != set(
            range(TEST_SIZE)
        ):
            raise ValueError("Missing or duplicated test question outputs")
        score = report["results"]["gsm8k"][metric]
        if (
            not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError(f"Invalid score for {metric}: {score}")
        values = [sample["exact_match"] for sample in selected]
        if any(value not in (0, 1) for value in values):
            raise ValueError(f"Non-binary per-question score for {metric}")
        correct = sum(values)
        if not math.isclose(score, correct / TEST_SIZE, abs_tol=1e-12):
            raise ValueError(f"Aggregate does not match saved answers for {metric}")
        metrics[metric] = {
            "correct": int(correct),
            "total": TEST_SIZE,
            "score": score,
            "percent": 100 * score,
            "passed": score >= THRESHOLD,
        }
    return {
        "complete": True,
        "threshold": THRESHOLD,
        "metrics": metrics,
        "passed": all(value["passed"] for value in metrics.values()),
    }


def evaluate(base_url: str, output: Path) -> None:
    command = [
        str(EVAL_ROOT / "bin/python"),
        "-m",
        "lm_eval",
        "--model",
        "local-chat-completions",
        "--apply_chat_template",
        "--tasks",
        str(ASSETS / "gsm8k.yaml"),
        "--output_path",
        str(output / "gsm8k-full"),
        "--log_samples",
        "--model_args",
        f"model=minimax-m3.1-flash,base_url={base_url}/v1/chat/completions,"
        "api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=64,"
        "timeout=1800,tokenized_requests=False,max_length=20480",
        "--gen_kwargs",
        "max_tokens=16384,temperature=0",
        "--seed",
        "0,1234,1234,1234",
    ]
    (output / "accuracy-command.json").write_text(json.dumps(command, indent=2))
    environment = dict(
        os.environ,
        HF_HUB_CACHE="/runner-env/eval-hub-cache",
        PYTHONPATH=str(ASSETS),
        OPENAI_API_KEY="EMPTY",
    )
    with (output / "accuracy.log").open("w") as log:
        subprocess.run(
            command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=5400,
        )
    reports = list((output / "gsm8k-full").rglob("results_*.json"))
    answers = list((output / "gsm8k-full").rglob("samples_gsm8k_*.jsonl"))
    if len(reports) != 1 or len(answers) != 1:
        raise ValueError("Expected one full evaluation report and answer log")
    with answers[0].open() as answer_log:
        samples = [json.loads(line) for line in answer_log]
    summary = validate_report(json.loads(reports[0].read_text()), samples)
    (output / "accuracy-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if not summary["passed"]:
        raise RuntimeError("Full GSM8K accuracy is below the 90% threshold")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output)
