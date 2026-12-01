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

import importlib.util
from pathlib import Path

import pipeline
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_TASK = "test/ci/ut/server-smoke-qwen3.8-27b-eagle4-mi355.yaml"
MODELS = "python/tokenspeed/runtime/models"
MODULE_PATH = Path(__file__).resolve().parents[1] / "eagle4_serving" / "eagle4_check.py"
SPEC = importlib.util.spec_from_file_location("eagle4_check", MODULE_PATH)
assert SPEC and SPEC.loader
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def test_accept_lengths_reads_the_request_finish_lines():
    log = (
        "INFO Req: gnt-a Finish! Accept_num_tokens_avg: 6.2\n"
        "INFO event=ts_request_finished\n"
        "INFO Req: gnt-b Finish! Accept_num_tokens_avg: 2.857142857142857\n"
    )
    assert check.accept_lengths(log) == [6.2, 2.857142857142857]


def test_harness_serving_matches_its_measurement():
    data = Path("/data/costs")
    serve = check.serve_command("harness", 8000, 8, data)
    measure = check.measure_command(data, 8)

    def flag(command, name):
        return command[command.index(name) + 1]

    assert flag(serve, "--speculative-exec-mode") == "0"
    assert flag(serve, "--speculative-data-path") == str(data)
    assert flag(measure, "--run-dir") == str(data)
    assert flag(measure, "--max-bs") == flag(serve, "--max-num-seqs")
    assert flag(measure, "--compute-intensity") == flag(
        serve, "--speculative-compute-intensity"
    )
    for measure_flag, serve_flag in (
        ("--topk", "--speculative-eagle-topk"),
        ("--num-steps", "--speculative-num-steps"),
        ("--num-draft-tokens", "--speculative-num-draft-tokens"),
        ("--attention-backend", "--attention-backend"),
        ("--mamba-ssm-dtype", "--mamba-ssm-dtype"),
    ):
        assert flag(measure, measure_flag) == flag(serve, serve_flag)


def test_static_modes_serve_without_the_harness():
    chain = check.serve_command("chain", 8000, 8, None)
    assert "--speculative-exec-mode" not in chain
    assert chain[chain.index("--speculative-eagle-topk") + 1] == "1"


@pytest.mark.parametrize(
    "changed,runs",
    [
        # Only a latent-MoE draft imports nemotron_h, through eagle4_latent_moe.
        (f"{MODELS}/nemotron_h.py", False),
        (f"{MODELS}/qwen3.py", False),
        (f"{MODELS}/llama.py", True),
        (f"{MODELS}/qwen3_5.py", True),
        (f"{MODELS}/llama_eagle4.py", True),
        (f"{MODELS}/eagle4_latent_moe.py", True),
        ("test/eagle4_serving/eagle4_check.py", True),
    ],
)
def test_smoke_runs_for_the_modules_its_models_import(changed, runs):
    kept = pipeline.drop_unaffected_tasks(
        [{"config": SMOKE_TASK}], [changed], REPO_ROOT, REPO_ROOT / "test" / "ci"
    )
    assert bool(kept) == runs
