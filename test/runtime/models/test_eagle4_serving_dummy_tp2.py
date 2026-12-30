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

"""test_eagle4_serving_dummy's EAGLE-Harness verify caps check at TP 2.

Past TP 1 the triton sampler keeps the target's logits vocab-sharded, whose
rounds verify the full window (the drafter's _verify_full_only). Blockwise
output logprobs gather whole rows, so both ranks run the narrow verifies; their
16384-wide blocks need a vocabulary of a multiple of it."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

# The CI runner executes registered test files as standalone scripts.
_TEST_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))

from test.runtime.models.test_eagle4_serving_dummy import (  # noqa: E402
    _write_draft,
    _write_target,
    check_verify_caps_keep_greedy_tokens,
)

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=150,
    suite="runtime-2gpu",
    exclusive_gpu="starts a two-rank serving engine",
)

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")


_VOCAB = 16384


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("eagle4_dummy_tp2")
    _write_target(root / "target", _VOCAB)
    _write_draft(root / "draft", _VOCAB)
    return root


def test_eagle_harness_verify_caps_keep_greedy_tokens_tp2(
    checkpoints: Path, tmp_path: Path, monkeypatch
):
    check_verify_caps_keep_greedy_tokens(
        checkpoints,
        tmp_path,
        monkeypatch,
        2,
        _VOCAB,
        ["--enable-output-logprobs", "--logprob-order", "blockwise-16384"],
    )
