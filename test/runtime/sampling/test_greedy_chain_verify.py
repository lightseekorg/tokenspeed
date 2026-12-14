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

"""Shared chain verification preserves the complete greedy Torch outputs."""

import importlib.util
import os
import sys

import pytest
import torch
from tokenspeed_kernel.ops.sampling.triton import (
    verify_chain_greedy_triton,
    verify_chain_target_sampled,
)
from tokenspeed_kernel.ops.sampling.triton.verify import (
    _verify_chain_target_sampled_kernel,
)

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=20, suite="runtime-1gpu")

from tokenspeed.runtime.sampling.backends.greedy import (  # noqa: E402
    _verify_chain_greedy_torch,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        ),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "greedy_chain_verify_kernel_test_utils",
        os.path.join(kernel_test_dir, "utils.py"),
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


@pytest.fixture
def device() -> str:
    return "cuda"


def _inputs(bs, width, pattern, device):
    target = (
        torch.arange(bs * width, device=device, dtype=torch.int64).view(bs, width) + 100
    )
    candidates = torch.full((bs, width), -7, device=device, dtype=torch.int32)
    candidates[:, 1:] = target[:, :-1].to(torch.int32)
    if pattern != "all" and width > 1:
        accepted = (
            torch.arange(bs, device=device) % width
            if pattern == "partial"
            else torch.zeros(bs, device=device, dtype=torch.int64)
        )
        mismatch = accepted < width - 1
        row = torch.arange(bs, device=device)[mismatch]
        candidates[row, accepted[mismatch] + 1] = -2
    if pattern == "invalid_tail" and width > 1:
        target[:, -1] = -1
        candidates[:, -1] = -1
    if pattern == "cast_wrap" and width > 1:
        target[:, 0] += 2**32
        candidates[:, 1] = target[:, 0].to(torch.int32)
    return candidates, target


def _outputs(bs, width, device):
    return (
        torch.full((bs * width,), 777, device=device, dtype=torch.int32),
        torch.full((bs, width), 17, device=device, dtype=torch.int32),
        torch.full((bs,), 99, device=device, dtype=torch.int32),
    )


def _reference(candidates, target):
    bs, width = candidates.shape
    out = _outputs(bs, width, candidates.device)
    _verify_chain_greedy_torch(*out, candidates, target, bs, width)
    return out


@pytest.mark.parametrize("bs", [0, 1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("width", [1, 2, 6, 9, 32])
@pytest.mark.parametrize(
    "pattern", ["none", "all", "partial", "invalid_tail", "cast_wrap"]
)
def test_greedy_chain_full_outputs_match_torch(device, bs, width, pattern):
    candidates, target = _inputs(bs, width, pattern, device)
    expected = _reference(candidates, target)
    actual = _outputs(bs, width, device)
    verify_chain_target_sampled(
        *actual,
        candidates,
        target,
        write_rejected_targets=True,
        count_bonus_token=False,
        enable_pdl=False,
    )
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("pattern", ["none", "all", "partial"])
def test_greedy_chain_counts_the_bonus_token_in_the_same_launch(device, pattern):
    """With ``count_bonus_token`` the lengths are the tokens each chain
    emits (accepted drafts plus the bonus token); the other outputs do not
    change."""
    candidates, target = _inputs(8, 6, pattern, device)
    expected = _reference(candidates, target)
    actual = _outputs(8, 6, device)
    verify_chain_target_sampled(
        *actual,
        candidates,
        target,
        write_rejected_targets=True,
        count_bonus_token=True,
        enable_pdl=False,
    )
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[2], expected[2] + 1, rtol=0, atol=0)


def test_sampled_chain_keeps_rejected_tails(device):
    candidates, target = _inputs(8, 6, "partial", device)
    full = _reference(candidates, target)
    actual = _outputs(8, 6, device)
    actual[1].fill_(-1)
    verify_chain_target_sampled(
        *actual,
        candidates,
        target,
        write_rejected_targets=False,
        count_bonus_token=False,
        enable_pdl=False,
    )
    torch.testing.assert_close(actual[1], full[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[2], full[2], rtol=0, atol=0)
    columns = torch.arange(6, device=device)[None, :]
    expected_tokens = torch.where(columns <= full[2][:, None], full[0].view(8, 6), 777)
    torch.testing.assert_close(actual[0].view(8, 6), expected_tokens, rtol=0, atol=0)


def test_greedy_chain_graph_replay_refreshes_full_window(device):
    candidates, target = _inputs(8, 6, "all", device)
    actual = _outputs(8, 6, device)
    verify_chain_target_sampled(
        *actual,
        candidates,
        target,
        write_rejected_targets=True,
        count_bonus_token=False,
        enable_pdl=False,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        verify_chain_target_sampled(
            *actual,
            candidates,
            target,
            write_rejected_targets=True,
            count_bonus_token=False,
            enable_pdl=False,
        )
    for pattern in ("all", "none", "partial", "invalid_tail"):
        new_candidates, new_target = _inputs(8, 6, pattern, device)
        candidates.copy_(new_candidates)
        target.copy_(new_target)
        graph.replay()
        for got, want in zip(actual, _reference(candidates, target)):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_greedy_chain_no_row_or_stride_specialization(device):
    candidates, target = _inputs(32, 6, "partial", device)
    actual = _outputs(32, 6, device)
    verify_chain_target_sampled(
        *actual,
        candidates,
        target,
        write_rejected_targets=True,
        count_bonus_token=False,
        enable_pdl=False,
    )
    with _kernel_test_utils().assert_no_triton_compile(
        _verify_chain_target_sampled_kernel
    ):
        for bs in range(1, 33):
            verify_chain_target_sampled(
                actual[0][: bs * 6],
                actual[1][:bs],
                actual[2][:bs],
                candidates[:bs],
                target[:bs],
                write_rejected_targets=True,
                count_bonus_token=False,
                enable_pdl=False,
            )
        for padding in (1, 7, 31):
            storage = torch.empty(8, 6 + padding, dtype=torch.int32, device=device)
            strided_candidates = storage[:, :6].copy_(candidates[:8])
            out = (
                torch.empty(8 * 6 * 2, dtype=torch.int32, device=device)[::2],
                torch.empty(8, 6 + padding, dtype=torch.int32, device=device)[:, :6],
                torch.empty(16, dtype=torch.int32, device=device)[::2],
            )
            verify_chain_target_sampled(
                *out,
                strided_candidates,
                target[:8],
                write_rejected_targets=True,
                count_bonus_token=False,
                enable_pdl=False,
            )
            for got, want in zip(out, _reference(strided_candidates, target[:8])):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("width", [1, 2, 7, 1024])
@pytest.mark.parametrize("pattern", ["none", "all", "partial", "invalid_tail"])
@pytest.mark.parametrize("use_mask", [False, True])
def test_verify_chain_greedy_triton_matches_torch(device, width, pattern, use_mask):
    bs = 12
    candidates, target = _inputs(bs, width, pattern, device)
    active_mask = (torch.arange(bs, device=device) % 3 != 1) if use_mask else None
    expected = _outputs(bs, width, device)
    _verify_chain_greedy_torch(
        *expected, candidates, target, bs, width, active_mask=active_mask
    )
    actual = _outputs(bs, width, device)
    verify_chain_greedy_triton(
        *actual, candidates, target, bs, width, active_mask=active_mask
    )
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    if active_mask is not None:
        inactive = ~active_mask
        assert (actual[0].view(bs, width)[inactive] == 777).all()
        assert (actual[1][inactive] == 17).all()
        assert (actual[2][inactive] == 99).all()
