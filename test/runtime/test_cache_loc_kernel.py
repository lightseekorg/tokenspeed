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

"""Write-location kernel: hole routing, overflow, and the page-table width.

The first tests pin the safety behaviors of the slot math: null/hole pages
and past-the-table positions must route to the dummy slot 0, never to a real
request's bytes, and the staged table's address recorded at capture must see
in-place updates on replay.

The last test pins the table's width as a runtime argument: ``tl.constexpr``
there recompiles the kernel once per distinct width.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import sys

import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from test.runtime.conftest import requires_cuda

from tokenspeed.runtime.execution.cache_loc_kernel import (
    compute_out_cache_loc_kernel,
    compute_out_cache_loc_uniform,
    dflash_prepare_decode,
    dflash_prepare_decode_kernel,
    fused_decode_input_prep,
    fused_decode_input_prep_kernel,
)
from tokenspeed.runtime.layers.attention.backends.base import DraftStepTargets

_P = 16  # kernel page size for the tests


def _uniform(table, cache_start, num_tokens):
    bs = table.shape[0]
    out = torch.zeros(bs * num_tokens, dtype=torch.int64, device=table.device)
    compute_out_cache_loc_uniform(
        out_cache_loc_ptr=out,
        uniform_input_length=num_tokens,
        cache_start=cache_start,
        page_table=table,
        page_size=_P,
    )
    return out.view(bs, num_tokens)


@requires_cuda
def test_mapping_matches_reference() -> None:
    table = torch.tensor(
        [[11, 12, 13, 14], [21, 22, 23, 24]], device="cuda", dtype=torch.int32
    )
    # Request 0 writes at 5 (inside page 0); request 1 at 35 (its page 2).
    cache_start = torch.tensor([5, 35], device="cuda", dtype=torch.int32)
    locs = _uniform(table, cache_start, num_tokens=3)
    for req in range(2):
        for k in range(3):
            position = int(cache_start[req]) + k
            page = int(table[req, position // _P])
            assert int(locs[req, k]) == page * _P + position % _P, (req, k)


@requires_cuda
def test_null_hole_routes_to_dummy_slot() -> None:
    """A write that lands on a null (id 0) column must route to slot 0,
    never to page 0's real bytes."""
    table = torch.tensor([[0, 12, 13, 14]], device="cuda", dtype=torch.int32)
    cache_start = torch.tensor([2], device="cuda", dtype=torch.int32)  # column 0
    locs = _uniform(table, cache_start, num_tokens=1)
    assert int(locs[0, 0]) == 0


@requires_cuda
def test_overflow_routes_to_dummy_slot() -> None:
    """The last valid position maps to its page and overflow uses slot 0."""
    table = torch.tensor([[91, 12, 13, 14]], device="cuda", dtype=torch.int32)
    cache_start = torch.tensor([63], device="cuda", dtype=torch.int32)
    locs = _uniform(table, cache_start, num_tokens=3)
    assert locs.tolist() == [[14 * _P + _P - 1, 0, 0]]


@requires_cuda
def test_empty_page_table_routes_to_dummy_slot() -> None:
    table = torch.empty((1, 0), device="cuda", dtype=torch.int32)
    cache_start = torch.tensor([0], device="cuda", dtype=torch.int32)
    assert _uniform(table, cache_start, num_tokens=2).tolist() == [[0, 0]]


def test_empty_decode_preparations_preserve_outputs() -> None:
    indices = torch.empty(0, dtype=torch.int64)
    lengths = torch.empty(0, dtype=torch.int32)
    out = torch.full((4,), -1, dtype=torch.int64)
    seq_lens = torch.full((4,), -1, dtype=torch.int32)
    block_end = torch.full_like(seq_lens, -1)
    block_ids = torch.full((1, 4), -1, dtype=torch.int32)
    fused_decode_input_prep(out, seq_lens, indices, lengths, 4)
    dflash_prepare_decode(
        lengths,
        lengths,
        indices,
        lengths,
        seq_lens,
        block_end,
        block_ids,
        out,
        3,
        4,
        32,
        step_targets=None,
    )
    compute_out_cache_loc_uniform(
        out, 4, lengths, torch.empty((0, 1), dtype=torch.int32), _P
    )
    compute_out_cache_loc_uniform(
        out, 0, seq_lens, torch.ones((4, 1), dtype=torch.int32), _P
    )
    assert out.tolist() == seq_lens.tolist() == block_end.tolist() == [-1] * 4
    assert block_ids.tolist() == [[-1] * 4]


@requires_cuda
def test_capture_replay_address_stability() -> None:
    """The staged table's address is recorded at capture; replays must see
    in-place updates. Mirrors how the drafter's multi-step loop uses it."""
    table = torch.tensor([[11, 12, 13, 14]], device="cuda", dtype=torch.int32)
    cache_start = torch.tensor([0], device="cuda", dtype=torch.int32)
    out = torch.zeros(1, dtype=torch.int64, device="cuda")

    # Warmup (Triton JIT) outside capture.
    compute_out_cache_loc_uniform(
        out_cache_loc_ptr=out,
        uniform_input_length=1,
        cache_start=cache_start,
        page_table=table,
        page_size=_P,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compute_out_cache_loc_uniform(
            out_cache_loc_ptr=out,
            uniform_input_length=1,
            cache_start=cache_start,
            page_table=table,
            page_size=_P,
        )
    page = (1 << 31) // _P + 1
    table[0, 0] = page  # in-place update, same address
    graph.replay()
    torch.cuda.synchronize()
    assert int(out[0]) == page * _P


@requires_cuda
def test_dflash_prepare_writes_the_block_end_lengths() -> None:
    """The block end is the clamped prefix plus the query width.

    It is written beside the prefix, the anchor token, and the positions."""
    width, verify = 4, 3
    output_tokens = torch.arange(12, dtype=torch.int32, device="cuda").view(4, 3) + 100
    accept_lengths = torch.tensor([1, 3, 0, 2], dtype=torch.int32, device="cuda")
    slots = torch.tensor([2, 0, 1, 3], dtype=torch.int64, device="cuda")
    valid = torch.tensor([10, 20, 30, 95], dtype=torch.int32, device="cuda")
    prefix = torch.empty(4, dtype=torch.int32, device="cuda")
    block_end = torch.empty(4, dtype=torch.int32, device="cuda")
    block_ids_storage = torch.full((4, width + 2), -1, dtype=torch.int32, device="cuda")
    block_ids = block_ids_storage[:, :width]
    positions = torch.empty(4, width, dtype=torch.int64, device="cuda")
    dflash_prepare_decode(
        output_tokens.view(-1),
        accept_lengths,
        slots,
        valid,
        prefix,
        block_end,
        block_ids,
        positions,
        verify_width=verify,
        draft_query_width=width,
        max_draft_prefix=96,
        step_targets=None,
    )
    expected = torch.minimum(valid[slots] + accept_lengths, torch.tensor(96).cuda())
    assert torch.equal(prefix, expected.int())
    assert torch.equal(block_end, expected.int() + width)
    anchor = accept_lengths.clamp(1, verify).long() - 1
    assert torch.equal(
        block_ids[:, 0], output_tokens[torch.arange(4, device="cuda"), anchor]
    )
    assert (block_ids_storage[:, 1:] == -1).all()
    assert torch.equal(
        positions, expected.long()[:, None] + torch.arange(width, device="cuda")
    )


@requires_cuda
@pytest.mark.parametrize("per_request", [False, True])
def test_dflash_prepare_decode_fused_step_targets(per_request: bool) -> None:
    """Fused decode_seq_lens and decode_locs match separate clamp/broadcast and
    page-table slot resolution, including overflow and unmapped page holes."""
    verify, width, page_size = 8, 8, 16
    output_tokens = torch.arange(4 * verify, dtype=torch.int32, device="cuda").view(
        4, verify
    )
    accept_lengths = torch.tensor([1, 4, 8, 2], dtype=torch.int32, device="cuda")
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    # Req 0: normal; Req 1: crosses page boundary into unmapped hole (0);
    # Req 2: overflows max_num_pages=4 (pos >= 64); Req 3: clamped to max_context_len.
    valid = torch.tensor([2, 12, 56, 70], dtype=torch.int32, device="cuda")
    page_table = torch.tensor(
        [
            [5, 6, 7, 8],
            [10, 0, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    prefix = torch.empty(4, dtype=torch.int32, device="cuda")
    block_end = torch.empty(4, dtype=torch.int32, device="cuda")
    block_ids = torch.full((4, width), -1, dtype=torch.int32, device="cuda")
    positions = torch.empty(4, width, dtype=torch.int64, device="cuda")
    decode_seq_lens = torch.full((4 * width,), -1, dtype=torch.int32, device="cuda")
    decode_locs = torch.full((4 * width,), -1, dtype=torch.int64, device="cuda")
    request_lens = (
        torch.full((4,), -1, dtype=torch.int32, device="cuda") if per_request else None
    )

    dflash_prepare_decode(
        output_tokens.view(-1),
        accept_lengths,
        slots,
        valid,
        prefix,
        block_end,
        block_ids,
        positions,
        verify_width=verify,
        draft_query_width=width,
        max_draft_prefix=96,
        step_targets=DraftStepTargets(
            decode_seq_lens=decode_seq_lens,
            request_lens=request_lens,
            min_seq_len=verify,
            max_context_len=76,
            decode_locs=decode_locs,
            page_table=page_table,
            page_size=page_size,
        ),
    )

    exp_seq_lens = block_end.clamp(verify, 76).unsqueeze(1).expand(4, width).reshape(-1)
    assert torch.equal(decode_seq_lens, exp_seq_lens)
    if per_request:
        assert torch.equal(request_lens, block_end.clamp(verify, 76))

    pos = positions.clamp_min(0)
    page_idx = pos // page_size
    overflow = page_idx >= page_table.shape[1]
    pages = page_table.long().gather(1, page_idx.clamp_max(page_table.shape[1] - 1))
    exp_locs = torch.where(
        overflow | (pages <= 0), 0, pages * page_size + pos % page_size
    ).reshape(-1)
    assert torch.equal(decode_locs, exp_locs)
    uniform = torch.full_like(decode_locs, -1)
    compute_out_cache_loc_uniform(uniform, width, prefix, page_table, page_size)
    assert torch.equal(decode_locs, uniform)


# --------------------------------------------------------------------------
# Page-table width stays a runtime argument
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kernel",
    [compute_out_cache_loc_kernel, dflash_prepare_decode_kernel],
    ids=["out_cache_loc", "dflash_prepare"],
)
def test_max_pages_is_not_constexpr(kernel) -> None:
    """Re-annotating it ``tl.constexpr`` is the regression to catch.

    These two kernels read a page table, whose width grows with context."""
    parameter = inspect.signature(kernel.fn).parameters["max_pages"]
    assert parameter.annotation is inspect.Parameter.empty


@requires_cuda
def test_fused_decode_input_prep_reuses_compilation_across_step_widths() -> None:
    """Varying uniform_input_length across step widths must not recompile."""
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "..",
        "tokenspeed-kernel",
        "test",
    )
    helper_spec = importlib.util.spec_from_file_location(
        "cache_loc_kernel_test_utils", os.path.join(kernel_test_dir, "utils.py")
    )
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)

    req_pool = torch.tensor([3, 1, 5, 2], dtype=torch.int64, device="cuda")
    valid_cache = torch.tensor(
        [0, 10, 25, 40, 55, 70], dtype=torch.int32, device="cuda"
    )
    positions = torch.empty(4 * 8, dtype=torch.int64, device="cuda")
    seq_lens = torch.empty(4, dtype=torch.int32, device="cuda")

    fused_decode_input_prep(positions[:4], seq_lens, req_pool, valid_cache, 1)
    with helper.assert_no_triton_compile(fused_decode_input_prep_kernel):
        for bs in (2, 4):
            for width in (1, 2, 4, 8):
                pool_slice = req_pool[:bs]
                pos_slice = positions[: bs * width]
                seq_slice = seq_lens[:bs]
                fused_decode_input_prep(
                    pos_slice, seq_slice, pool_slice, valid_cache, width
                )
                expected_start = valid_cache[pool_slice].long()
                expected_pos = expected_start[:, None] + torch.arange(
                    width, dtype=torch.int64, device="cuda"
                )
                assert torch.equal(pos_slice.view(bs, width), expected_pos)
                assert torch.equal(seq_slice, expected_start.int() + width)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
