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
    fused_decode_input_prep_padded,
    fused_decode_input_prep_padded_kernel,
    gather_decode_input_ids,
    gather_decode_input_ids_kernel,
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


def _load_kernel_test_utils():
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
    return helper


@requires_cuda
@pytest.mark.parametrize("req_pool_pad", [0, 31])
@pytest.mark.parametrize("defer_gather", [False, True])
def test_fused_decode_input_prep_padded_matches_reference(
    req_pool_pad: int, defer_gather: bool
) -> None:
    """Single launch fills live rows, graph padding rows, and full tail scrub."""
    max_bs, max_tokens, width = 16, 64, 3
    actual_bs, padded_bs = 3, 8
    state_pad = 31
    req_pool = torch.full((max_bs,), -9, dtype=torch.int64, device="cuda")
    req_pool[:actual_bs] = torch.tensor([5, 2, 7], dtype=torch.int64, device="cuda")
    valid = torch.arange(32, dtype=torch.int32, device="cuda") * 10
    positions = torch.full((max_tokens,), -5, dtype=torch.int64, device="cuda")
    seq_lens = torch.full((max_bs,), -5, dtype=torch.int32, device="cuda")
    state_write = torch.full((max_bs,), -5, dtype=torch.int64, device="cuda")
    input_lengths = torch.full((max_tokens,), -5, dtype=torch.int32, device="cuda")
    input_ids = torch.full((max_tokens,), 99, dtype=torch.int32, device="cuda")
    mrope = torch.full((3, max_tokens), 7, dtype=torch.int64, device="cuda")

    ids_clear_start = padded_bs * width if defer_gather else actual_bs * width
    fused_decode_input_prep_padded(
        req_pool_indices=req_pool,
        valid_cache_lengths=valid,
        positions=positions,
        seq_lens=seq_lens,
        state_write_req_pool_indices=state_write,
        input_lengths=input_lengths,
        input_ids=input_ids,
        mrope_positions=mrope,
        actual_bs=actual_bs,
        padded_bs=padded_bs,
        clear_bs=max_bs,
        clear_tokens=max_tokens,
        clear_input_lengths=max_tokens,
        clear_mrope_tokens=20,
        input_ids_clear_start=ids_clear_start,
        uniform_input_length=width,
        req_pool_padding_slot=req_pool_pad,
        state_write_padding_slot=state_pad,
    )
    torch.cuda.synchronize()

    assert req_pool[:actual_bs].tolist() == [5, 2, 7]
    assert req_pool[actual_bs:padded_bs].tolist() == [req_pool_pad] * (
        padded_bs - actual_bs
    )
    assert req_pool[padded_bs:].tolist() == [0] * (max_bs - padded_bs)
    assert seq_lens[:actual_bs].tolist() == [53, 23, 73]
    assert seq_lens[actual_bs:padded_bs].tolist() == [width] * (padded_bs - actual_bs)
    assert seq_lens[padded_bs:].tolist() == [1] * (max_bs - padded_bs)
    assert state_write[:actual_bs].tolist() == [5, 2, 7]
    assert state_write[actual_bs:].tolist() == [state_pad] * (max_bs - actual_bs)
    assert input_lengths[:actual_bs].tolist() == [width] * actual_bs
    assert input_lengths[actual_bs:].tolist() == [0] * (max_tokens - actual_bs)
    assert positions[: actual_bs * width].tolist() == [
        50,
        51,
        52,
        20,
        21,
        22,
        70,
        71,
        72,
    ]
    assert positions[actual_bs * width :].tolist() == [0] * (
        max_tokens - actual_bs * width
    )
    assert input_ids[:ids_clear_start].tolist() == [99] * ids_clear_start
    assert input_ids[ids_clear_start:].tolist() == [1] * (max_tokens - ids_clear_start)
    assert (mrope[:, : actual_bs * width] == 7).all()
    assert (mrope[:, actual_bs * width : 20] == 0).all()
    assert (mrope[:, 20:] == 7).all()


@requires_cuda
def test_fused_decode_input_prep_padded_compiles_once() -> None:
    """Varying batch, padded size, width, padding slot, and mrope extent must not recompile."""
    helper = _load_kernel_test_utils()
    max_bs, max_tokens = 32, 256
    req_pool = torch.zeros(max_bs, dtype=torch.int64, device="cuda")
    valid = torch.arange(64, dtype=torch.int32, device="cuda")
    positions = torch.zeros(max_tokens, dtype=torch.int64, device="cuda")
    seq_lens = torch.ones(max_bs, dtype=torch.int32, device="cuda")
    state_write = torch.zeros(max_bs, dtype=torch.int64, device="cuda")
    input_lengths = torch.zeros(max_tokens, dtype=torch.int32, device="cuda")
    input_ids = torch.ones(max_tokens, dtype=torch.int32, device="cuda")
    mrope = torch.zeros((3, max_tokens), dtype=torch.int64, device="cuda")

    def run(actual_bs, padded_bs, width, pad_slot, clear_mrope):
        fused_decode_input_prep_padded(
            req_pool_indices=req_pool,
            valid_cache_lengths=valid,
            positions=positions,
            seq_lens=seq_lens,
            state_write_req_pool_indices=state_write,
            input_lengths=input_lengths,
            input_ids=input_ids,
            mrope_positions=mrope,
            actual_bs=actual_bs,
            padded_bs=padded_bs,
            clear_bs=max_bs,
            clear_tokens=max_tokens,
            clear_input_lengths=max_tokens,
            clear_mrope_tokens=clear_mrope,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=pad_slot,
            state_write_padding_slot=63,
        )

    run(1, 1, 1, 0, 0)
    with helper.assert_no_triton_compile(fused_decode_input_prep_padded_kernel):
        for cfg in (
            (1, 4, 1, 0, 0),
            (3, 8, 4, 63, 0),
            (8, 8, 1, 0, 32),
            (16, 32, 8, 63, 128),
        ):
            run(*cfg)


@requires_cuda
def test_gather_decode_input_ids_padding_and_compiles_once() -> None:
    """In-graph gather pads sentinel rows to 1 without reading garbage and compiles once."""
    helper = _load_kernel_test_utils()
    pad_slot = 7
    future = torch.tensor(
        [
            [5, 6, 7],
            [-3, 100, 999],
            [12, 13, 14],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [99999, -99999, 88888],  # sentinel row: must never be read
        ],
        dtype=torch.int32,
        device="cuda",
    )
    slots = torch.tensor([1, 2, pad_slot, pad_slot], dtype=torch.int64, device="cuda")
    out = torch.empty(4 * 3, dtype=torch.int32, device="cuda")

    gather_decode_input_ids(
        future,
        slots,
        out,
        input_vocab_size=200,
        vocab_size=50,
        padding_index=pad_slot,
    )
    torch.cuda.synchronize()
    assert out.view(4, 3).tolist() == [
        [0, 49, 49],
        [12, 13, 14],
        [1, 1, 1],
        [1, 1, 1],
    ]

    with helper.assert_no_triton_compile(gather_decode_input_ids_kernel):
        for bs in (1, 2, 4):
            for width in (1, 3):
                for pad in (None, pad_slot, 5):
                    gather_decode_input_ids(
                        future[:, :width],
                        slots[:bs],
                        out[: bs * width],
                        input_vocab_size=200,
                        vocab_size=50,
                        padding_index=pad,
                    )


@requires_cuda
def test_fused_decode_input_prep_padded_actual_bs_dev_graph_replay_and_no_recompile() -> (
    None
):
    """One captured graph with actual_bs_dev handles 0..padded_bs without recompiling."""
    helper = _load_kernel_test_utils()
    max_bs, padded_bs, max_tokens, width = 16, 8, 64, 2
    req_pad, state_pad = 31, 31
    req_pool = torch.zeros(max_bs, dtype=torch.int64, device="cuda")
    valid = torch.arange(32, dtype=torch.int32, device="cuda") * 10
    positions = torch.zeros(max_tokens, dtype=torch.int64, device="cuda")
    seq_lens = torch.ones(max_bs, dtype=torch.int32, device="cuda")
    state_write = torch.full((max_bs,), state_pad, dtype=torch.int64, device="cuda")
    input_lengths = torch.zeros(max_tokens, dtype=torch.int32, device="cuda")
    input_ids = torch.ones(max_tokens, dtype=torch.int32, device="cuda")
    mrope = torch.zeros((3, max_tokens), dtype=torch.int64, device="cuda")
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")

    # Warm once with scalar actual_bs; switching to actual_bs_dev must not recompile.
    fused_decode_input_prep_padded(
        req_pool_indices=req_pool,
        valid_cache_lengths=valid,
        positions=positions,
        seq_lens=seq_lens,
        state_write_req_pool_indices=state_write,
        input_lengths=input_lengths,
        input_ids=input_ids,
        mrope_positions=mrope,
        actual_bs=1,
        padded_bs=padded_bs,
        clear_bs=max_bs,
        clear_tokens=max_tokens,
        clear_input_lengths=max_tokens,
        clear_mrope_tokens=0,
        input_ids_clear_start=padded_bs * width,
        uniform_input_length=width,
        req_pool_padding_slot=req_pad,
        state_write_padding_slot=state_pad,
    )
    with helper.assert_no_triton_compile(fused_decode_input_prep_padded_kernel):
        fused_decode_input_prep_padded(
            req_pool_indices=req_pool,
            valid_cache_lengths=valid,
            positions=positions,
            seq_lens=seq_lens,
            state_write_req_pool_indices=state_write,
            input_lengths=input_lengths,
            input_ids=input_ids,
            mrope_positions=mrope,
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            padded_bs=padded_bs,
            clear_bs=max_bs,
            clear_tokens=max_tokens,
            clear_input_lengths=max_tokens,
            clear_mrope_tokens=0,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=req_pad,
            state_write_padding_slot=state_pad,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_decode_input_prep_padded(
                req_pool_indices=req_pool,
                valid_cache_lengths=valid,
                positions=positions,
                seq_lens=seq_lens,
                state_write_req_pool_indices=state_write,
                input_lengths=input_lengths,
                input_ids=input_ids,
                mrope_positions=mrope,
                actual_bs=0,
                actual_bs_dev=actual_bs_dev,
                padded_bs=padded_bs,
                clear_bs=max_bs,
                clear_tokens=max_tokens,
                clear_input_lengths=max_tokens,
                clear_mrope_tokens=0,
                input_ids_clear_start=padded_bs * width,
                uniform_input_length=width,
                req_pool_padding_slot=req_pad,
                state_write_padding_slot=state_pad,
            )
    torch.cuda.current_stream().wait_stream(stream)

    for device_count, slots_val in [
        (0, []),
        (3, [5, 2, 7]),
        (8, [1, 3, 5, 7, 9, 11, 13, 15]),
        (9, [1, 3, 5, 7, 9, 11, 13, 15]),
        (2, [20, 4]),
        (0, []),
    ]:
        actual_bs = len(slots_val)
        actual_bs_dev.fill_(device_count)
        req_pool.fill_(-9)
        if actual_bs > 0:
            req_pool[:actual_bs] = torch.tensor(
                slots_val, dtype=torch.int64, device="cuda"
            )
        input_ids.fill_(77)
        graph.replay()
        torch.cuda.synchronize()

        assert req_pool[:actual_bs].tolist() == slots_val
        assert req_pool[actual_bs:padded_bs].tolist() == [req_pad] * (
            padded_bs - actual_bs
        )
        assert req_pool[padded_bs:].tolist() == [0] * (max_bs - padded_bs)
        assert seq_lens[:actual_bs].tolist() == [s * 10 + width for s in slots_val]
        assert seq_lens[actual_bs:padded_bs].tolist() == [width] * (
            padded_bs - actual_bs
        )
        assert seq_lens[padded_bs:].tolist() == [1] * (max_bs - padded_bs)
        assert state_write[:actual_bs].tolist() == slots_val
        assert state_write[actual_bs:].tolist() == [state_pad] * (max_bs - actual_bs)
        assert input_lengths[:actual_bs].tolist() == [width] * actual_bs
        assert input_lengths[actual_bs:].tolist() == [0] * (max_tokens - actual_bs)
        expected_pos = [s * 10 + c for s in slots_val for c in range(width)]
        assert positions[: actual_bs * width].tolist() == expected_pos
        assert positions[actual_bs * width :].tolist() == [0] * (
            max_tokens - actual_bs * width
        )
        assert input_ids[: padded_bs * width].tolist() == [77] * (padded_bs * width)
        assert input_ids[padded_bs * width :].tolist() == [1] * (
            max_tokens - padded_bs * width
        )
    graph.reset()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
