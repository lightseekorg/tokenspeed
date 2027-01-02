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

"""Bitwise parity, compile-stability, and int64-offset tests for DeepInfer helper ops."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.sampling.deepinfer import (
    deepinfer_commit_counts,
    deepinfer_finalize_verify,
    deepinfer_gather_draft_probs,
    deepinfer_gather_pool_params,
    deepinfer_prepare_draft_logits,
    deepinfer_prepare_target_scores,
    deepinfer_prepare_verify_meta,
    deepinfer_publish_draft_probs,
    deepinfer_sanitize_draft_probs_inplace,
)
from tokenspeed_kernel.ops.sampling.torch import (
    torch_deepinfer_commit_counts,
    torch_deepinfer_finalize_verify,
    torch_deepinfer_gather_draft_probs,
    torch_deepinfer_gather_pool_params,
    torch_deepinfer_prepare_draft_logits,
    torch_deepinfer_prepare_target_scores,
    torch_deepinfer_prepare_verify_meta,
    torch_deepinfer_publish_draft_probs,
    torch_deepinfer_sanitize_draft_probs_inplace,
)
from tokenspeed_kernel.ops.sampling.triton import deepinfer_ops
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile


@pytest.fixture(scope="module")
def device() -> str:
    platform = current_platform()
    if platform.is_npu:
        return "npu"
    if platform.is_amd or platform.is_nvidia:
        return "cuda"
    pytest.skip("DeepInfer Triton helper ops require CUDA, ROCm, or Ascend")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.parametrize("sanitize", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_prepare_target_scores_matches_torch_bitwise(
    device: str,
    dtype: torch.dtype,
    width: int,
    sanitize: bool,
    packed: bool,
) -> None:
    torch.manual_seed(17)
    bs, vocab, pool_rows = 4, 4113, 8
    slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
    counts = torch.zeros((pool_rows, vocab), dtype=torch.int32, device=device)
    counts[2, torch.tensor([0, 5, 19, 2048, 4112], device=device)] = torch.tensor(
        [1, 3, 2, 4, 1], dtype=torch.int32, device=device
    )
    counts[4, torch.tensor([1, 5, 99], device=device)] = torch.tensor(
        [2, 1, 5], dtype=torch.int32, device=device
    )
    logit_bias = torch.zeros((pool_rows, vocab), dtype=torch.bfloat16, device=device)
    logit_bias[3, 7] = 1.5
    logit_bias[3, 2050] = -float("inf")
    logit_bias[4, 5] = -0.75
    has_bias = torch.tensor(
        [0, 0, 0, 1, 1, 0, 0, 0],
        dtype=torch.int32,
        device=device,
    )
    rep = torch.tensor(
        [1.0, 1.0, 1.25, 1.0, 2e-38, 1.0, 1.0, 1.0],
        dtype=torch.bfloat16,
        device=device,
    )
    freq = torch.tensor(
        [0.0, 0.0, 0.5, 0.0, -0.25, 0.0, 0.0, 0.0],
        dtype=torch.bfloat16,
        device=device,
    )
    pres = torch.tensor(
        [0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.0, 0.0],
        dtype=torch.bfloat16,
        device=device,
    )
    candidates = (
        torch.tensor(
            [
                [0, 5, 5, 19, -1, vocab + 3][:width],
                [1, 5, 2048, 5, 0, 4112][:width],
                [2, 7, 2050, 1, 2, 3][:width],
                [3, 1, 5, 99, 5, 0][:width],
            ],
            dtype=torch.int32,
            device=device,
        )
        if width > 1
        else None
    )

    if packed:
        # Request 0: 1 row, Request 1: 0 rows, Request 2: width rows, Request 3: min(3, width), plus 2 padding rows
        owners = torch.tensor(
            [0] + [2] * width + [3] * min(3, width) + [0, 0],
            dtype=torch.int64,
            device=device,
        )
        local_cols = torch.tensor(
            [0] + list(range(width)) + list(range(min(3, width))) + [width + 1, -1],
            dtype=torch.int64,
            device=device,
        )
        rows = owners.numel()
        row_slots = slots.index_select(0, owners)
    else:
        owners = local_cols = None
        rows = bs * width
        row_slots = slots.repeat_interleave(width)

    logits = torch.randn((rows, vocab), dtype=dtype, device=device) * 4.0
    logits[0, 0] = float("nan")
    logits[0, 1] = float("inf")
    logits[0, 2] = -float("inf")
    if rows > 1:
        logits[-1, 5] = 10.0

    got = deepinfer_prepare_target_scores(
        logits,
        row_slots,
        counts,
        logit_bias,
        rep,
        freq,
        pres,
        has_bias,
        candidates=candidates,
        owners=owners,
        local_cols=local_cols,
        width=width,
        sanitize=sanitize,
    )
    ref = torch_deepinfer_prepare_target_scores(
        logits,
        row_slots,
        counts,
        logit_bias,
        rep,
        freq,
        pres,
        has_bias,
        candidates=candidates,
        owners=owners,
        local_cols=local_cols,
        width=width,
        sanitize=sanitize,
    )
    assert got.dtype == torch.float32
    assert torch.equal(got.isnan(), ref.isnan())
    non_nan = ~ref.isnan()
    # Compare on CPU: torch_npu's device torch.equal returns False on matching +-inf.
    assert torch.equal(got[non_nan].cpu(), ref[non_nan].cpu())
    if sanitize:
        assert not got.isnan().any()
        assert not got.isposinf().any()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_extend", [False, True])
@pytest.mark.parametrize("with_draft", [False, True])
def test_prepare_verify_meta_and_gather_and_finalize_match_torch(
    device: str, packed: bool, with_extend: bool, with_draft: bool
) -> None:
    bs, width, vocab, pool_rows = 4, 6 if with_draft else 1, 259, 8
    slots = torch.tensor([2, 0, 5, 3], dtype=torch.int64, device=device)
    valid_cache = torch.tensor(
        [0, 10, 20, 30, 40, 50, 60, 70], dtype=torch.int32, device=device
    )
    extend_lengths = (
        torch.tensor([7, 3], dtype=torch.int32, device=device) if with_extend else None
    )
    temp_pool = torch.linspace(0.0, 1.4, pool_rows, dtype=torch.float32, device=device)
    top_k_pool = torch.arange(1, pool_rows + 1, dtype=torch.int32, device=device)
    top_p_pool = torch.full((pool_rows,), 0.95, dtype=torch.float32, device=device)
    seed_pool = torch.arange(100, 100 + pool_rows, dtype=torch.int64, device=device)
    min_p_gap_pool = torch.full((pool_rows,), 2.5, dtype=torch.float32, device=device)
    min_p_gap_pool[2] = float("inf")

    candidates = None
    table = None
    if with_draft:
        candidates = torch.tensor(
            [
                [0, 1, 2, -1, vocab, 4],
                [0, 1, 2, 3, 4, 5],
                [0, 10, 20, 30, 40, 50],
                [0, 5, 6, 7, 8, 9],
            ],
            dtype=torch.int32,
            device=device,
        )
        table = torch.full(
            (pool_rows, width, vocab), 2.0, dtype=torch.float32, device=device
        )
        table[2, 0].zero_()
        table[2, 0, 1] = 0.5
        table[2, 1].zero_()
        table[2, 1, 2] = 2**-32  # below min_draft_mass -> verify must be False
        table[5, :5].zero_()
        table[5, 0, 10] = 1.0
        table[5, 1, 20] = 2**-31  # exact min_draft_mass -> verify must be True
        table[5, 2, 30] = 1.0 + 2**-23  # above 1.0 -> verify must be False
        table[3, :5].zero_()
        table[3, 0, 5] = 0.25
        table[3, 1, 6] = 0.75

    owners = local_cols = live = widths = query_start_loc = None
    if packed:
        sizes = [1, 0, width, min(3, width)] if with_draft else [1, 0, 1, 1]
        query_start_loc = torch.tensor(
            [0] + list(torch.tensor(sizes).cumsum(0).tolist()),
            dtype=torch.int64,
            device=device,
        )
        widths = query_start_loc[1:] - query_start_loc[:-1]
        rows = int(query_start_loc[-1].item()) + 2
        owners_list, local_list, live_list = [], [], []
        for req, sz in enumerate(sizes):
            for c in range(sz):
                owners_list.append(req)
                local_list.append(c)
                live_list.append(True)
        while len(owners_list) < rows:
            owners_list.append(0)
            local_list.append(0)
            live_list.append(False)
        owners = torch.tensor(owners_list, dtype=torch.int64, device=device)
        local_cols = torch.tensor(local_list, dtype=torch.int64, device=device)
        live = torch.tensor(live_list, dtype=torch.bool, device=device)
    else:
        rows = bs * width

    got_meta = deepinfer_prepare_verify_meta(
        temp_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        min_p_gap_pool,
        slots,
        valid_cache,
        extend_lengths=extend_lengths,
        candidates=candidates,
        table=table,
        owners=owners,
        local_cols=local_cols,
        live=live,
        widths=widths,
        rows=rows,
        width=width,
        vocab_size=vocab,
    )
    ref_meta = torch_deepinfer_prepare_verify_meta(
        temp_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        min_p_gap_pool,
        slots,
        valid_cache,
        extend_lengths=extend_lengths,
        candidates=candidates,
        table=table,
        owners=owners,
        local_cols=local_cols,
        live=live,
        widths=widths,
        rows=rows,
        width=width,
        vocab_size=vocab,
    )
    for g, r in zip(got_meta, ref_meta, strict=True):
        if r is None:
            assert g is None
        else:
            assert torch.equal(g.cpu(), r.cpu())

    row_slots, *_, verify = got_meta
    if with_draft:
        assert table is not None and verify is not None
        got_dp = deepinfer_gather_draft_probs(
            table, row_slots, verify, local_cols=local_cols, width=width
        )
        ref_dp = torch_deepinfer_gather_draft_probs(
            table, row_slots, verify, local_cols=local_cols, width=width
        )
        assert torch.equal(got_dp[verify], ref_dp[verify])

    ids = torch.arange(10, 10 + rows, dtype=torch.int32, device=device) % vocab
    accepted = (
        torch.tensor([i % 3 != 1 for i in range(rows)], dtype=torch.bool, device=device)
        if with_draft
        else None
    )
    got_tokens = torch.full((bs * width,), -9, dtype=torch.int32, device=device)
    ref_tokens = got_tokens.clone()
    got_lengths = torch.full((bs,), -9, dtype=torch.int32, device=device)
    ref_lengths = got_lengths.clone()
    deepinfer_finalize_verify(
        ids,
        accepted=accepted,
        verify=verify,
        query_start_loc=query_start_loc,
        tokens_out=got_tokens,
        lengths_out=got_lengths,
        bs=bs,
        width=width,
    )
    torch_deepinfer_finalize_verify(
        ids,
        accepted=accepted,
        verify=verify,
        query_start_loc=query_start_loc,
        tokens_out=ref_tokens,
        lengths_out=ref_lengths,
        bs=bs,
        width=width,
    )
    assert torch.equal(got_tokens, ref_tokens)
    assert torch.equal(got_lengths, ref_lengths)

    got_counts = torch.zeros((pool_rows, vocab), dtype=torch.int32, device=device)
    ref_counts = got_counts.clone()
    weights = torch.tensor([1, 1, 0, 1, 1, 1], dtype=torch.int32, device=device)
    got_idx = torch.full((bs * width,), -7, dtype=torch.int32, device=device)
    ref_idx = got_idx.clone()
    deepinfer_commit_counts(
        got_counts,
        slots,
        got_tokens,
        got_lengths,
        weights,
        accept_index_out=got_idx if with_draft else None,
        batch_row_offset=1,
        width=width,
        mask_unemitted_tokens=packed,
    )
    torch_deepinfer_commit_counts(
        ref_counts,
        slots,
        ref_tokens,
        ref_lengths,
        weights,
        accept_index_out=ref_idx if with_draft else None,
        batch_row_offset=1,
        width=width,
        mask_unemitted_tokens=packed,
    )
    assert torch.equal(got_tokens, ref_tokens)
    assert torch.equal(got_idx, ref_idx)
    assert torch.equal(got_counts, ref_counts)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("steps", [1, 3])
def test_prepare_and_publish_draft_matches_torch_bitwise(
    device: str, dtype: torch.dtype, with_bias: bool, steps: int
) -> None:
    bs, vocab, pool_rows, width = 5, 4113, 9, 6
    rows = steps * bs
    torch.manual_seed(99)
    logits = torch.randn((rows, vocab), dtype=dtype, device=device)
    # Row 0: healthy; Row 1: NaN; Row 2: +inf; Row 3: all -inf; Row 4: healthy
    logits[1, 3000] = float("nan")
    logits[2, 17] = float("inf")
    logits[3].fill_(-float("inf"))
    bias = (
        torch.randn((rows, vocab), dtype=torch.float32, device=device)
        if with_bias
        else None
    )
    base_pos = torch.arange(10, 10 + rows, dtype=torch.int64, device=device)
    got_pos = torch.empty_like(base_pos)
    ref_pos = torch.empty_like(base_pos)

    got_logits, got_flags = deepinfer_prepare_draft_logits(
        logits,
        bias=bias,
        out_logits=None,
        row_flags=None,
        base_positions=base_pos,
        step_positions=got_pos,
        pos_delta=10000019,
    )
    ref_logits, ref_flags = torch_deepinfer_prepare_draft_logits(
        logits,
        bias=bias,
        out_logits=None,
        row_flags=None,
        base_positions=base_pos,
        step_positions=ref_pos,
        pos_delta=10000019,
    )
    assert torch.equal(got_pos, ref_pos)
    assert torch.equal(got_flags, ref_flags)
    assert torch.equal(got_logits.cpu(), ref_logits.cpu())

    probs = torch.rand((rows, vocab), dtype=torch.float32, device=device)
    probs[0, 0] = 1.0 + 2**-23  # singleton ULP overshoot must clamp to 1.0
    got_in = probs.clone()
    ref_in = probs.clone()
    deepinfer_sanitize_draft_probs_inplace(got_in, got_flags)
    torch_deepinfer_sanitize_draft_probs_inplace(ref_in, ref_flags)
    assert torch.equal(got_in, ref_in)

    sink = pool_rows - 1
    write_slots = torch.tensor([1, 4, 6, sink, sink], dtype=torch.int64, device=device)
    got_table = torch.full(
        (pool_rows, width, vocab), -2.0, dtype=torch.float32, device=device
    )
    ref_table = got_table.clone()
    ids = torch.arange(100, 100 + rows, dtype=torch.int32, device=device)
    out_shape = (bs,) if steps == 1 else (bs, steps)
    got_out_ids = torch.full(out_shape, -5, dtype=torch.int32, device=device)
    ref_out_ids = got_out_ids.clone()

    deepinfer_publish_draft_probs(
        probs,
        got_flags,
        write_slots,
        got_table,
        step_offset=2,
        ids=ids,
        out_ids=got_out_ids,
    )
    torch_deepinfer_publish_draft_probs(
        probs,
        ref_flags,
        write_slots,
        ref_table,
        step_offset=2,
        ids=ids,
        out_ids=ref_out_ids,
    )
    assert torch.equal(got_table, ref_table)
    assert (got_table[sink] == -2.0).all()
    assert torch.equal(got_out_ids, ref_out_ids)


def test_gather_pool_params_matches_torch(device: str) -> None:
    pool_rows = 8
    temps = torch.linspace(0.0, 1.4, pool_rows, dtype=torch.float32, device=device)
    top_ks = torch.arange(1, pool_rows + 1, dtype=torch.int32, device=device)
    top_ps = torch.full((pool_rows,), 0.9, dtype=torch.float32, device=device)
    seeds = torch.tensor(
        [0, -1, 12345, (1 << 62), -999, 7, 8, 9], dtype=torch.int64, device=device
    )
    gaps = torch.full((pool_rows,), 1.5, dtype=torch.float32, device=device)
    slots = torch.tensor([3, 0, 7, 1, 2], dtype=torch.int64, device=device)
    got = deepinfer_gather_pool_params(
        temps, top_ks, top_ps, seeds, gaps, slots, seed_offset=1000000007
    )
    ref = torch_deepinfer_gather_pool_params(
        temps, top_ks, top_ps, seeds, gaps, slots, seed_offset=1000000007
    )
    for g, r in zip(got, ref, strict=True):
        assert torch.equal(g, r)


def test_deepinfer_helper_kernels_no_recompile_on_dynamic_shapes(device: str) -> None:
    pool_rows = 16
    vocab = 256
    counts = torch.zeros((pool_rows, vocab), dtype=torch.int32, device=device)
    logit_bias = torch.zeros((pool_rows, vocab), dtype=torch.bfloat16, device=device)
    rep = torch.ones((pool_rows,), dtype=torch.bfloat16, device=device)
    freq = torch.zeros((pool_rows,), dtype=torch.bfloat16, device=device)
    pres = torch.zeros((pool_rows,), dtype=torch.bfloat16, device=device)
    has_bias = torch.zeros((pool_rows,), dtype=torch.int32, device=device)
    temp_pool = torch.ones((pool_rows,), dtype=torch.float32, device=device)
    top_k_pool = torch.full((pool_rows,), 32, dtype=torch.int32, device=device)
    top_p_pool = torch.full((pool_rows,), 0.95, dtype=torch.float32, device=device)
    seed_pool = torch.arange(pool_rows, dtype=torch.int64, device=device)
    gap_pool = torch.full(
        (pool_rows,), float("inf"), dtype=torch.float32, device=device
    )
    valid_cache = torch.arange(pool_rows, dtype=torch.int32, device=device)
    sample_weights = torch.ones((32,), dtype=torch.int32, device=device)

    def run_all(bs: int, width: int, vocab_slice: int) -> None:
        rows = bs * width
        slots = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
        cands = torch.zeros((bs, width), dtype=torch.int32, device=device)
        table = torch.full(
            (pool_rows, width, vocab_slice), 0.5, dtype=torch.float32, device=device
        )
        # Non-contiguous padded row stride to exercise stride invariance.
        logits_backing = torch.randn(
            (rows, vocab_slice + 13), dtype=torch.bfloat16, device=device
        )
        logits = logits_backing[:, :vocab_slice]
        meta = deepinfer_prepare_verify_meta(
            temp_pool,
            top_k_pool,
            top_p_pool,
            seed_pool,
            gap_pool,
            slots,
            valid_cache,
            extend_lengths=None,
            candidates=cands,
            table=table,
            owners=None,
            local_cols=None,
            live=None,
            widths=None,
            rows=rows,
            width=width,
            vocab_size=vocab_slice,
        )
        row_slots, *_, verify = meta
        deepinfer_prepare_target_scores(
            logits,
            row_slots,
            counts[:, :vocab_slice],
            logit_bias[:, :vocab_slice],
            rep,
            freq,
            pres,
            has_bias,
            candidates=cands,
            owners=None,
            local_cols=None,
            width=width,
            sanitize=True,
        )
        deepinfer_gather_draft_probs(
            table, row_slots, verify, local_cols=None, width=width
        )
        ids = torch.zeros((rows,), dtype=torch.int32, device=device)
        accepted = torch.ones((rows,), dtype=torch.bool, device=device)
        tokens_out = torch.empty((rows,), dtype=torch.int32, device=device)
        lengths_out = torch.empty((bs,), dtype=torch.int32, device=device)
        accept_idx = torch.empty((rows,), dtype=torch.int32, device=device)
        deepinfer_finalize_verify(
            ids,
            accepted=accepted,
            verify=verify,
            query_start_loc=None,
            tokens_out=tokens_out,
            lengths_out=lengths_out,
            bs=bs,
            width=width,
        )
        deepinfer_commit_counts(
            counts[:, :vocab_slice],
            slots,
            tokens_out,
            lengths_out,
            sample_weights,
            accept_index_out=accept_idx,
            batch_row_offset=0,
            width=width,
            mask_unemitted_tokens=False,
        )
        deepinfer_gather_pool_params(
            temp_pool, top_k_pool, top_p_pool, seed_pool, gap_pool, slots, seed_offset=1
        )
        d_logits = torch.randn(
            (bs, vocab_slice + 7), dtype=torch.float32, device=device
        )[:, :vocab_slice]
        d_bias = torch.randn((bs, vocab_slice), dtype=torch.float32, device=device)
        base_pos = torch.zeros((bs,), dtype=torch.int64, device=device)
        step_pos = torch.empty_like(base_pos)
        _, flags = deepinfer_prepare_draft_logits(
            d_logits,
            bias=d_bias,
            out_logits=None,
            row_flags=None,
            base_positions=base_pos,
            step_positions=step_pos,
            pos_delta=10000019,
        )
        probs = torch.full((bs, vocab_slice), 0.25, dtype=torch.float32, device=device)
        out_ids = torch.empty((bs,), dtype=torch.int32, device=device)
        deepinfer_publish_draft_probs(
            probs, flags, slots, table, step_offset=0, ids=ids[:bs], out_ids=out_ids
        )
        deepinfer_sanitize_draft_probs_inplace(probs, flags)

    # Warm up once on (bs=2, width=4, vocab=128)
    run_all(2, 4, 128)
    kernels = [
        deepinfer_ops._deepinfer_prepare_target_scores_kernel,
        deepinfer_ops._deepinfer_patch_candidate_penalties_kernel,
        deepinfer_ops._deepinfer_prepare_verify_meta_kernel,
        deepinfer_ops._deepinfer_gather_draft_probs_kernel,
        deepinfer_ops._deepinfer_finalize_verify_kernel,
        deepinfer_ops._deepinfer_commit_counts_kernel,
        deepinfer_ops._deepinfer_gather_pool_params_kernel,
        deepinfer_ops._deepinfer_init_draft_step_kernel,
        deepinfer_ops._deepinfer_prepare_draft_logits_kernel,
        deepinfer_ops._deepinfer_mask_invalid_draft_rows_kernel,
        deepinfer_ops._deepinfer_publish_draft_probs_kernel,
        deepinfer_ops._deepinfer_sanitize_draft_probs_inplace_kernel,
    ]
    with assert_no_triton_compile(*kernels):
        for bs, width, v in ((1, 6, 128), (5, 3, 256), (9, 8, 193)):
            run_all(bs, width, v)


def test_int64_offsets_beyond_int32_max(device: str) -> None:
    """Exercise slot/row strides whose product exceeds 2**31 elements without huge VRAM."""
    vocab = 64
    far_slot = 1 << 26  # far_slot * vocab == 2**32 > INT32_MAX
    # Allocate tiny physical buffers and view only row 0 and a far-strided row via
    # zero-stride alias on the far end so we never allocate gigabytes while proving
    # int64 address math does not wrap.
    # For a real physical offset > 2**31 elements (> 2**31 * 4B = 8 GiB, fine on B300/H100
    # if enough free memory; skip cleanly on smaller GPUs).
    free_bytes, _ = torch.get_device_module(device).mem_get_info()
    needed = (far_slot + 2) * vocab
    # Use int8/bf16 where needed or check >10 GiB free for a real >2**31 element offset.
    if free_bytes < 12 * (1 << 30):
        pytest.skip("Requires >= 12 GiB free VRAM for >2**31 element offset test")
    # Real 2-row buffer spaced > 2**31 elements apart in FP32 (~8.6 GiB)
    big_elements = (1 << 31) + 4096
    big = torch.zeros((big_elements,), dtype=torch.bfloat16, device=device)
    big[big_elements - vocab :] = 3.5
    stride = big_elements - vocab
    logits = torch.as_strided(big, (2, vocab), (stride, 1))
    counts = torch.zeros((2, vocab), dtype=torch.int32, device=device)
    bias = torch.zeros((2, vocab), dtype=torch.bfloat16, device=device)
    rep = torch.ones((2,), dtype=torch.bfloat16, device=device)
    freq = torch.zeros((2,), dtype=torch.bfloat16, device=device)
    pres = torch.zeros((2,), dtype=torch.bfloat16, device=device)
    has_bias = torch.zeros((2,), dtype=torch.int32, device=device)
    row_slots = torch.tensor([0, 1], dtype=torch.int64, device=device)

    out = deepinfer_prepare_target_scores(
        logits,
        row_slots,
        counts,
        bias,
        rep,
        freq,
        pres,
        has_bias,
        candidates=None,
        owners=None,
        local_cols=None,
        width=1,
        sanitize=True,
    )
    assert torch.equal(out[0], torch.zeros(vocab, device=device))
    assert torch.equal(out[1], torch.full((vocab,), 3.5, device=device))

    # Also test draft logits at >2**31 element offset
    d_out, flags = deepinfer_prepare_draft_logits(
        logits,
        bias=None,
        out_logits=None,
        row_flags=None,
        base_positions=None,
        step_positions=None,
        pos_delta=0,
    )
    assert flags.tolist() == [2, 2]
    assert torch.equal(d_out[1], torch.full((vocab,), 3.5, device=device))
    del big
