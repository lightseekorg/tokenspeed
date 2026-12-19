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

"""Tests for fused decode handoff validation and verify-mask preparation."""

from __future__ import annotations

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.metadata.decode_handoff import (
    _prepare_decode_handoff_kernel,
    prepare_decode_handoff,
)


def _reference_decode_handoff(
    *,
    slots: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    stopped: torch.Tensor,
    future_input_map: torch.Tensor,
    draft_sample_ids: torch.Tensor,
    draft_probs: torch.Tensor,
    vocab_size: int,
    vocab_start: int,
    ids: torch.Tensor | None,
    context_only_prefill: bool,
    force_single_buf: torch.Tensor,
    invalid_drafts_buf: torch.Tensor,
    num_extends: int,
    clear_masks: bool,
) -> torch.Tensor:
    if clear_masks:
        force_single_buf.zero_()
        invalid_drafts_buf.zero_()
    count = slots.numel()
    ready = spec_candidates_ready.index_select(0, slots)
    proposals = future_input_map.index_select(0, slots)
    candidates = proposals[:, 1:]
    steps = torch.arange(candidates.shape[1], device=slots.device)
    columns = draft_probs.shape[-1]
    local = candidates.to(torch.int64) - vocab_start
    mass = draft_probs[slots[:, None], steps, local.clamp(0, columns - 1)]
    valid = (mass > 0) & (mass <= 1)
    if columns != vocab_size:
        valid |= (local < 0) | (local >= columns)
    valid &= (candidates >= 0) & (candidates < vocab_size)
    valid &= candidates == draft_sample_ids.index_select(0, slots)
    invalid = ~ready | ~valid.all(dim=1)
    if ids is not None:
        invalid |= (ids != -1) & (ids != proposals[:, 0])
    force_single = None
    if context_only_prefill:
        fresh = (draft_sample_ids.index_select(0, slots) == -1).all(dim=1)
        force_single = ~ready & fresh
        invalid &= ~force_single
    invalid &= ~stopped.index_select(0, slots)
    draft_sample_ids.index_fill_(0, slots, -2)
    if force_single is not None:
        force_single_buf[num_extends : num_extends + count].copy_(force_single)
    if ids is not None:
        eff_ids = ids
        if force_single is not None:
            eff_ids = torch.where(ids != -1, ids, future_input_map[slots, 0])
            future_input_map[slots, 1:] = torch.where(
                force_single[:, None], eff_ids[:, None], future_input_map[slots, 1:]
            )
        future_input_map[slots, 0] = eff_ids
        spec_candidates_ready.index_fill_(0, slots, False)
    return invalid


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("has_ids", [False, True])
@pytest.mark.parametrize("context_only_prefill", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("clear_masks", [False, True])
@pytest.mark.parametrize("num_extends", [0, 3])
def test_prepare_decode_handoff_matches_reference(
    has_ids: bool,
    context_only_prefill: bool,
    sharded: bool,
    clear_masks: bool,
    num_extends: int,
) -> None:
    """Verify fused decode handoff matches reference across all mode flags."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    pool_size = 64
    num_steps = 3
    vocab_size = 128
    vocab_start = 32 if sharded else 0
    columns = 48 if sharded else vocab_size
    count = 17
    buf_len = 32

    slots = torch.randperm(pool_size, device=device, dtype=torch.int64)[:count]
    ready = torch.randint(0, 2, (pool_size,), device=device, dtype=torch.bool)
    stopped = torch.randint(0, 2, (pool_size,), device=device, dtype=torch.bool)
    window = torch.randint(
        -2, vocab_size + 4, (pool_size, 1 + num_steps), device=device, dtype=torch.int32
    )
    draft_sample_ids = window[:, 1:].clone()
    # Mix fresh (-1), consumed (-2), mismatched, and matching draw records.
    draft_sample_ids[slots[0]] = -1
    draft_sample_ids[slots[1]] = -2
    draft_sample_ids[slots[2], 1] = -1
    draft_sample_ids[slots[3], 2] = (draft_sample_ids[slots[3], 2] + 1) % vocab_size
    ready[slots[0]] = False
    ready[slots[1]] = False

    draft_probs = torch.zeros(
        (pool_size, 1 + num_steps, columns), device=device, dtype=torch.float32
    )
    for row in range(pool_size):
        for s in range(num_steps):
            loc = int(window[row, 1 + s].item()) - vocab_start
            if 0 <= loc < columns:
                draft_probs[row, s, loc] = 0.25
    # Exercise zero mass, >1 sentinel mass, and NaN mass.
    loc4 = int(window[slots[4], 1].item()) - vocab_start
    if 0 <= loc4 < columns:
        draft_probs[slots[4], 0, loc4] = 0.0
    loc5 = int(window[slots[5], 2].item()) - vocab_start
    if 0 <= loc5 < columns:
        draft_probs[slots[5], 1, loc5] = 2.0
    loc6 = int(window[slots[6], 1].item()) - vocab_start
    if 0 <= loc6 < columns:
        draft_probs[slots[6], 0, loc6] = float("nan")

    ids = None
    if has_ids:
        ids = window[slots, 0].clone()
        ids[0] = -1
        ids[2] = 7
        ids[4] = (ids[4] + 3) % vocab_size

    fs_init = torch.ones((buf_len,), device=device, dtype=torch.bool)
    inv_init = torch.ones((buf_len,), device=device, dtype=torch.bool)

    ready_ref, window_ref, dsi_ref = (
        ready.clone(),
        window.clone(),
        draft_sample_ids.clone(),
    )
    fs_ref, inv_ref = fs_init.clone(), inv_init.clone()
    out_ref = _reference_decode_handoff(
        slots=slots,
        spec_candidates_ready=ready_ref,
        stopped=stopped,
        future_input_map=window_ref,
        draft_sample_ids=dsi_ref,
        draft_probs=draft_probs,
        vocab_size=vocab_size,
        vocab_start=vocab_start,
        ids=ids,
        context_only_prefill=context_only_prefill,
        force_single_buf=fs_ref,
        invalid_drafts_buf=inv_ref,
        num_extends=num_extends,
        clear_masks=clear_masks,
    )

    out_got = prepare_decode_handoff(
        slots=slots,
        spec_candidates_ready=ready,
        stopped=stopped,
        future_input_map=window,
        draft_sample_ids=draft_sample_ids,
        draft_probs=draft_probs,
        vocab_size=vocab_size,
        vocab_start=vocab_start,
        ids=ids,
        context_only_prefill=context_only_prefill,
        force_single_buf=fs_init,
        invalid_drafts_buf=inv_init,
        num_extends=num_extends,
        clear_masks=clear_masks,
    )

    assert torch.equal(out_got, out_ref)
    assert torch.equal(ready, ready_ref)
    assert torch.equal(window, window_ref)
    assert torch.equal(draft_sample_ids, dsi_ref)
    assert torch.equal(fs_init, fs_ref)
    assert torch.equal(inv_init, inv_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_decode_handoff_no_recompile_across_runtime_args() -> None:
    """Verify runtime args and unaligned slices trigger zero recompiles."""
    device = torch.device("cuda")
    # Warm up once on a tiny 1-row scratch like InputBuffers.warmup_kernels.
    prepare_decode_handoff(
        slots=torch.zeros((1,), dtype=torch.int64, device=device),
        spec_candidates_ready=torch.zeros((1,), dtype=torch.bool, device=device),
        stopped=torch.zeros((1,), dtype=torch.bool, device=device),
        future_input_map=torch.zeros((1, 2), dtype=torch.int32, device=device),
        draft_sample_ids=torch.full((1, 1), -1, dtype=torch.int32, device=device),
        draft_probs=torch.zeros((1, 2, 1), dtype=torch.float32, device=device),
        vocab_size=1,
        vocab_start=0,
        ids=None,
        context_only_prefill=True,
        force_single_buf=torch.zeros((1,), dtype=torch.bool, device=device),
        invalid_drafts_buf=torch.zeros((1,), dtype=torch.bool, device=device),
        num_extends=0,
        clear_masks=True,
    )
    with assert_no_triton_compile(_prepare_decode_handoff_kernel):
        for count, num_steps, has_ids, ctx_only, clear in [
            (1, 3, False, True, False),
            (13, 3, True, True, True),
            (160, 5, True, False, True),
            (65, 3, False, False, False),
        ]:
            slots_backing = torch.arange(count + 3, dtype=torch.int64, device=device)
            # Unaligned slice to verify do_not_specialize_on_alignment.
            slots = slots_backing[1 : 1 + count]
            pool = count + 4
            prepare_decode_handoff(
                slots=slots,
                spec_candidates_ready=torch.ones(
                    (pool,), dtype=torch.bool, device=device
                ),
                stopped=torch.zeros((pool,), dtype=torch.bool, device=device),
                future_input_map=torch.zeros(
                    (pool, 1 + num_steps), dtype=torch.int32, device=device
                ),
                draft_sample_ids=torch.zeros(
                    (pool, num_steps), dtype=torch.int32, device=device
                ),
                draft_probs=torch.full(
                    (pool, 1 + num_steps, 64), 0.5, dtype=torch.float32, device=device
                ),
                vocab_size=64,
                vocab_start=0,
                ids=(
                    torch.zeros((count,), dtype=torch.int32, device=device)
                    if has_ids
                    else None
                ),
                context_only_prefill=ctx_only,
                force_single_buf=torch.zeros(
                    (count + 8,), dtype=torch.bool, device=device
                ),
                invalid_drafts_buf=torch.zeros(
                    (count + 8,), dtype=torch.bool, device=device
                ),
                num_extends=1,
                clear_masks=clear,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_decode_handoff_int64_draft_probs_offset() -> None:
    """Verify slot * draft_probs.stride(0) > 2**31 elements does not wrap."""
    device = torch.device("cuda")
    # Exercise a >2^31-element float32 pool (~8.8 GB) when GPU memory allows.
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 12 * 1024**3:
        pytest.skip("requires >=12 GiB free GPU memory for >2^31-element float32 pool")
    # 5000 * 4 * 110000 = 2.2e9 > 2**31 elements (~8.8 GB).
    pool_size = 5000
    num_steps = 3
    vocab_size = 110000
    draft_probs = torch.zeros(
        (pool_size, 1 + num_steps, vocab_size), dtype=torch.float32, device=device
    )
    far_slot = pool_size - 1
    draft_probs[far_slot, 0, 100] = 0.5
    draft_probs[far_slot, 1, 200] = 0.5
    draft_probs[far_slot, 2, 300] = 0.5

    slots = torch.tensor([far_slot], dtype=torch.int64, device=device)
    ready = torch.ones((pool_size,), dtype=torch.bool, device=device)
    stopped = torch.zeros((pool_size,), dtype=torch.bool, device=device)
    window = torch.zeros((pool_size, 1 + num_steps), dtype=torch.int32, device=device)
    window[far_slot] = torch.tensor(
        [10, 100, 200, 300], dtype=torch.int32, device=device
    )
    dsi = torch.full((pool_size, num_steps), -1, dtype=torch.int32, device=device)
    dsi[far_slot] = torch.tensor([100, 200, 300], dtype=torch.int32, device=device)
    fs_buf = torch.zeros((4,), dtype=torch.bool, device=device)
    inv_buf = torch.zeros((4,), dtype=torch.bool, device=device)

    # Warm up on a tiny 8-byte pool like InputBuffers.warmup_kernels, then
    # verify the >2 GiB proposal pool reuses the compiled kernel without JIT.
    prepare_decode_handoff(
        slots=torch.zeros((1,), dtype=torch.int64, device=device),
        spec_candidates_ready=torch.zeros((1,), dtype=torch.bool, device=device),
        stopped=torch.zeros((1,), dtype=torch.bool, device=device),
        future_input_map=torch.zeros((1, 2), dtype=torch.int32, device=device),
        draft_sample_ids=torch.full((1, 1), -1, dtype=torch.int32, device=device),
        draft_probs=torch.zeros((1, 2, 1), dtype=torch.float32, device=device),
        vocab_size=1,
        vocab_start=0,
        ids=None,
        context_only_prefill=True,
        force_single_buf=torch.zeros((1,), dtype=torch.bool, device=device),
        invalid_drafts_buf=torch.zeros((1,), dtype=torch.bool, device=device),
        num_extends=0,
        clear_masks=True,
    )
    with assert_no_triton_compile(_prepare_decode_handoff_kernel):
        invalid = prepare_decode_handoff(
            slots=slots,
            spec_candidates_ready=ready,
            stopped=stopped,
            future_input_map=window,
            draft_sample_ids=dsi,
            draft_probs=draft_probs,
            vocab_size=vocab_size,
            vocab_start=0,
            ids=None,
            context_only_prefill=True,
            force_single_buf=fs_buf,
            invalid_drafts_buf=inv_buf,
            num_extends=0,
            clear_masks=True,
        )
    assert not bool(invalid[0].item())
    assert torch.equal(
        dsi[far_slot], torch.full((num_steps,), -2, dtype=torch.int32, device=device)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepare_decode_handoff_row_padded_window_without_ids() -> None:
    """Verify row-padded future_input_map succeeds when ids is None."""
    device = torch.device("cuda")
    pool_size = 8
    num_steps = 3
    vocab_size = 32
    backing = torch.zeros((pool_size, 8), dtype=torch.int32, device=device)
    window = backing[:, : 1 + num_steps]
    assert not window.is_contiguous()
    assert window.stride(1) == 1
    window[2] = torch.tensor([3, 4, 5, 6], dtype=torch.int32, device=device)
    dsi = torch.full((pool_size, num_steps), -1, dtype=torch.int32, device=device)
    dsi[2] = torch.tensor([4, 5, 6], dtype=torch.int32, device=device)
    probs = torch.full(
        (pool_size, 1 + num_steps, vocab_size), 0.25, dtype=torch.float32, device=device
    )
    invalid = prepare_decode_handoff(
        slots=torch.tensor([2], dtype=torch.int64, device=device),
        spec_candidates_ready=torch.ones((pool_size,), dtype=torch.bool, device=device),
        stopped=torch.zeros((pool_size,), dtype=torch.bool, device=device),
        future_input_map=window,
        draft_sample_ids=dsi,
        draft_probs=probs,
        vocab_size=vocab_size,
        vocab_start=0,
        ids=None,
        context_only_prefill=True,
        force_single_buf=torch.zeros((4,), dtype=torch.bool, device=device),
        invalid_drafts_buf=torch.zeros((4,), dtype=torch.bool, device=device),
        num_extends=0,
        clear_masks=True,
    )
    assert not bool(invalid[0].item())
    assert torch.equal(
        dsi[2], torch.full((num_steps,), -2, dtype=torch.int32, device=device)
    )
