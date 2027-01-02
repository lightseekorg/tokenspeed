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

"""Bit-exactness, no-recompile, and int64 tests for fused decode handoff ops."""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch
from tokenspeed_kernel.ops.metadata import (
    DecodeHandoffIsolation,
    bind_sampling_scalar_slots,
    clear_verify_masks,
    prepare_decode_handoff_chain,
    prepare_decode_handoff_nonchain,
    write_remote_spec_candidates,
)
from tokenspeed_kernel.ops.metadata.decode_handoff import (
    _bind_sampling_scalar_slots_kernel,
    _clear_verify_masks_kernel,
    _decode_handoff_chain_kernel,
    _decode_handoff_nonchain_kernel,
    _write_remote_spec_candidates_kernel,
)
from utils import assert_no_triton_compile

_DEVICE = "cuda"


class _ChainFixture(NamedTuple):
    """Randomized inputs for a chain decode handoff parity check."""

    slots: torch.Tensor
    ready: torch.Tensor
    stopped: torch.Tensor
    window: torch.Tensor
    sample_ids: torch.Tensor
    draft_probs: torch.Tensor | None
    vocab_start: int
    q_q: torch.Tensor | None
    q_ids: torch.Tensor | None
    q_slot: torch.Tensor | None
    q_pos: torch.Tensor | None
    parents: torch.Tensor | None


def _reference_chain_handoff(
    slots: torch.Tensor,
    ids_list: list[int] | None,
    ready: torch.Tensor,
    window: torch.Tensor,
    sample_ids: torch.Tensor,
    stopped: torch.Tensor,
    *,
    vocab_size: int,
    point_proposals: bool,
    draft_probs: torch.Tensor | None,
    vocab_start: int,
    q_q: torch.Tensor | None,
    q_ids: torch.Tensor | None,
    q_slot: torch.Tensor | None,
    q_pos: torch.Tensor | None,
    parents: torch.Tensor | None,
    context_only: bool,
    validate_local: bool,
    force_single_buf: torch.Tensor,
    invalid_drafts_buf: torch.Tensor,
    num_extends: int,
    clear_dirty: bool,
    isolate_inline: bool,
    synthetic_lengths: torch.Tensor | None,
) -> torch.Tensor:
    """Reference PyTorch implementation of chain decode handoff."""
    if clear_dirty:
        force_single_buf.zero_()
        invalid_drafts_buf.zero_()
    count = slots.numel()
    work_slots = slots
    rows = None
    ids = None
    if ids_list is not None:
        if not context_only and not validate_local and -1 in ids_list:
            explicit = [(i, tok) for i, tok in enumerate(ids_list) if tok != -1]
            if not explicit:
                return torch.zeros(count, dtype=torch.bool, device=slots.device)
            packed = torch.tensor(explicit, dtype=torch.int32, device=slots.device)
            rows, ids = packed.unbind(1)
            work_slots = slots.index_select(0, rows)
        else:
            ids = torch.tensor(ids_list, dtype=torch.int32, device=slots.device)

    r_ready = ready.index_select(0, work_slots)
    proposals = window.index_select(0, work_slots)
    cands = proposals[:, 1:]
    steps = torch.arange(cands.shape[1], device=slots.device)
    if point_proposals:
        valid = (cands >= 0) & (cands < vocab_size)
        valid &= cands == sample_ids.index_select(0, work_slots)
        bad_rows = ~valid.all(dim=1)
    elif draft_probs is not None:
        cols = draft_probs.shape[-1]
        local = cands.to(torch.int64) - vocab_start
        mass = draft_probs[work_slots[:, None], steps, local.clamp(0, cols - 1)]
        valid = (mass > 0) & (mass <= 1)
        if cols != vocab_size:
            valid |= (local < 0) | (local >= cols)
        valid &= (cands >= 0) & (cands < vocab_size)
        valid &= cands == sample_ids.index_select(0, work_slots)
        bad_rows = ~valid.all(dim=1)
    else:
        assert (
            q_q is not None
            and q_ids is not None
            and q_slot is not None
            and q_pos is not None
        )
        lanes = q_pos[work_slots, 1:].long()
        safe = lanes.clamp(0, q_q.shape[2] - 1)
        mass = q_q[work_slots[:, None], steps, safe]
        valid = (q_slot[work_slots, 1:] == steps) & (safe == lanes)
        valid &= q_ids[work_slots[:, None], steps, safe] == cands
        valid &= (mass > 0) & (mass <= 1)
        valid &= (cands >= 0) & (cands < vocab_size)
        valid &= cands == sample_ids.index_select(0, work_slots)
        bad_rows = ~valid.all(dim=1)

    invalid = ~r_ready | bad_rows
    if ids is not None:
        invalid |= (ids != -1) & (ids != proposals[:, 0])
    force_single = None
    if context_only:
        force_single = ~r_ready & (sample_ids.index_select(0, work_slots) == -1).all(
            dim=1
        )
        invalid &= ~force_single
    invalid &= ~stopped.index_select(0, work_slots)
    sample_ids.index_fill_(0, work_slots, -2)
    if rows is not None:
        failures = invalid.new_zeros(count)
        failures[rows] = invalid
        invalid = failures

    if force_single is not None:
        force_single_buf[num_extends : num_extends + count].copy_(force_single)
    if ids is not None:
        ids = torch.where(ids != -1, ids, window[work_slots, 0])
        if force_single is not None:
            if window.shape[1] > 1:
                window[work_slots, 1:] = torch.where(
                    force_single[:, None], ids[:, None], window[work_slots, 1:]
                )
            if parents is not None:
                chain_p = torch.arange(
                    -1, window.shape[1] - 1, dtype=torch.int32, device=slots.device
                )
                parents[work_slots] = torch.where(
                    force_single[:, None], chain_p, parents[work_slots]
                )
            if q_slot is not None:
                q_slot[work_slots] = torch.where(
                    force_single[:, None], -1, q_slot[work_slots]
                )
        window[work_slots, 0] = ids
        ready.index_fill_(0, work_slots, False)

    if isolate_inline:
        sl = slice(num_extends, num_extends + count)
        invalid_drafts_buf[sl].copy_(invalid)
        force_single_buf[sl] |= invalid
        if synthetic_lengths is not None:
            synthetic_lengths[sl].masked_fill_(force_single_buf[sl], 1)
    return invalid


def _build_chain_fixture(
    gen: torch.Generator,
    proposal_kind: str,
    context_only: bool,
    width: int,
    pool_size: int,
    vocab_size: int,
    count: int,
) -> _ChainFixture:
    """Build randomized chain handoff state mixing valid and faulty rows."""
    num_cand = width - 1
    perm = torch.randperm(pool_size - 1, generator=gen) + 1
    slots = perm[:count].to(dtype=torch.int64, device=_DEVICE)
    ready = torch.randint(0, 2, (pool_size,), generator=gen, dtype=torch.bool).to(
        _DEVICE
    )
    stopped = (torch.rand((pool_size,), generator=gen) < 0.2).to(_DEVICE)
    window = torch.randint(
        -2, vocab_size + 4, (pool_size, width), generator=gen, dtype=torch.int32
    ).to(_DEVICE)
    sample_ids = window[:, 1:].clone()
    for row in range(pool_size):
        r = float(torch.rand((), generator=gen).item())
        if num_cand > 0:
            if r < 0.15:
                sample_ids[row].fill_(-1)
            elif r < 0.30:
                sample_ids[row].fill_(-2)
            elif r < 0.45:
                sample_ids[row, 0] ^= 1

    vocab_start = 16 if proposal_kind == "dense_shard" else 0
    cols = 32 if proposal_kind == "dense_shard" else vocab_size
    draft_probs = None
    q_q = q_ids = q_slot = q_pos = None
    parents = (
        torch.randint(
            -1, width, (pool_size, width), generator=gen, dtype=torch.int32
        ).to(_DEVICE)
        if context_only
        else None
    )
    if proposal_kind in ("dense", "dense_shard"):
        draft_probs = torch.full(
            (pool_size, width, cols), 0.25, dtype=torch.float32, device=_DEVICE
        )
        fault_vals = [0.0, -0.5, 1.0, 1.01, 3.0, float("nan"), float("inf"), 1e-6]
        for row in range(pool_size):
            if num_cand > 0 and row % 3 == 0:
                s = row % num_cand
                tok = int(window[row, s + 1].item())
                loc = tok - vocab_start
                if 0 <= loc < cols:
                    draft_probs[row, s, loc] = fault_vals[row % len(fault_vals)]
    elif proposal_kind == "sparse_q":
        k_cand = 4
        q_q = torch.full(
            (pool_size, max(num_cand, 1), k_cand),
            0.3,
            dtype=torch.float32,
            device=_DEVICE,
        )
        q_ids = torch.zeros(
            (pool_size, max(num_cand, 1), k_cand), dtype=torch.int32, device=_DEVICE
        )
        q_slot = torch.full((pool_size, width), -1, dtype=torch.int32, device=_DEVICE)
        q_pos = torch.zeros((pool_size, width), dtype=torch.int32, device=_DEVICE)
        for row in range(pool_size):
            for s in range(num_cand):
                lane = (row + s) % k_cand
                q_slot[row, s + 1] = s if (row % 5 != 0) else s + 1
                q_pos[row, s + 1] = lane if (row % 7 != 0) else k_cand + 1
                q_ids[row, s, lane] = (
                    window[row, s + 1] if (row % 6 != 0) else window[row, s + 1] + 1
                )
                if row % 9 == 0:
                    q_q[row, s, lane] = float("nan")
                elif row % 11 == 0:
                    q_q[row, s, lane] = 0.0

    return _ChainFixture(
        slots=slots,
        ready=ready,
        stopped=stopped,
        window=window,
        sample_ids=sample_ids,
        draft_probs=draft_probs,
        vocab_start=vocab_start,
        q_q=q_q,
        q_ids=q_ids,
        q_slot=q_slot,
        q_pos=q_pos,
        parents=parents,
    )


def _check_chain_id_case(
    fx: _ChainFixture,
    gen: torch.Generator,
    ids_list: list[int] | None,
    *,
    vocab_size: int,
    max_bs: int,
    num_extends: int,
    point_proposals: bool,
    context_only: bool,
    validate_local: bool,
    isolate_inline: bool,
    clear_dirty: bool,
) -> None:
    """Compare fused chain handoff against the PyTorch reference on one case."""
    if clear_dirty:
        force_ref = torch.randint(0, 2, (max_bs,), generator=gen, dtype=torch.bool).to(
            _DEVICE
        )
        inv_ref = torch.randint(0, 2, (max_bs,), generator=gen, dtype=torch.bool).to(
            _DEVICE
        )
    else:
        force_ref = torch.zeros((max_bs,), dtype=torch.bool, device=_DEVICE)
        inv_ref = torch.zeros((max_bs,), dtype=torch.bool, device=_DEVICE)
    synth_ref = (
        torch.full((max_bs,), 4, dtype=torch.int32, device=_DEVICE)
        if isolate_inline and ids_list is not None
        else None
    )

    ready_f, window_f, sample_f = (
        fx.ready.clone(),
        fx.window.clone(),
        fx.sample_ids.clone(),
    )
    q_slot_f = None if fx.q_slot is None else fx.q_slot.clone()
    parents_f = None if fx.parents is None else fx.parents.clone()
    force_f, inv_f = force_ref.clone(), inv_ref.clone()
    synth_f = None if synth_ref is None else synth_ref.clone()

    ready_r, window_r, sample_r = (
        fx.ready.clone(),
        fx.window.clone(),
        fx.sample_ids.clone(),
    )
    q_slot_r = None if fx.q_slot is None else fx.q_slot.clone()
    parents_r = None if fx.parents is None else fx.parents.clone()

    ref_invalid = _reference_chain_handoff(
        fx.slots,
        ids_list,
        ready_r,
        window_r,
        sample_r,
        fx.stopped,
        vocab_size=vocab_size,
        point_proposals=point_proposals,
        draft_probs=fx.draft_probs,
        vocab_start=fx.vocab_start,
        q_q=fx.q_q,
        q_ids=fx.q_ids,
        q_slot=q_slot_r,
        q_pos=fx.q_pos,
        parents=parents_r,
        context_only=context_only,
        validate_local=validate_local,
        force_single_buf=force_ref,
        invalid_drafts_buf=inv_ref,
        num_extends=num_extends,
        clear_dirty=clear_dirty,
        isolate_inline=isolate_inline,
        synthetic_lengths=synth_ref,
    )

    ids_dev = (
        torch.tensor(ids_list, dtype=torch.int32, device=_DEVICE)
        if ids_list is not None
        else None
    )
    isolation = (
        DecodeHandoffIsolation(inv_f, force_f, synth_f) if isolate_inline else None
    )
    fused_invalid = prepare_decode_handoff_chain(
        fx.slots,
        ids_dev,
        ready_f,
        window_f,
        sample_f,
        fx.stopped,
        vocab_size=vocab_size,
        point_proposals=point_proposals,
        draft_probs=fx.draft_probs,
        draft_probs_vocab_start=fx.vocab_start,
        future_draft_q_q=fx.q_q,
        future_draft_q_ids=fx.q_ids,
        future_draft_q_slot=q_slot_f,
        future_draft_q_pos=fx.q_pos,
        future_parent_map=parents_f,
        context_only_prefill=context_only,
        validate_local_drafts=validate_local,
        force_single_buf=force_f,
        invalid_drafts_buf=inv_f,
        num_extends=num_extends,
        clear_dirty=clear_dirty,
        isolation=isolation,
    )

    assert torch.equal(fused_invalid, ref_invalid)
    assert torch.equal(ready_f, ready_r)
    assert torch.equal(window_f, window_r)
    assert torch.equal(sample_f, sample_r)
    assert torch.equal(force_f, force_ref)
    assert torch.equal(inv_f, inv_ref)
    if parents_f is not None:
        assert torch.equal(parents_f, parents_r)
    if q_slot_f is not None:
        assert torch.equal(q_slot_f, q_slot_r)
    if synth_f is not None:
        assert torch.equal(synth_f, synth_ref)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_clear_remote_candidates_and_sampling_scalars_parity(device: str):
    """Verify mask clearing, remote candidate writes, and scalar slot binds."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    # 1. clear_verify_masks
    a = torch.ones(311, dtype=torch.bool, device=device)
    b = torch.ones(311, dtype=torch.bool, device=device)
    clear_verify_masks(a, b)
    assert not a.any() and not b.any()

    # 2. write_remote_spec_candidates with write_samples=True and False
    window = torch.full((16, 6), -9, dtype=torch.int32, device=device)
    ready = torch.zeros(16, dtype=torch.bool, device=device)
    samples = torch.full((16, 5), -1, dtype=torch.int32, device=device)
    ids = torch.tensor([11, 22, 33, 44, 55, 66], dtype=torch.int32, device=device)
    write_remote_spec_candidates(7, ids, window, ready, samples, write_samples=True)
    assert window[7].tolist() == [11, 22, 33, 44, 55, 66]
    assert samples[7].tolist() == [22, 33, 44, 55, 66]
    assert ready.tolist() == [i == 7 for i in range(16)]
    assert (window[6] == -9).all() and (samples[6] == -1).all()

    write_remote_spec_candidates(3, ids, window, ready, None, write_samples=False)
    assert window[3].tolist() == [11, 22, 33, 44, 55, 66]
    assert (samples[3] == -1).all()
    assert ready[3].item() is True

    # 3. bind_sampling_scalar_slots
    temps = torch.ones(32, dtype=torch.float32, device=device)
    top_ks = torch.full((32,), -1, dtype=torch.int32, device=device)
    top_ps = torch.ones(32, dtype=torch.float32, device=device)
    seeds = torch.zeros(32, dtype=torch.int64, device=device)
    bind_sampling_scalar_slots(
        [3, 19, 1],
        [0.0, 0.75, 1.25],
        [1, 50, -1],
        [1.0, 0.9, 0.95],
        [42, 1 << 50, -1234567890123],
        temps,
        top_ks,
        top_ps,
        seeds,
    )
    assert temps[[3, 19, 1]].tolist() == pytest.approx([0.0, 0.75, 1.25])
    assert top_ks[[3, 19, 1]].tolist() == [1, 50, -1]
    assert top_ps[[3, 19, 1]].tolist() == pytest.approx([1.0, 0.9, 0.95])
    assert seeds[[3, 19, 1]].tolist() == [42, 1 << 50, -1234567890123]
    assert temps[0].item() == 1.0 and seeds[0].item() == 0


def test_handoff_input_validation_raises():
    """Verify clear_verify_masks, remote candidate, and scalar validation."""
    with pytest.raises(ValueError, match="equal-shape"):
        clear_verify_masks(
            torch.zeros(4, dtype=torch.bool), torch.zeros(5, dtype=torch.bool)
        )
    with pytest.raises(ValueError, match="contiguous"):
        write_remote_spec_candidates(
            0,
            torch.zeros(4, dtype=torch.int32)[::2],
            torch.zeros((2, 2), dtype=torch.int32),
            torch.zeros(2, dtype=torch.bool),
            None,
            write_samples=False,
        )
    with pytest.raises(ValueError, match="equal lengths"):
        bind_sampling_scalar_slots(
            [0, 1],
            [1.0],
            [-1, -1],
            [1.0, 1.0],
            [0, 1],
            torch.ones(4, dtype=torch.float32),
            torch.zeros(4, dtype=torch.int32),
            torch.ones(4, dtype=torch.float32),
            torch.zeros(4, dtype=torch.int64),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("proposal_kind", ["dense", "dense_shard", "point", "sparse_q"])
@pytest.mark.parametrize("context_only", [False, True])
@pytest.mark.parametrize("validate_local", [False, True])
@pytest.mark.parametrize("isolate_inline", [False, True])
@pytest.mark.parametrize("clear_dirty", [False, True])
@pytest.mark.parametrize("width", [1, 2, 6])
def test_prepare_decode_handoff_chain_bit_exact(
    proposal_kind: str,
    context_only: bool,
    validate_local: bool,
    isolate_inline: bool,
    clear_dirty: bool,
    width: int,
):
    """Verify chain handoff matches PyTorch across proposal and local modes."""
    seed = (
        hash(
            (
                proposal_kind,
                context_only,
                validate_local,
                isolate_inline,
                clear_dirty,
                width,
            )
        )
        & 0xFFFF
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pool_size, vocab_size, max_bs, num_extends, count = 64, 64, 40, 3, 33
    fx = _build_chain_fixture(
        gen, proposal_kind, context_only, width, pool_size, vocab_size, count
    )

    id_cases: list[list[int] | None] = [
        [
            (
                -1
                if (i % 3 != 0)
                else (int(fx.window[fx.slots[i], 0].item()) if i % 6 == 0 else i + 3)
            )
            for i in range(count)
        ],
        [
            (
                int(fx.window[fx.slots[i], 0].item())
                if i % 2 == 0
                else (i + 7) % vocab_size
            )
            for i in range(count)
        ],
    ]
    if context_only or validate_local:
        id_cases.append(None)

    for ids_list in id_cases:
        if (
            ids_list is not None
            and not context_only
            and not validate_local
            and all(x == -1 for x in ids_list)
        ):
            continue
        _check_chain_id_case(
            fx,
            gen,
            ids_list,
            vocab_size=vocab_size,
            max_bs=max_bs,
            num_extends=num_extends,
            point_proposals=proposal_kind == "point",
            context_only=context_only,
            validate_local=validate_local,
            isolate_inline=isolate_inline,
            clear_dirty=clear_dirty,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [1, 4, 6])
@pytest.mark.parametrize("has_parents", [False, True])
@pytest.mark.parametrize("clear_dirty", [False, True])
@pytest.mark.parametrize("with_synth", [False, True])
def test_prepare_decode_handoff_nonchain_bit_exact(
    width: int, has_parents: bool, clear_dirty: bool, with_synth: bool
):
    """Verify non-chain decode handoff matches PyTorch reference bit for bit."""
    pool_size, max_bs, num_extends, count = 32, 24, 2, 17
    slots = torch.arange(1, 1 + count, dtype=torch.int64, device=_DEVICE)
    ids = torch.tensor(
        [-1 if i % 3 == 0 else (10 + i) for i in range(count)],
        dtype=torch.int32,
        device=_DEVICE,
    )
    ready = (torch.arange(pool_size, device=_DEVICE) % 2) == 0
    window = torch.arange(pool_size * width, dtype=torch.int32, device=_DEVICE).reshape(
        pool_size, width
    )
    parents = (
        torch.full((pool_size, width), 99, dtype=torch.int32, device=_DEVICE)
        if has_parents
        else None
    )
    q_slot = torch.full((pool_size, width), 7, dtype=torch.int32, device=_DEVICE)
    force = torch.ones(max_bs, dtype=torch.bool, device=_DEVICE)
    inv = torch.ones(max_bs, dtype=torch.bool, device=_DEVICE)
    synth = (
        torch.full((max_bs,), 5, dtype=torch.int32, device=_DEVICE)
        if with_synth
        else None
    )

    ready_r, window_r = ready.clone(), window.clone()
    parents_r = None if parents is None else parents.clone()
    q_slot_r = q_slot.clone()
    force_r, inv_r = force.clone(), inv.clone()
    synth_r = None if synth is None else synth.clone()

    if clear_dirty:
        force_r.zero_()
        inv_r.zero_()
    fs = (ids != -1) & ~ready_r.index_select(0, slots)
    force_r[num_extends : num_extends + count].copy_(fs)
    eff = torch.where(ids != -1, ids, window_r[slots, 0])
    if width > 1:
        window_r[slots, 1:] = torch.where(
            fs[:, None], eff[:, None], window_r[slots, 1:]
        )
    if parents_r is not None:
        chain_p = torch.arange(-1, width - 1, dtype=torch.int32, device=_DEVICE)
        parents_r[slots] = torch.where(fs[:, None], chain_p, parents_r[slots])
    q_slot_r[slots] = torch.where(fs[:, None], -1, q_slot_r[slots])
    window_r[slots, 0] = eff
    ready_r.index_fill_(0, slots, False)
    if synth_r is not None:
        synth_r[num_extends : num_extends + count].masked_fill_(fs, 1)

    prepare_decode_handoff_nonchain(
        slots,
        ids,
        ready,
        window,
        future_parent_map=parents,
        future_draft_q_slot=q_slot,
        force_single_buf=force,
        invalid_drafts_buf=inv,
        num_extends=num_extends,
        clear_dirty=clear_dirty,
        synthetic_lengths=synth,
    )

    assert torch.equal(ready, ready_r)
    assert torch.equal(window, window_r)
    assert torch.equal(q_slot, q_slot_r)
    assert torch.equal(force, force_r)
    assert torch.equal(inv, inv_r)
    if parents is not None:
        assert torch.equal(parents, parents_r)
    if synth is not None:
        assert torch.equal(synth, synth_r)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_no_triton_recompile_across_runtime_shapes():
    """Verify handoff and slot-binding kernels reuse binaries across shapes."""
    pool_size, vocab_size, max_bs = 160, 64, 140
    ready = torch.ones(pool_size, dtype=torch.bool, device=_DEVICE)
    stopped = torch.zeros(pool_size, dtype=torch.bool, device=_DEVICE)
    probs = torch.full(
        (pool_size, 8, vocab_size), 0.25, dtype=torch.float32, device=_DEVICE
    )
    force = torch.zeros(max_bs, dtype=torch.bool, device=_DEVICE)
    inv = torch.zeros(max_bs, dtype=torch.bool, device=_DEVICE)
    synth = torch.full((max_bs,), 3, dtype=torch.int32, device=_DEVICE)
    temps = torch.ones(pool_size, dtype=torch.float32, device=_DEVICE)
    top_ks = torch.full((pool_size,), -1, dtype=torch.int32, device=_DEVICE)
    top_ps = torch.ones(pool_size, dtype=torch.float32, device=_DEVICE)
    seeds = torch.zeros(pool_size, dtype=torch.int64, device=_DEVICE)

    w0 = torch.zeros((pool_size, 6), dtype=torch.int32, device=_DEVICE)
    s0 = torch.zeros((pool_size, 5), dtype=torch.int32, device=_DEVICE)
    iso = DecodeHandoffIsolation(inv, force, synth)
    prepare_decode_handoff_chain(
        torch.tensor([1], dtype=torch.int64, device=_DEVICE),
        torch.tensor([0], dtype=torch.int32, device=_DEVICE),
        ready,
        w0,
        s0,
        stopped,
        vocab_size=vocab_size,
        point_proposals=False,
        draft_probs=probs[:, :6],
        draft_probs_vocab_start=0,
        future_draft_q_q=None,
        future_draft_q_ids=None,
        future_draft_q_slot=None,
        future_draft_q_pos=None,
        future_parent_map=None,
        context_only_prefill=False,
        validate_local_drafts=False,
        force_single_buf=force,
        invalid_drafts_buf=inv,
        num_extends=0,
        clear_dirty=False,
        isolation=iso,
    )
    prepare_decode_handoff_nonchain(
        torch.tensor([1], dtype=torch.int64, device=_DEVICE),
        torch.tensor([0], dtype=torch.int32, device=_DEVICE),
        ready,
        w0,
        future_parent_map=None,
        future_draft_q_slot=None,
        force_single_buf=force,
        invalid_drafts_buf=inv,
        num_extends=0,
        clear_dirty=False,
        synthetic_lengths=synth,
    )
    clear_verify_masks(force, inv)
    write_remote_spec_candidates(
        1,
        torch.zeros(6, dtype=torch.int32, device=_DEVICE),
        w0,
        ready,
        s0,
        write_samples=True,
    )
    bind_sampling_scalar_slots(
        [1], [1.0], [-1], [1.0], [0], temps, top_ks, top_ps, seeds
    )

    with assert_no_triton_compile(
        _decode_handoff_chain_kernel,
        _decode_handoff_nonchain_kernel,
        _clear_verify_masks_kernel,
        _write_remote_spec_candidates_kernel,
        _bind_sampling_scalar_slots_kernel,
    ):
        for bs, n_ext, width, dirty in (
            (1, 0, 6, False),
            (2, 1, 6, True),
            (16, 0, 2, False),
            (37, 2, 8, True),
            (130, 0, 4, True),
        ):
            count = bs - n_ext
            # Slice at odd row offset to cross pointer alignment classes.
            w_backing = torch.zeros(
                (pool_size + 1, width + 1), dtype=torch.int32, device=_DEVICE
            )
            w = w_backing[1:, :width]
            s = torch.zeros((pool_size, width - 1), dtype=torch.int32, device=_DEVICE)
            slots = torch.arange(1, 1 + count, dtype=torch.int64, device=_DEVICE)
            ids = torch.full((count,), -1, dtype=torch.int32, device=_DEVICE)
            ids[0] = 3
            prepare_decode_handoff_chain(
                slots,
                ids,
                ready,
                w,
                s,
                stopped,
                vocab_size=vocab_size,
                point_proposals=False,
                draft_probs=probs[:, :width],
                draft_probs_vocab_start=0,
                future_draft_q_q=None,
                future_draft_q_ids=None,
                future_draft_q_slot=None,
                future_draft_q_pos=None,
                future_parent_map=None,
                context_only_prefill=False,
                validate_local_drafts=False,
                force_single_buf=force,
                invalid_drafts_buf=inv,
                num_extends=n_ext,
                clear_dirty=dirty,
                isolation=iso,
            )
            prepare_decode_handoff_nonchain(
                slots,
                ids,
                ready,
                w,
                future_parent_map=None,
                future_draft_q_slot=None,
                force_single_buf=force,
                invalid_drafts_buf=inv,
                num_extends=n_ext,
                clear_dirty=dirty,
                synthetic_lengths=synth,
            )
            clear_verify_masks(force[:bs], inv[:bs])
            write_remote_spec_candidates(
                bs % pool_size,
                torch.arange(width, dtype=torch.int32, device=_DEVICE),
                w,
                ready,
                s,
                write_samples=(width > 1),
            )
            k = min(bs, 32)
            bind_sampling_scalar_slots(
                list(range(k)),
                [0.8] * k,
                [10] * k,
                [0.9] * k,
                list(range(k)),
                temps,
                top_ks,
                top_ps,
                seeds,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dense_handoff_int64_offset_above_2gb_elements():
    """Verify int64 addressing when draft_probs offsets exceed 2^31 elements."""
    free_bytes, _ = torch.cuda.mem_get_info()
    # 3000 slots * 6 * 131072 = 2,359,296,000 elements (> 2^31) ~= 9.44 GB fp32.
    num_slots, width, vocab = 3000, 6, 131072
    need_bytes = num_slots * width * vocab * 4
    if free_bytes < need_bytes + (2 << 30):
        pytest.skip("insufficient free GPU memory for >2^31 draft_probs test")
    probs = torch.empty((num_slots, width, vocab), dtype=torch.float32, device=_DEVICE)
    high_slot = num_slots - 1
    assert high_slot * probs.stride(0) > (1 << 31)
    probs[high_slot, :-1, 42] = 0.5
    ready = torch.zeros(num_slots, dtype=torch.bool, device=_DEVICE)
    ready[high_slot] = True
    stopped = torch.zeros(num_slots, dtype=torch.bool, device=_DEVICE)
    window = torch.full((num_slots, width), 42, dtype=torch.int32, device=_DEVICE)
    sample_ids = torch.full(
        (num_slots, width - 1), 42, dtype=torch.int32, device=_DEVICE
    )
    force = torch.zeros(4, dtype=torch.bool, device=_DEVICE)
    inv = torch.zeros(4, dtype=torch.bool, device=_DEVICE)
    slots = torch.tensor([high_slot], dtype=torch.int64, device=_DEVICE)
    ids = torch.tensor([42], dtype=torch.int32, device=_DEVICE)
    out = prepare_decode_handoff_chain(
        slots,
        ids,
        ready,
        window,
        sample_ids,
        stopped,
        vocab_size=vocab,
        point_proposals=False,
        draft_probs=probs,
        draft_probs_vocab_start=0,
        future_draft_q_q=None,
        future_draft_q_ids=None,
        future_draft_q_slot=None,
        future_draft_q_pos=None,
        future_parent_map=None,
        context_only_prefill=False,
        validate_local_drafts=False,
        force_single_buf=force,
        invalid_drafts_buf=inv,
        num_extends=0,
        clear_dirty=False,
        isolation=DecodeHandoffIsolation(inv, force, None),
    )
    assert out.tolist() == [False]
    assert not force[0].item()

    probs[high_slot, 2, 42] = 0.0
    ready[high_slot] = True
    sample_ids[high_slot].fill_(42)
    out2 = prepare_decode_handoff_chain(
        slots,
        ids,
        ready,
        window,
        sample_ids,
        stopped,
        vocab_size=vocab,
        point_proposals=False,
        draft_probs=probs,
        draft_probs_vocab_start=0,
        future_draft_q_q=None,
        future_draft_q_ids=None,
        future_draft_q_slot=None,
        future_draft_q_pos=None,
        future_parent_map=None,
        context_only_prefill=False,
        validate_local_drafts=False,
        force_single_buf=force,
        invalid_drafts_buf=inv,
        num_extends=0,
        clear_dirty=False,
        isolation=DecodeHandoffIsolation(inv, force, None),
    )
    assert out2.tolist() == [True]
    assert force[0].item()
    del probs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_write_remote_spec_candidates_int64_offset_above_int32():
    """Verify remote candidate writes use int64 offsets past 2^31 elements."""
    free_bytes, _ = torch.cuda.mem_get_info()
    stride = (1 << 31) + 8
    if free_bytes < stride * 4 + (2 << 30):
        pytest.skip("insufficient free GPU memory for >2^31 remote write test")
    future = torch.empty_strided((2, 6), (stride, 1), dtype=torch.int32, device=_DEVICE)
    samples = torch.full((2, 5), -1, dtype=torch.int32, device=_DEVICE)
    ready = torch.zeros(2, dtype=torch.bool, device=_DEVICE)
    ids = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.int32, device=_DEVICE)
    write_remote_spec_candidates(1, ids, future, ready, samples, write_samples=True)
    assert future[1].tolist() == [10, 20, 30, 40, 50, 60]
    assert samples[1].tolist() == [20, 30, 40, 50, 60]
    assert ready.tolist() == [False, True]
    del future
