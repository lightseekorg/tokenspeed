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

"""Tests for fused sampled DSpark Markov kernels."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    dspark_markov_sample_workspace,
    dspark_markov_softmax,
    dspark_markov_softmax_inplace,
    dspark_probs_sample_direct,
    dspark_probs_scatter_and_sample,
    dspark_probs_scatter_filtered,
)
from tokenspeed_kernel.ops.sampling.packed_verify import (
    DRAFT_POS_HASH_MUL,
    RNG_TAG_DRAFT,
)
from tokenspeed_kernel.ops.sampling.triton import dspark_markov as dspark_markov_mod
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.deepgemm import has_cublaslt_gemm_nt
from utils import assert_no_triton_compile, recorded_triton_launches

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def _philox4x32_10_uniform(seed: int, position: int, tag: int) -> float:
    mask32 = 0xFFFFFFFF
    bits = seed & 0xFFFFFFFFFFFFFFFF
    pos = position & 0xFFFFFFFFFFFFFFFF
    k0, k1 = bits & mask32, (bits >> 32) & mask32
    x0, x1, x2, x3 = pos & mask32, (pos >> 32) & mask32, tag & mask32, 0
    for _ in range(10):
        p0 = x0 * 0xD2511F53
        p1 = x2 * 0xCD9E8D57
        x0 = ((p1 >> 32) ^ x1 ^ k0) & mask32
        x1 = p1 & mask32
        x2 = ((p0 >> 32) ^ x3 ^ k1) & mask32
        x3 = p0 & mask32
        k0 = (k0 + 0x9E3779B9) & mask32
        k1 = (k1 + 0xBB67AE85) & mask32
    return (x0 >> 8) / float(1 << 24)


def _reference_draw(row_probs: torch.Tensor, coin: float) -> int:
    values = row_probs.float()
    mass = float(values.sum().item())
    if mass > 0.0:
        threshold = coin * mass
        cdf = values.cumsum(0)
        hits = torch.nonzero((values > 0.0) & (cdf > threshold), as_tuple=False)
        if hits.numel() > 0:
            return int(hits[0].item())
    return int(torch.argmax(values).item())


def _setup(
    rows: int,
    block: int,
    vocab: int,
    local_vocab: int,
    rank: int,
    pool_rows: int = 16,
    *,
    dtype: torch.dtype = torch.bfloat16,
    base_dtype: torch.dtype = torch.float32,
    seed: int = 17,
    record_uncut: bool = False,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    base_logits = torch.randn(
        (rows, block, local_vocab), dtype=base_dtype, device="cuda", generator=gen
    )
    # Power-of-two fractions keep every BF16->FP32 dot product summation-order exact.
    embedding = (
        torch.randint(-3, 4, (vocab, rank), device="cuda", generator=gen).float() / 8.0
    ).to(dtype)
    projection = (
        torch.randint(-3, 4, (local_vocab, rank), device="cuda", generator=gen).float()
        / 8.0
    ).to(dtype)
    temperature_pool = torch.ones((pool_rows,), device="cuda", dtype=torch.float32)
    top_k_pool = torch.full((pool_rows,), 1 << 30, device="cuda", dtype=torch.int32)
    top_p_pool = torch.ones((pool_rows,), device="cuda", dtype=torch.float32)
    seed_pool = torch.arange(pool_rows, device="cuda", dtype=torch.int64) * 97 - 11
    ws = dspark_markov_sample_workspace(
        max_rows=max(rows, 1),
        vocab_size=vocab,
        rank=rank,
        embed_dtype=dtype,
        device="cuda",
        record_uncut_rows=record_uncut,
    )
    return (
        base_logits,
        embedding,
        projection,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        ws,
    )


@pytest.mark.parametrize(
    ("rows", "block", "vocab", "local_vocab", "rank", "offset"),
    [
        (1, 2, 32, 48, 24, 0),
        (5, 3, 1025, 1088, 32, 0),
        (19, 4, 4100, 4128, 512, 0),
        (5, 3, 8208, 8256, 64, 0),
        (5, 3, 8208, 8256, 64, 1),
    ],
)
@pytest.mark.parametrize("record_uncut", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_dspark_markov_softmax_and_scatter_match_reference(
    rows: int,
    block: int,
    vocab: int,
    local_vocab: int,
    rank: int,
    offset: int,
    record_uncut: bool,
    inplace: bool,
):
    """Verify Markov softmax and scatter match FP32 reference across modes."""
    pool_rows = 24
    (
        base_logits,
        embedding,
        projection,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        ws,
    ) = _setup(
        rows,
        block,
        vocab,
        local_vocab,
        rank,
        pool_rows=pool_rows,
        record_uncut=record_uncut,
    )
    assert ws.block_size_v == 2048
    assert (ws.any_filtered is not None) == record_uncut
    # Exercise an aligned partial tile and the same width on a misaligned view.
    if offset:
        backing = torch.full((rows, vocab + 2), -4.0, device="cuda")
        ws = replace(ws, probs=backing[:, offset : offset + vocab])
    slots = torch.tensor([(i * 3 + 1) % pool_rows for i in range(rows)], device="cuda")
    write_slots = torch.tensor(
        [(pool_rows - 1 - i) % pool_rows for i in range(rows)], device="cuda"
    )
    for idx, slot in enumerate(slots.tolist()):
        if idx % 3 == 0:
            # Canonical lowest-index greedy tie-breaking at top_k == 1.
            top_k_pool[slot] = 1
            base_logits[idx, 0, :vocab] = 0.0
            if rows == 1:
                embedding.zero_()
        else:
            temperature_pool[slot] = 0.65 + 0.4 * (idx % 3)

    start_pos = torch.arange(rows, device="cuda", dtype=torch.int64) * 19 + 41
    # Guarded token storage (extra rows & anchor col 0) and out-of-range anchor.
    tokens = torch.full((rows + 2, block + 1), -99, device="cuda", dtype=torch.int32)
    tokens[1 : 1 + rows, 0] = torch.tensor(
        [
            -5 if i == 0 else (vocab + 7 if i == rows - 1 else (i * 11) % vocab)
            for i in range(rows)
        ],
        device="cuda",
        dtype=torch.int32,
    )
    anchor_ids = tokens[1 : 1 + rows, 0]
    tokens_before = tokens.clone()
    base_before = base_logits.clone()
    storage = torch.full(
        (pool_rows, block, vocab + 2 * offset), -3.0, device="cuda", dtype=torch.float32
    )
    draft_probs = storage[:, :, offset : offset + vocab]
    draft_before = draft_probs.clone()
    softmax_op = dspark_markov_softmax_inplace if inplace else dspark_markov_softmax

    prev = anchor_ids.clone()
    expected_tokens = []
    expected_probs = []
    for step in range(block):
        clamped = prev.clamp(0, vocab - 1).long()
        emb = embedding[clamped]
        bias_fp32 = emb.float() @ projection[:vocab].float().T
        logits = base_before[:, step, :vocab].float() + bias_fp32
        row_probs = []
        row_toks = []
        for r in range(rows):
            slot = int(slots[r].item())
            pos = int(start_pos[r].item()) + 1 + (step + 1) * DRAFT_POS_HASH_MUL
            if top_k_pool[slot].item() == 1:
                best = int(torch.argmax(logits[r]).item())
                p = torch.zeros((vocab,), device="cuda", dtype=torch.float32)
                p[best] = 1.0
                tok = best
            else:
                temp = float(temperature_pool[slot].item())
                p = torch.softmax(logits[r] / temp, dim=-1, dtype=torch.float32)
                coin = _philox4x32_10_uniform(
                    int(seed_pool[slot].item()), pos, RNG_TAG_DRAFT
                )
                tok = _reference_draw(p, coin)
            row_probs.append(p)
            row_toks.append(tok)
        expected_probs.append(torch.stack(row_probs, dim=0))
        prev = torch.tensor(row_toks, device="cuda", dtype=torch.int32)
        expected_tokens.append(prev)

        actual_p = softmax_op(
            base_logits,
            step,
            anchor_ids,
            embedding,
            projection,
            slots,
            temperature_pool,
            top_k_pool,
            top_p_pool,
            seed_pool,
            ws,
            vocab,
            prepare_step_inputs=(step == 0),
            write_slots=write_slots if record_uncut else None,
            draft_probs=draft_probs if record_uncut else None,
            track_any_filtered=True,
        )
        # All rows are greedy or temperature-only. They must be complete
        # before scatter, and sampling must never read the old scratch.
        if record_uncut:
            actual_p.fill_(float("nan"))
        recorded = draft_probs[write_slots, step] if record_uncut else actual_p
        torch.testing.assert_close(recorded, expected_probs[-1], atol=2e-6, rtol=2e-6)
        dspark_probs_scatter_and_sample(
            actual_p,
            write_slots,
            draft_probs,
            step,
            ws.seeds[:rows],
            start_pos,
            1 + (step + 1) * DRAFT_POS_HASH_MUL,
            RNG_TAG_DRAFT,
            embedding,
            tokens[1 : 1 + rows, 1:],
            ws,
            vocab,
            gather_next_embed=(step + 1 < block),
        )

    if not inplace:
        assert torch.equal(base_logits, base_before)

    if offset:
        assert (backing[:, [0, -1]] == -4.0).all()
        assert (storage[:, :, [0, -1]] == -3.0).all()
    assert torch.equal(tokens[:, 0], tokens_before[:, 0])
    assert torch.equal(tokens[0], tokens_before[0])
    assert torch.equal(tokens[-1], tokens_before[-1])
    expected_block = torch.stack(expected_tokens, dim=1)
    assert torch.equal(tokens[1 : 1 + rows, 1:], expected_block)
    touched = set(write_slots.tolist())
    for slot in range(pool_rows):
        if slot not in touched:
            assert torch.equal(draft_probs[slot], draft_before[slot])
    for step in range(block):
        torch.testing.assert_close(
            draft_probs[write_slots, step],
            expected_probs[step],
            atol=2e-6,
            rtol=2e-6,
        )


@pytest.mark.parametrize(
    ("record_uncut", "inplace"),
    [(False, False), (True, True)],
)
def test_dspark_markov_no_triton_recompilation_and_empty_rows(
    record_uncut: bool,
    inplace: bool,
):
    """Verify varying row counts and strides compile no new Triton kernels."""
    base_logits, emb, proj, t_pool, k_pool, p_pool, s_pool, ws = _setup(
        18, 5, 2048, 2112, 64, pool_rows=16, record_uncut=record_uncut
    )
    slots = torch.arange(18, device="cuda") % 16
    write_slots = (slots + 3) % 16
    start_pos = torch.arange(18, device="cuda", dtype=torch.int64) * 5 + 10
    draft_probs = torch.zeros((16, 5, 2048), device="cuda", dtype=torch.float32)
    out = torch.empty((18, 5), device="cuda", dtype=torch.int32)
    anchors = torch.arange(18, device="cuda", dtype=torch.int32) % 2048
    direct_kw = (
        {"write_slots": write_slots, "draft_probs": draft_probs} if record_uncut else {}
    )
    softmax_op = dspark_markov_softmax_inplace if inplace else dspark_markov_softmax

    empty_out = softmax_op(
        base_logits[:0],
        0,
        anchors[:0],
        emb,
        proj,
        slots[:0],
        t_pool,
        k_pool,
        p_pool,
        s_pool,
        ws,
        2048,
        prepare_step_inputs=True,
        track_any_filtered=True,
        **(
            {"write_slots": write_slots[:0], "draft_probs": draft_probs}
            if record_uncut
            else {}
        ),
    )
    assert empty_out.shape == (0, 2048)

    # Warm up both gather_next_embed={True, False} and registered init variants.
    warm_base = base_logits.clone()
    dspark_markov_mod._dspark_markov_init_kernel.device_caches.clear()
    with kernel_warmup(enabled=True), recorded_triton_launches() as launched:
        for step in range(5):
            probs = softmax_op(
                warm_base,
                step,
                anchors,
                emb,
                proj,
                slots,
                t_pool,
                k_pool,
                p_pool,
                s_pool,
                ws,
                2048,
                prepare_step_inputs=(step == 0),
                track_any_filtered=True,
                **direct_kw,
            )
            dspark_probs_scatter_and_sample(
                probs,
                write_slots,
                draft_probs,
                step,
                ws.seeds[:18],
                start_pos,
                step + 1,
                RNG_TAG_DRAFT,
                emb,
                out,
                ws,
                2048,
                gather_next_embed=(step + 1 < 5),
            )
    if (
        record_uncut
        and inplace
        and current_platform().is_nvidia
        and has_cublaslt_gemm_nt()
    ):
        assert "_dspark_markov_stage1_readonly_kernel" in launched

    kernels = (
        dspark_markov_mod._dspark_markov_init_kernel,
        dspark_markov_mod._dspark_markov_stage1_kernel,
        dspark_markov_mod._dspark_markov_stage1_vector_kernel,
        dspark_markov_mod._dspark_markov_stage1_readonly_kernel,
        dspark_markov_mod._dspark_markov_stage1_triton_dot_kernel,
        dspark_markov_mod._dspark_markov_stage2_norm_kernel,
        dspark_markov_mod._dspark_scatter_and_mass_kernel,
        dspark_markov_mod._dspark_scatter_filtered_kernel,
        dspark_markov_mod._dspark_select_and_embed_kernel,
    )
    with assert_no_triton_compile(*kernels):
        for rows in (1, 3, 7, 16, 17):
            strided_base = torch.cat(
                [base_logits[:rows], torch.zeros_like(base_logits[:rows])], dim=-1
            )[:, :, :2112]
            strided_out = torch.empty((rows, 10), device="cuda", dtype=torch.int32)[
                :, :5
            ]
            row_direct_kw = (
                {"write_slots": write_slots[:rows], "draft_probs": draft_probs}
                if record_uncut
                else {}
            )
            for step in range(5):
                probs = softmax_op(
                    strided_base,
                    step,
                    anchors[:rows],
                    emb,
                    proj,
                    slots[:rows],
                    t_pool,
                    k_pool,
                    p_pool,
                    s_pool,
                    ws,
                    2048,
                    prepare_step_inputs=(step == 0),
                    track_any_filtered=True,
                    **row_direct_kw,
                )
                dspark_probs_scatter_and_sample(
                    probs,
                    write_slots[:rows],
                    draft_probs,
                    step,
                    ws.seeds[:rows],
                    start_pos[:rows],
                    step + 1,
                    RNG_TAG_DRAFT,
                    emb,
                    strided_out,
                    ws,
                    2048,
                    gather_next_embed=(step + 1 < 5),
                )

        # Verify track_any_filtered=False triggers zero recompilations for both
        # record_uncut modes, leaves ws.any_filtered untouched, and matches the
        # tracked run on an all-uncut batch.
        untracked_base = base_logits[:4].clone()
        tracked_base = base_logits[:4].clone()
        untracked_probs = torch.zeros_like(draft_probs)
        tracked_probs = torch.zeros_like(draft_probs)
        untracked_direct_kw = (
            {"write_slots": write_slots[:4], "draft_probs": untracked_probs}
            if record_uncut
            else {}
        )
        tracked_direct_kw = (
            {"write_slots": write_slots[:4], "draft_probs": tracked_probs}
            if record_uncut
            else {}
        )
        if ws.any_filtered is not None:
            ws.any_filtered.fill_(True)
        got_untracked = softmax_op(
            untracked_base,
            0,
            anchors[:4],
            emb,
            proj,
            slots[:4],
            t_pool,
            k_pool,
            p_pool,
            s_pool,
            ws,
            2048,
            prepare_step_inputs=True,
            track_any_filtered=False,
            **untracked_direct_kw,
        )
        if ws.any_filtered is not None:
            assert bool(ws.any_filtered.item()) is True
        if record_uncut:
            softmax_op(
                tracked_base,
                0,
                anchors[:4],
                emb,
                proj,
                slots[:4],
                t_pool,
                k_pool,
                p_pool,
                s_pool,
                ws,
                2048,
                prepare_step_inputs=True,
                track_any_filtered=True,
                **tracked_direct_kw,
            )
            torch.testing.assert_close(
                untracked_probs[write_slots[:4], 0],
                tracked_probs[write_slots[:4], 0],
                rtol=0,
                atol=0,
            )
        else:
            assert got_untracked.shape == (4, 2048)


def test_dspark_markov_inplace_skips_overlapping_expanded_steps():
    """Expanded step views must route through workspace without aliasing."""
    rows, block, vocab, rank = 4, 3, 2048, 64
    _, emb, proj, t_pool, k_pool, p_pool, s_pool, ws = _setup(
        rows, block, vocab, vocab, rank, pool_rows=8, seed=29, record_uncut=True
    )
    gen = torch.Generator(device="cuda").manual_seed(31)
    single_step = torch.randn((rows, 1, vocab), device="cuda", generator=gen)
    before = single_step.clone()
    expanded = single_step.expand(rows, block, vocab)
    assert expanded.stride(1) == 0
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)
    write_slots = slots.clone()
    start_pos = torch.arange(rows, device="cuda", dtype=torch.int64) * 11
    anchors = torch.tensor([3, 7, 11, 15], device="cuda", dtype=torch.int32)
    draft_probs = torch.zeros((8, block, vocab), device="cuda", dtype=torch.float32)
    ref_probs = torch.zeros_like(draft_probs)
    out = torch.empty((rows, block), device="cuda", dtype=torch.int32)
    ref_out = torch.empty_like(out)

    for step in range(block):
        p_in = dspark_markov_softmax_inplace(
            expanded,
            step,
            anchors,
            emb,
            proj,
            slots,
            t_pool,
            k_pool,
            p_pool,
            s_pool,
            ws,
            vocab,
            prepare_step_inputs=(step == 0),
            write_slots=write_slots,
            draft_probs=draft_probs,
            track_any_filtered=True,
        )
        dspark_probs_scatter_and_sample(
            p_in,
            write_slots,
            draft_probs,
            step,
            ws.seeds[:rows],
            start_pos,
            step + 1,
            RNG_TAG_DRAFT,
            emb,
            out,
            ws,
            vocab,
            gather_next_embed=(step + 1 < block),
        )
    assert torch.equal(single_step, before)

    for step in range(block):
        p_ref = dspark_markov_softmax(
            expanded,
            step,
            anchors,
            emb,
            proj,
            slots,
            t_pool,
            k_pool,
            p_pool,
            s_pool,
            ws,
            vocab,
            prepare_step_inputs=(step == 0),
            write_slots=write_slots,
            draft_probs=ref_probs,
            track_any_filtered=True,
        )
        dspark_probs_scatter_and_sample(
            p_ref,
            write_slots,
            ref_probs,
            step,
            ws.seeds[:rows],
            start_pos,
            step + 1,
            RNG_TAG_DRAFT,
            emb,
            ref_out,
            ws,
            vocab,
            gather_next_embed=(step + 1 < block),
        )
    torch.testing.assert_close(draft_probs, ref_probs, atol=0, rtol=0)
    assert torch.equal(out, ref_out)


@pytest.mark.parametrize(
    "vocab,rows,record_uncut,valid",
    [
        (4095, 1, False, True),  # A smaller standalone input fits two tiles.
        (4095, 1, True, False),  # Must match the preceding softmax.
        (4097, 1, False, False),  # A third tile would overflow the partials.
        (4096, 2, False, False),  # The workspace holds only one row.
        (0, 1, False, False),  # A nonempty batch needs a vocabulary.
    ],
)
def test_dspark_scatter_workspace_capacity(vocab, rows, record_uncut, valid):
    ws = dspark_markov_sample_workspace(
        max_rows=1,
        vocab_size=4096,
        rank=32,
        embed_dtype=torch.bfloat16,
        device="cuda",
        record_uncut_rows=record_uncut,
    )
    probs = torch.zeros((rows, vocab), device="cuda")
    probs[:, -1:] = 1.0
    table = torch.zeros((rows, 1, vocab), device="cuda")
    out = torch.full((rows, 1), -1, device="cuda", dtype=torch.int32)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    emb = torch.zeros((vocab, 32), device="cuda", dtype=torch.bfloat16)

    def scatter():
        dspark_probs_scatter_and_sample(
            probs,
            slots,
            table,
            0,
            slots,
            slots,
            1,
            RNG_TAG_DRAFT,
            emb,
            out,
            ws,
            vocab,
            gather_next_embed=False,
        )

    if not valid:
        with pytest.raises(ValueError, match="does not cover this batch"):
            scatter()
        return
    scatter()
    assert torch.equal(table[:, 0], probs)
    assert (out == vocab - 1).all()


@pytest.mark.skipif(
    not current_platform().is_nvidia,
    reason="packed probability sampling requires NVIDIA CUDA",
)
@pytest.mark.parametrize("record_uncut", [False, True])
def test_dspark_markov_scatter_beyond_2gb_and_matches_sample_probs(record_uncut):
    cute_verify = pytest.importorskip("tokenspeed_kernel.ops.sampling._cute_dsl")
    del cute_verify
    from tokenspeed_kernel.ops.sampling.packed_verify import sample_probs

    vocab = 129280
    rows, block, rank = 2, 2, 64
    step = block - 1
    # Put the last slot beyond 2^31 FP32 elements.
    # Only the two selected slots are touched.
    pool_rows = (1 << 31) // (block * vocab) + 2
    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("requires 9 GiB free for a >2^31-element slot offset")
    base_logits, emb, proj, t_pool, k_pool, p_pool, s_pool, ws = _setup(
        rows,
        block,
        vocab,
        vocab,
        rank,
        pool_rows=16,
        seed=71,
        record_uncut=record_uncut,
    )
    slots = torch.tensor([2, 9], device="cuda", dtype=torch.int64)
    write_slots = torch.tensor([1, pool_rows - 1], device="cuda", dtype=torch.int64)
    t_pool[slots] = torch.tensor([0.75, 1.2], device="cuda")
    start_pos = torch.tensor([101, 505], device="cuda", dtype=torch.int64)
    anchors = torch.tensor([13, 99], device="cuda", dtype=torch.int32)
    out = torch.empty((rows, block), device="cuda", dtype=torch.int32)

    def normalize(workspace, *, inplace: bool, **kwargs):
        softmax_op = dspark_markov_softmax_inplace if inplace else dspark_markov_softmax
        return softmax_op(
            base_logits,
            step,
            anchors,
            emb,
            proj,
            slots,
            t_pool,
            k_pool,
            p_pool,
            s_pool,
            workspace,
            vocab,
            prepare_step_inputs=True,
            track_any_filtered=True,
            **kwargs,
        )

    try:
        draft_probs = torch.empty(
            (pool_rows, block, vocab), device="cuda", dtype=torch.float32
        )
        assert (pool_rows - 1) * draft_probs.stride(0) > (1 << 31)
        draft_probs[write_slots, 0] = -1
        if record_uncut:
            # Direct recording leaves workspace.probs invalid for these rows.
            expected = normalize(replace(ws, draw_stats=None), inplace=False).clone()
            probs = normalize(
                ws,
                inplace=True,
                write_slots=write_slots,
                draft_probs=draft_probs,
            )
            probs.fill_(float("nan"))
        else:
            probs = expected = normalize(ws, inplace=False)
        position_delta = 1 + (step + 1) * DRAFT_POS_HASH_MUL
        dspark_probs_scatter_and_sample(
            probs,
            write_slots,
            draft_probs,
            step,
            ws.seeds[:rows],
            start_pos,
            position_delta,
            RNG_TAG_DRAFT,
            emb,
            out,
            ws,
            vocab,
            gather_next_embed=True,
        )
        assert (draft_probs[write_slots, 0] == -1).all()
        recorded = draft_probs[write_slots, step]
        # Direct recording can change the FP32 reduction order in stage 1.
        rtol = 2e-6 if record_uncut else 0
        torch.testing.assert_close(recorded, expected, atol=0, rtol=rtol)

        # Compare the two draws bit for bit on the same recorded probabilities.
        cute_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
        sample_probs(
            probs=recorded,
            seeds=s_pool.index_select(0, slots),
            positions=start_pos + position_delta,
            output=cute_out,
            rng_tag=RNG_TAG_DRAFT,
        )
        # A failed read could fall back to the argmax stored in the draw stats.
        assert cute_out[-1] != recorded[-1].argmax()
        assert torch.equal(out[:, step], cute_out)
    finally:
        draft_probs = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_dspark_markov_softmax_matches_matmul_across_dtypes(dtype: torch.dtype):
    """Verify BF16, FP16, and FP32 stage-1 paths match reference softmax."""
    rows, block, vocab, local_vocab, rank, pool_rows = 11, 3, 2100, 2176, 256, 16
    (
        base_logits,
        embedding,
        projection,
        t_pool,
        k_pool,
        p_pool,
        s_pool,
        ws,
    ) = _setup(
        rows,
        block,
        vocab,
        local_vocab,
        rank,
        pool_rows=pool_rows,
        dtype=dtype,
        seed=103,
    )
    t_pool.fill_(0.85)
    k_pool[3] = 1
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)
    anchors = torch.arange(rows, device="cuda", dtype=torch.int32) * 7 % vocab

    probs = dspark_markov_softmax(
        base_logits,
        1,
        anchors,
        embedding,
        projection,
        slots,
        t_pool,
        k_pool,
        p_pool,
        s_pool,
        ws,
        vocab,
        prepare_step_inputs=True,
        track_any_filtered=True,
    )
    emb = embedding[anchors.long()]
    bias = emb.float() @ projection[:vocab].float().T
    logits = base_logits[:, 1, :vocab].float() + bias
    expected = torch.softmax(logits / 0.85, dim=-1, dtype=torch.float32)
    expected[3] = 0.0
    expected[3, int(torch.argmax(logits[3]).item())] = 1.0
    torch.testing.assert_close(probs, expected, atol=2e-6, rtol=2e-6)


def _run_bf16_inplace_block(
    base_logits: torch.Tensor,
    anchors: torch.Tensor,
    emb: torch.Tensor,
    proj: torch.Tensor,
    slots: torch.Tensor,
    write_slots: torch.Tensor,
    start_pos: torch.Tensor,
    pools: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ws,
    vocab: int,
    draft_probs: torch.Tensor,
    out: torch.Tensor,
    *,
    mode: str,
) -> bool:
    """Run one BF16 in-place Markov block and return step-0 ``any_filtered``.

    Args:
        base_logits: ``[rows, block, local_vocab]`` BF16 step logits.
        anchors: ``[rows]`` anchor tokens preceding step 0.
        emb: Bigram embedding table.
        proj: Bigram projection table.
        slots: ``[rows]`` pool indices reading sampling metadata.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        start_pos: ``[rows]`` base positions for Philox sampling.
        pools: Tuple ``(t_pool, k_pool, p_pool, s_pool)``.
        ws: Direct-recording ``DsparkMarkovSampleWorkspace``.
        vocab: Active vocabulary width.
        draft_probs: ``[pool_rows, block, vocab]`` destination table.
        out: ``[rows, block]`` int32 sampled token destination.
        mode: Dispatch mode: ``"direct"``, ``"split"``, or ``"combined"``.

    Returns:
        Boolean value of ``ws.any_filtered`` observed after step 0.
    """
    t_pool, k_pool, p_pool, s_pool = pools
    rows, block, _ = base_logits.shape
    any_filtered = False
    for step in range(block):
        probs = dspark_markov_softmax_inplace(
            base_logits,
            step,
            anchors,
            emb,
            proj,
            slots,
            t_pool,
            k_pool,
            p_pool,
            s_pool,
            ws,
            vocab,
            prepare_step_inputs=(step == 0),
            write_slots=write_slots,
            draft_probs=draft_probs,
            track_any_filtered=True,
        )
        if step == 0:
            assert ws.any_filtered is not None
            any_filtered = bool(ws.any_filtered.item())
        if mode == "combined":
            dspark_probs_scatter_and_sample(
                probs,
                write_slots,
                draft_probs,
                step,
                ws.seeds[:rows],
                start_pos,
                1 + (step + 1) * DRAFT_POS_HASH_MUL,
                RNG_TAG_DRAFT,
                emb,
                out,
                ws,
                vocab,
                gather_next_embed=(step + 1 < block),
            )
        else:
            if mode == "split":
                dspark_probs_scatter_filtered(
                    probs, write_slots, draft_probs, step, ws, vocab
                )
            dspark_probs_sample_direct(
                write_slots,
                draft_probs,
                step,
                ws.seeds[:rows],
                start_pos,
                1 + (step + 1) * DRAFT_POS_HASH_MUL,
                RNG_TAG_DRAFT,
                emb,
                out,
                ws,
                vocab,
                gather_next_embed=(step + 1 < block),
            )
    return any_filtered


def test_dspark_markov_bf16_inplace_any_filtered_and_no_recompile():
    """Verify BF16 in-place bias add, any_filtered flag, split ops, and JIT."""
    rows, block, vocab, local_vocab, rank, pool_rows = 18, 4, 8208, 8256, 64, 24
    base_logits, emb, proj, t_pool, k_pool, p_pool, s_pool, ws = _setup(
        rows,
        block,
        vocab,
        local_vocab,
        rank,
        pool_rows=pool_rows,
        base_dtype=torch.bfloat16,
        seed=131,
        record_uncut=True,
    )
    assert ws.block_size_v == 2048
    assert ws.any_filtered is not None
    pools = (t_pool, k_pool, p_pool, s_pool)
    slots = torch.arange(rows, device="cuda") % pool_rows
    write_slots = (slots + 5) % pool_rows
    t_pool[slots] = 0.8
    k_pool[slots[0]] = 1
    start_pos = torch.arange(rows, device="cuda", dtype=torch.int64) * 13 + 7
    anchors = torch.arange(rows, device="cuda", dtype=torch.int32) * 3 % vocab
    draft_probs = torch.full(
        (pool_rows, block, vocab), -2.0, device="cuda", dtype=torch.float32
    )
    out = torch.empty((rows, block), device="cuda", dtype=torch.int32)
    base_before = base_logits.clone()
    uses_bf16_badd = current_platform().is_nvidia and has_cublaslt_gemm_nt()

    with recorded_triton_launches() as launched:
        any_filtered = _run_bf16_inplace_block(
            base_logits,
            anchors,
            emb,
            proj,
            slots,
            write_slots,
            start_pos,
            pools,
            ws,
            vocab,
            draft_probs,
            out,
            mode="direct",
        )
    assert not any_filtered
    if uses_bf16_badd:
        assert "_dspark_markov_stage1_readonly_kernel" in launched

    prev = anchors.clone()
    for step in range(block):
        bias = emb[prev.long()].float() @ proj[:vocab].float().T
        logits = base_before[:, step, :vocab].float() + bias
        if uses_bf16_badd:
            logits = logits.to(torch.bfloat16).float()
        expected = torch.softmax(logits / 0.8, dim=-1, dtype=torch.float32)
        best0 = int(torch.argmax(logits[0]).item())
        expected[0] = 0.0
        expected[0, best0] = 1.0
        torch.testing.assert_close(
            draft_probs[write_slots, step], expected, atol=2e-6, rtol=2e-6
        )
        prev = out[:, step]

    # Mark one row filtered and verify any_filtered flips True and split
    # scatter + direct sample match the combined scatter_and_sample op.
    k_pool[slots[2]] = 32
    split_probs = torch.full_like(draft_probs, -3.0)
    combined_probs = torch.full_like(draft_probs, -3.0)
    split_out = torch.empty_like(out)
    combined_out = torch.empty_like(out)
    assert _run_bf16_inplace_block(
        base_before.clone(),
        anchors,
        emb,
        proj,
        slots,
        write_slots,
        start_pos,
        pools,
        ws,
        vocab,
        split_probs,
        split_out,
        mode="split",
    )
    _run_bf16_inplace_block(
        base_before.clone(),
        anchors,
        emb,
        proj,
        slots,
        write_slots,
        start_pos,
        pools,
        ws,
        vocab,
        combined_probs,
        combined_out,
        mode="combined",
    )
    torch.testing.assert_close(split_probs, combined_probs, atol=0, rtol=0)
    assert torch.equal(split_out, combined_out)

    kernels = (
        dspark_markov_mod._dspark_markov_init_kernel,
        dspark_markov_mod._dspark_markov_stage1_kernel,
        dspark_markov_mod._dspark_markov_stage1_vector_kernel,
        dspark_markov_mod._dspark_markov_stage1_readonly_kernel,
        dspark_markov_mod._dspark_markov_stage1_triton_dot_kernel,
        dspark_markov_mod._dspark_markov_stage2_norm_kernel,
        dspark_markov_mod._dspark_scatter_and_mass_kernel,
        dspark_markov_mod._dspark_scatter_filtered_kernel,
        dspark_markov_mod._dspark_select_and_embed_kernel,
    )
    with assert_no_triton_compile(*kernels):
        for r in (1, 3, 7, 16, 17):
            strided = torch.cat(
                [base_before[:r], torch.zeros_like(base_before[:r])], dim=-1
            )[:, :, :local_vocab]
            strided_out = torch.empty((r, block), device="cuda", dtype=torch.int32)
            _run_bf16_inplace_block(
                strided,
                anchors[:r],
                emb,
                proj,
                slots[:r],
                write_slots[:r],
                start_pos[:r],
                pools,
                ws,
                vocab,
                split_probs,
                strided_out,
                mode="split",
            )
