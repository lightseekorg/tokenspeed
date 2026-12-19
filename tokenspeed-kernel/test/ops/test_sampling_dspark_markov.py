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

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    DsparkMarkovSampleWorkspace,
    dspark_markov_sample_workspace,
    dspark_markov_sample_workspace_recording_uncut,
    dspark_markov_softmax,
    dspark_markov_softmax_recording_uncut,
    dspark_probs_sample,
    dspark_probs_scatter,
    dspark_probs_scatter_and_sample,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    fused_topk_topp_available,
    fused_topk_topp_renorm,
    fused_topk_topp_workspace_size,
)
from tokenspeed_kernel.ops.sampling.packed_verify import (
    DRAFT_POS_HASH_MUL,
    RNG_TAG_DRAFT,
)
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def _run_softmax(
    base_logits: torch.Tensor,
    step: int,
    anchor_ids: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    slots: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: torch.Tensor,
    draft_probs: torch.Tensor,
) -> torch.Tensor:
    """Dispatch to the softmax entry point matching ``workspace`` mode.

    Args:
        base_logits: Step base logits.
        step: Block step index.
        anchor_ids: Anchor token IDs.
        embedding: Bigram embedding weights.
        projection: Bigram projection weights.
        slots: Request pool indices.
        temperature_pool: Pool-indexed temperatures.
        top_k_pool: Pool-indexed top-k cutoffs.
        top_p_pool: Pool-indexed top-p cutoffs.
        seed_pool: Pool-indexed Philox seeds.
        workspace: Allocated DSpark Markov workspace.
        vocab_size: Valid vocabulary width.
        prepare_step_inputs: Whether to prefetch step-0 inputs.
        write_slots: Destination pool rows for direct-recording workspaces.
        draft_probs: Proposal table for direct-recording workspaces.

    Returns:
        Normalized ``[rows, vocab_size]`` probabilities view in
        ``workspace.probs``.
    """
    if workspace.record_uncut_rows:
        return dspark_markov_softmax_recording_uncut(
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
            workspace,
            vocab_size,
            prepare_step_inputs=prepare_step_inputs,
            write_slots=write_slots,
            draft_probs=draft_probs,
        )
    return dspark_markov_softmax(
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
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
    )


def _scatter_and_sample(
    probs: torch.Tensor,
    write_slots: torch.Tensor,
    draft_probs: torch.Tensor,
    step: int,
    seeds: torch.Tensor,
    base_positions: torch.Tensor,
    position_delta: int,
    rng_tag: int,
    embedding: torch.Tensor,
    next_tokens_out: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    gather_next_embed: bool,
) -> None:
    """Record one step's laws, then draw the step tokens from them.

    Exercises both the combined wrapper (when ``record_uncut_rows`` is False)
    and the split scatter/sample entry points (when ``record_uncut_rows`` is
    True).

    Args:
        probs: Step probabilities from ``dspark_markov_softmax``.
        write_slots: Proposal table rows the step records.
        draft_probs: Proposal table.
        step: Block step.
        seeds: Per-row Philox seeds.
        base_positions: Per-row base positions.
        position_delta: Step offset of the Philox position.
        rng_tag: Philox counter namespace tag.
        embedding: Bigram embedding weights.
        next_tokens_out: Destination token table.
        workspace: Workspace the softmax used.
        vocab_size: Distribution width.
        gather_next_embed: Whether to prefetch the next step's embeddings.
    """
    if not workspace.record_uncut_rows:
        dspark_probs_scatter_and_sample(
            probs,
            write_slots,
            draft_probs,
            step,
            seeds,
            base_positions,
            position_delta,
            rng_tag,
            embedding,
            next_tokens_out,
            workspace,
            vocab_size,
            gather_next_embed=gather_next_embed,
        )
        return
    dspark_probs_scatter(probs, write_slots, draft_probs, step, workspace, vocab_size)
    dspark_probs_sample(
        write_slots,
        draft_probs,
        step,
        seeds,
        base_positions,
        position_delta,
        rng_tag,
        embedding,
        next_tokens_out,
        workspace,
        vocab_size,
        gather_next_embed=gather_next_embed,
    )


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
    seed: int = 17,
    record_uncut_rows: bool,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    base_logits = torch.randn((rows, block, local_vocab), device="cuda", generator=gen)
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
    allocate_ws = (
        dspark_markov_sample_workspace_recording_uncut
        if record_uncut_rows
        else dspark_markov_sample_workspace
    )
    ws = allocate_ws(
        max_rows=max(rows, 1),
        vocab_size=vocab,
        rank=rank,
        embed_dtype=dtype,
        device="cuda",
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


@pytest.mark.parametrize("record_uncut_rows", [False, True])
@pytest.mark.parametrize(
    ("rows", "block", "vocab", "local_vocab", "rank"),
    [
        (1, 2, 32, 48, 24),
        (5, 3, 1025, 1088, 32),
        (19, 4, 4100, 4128, 512),
    ],
)
def test_dspark_markov_softmax_and_scatter_match_reference(
    rows: int,
    block: int,
    vocab: int,
    local_vocab: int,
    rank: int,
    record_uncut_rows: bool,
):
    """Recorded laws and drawn tokens match the reference in both modes.

    Every row is greedy or cuts nothing, so with ``record_uncut_rows`` the
    softmax records each law itself and its returned rows are unspecified.
    """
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
        record_uncut_rows=record_uncut_rows,
    )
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
    draft_probs = torch.full(
        (pool_rows, block, vocab), -3.0, device="cuda", dtype=torch.float32
    )
    draft_before = draft_probs.clone()

    prev = anchor_ids.clone()
    expected_tokens = []
    expected_probs = []
    for step in range(block):
        clamped = prev.clamp(0, vocab - 1).long()
        emb = embedding[clamped]
        bias_fp32 = emb.float() @ projection[:vocab].float().T
        logits = base_logits[:, step, :vocab].float() + bias_fp32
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

        actual_p = _run_softmax(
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
            write_slots=write_slots,
            draft_probs=draft_probs,
        )
        if not record_uncut_rows:
            torch.testing.assert_close(
                actual_p, expected_probs[-1], atol=2e-6, rtol=2e-6
            )
        _scatter_and_sample(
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


def test_dspark_markov_no_triton_recompilation_and_empty_rows():
    base_logits, emb, proj, t_pool, k_pool, p_pool, s_pool, ws = _setup(
        18, 5, 2048, 2112, 64, pool_rows=16, record_uncut_rows=True
    )
    slots = torch.arange(18, device="cuda") % 16
    write_slots = (slots + 3) % 16
    start_pos = torch.arange(18, device="cuda", dtype=torch.int64) * 5 + 10
    draft_probs = torch.zeros((16, 5, 2048), device="cuda", dtype=torch.float32)
    out = torch.empty((18, 5), device="cuda", dtype=torch.int32)
    anchors = torch.arange(18, device="cuda", dtype=torch.int32) % 2048

    empty_out = dspark_markov_softmax_recording_uncut(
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
        write_slots=write_slots[:0],
        draft_probs=draft_probs,
    )
    assert empty_out.shape == (0, 2048)

    # Warm up both gather_next_embed={True, False}.
    for step in range(5):
        probs = dspark_markov_softmax_recording_uncut(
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
            2048,
            prepare_step_inputs=(step == 0),
            write_slots=write_slots,
            draft_probs=draft_probs,
        )
        _scatter_and_sample(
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

    with assert_no_triton_compile():
        for rows in (1, 3, 7, 16, 17):
            strided_base = torch.cat(
                [base_logits[:rows], torch.zeros_like(base_logits[:rows])], dim=-1
            )[:, :, :2112]
            strided_out = torch.empty((rows, 10), device="cuda", dtype=torch.int32)[
                :, :5
            ]
            for step in range(5):
                probs = dspark_markov_softmax_recording_uncut(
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
                    write_slots=write_slots[:rows],
                    draft_probs=draft_probs,
                )
                _scatter_and_sample(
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


@pytest.mark.skipif(
    not current_platform().is_nvidia,
    reason="packed probability sampling requires NVIDIA CUDA",
)
def test_dspark_markov_scatter_beyond_2gb_and_matches_sample_probs():
    """Scatter beyond 2 GiB offsets and match CuTe ``sample_probs`` bitwise."""
    cute_verify = pytest.importorskip("tokenspeed_kernel.ops.sampling._cute_dsl")
    del cute_verify
    from tokenspeed_kernel.ops.sampling.packed_verify import sample_probs

    vocab = 129280
    # 5000 * 1 * 129280 fp32 = ~2.585 GB (> 2^31 bytes).
    pool_rows = 5000
    rows, block, rank = 2, 2, 64
    base_logits, emb, proj, t_pool, k_pool, p_pool, s_pool, ws = _setup(
        rows, block, vocab, vocab, rank, pool_rows=16, seed=71, record_uncut_rows=False
    )
    slots = torch.tensor([2, 9], device="cuda", dtype=torch.int64)
    write_slots = torch.tensor([1, pool_rows - 1], device="cuda", dtype=torch.int64)
    t_pool[slots] = torch.tensor([0.75, 1.2], device="cuda")
    start_pos = torch.tensor([101, 505], device="cuda", dtype=torch.int64)
    anchors = torch.tensor([13, 99], device="cuda", dtype=torch.int32)
    out = torch.empty((rows, block), device="cuda", dtype=torch.int32)

    try:
        draft_probs = torch.empty(
            (pool_rows, 1, vocab), device="cuda", dtype=torch.float32
        )
        assert draft_probs.numel() * draft_probs.element_size() > (1 << 31)
        probs = dspark_markov_softmax(
            base_logits,
            0,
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
            prepare_step_inputs=True,
        )
        _scatter_and_sample(
            probs,
            write_slots,
            draft_probs,
            0,
            ws.seeds[:rows],
            start_pos,
            DRAFT_POS_HASH_MUL + 1,
            RNG_TAG_DRAFT,
            emb,
            out,
            ws,
            vocab,
            gather_next_embed=True,
        )
        torch.testing.assert_close(draft_probs[1, 0], probs[0], atol=0, rtol=0)
        torch.testing.assert_close(
            draft_probs[pool_rows - 1, 0], probs[1], atol=0, rtol=0
        )

        # Sampled tokens must match CuTe ``packed_verify.sample_probs`` bitwise.
        cute_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
        sample_probs(
            probs=probs,
            seeds=s_pool.index_select(0, slots),
            positions=start_pos + DRAFT_POS_HASH_MUL + 1,
            output=cute_out,
            rng_tag=RNG_TAG_DRAFT,
        )
        assert torch.equal(out[:, 0], cute_out)
    finally:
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
        record_uncut_rows=False,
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
    )
    emb = embedding[anchors.long()]
    bias = emb.float() @ projection[:vocab].float().T
    logits = base_logits[:, 1, :vocab].float() + bias
    expected = torch.softmax(logits / 0.85, dim=-1, dtype=torch.float32)
    expected[3] = 0.0
    expected[3, int(torch.argmax(logits[3]).item())] = 1.0
    torch.testing.assert_close(probs, expected, atol=2e-6, rtol=2e-6)


def _filtered_walk(
    record_uncut_rows: bool, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draft a block with the fused renorm between softmax and scatter.

    Rows mix greedy, uncut, Top-K, Top-P and both filters.

    Returns:
        ``(draft_probs, tokens)``: the ``[16, block, vocab]`` proposal table
        and the ``[rows, block]`` drawn tokens.
    """
    rows, block, vocab, local_vocab, rank, pool_rows = 10, 3, 4100, 4128, 64, 16
    base_logits, emb, proj, t_pool, k_pool, p_pool, s_pool, ws = _setup(
        rows,
        block,
        vocab,
        local_vocab,
        rank,
        pool_rows=pool_rows,
        seed=seed,
        record_uncut_rows=record_uncut_rows,
    )
    k_pool[:rows] = torch.tensor(
        [1, 1 << 30, 20, 1 << 30, 50, 1, 1 << 30, 7, 1 << 30, 100],
        dtype=torch.int32,
    )
    p_pool[:rows] = torch.tensor([1.0, 1.0, 1.0, 0.8, 0.9, 0.5, 1.0, 1.0, 0.95, 1.0])
    t_pool[:rows] = torch.linspace(0.7, 1.3, rows)
    slots = torch.arange(rows, device="cuda")
    write_slots = (slots * 3 + 2) % pool_rows
    start_pos = torch.arange(rows, device="cuda", dtype=torch.int64) * 13 + 5
    anchors = torch.arange(rows, device="cuda", dtype=torch.int32) * 31 % vocab
    draft_probs = torch.full((pool_rows, block, vocab), -3.0, device="cuda")
    tokens = torch.empty((rows, block), device="cuda", dtype=torch.int32)
    renorm_ws = torch.empty(
        fused_topk_topp_workspace_size(rows, vocab), dtype=torch.uint8, device="cuda"
    )
    for step in range(block):
        probs = _run_softmax(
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
        )
        fused_topk_topp_renorm(
            probs,
            ws.top_ks[:rows],
            ws.top_ps[:rows],
            workspace=renorm_ws,
            out=probs,
            in_place_skip=True,
        )
        _scatter_and_sample(
            probs,
            write_slots,
            draft_probs,
            step,
            ws.seeds[:rows],
            start_pos,
            1 + (step + 1) * DRAFT_POS_HASH_MUL,
            RNG_TAG_DRAFT,
            emb,
            tokens,
            ws,
            vocab,
            gather_next_embed=(step + 1 < block),
        )
    return draft_probs, tokens


@pytest.mark.skipif(
    not fused_topk_topp_available,
    reason="the fused Top-K/Top-P renorm requires NVIDIA CUDA",
)
def test_recording_uncut_rows_keeps_laws_and_tokens_bitwise():
    """Recording skipped rows in the softmax changes no law and no token.

    With the fused in-place renorm between the softmax and the scatter, a
    workspace that records greedy and uncut rows directly leaves the
    proposal table and every drawn token bitwise equal to one that copies
    all rows in the scatter.
    """
    for seed in (5, 6):
        copied = _filtered_walk(record_uncut_rows=False, seed=seed)
        recorded = _filtered_walk(record_uncut_rows=True, seed=seed)
        assert torch.equal(recorded[0], copied[0])
        assert torch.equal(recorded[1], copied[1])


def test_dspark_markov_softmax_rejects_mismatched_workspace_mode():
    """Softmax entry points reject a workspace built for the opposite mode."""
    rows, block, vocab, local_vocab, rank, pool_rows = 2, 2, 64, 64, 32, 4
    base_logits, emb, proj, t_pool, k_pool, p_pool, s_pool, ws_plain = _setup(
        rows,
        block,
        vocab,
        local_vocab,
        rank,
        pool_rows=pool_rows,
        record_uncut_rows=False,
    )
    ws_record = dspark_markov_sample_workspace_recording_uncut(
        max_rows=rows,
        vocab_size=vocab,
        rank=rank,
        embed_dtype=emb.dtype,
        device="cuda",
    )
    slots = torch.arange(rows, device="cuda", dtype=torch.int32)
    anchors = torch.zeros((rows,), device="cuda", dtype=torch.int32)
    draft_probs = torch.empty((pool_rows, block, vocab), device="cuda")

    with pytest.raises(ValueError, match="record_uncut_rows"):
        dspark_markov_softmax(
            base_logits,
            0,
            anchors,
            emb,
            proj,
            slots,
            t_pool,
            k_pool,
            p_pool,
            s_pool,
            ws_record,
            vocab,
            prepare_step_inputs=True,
        )
    with pytest.raises(ValueError, match="record_uncut_rows"):
        dspark_markov_softmax_recording_uncut(
            base_logits,
            0,
            anchors,
            emb,
            proj,
            slots,
            t_pool,
            k_pool,
            p_pool,
            s_pool,
            ws_plain,
            vocab,
            prepare_step_inputs=True,
            write_slots=slots,
            draft_probs=draft_probs,
        )
