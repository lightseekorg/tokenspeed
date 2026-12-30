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

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.sampling import (
    torch_dspark_block_greedy,
    torch_top_k_top_p_support,
)
from tokenspeed_kernel.ops.sampling.triton import (
    _QRITA_PERCENTILE_TO_STD_TABLE,
    dspark_block_candidate_tiles,
    dspark_block_greedy_resolve,
    dspark_block_greedy_step,
    dspark_markov_shard_logits,
    gumbel_sample_from_pools,
    gumbel_sample_from_pools_compact,
    gumbel_sample_from_pools_generic,
    gumbel_sample_min_p_from_pools,
    gumbel_sample_min_p_from_pools_parallel,
    gumbel_sample_top_k_top_p_from_pools,
    gumbel_sample_top_k_top_p_qrita_from_pools,
    gumbel_sample_top_p_parallel_from_pools,
    gumbel_scratch_shape,
)

# Sentinel matching tokenspeed.runtime.sampling.sampling_params._TOP_K_DISABLED.
_TOP_K_DISABLED = 1 << 30


def _gumbel_scratch(rows: int, vocab_size: int, device: str):
    shape = gumbel_scratch_shape(rows, vocab_size)
    local_ids = torch.empty(shape, dtype=torch.int32, device=device)
    local_scores = torch.empty(shape, dtype=torch.float32, device=device)
    out = torch.empty((rows,), dtype=torch.int32, device=device)
    return local_ids, local_scores, out


def test_gumbel_scratch_shape_covers_the_kernel_blocks() -> None:
    # One (id, score) per 1024-token block, rounded up for the ragged tail.
    assert gumbel_scratch_shape(4, 1024) == (4, 1)
    assert gumbel_scratch_shape(4, 1025) == (4, 2)
    assert gumbel_scratch_shape(0, 129280) == (0, 127)
    with pytest.raises(ValueError, match="vocab_size > 0"):
        gumbel_scratch_shape(4, 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("probability_order", ["canonical", "tiled"])
def test_draft_sample_records_biased_rows_without_recompiling(
    device, dtype, probability_order
):
    from tokenspeed_kernel.ops.sampling import (
        draft_sample_and_record,
        draft_sample_workspace,
    )
    from tokenspeed_kernel.ops.sampling.draft import prepare_draft_anchor
    from tokenspeed_kernel.ops.sampling.triton import DRAFT_SAMPLE_OFFSET_SALT
    from tokenspeed_kernel.ops.sampling.triton.draft import (
        _draft_sample_partials,
        _draft_sample_record,
        _draft_sample_reduce,
    )
    from utils import assert_no_triton_compile

    rows, vocab, width, pool = 5, 2051, 5, 7
    torch.manual_seed(37)
    logits = torch.randn(rows, vocab * 2, dtype=dtype, device=device)[:, ::2]
    bias = torch.randn_like(logits) * 0.1
    logits[1, 31] = logits[1, 99] = 50
    bias[1].zero_()
    logits[2].fill_(-torch.inf)
    logits[3, 5] = torch.nan
    slots = torch.tensor([1, 4, 2, 3, 5], device=device)
    write_slots = torch.tensor([1, 4, 2, 3, 6], device=device)
    temperatures = torch.linspace(0.7, 1.3, pool, device=device)
    top_k = torch.full((pool,), -1, dtype=torch.int32, device=device)
    top_k[4] = 1
    seeds = torch.arange(pool, device=device, dtype=torch.int64) * 37
    positions = torch.arange(pool, device=device, dtype=torch.int32) * 13
    q = torch.full((pool, width, vocab), -7.0, device=device)
    tokens = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    embedding = torch.randn(17, 14, dtype=dtype, device=device)[:, ::2]
    anchors = torch.tensor([-1, 0, 1, 16, 31], dtype=torch.int32, device=device)
    latent = prepare_draft_anchor(embedding, anchors, tokens[:, 0])
    assert torch.equal(tokens[:, 0], anchors.clamp_min(0))
    assert torch.equal(latent, embedding[anchors.clamp(0, 16)])
    workspace = draft_sample_workspace(
        rows, vocab, device, probability_order=probability_order, pool_rows=pool
    )

    def run(count, step):
        return draft_sample_and_record(
            logits[:count],
            slots[:count],
            write_slots[:count],
            temperatures,
            top_k,
            seeds,
            positions,
            None,
            q,
            workspace,
            step=step,
            offset_scale=width,
            sentinel=3.0,
            inverse_vocab_map=None,
            bias=bias[:count],
            out=tokens[:count, step + 1],
            next_embedding=(embedding, latent[:count]),
        )

    run(rows, 0)
    from tokenspeed_kernel.ops.sampling.triton.canonical_draft import (
        _finish_tokens,
        _finite_partials,
        _prepare,
        _record_q,
    )

    kernels = (
        (_prepare, _finite_partials, _record_q, _finish_tokens)
        if probability_order == "canonical"
        else (_draft_sample_partials, _draft_sample_reduce, _draft_sample_record)
    )
    with assert_no_triton_compile(*kernels):
        for count in (1, 3, rows):
            run(count, 1)
    combined = logits + bias.to(dtype)
    from tokenspeed_kernel.platform import current_platform

    if probability_order == "canonical" and current_platform().is_nvidia:
        from tokenspeed_kernel.ops.sampling.flashinfer import softmax

        expected = softmax(combined.contiguous(), temperature=temperatures[slots, None])
    else:
        expected = torch.softmax(combined.float() / temperatures[slots, None], -1)
    invalid = ~torch.isfinite(expected).all(1)
    expected[1].zero_()
    expected[1, 31] = 1
    expected.masked_fill_(invalid[:, None], 3.0)
    torch.testing.assert_close(q[write_slots, 1], expected, rtol=2e-6, atol=2e-7)
    offsets = positions.long() * width + DRAFT_SAMPLE_OFFSET_SALT + 1
    ids, scores, reference = _gumbel_scratch(rows, vocab, device)
    combined_c = combined.contiguous()
    row_max = None
    if probability_order == "canonical":
        from tokenspeed_kernel.ops.sampling import argmax

        row_max = (
            combined_c.gather(1, argmax(combined_c).long().clamp_min(0)[:, None])
            .squeeze(1)
            .to(torch.float32)
            .contiguous()
        )
    gumbel_sample_from_pools(
        combined_c,
        slots.int(),
        temperatures,
        seeds,
        offsets,
        ids,
        scores,
        reference,
        row_max=row_max,
    )
    assert torch.equal(tokens[[0, 4], 2], reference[[0, 4]])
    assert tokens[1, 2] == 31
    assert torch.equal(latent, embedding[tokens[:, 2].clamp(0, 16)])
    assert ((tokens[:, 2] >= 0) & (tokens[:, 2] < vocab)).all()
    assert (q[:, 2:] == -7).all()
    assert (q[0] == -7).all()


@pytest.mark.parametrize("probability_order", ["canonical", "tiled"])
def test_draft_sample_records_a_pool_slot_beyond_int32_offsets(
    device, probability_order
):
    from tokenspeed_kernel.ops.sampling import (
        draft_sample_and_record,
        draft_sample_workspace,
    )

    vocab = 33
    logits = torch.zeros((1, vocab), device=device)
    logits[0, -1] = 20
    slots = torch.ones(1, dtype=torch.int64, device=device)
    temperatures = torch.ones(2, device=device)
    top_k = torch.ones(2, dtype=torch.int32, device=device)
    seeds = torch.zeros(2, dtype=torch.int64, device=device)
    positions = torch.zeros(2, dtype=torch.int32, device=device)
    q = torch.empty_strided((2, 2, vocab), (2**31 + 256, vocab, 1), device=device)
    out = torch.empty(1, dtype=torch.int32, device=device)
    draft_sample_and_record(
        logits,
        slots,
        slots,
        temperatures,
        top_k,
        seeds,
        positions,
        None,
        q,
        draft_sample_workspace(
            1, vocab, device, probability_order=probability_order, pool_rows=2
        ),
        step=0,
        offset_scale=2,
        sentinel=3.0,
        inverse_vocab_map=None,
        bias=None,
        out=out,
    )
    assert out.item() == vocab - 1
    assert q[1, 0, -1].item() == 1
    assert q[1, 0, :-1].count_nonzero().item() == 0


def _top_k_top_p_gumbel_scratch(
    rows: int, vocab_size: int, device: str, block_size: int = 2048
):
    num_blocks = (vocab_size + block_size - 1) // block_size
    num_candidates = num_blocks * 128
    candidate_ids = torch.empty(
        (rows, num_candidates), dtype=torch.int32, device=device
    )
    candidate_logits = torch.empty(
        (rows, num_candidates), dtype=torch.float32, device=device
    )
    out = torch.empty((rows,), dtype=torch.int32, device=device)
    return candidate_ids, candidate_logits, out


def _top_p_parallel_scratch(
    rows: int, vocab_size: int, block_size: int, attempts: int, device: str
):
    num_blocks = (vocab_size + block_size - 1) // block_size
    local_max = torch.empty((rows, num_blocks), dtype=torch.float32, device=device)
    local_sum = torch.empty_like(local_max)
    local_argmax = torch.empty((rows, num_blocks), dtype=torch.int32, device=device)
    local_scores = torch.empty(
        (rows, num_blocks, attempts), dtype=torch.float32, device=device
    )
    local_logits = torch.empty_like(local_scores)
    local_ids = torch.empty(
        (rows, num_blocks, attempts), dtype=torch.int32, device=device
    )
    row_max = torch.empty((rows,), dtype=torch.float32, device=device)
    row_total = torch.empty_like(row_max)
    row_argmax = torch.empty((rows,), dtype=torch.int32, device=device)
    row_candidate_logits = torch.empty(
        (rows, attempts), dtype=torch.float32, device=device
    )
    row_candidate_ids = torch.empty((rows, attempts), dtype=torch.int32, device=device)
    accepted = torch.empty((rows,), dtype=torch.int32, device=device)
    out = torch.empty((rows,), dtype=torch.int32, device=device)
    return (
        local_max,
        local_sum,
        local_argmax,
        local_scores,
        local_logits,
        local_ids,
        row_max,
        row_total,
        row_argmax,
        row_candidate_logits,
        row_candidate_ids,
        accepted,
        out,
    )


def _qrita_gumbel_scratch(rows: int, vocab_size: int, device: str):
    buffer = torch.empty((rows, vocab_size), dtype=torch.float32, device=device)
    table = torch.tensor(
        _QRITA_PERCENTILE_TO_STD_TABLE, dtype=torch.float32, device=device
    )
    out = torch.empty((rows,), dtype=torch.int32, device=device)
    return buffer, table, out


def _top_k_topp_allowed_ids(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float
) -> set[int]:
    return torch_top_k_top_p_support(logits, temperature, top_k, top_p, None)


def _top_k_topp_minp_allowed_ids(
    logits: torch.Tensor, temperature: float, top_k: int, top_p: float, min_p: float
) -> set[int]:
    return torch_top_k_top_p_support(logits, temperature, top_k, top_p, min_p)


def test_gumbel_sample_from_pools_takes_tail_token(device: str) -> None:
    rows, vocab_size = 3, 1025
    logits = torch.full((rows, vocab_size), -10.0, dtype=torch.float32, device=device)
    logits[0, vocab_size - 1] = 1.0e6
    logits[1, vocab_size - 17] = 1.0e6
    logits[2, vocab_size - 33] = 1.0e6
    req_pool_indices = torch.tensor([4, 2, 7], dtype=torch.int32, device=device)
    pool_rows = 9
    temperature_pool = torch.ones((pool_rows,), dtype=torch.float32, device=device)
    seed_pool = torch.arange(123, 123 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(17, 17 + pool_rows, dtype=torch.int64, device=device)
    local_ids, local_scores, out = _gumbel_scratch(rows, vocab_size, device)

    sampled = gumbel_sample_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        seed_pool,
        offsets_pool,
        local_ids,
        local_scores,
        out,
    )

    torch.testing.assert_close(
        sampled.cpu(),
        torch.tensor(
            [vocab_size - 1, vocab_size - 17, vocab_size - 33], dtype=torch.int32
        ),
    )

    compact_out = torch.empty((rows,), dtype=torch.int32, device=device)
    compact = gumbel_sample_from_pools_compact(
        logits,
        req_pool_indices,
        temperature_pool,
        seed_pool,
        offsets_pool,
        compact_out,
        block_size=1024,
    ).clone()

    torch.testing.assert_close(compact.cpu(), sampled.cpu())


def test_gumbel_sample_from_pools_rows_beyond_int32_offsets(device: str) -> None:
    """Verify rows x vocab past 2**31 elements (e.g. 136 requests x 64 tree nodes)."""
    rows, vocab_size = 8704, 248320
    assert (rows - 1) * vocab_size > 2**31
    logits = torch.full((rows, vocab_size), -10.0, dtype=torch.bfloat16, device=device)
    logits[:, 777] = 1.0e3
    logits[-1, 777] = -10.0
    logits[-1, 12345] = 1.0e3
    req_pool_indices = torch.arange(rows, dtype=torch.int32, device=device)
    temperature_pool = torch.ones((rows,), dtype=torch.float32, device=device)
    seed_pool = torch.arange(rows, dtype=torch.int64, device=device)
    offsets_pool = torch.zeros((rows,), dtype=torch.int64, device=device)
    local_ids, local_scores, out = _gumbel_scratch(rows, vocab_size, device)
    pools = (req_pool_indices, temperature_pool, seed_pool, offsets_pool)

    sampled = gumbel_sample_from_pools(logits, *pools, local_ids, local_scores, out)
    compact_out = torch.empty((rows,), dtype=torch.int32, device=device)
    compact = gumbel_sample_from_pools_compact(
        logits, *pools, compact_out, block_size=1024
    )

    for got in (sampled, compact):
        assert int(got[0]) == 777
        assert int(got[-1]) == 12345


def test_gumbel_no_filter_verify_idx_mapping_matches_expanded_rows(
    device: str,
) -> None:
    torch.manual_seed(2027)
    bs, n = 2, 3
    rows = bs * n
    vocab_size = 1025
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.0
    req_pool_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    pool_rows = 5
    temperature_pool = torch.linspace(
        0.8, 1.2, pool_rows, dtype=torch.float32, device=device
    )
    seed_pool = torch.arange(701, 701 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(19, 19 + pool_rows, dtype=torch.int64, device=device)

    mapped_out = torch.empty((rows,), dtype=torch.int32, device=device)
    mapped = gumbel_sample_from_pools_compact(
        logits,
        req_pool_indices,
        temperature_pool,
        seed_pool,
        offsets_pool,
        mapped_out,
        block_size=1024,
        num_tokens_per_req=n,
    ).clone()

    expanded_req = torch.arange(rows, dtype=torch.int32, device=device)
    expanded_temperature = torch.empty((rows,), dtype=torch.float32, device=device)
    expanded_seed = torch.empty((rows,), dtype=torch.int64, device=device)
    expanded_offsets = torch.empty((rows,), dtype=torch.int64, device=device)
    for row in range(rows):
        pool_idx = int(req_pool_indices[row // n].item())
        expanded_temperature[row] = temperature_pool[pool_idx]
        expanded_seed[row] = seed_pool[pool_idx]
        expanded_offsets[row] = offsets_pool[pool_idx] + row % n

    expanded_out = torch.empty((rows,), dtype=torch.int32, device=device)
    expanded = gumbel_sample_from_pools_compact(
        logits,
        expanded_req,
        expanded_temperature,
        expanded_seed,
        expanded_offsets,
        expanded_out,
        block_size=1024,
    ).clone()

    torch.testing.assert_close(mapped, expanded)


def test_gumbel_generic_mixed_batch_samples_allowed_set(device: str) -> None:
    torch.manual_seed(321)
    rows, vocab_size = 4, 257
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.5
    req_pool_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    pool_rows = 5
    temperature_pool = torch.linspace(
        0.8, 1.2, pool_rows, dtype=torch.float32, device=device
    )
    top_k_pool = torch.tensor(
        [1, _TOP_K_DISABLED, 16, _TOP_K_DISABLED, 32],
        dtype=torch.int32,
        device=device,
    )
    top_p_pool = torch.tensor(
        [1.0, 1.0, 0.9, 0.75, 0.85],
        dtype=torch.float32,
        device=device,
    )
    seed_pool = torch.arange(99, 99 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(7, 7 + pool_rows, dtype=torch.int64, device=device)
    out = torch.empty((rows,), dtype=torch.int32, device=device)

    first = gumbel_sample_from_pools_generic(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        out,
    ).clone()
    second = gumbel_sample_from_pools_generic(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        out,
    ).clone()

    torch.testing.assert_close(first, second)
    for row, token_id in enumerate(first.cpu().tolist()):
        pool_idx = int(req_pool_indices[row].item())
        top_k = int(top_k_pool[pool_idx].item())
        if top_k == _TOP_K_DISABLED:
            top_k = logits.shape[1]
        allowed = _top_k_topp_allowed_ids(
            logits[row],
            float(temperature_pool[pool_idx].item()),
            top_k,
            float(top_p_pool[pool_idx].item()),
        )
        assert token_id in allowed


@pytest.mark.parametrize("top_k,top_p", [(1, 1.0), (8, 1.0), (64, 0.9)])
def test_gumbel_top_k_top_p_samples_allowed_set(
    device: str, top_k: int, top_p: float
) -> None:
    torch.manual_seed(42 + top_k)
    rows, vocab_size = 3, 513
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 3.0
    # Mask a very tempting token to prove -inf logits stay out of the sample set.
    logits[:, vocab_size - 1] = float("-inf")
    req_pool_indices = torch.tensor([4, 2, 7], dtype=torch.int32, device=device)
    pool_rows = 9
    temperature_pool = torch.linspace(
        0.7, 1.3, pool_rows, dtype=torch.float32, device=device
    )
    top_k_pool = torch.full((pool_rows,), top_k, dtype=torch.int32, device=device)
    top_p_pool = torch.full((pool_rows,), top_p, dtype=torch.float32, device=device)
    seed_pool = torch.arange(123, 123 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(17, 17 + pool_rows, dtype=torch.int64, device=device)
    candidate_ids, candidate_logits, out = _top_k_top_p_gumbel_scratch(
        rows, vocab_size, device
    )

    sampled = gumbel_sample_top_k_top_p_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        candidate_ids,
        candidate_logits,
        out,
    )

    if top_k == 1:
        torch.testing.assert_close(
            sampled, torch.argmax(logits, dim=-1).to(torch.int32)
        )
        return

    for row, token_id in enumerate(sampled.cpu().tolist()):
        pool_idx = int(req_pool_indices[row].item())
        allowed = _top_k_topp_allowed_ids(
            logits[row],
            float(temperature_pool[pool_idx].item()),
            top_k,
            top_p,
        )
        assert token_id in allowed


def test_gumbel_top_k_top_p_min_p_samples_allowed_set(device: str) -> None:
    torch.manual_seed(43)
    rows, vocab_size = 3, 513
    top_k, top_p, min_p = 64, 0.9, 0.15
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 3.0
    req_pool_indices = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    pool_rows = 4
    temperature_pool = torch.linspace(
        0.7, 1.1, pool_rows, dtype=torch.float32, device=device
    )
    top_k_pool = torch.full((pool_rows,), top_k, dtype=torch.int32, device=device)
    top_p_pool = torch.full((pool_rows,), top_p, dtype=torch.float32, device=device)
    min_p_pool = torch.full((pool_rows,), min_p, dtype=torch.float32, device=device)
    seed_pool = torch.arange(321, 321 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(13, 13 + pool_rows, dtype=torch.int64, device=device)
    candidate_ids, candidate_logits, out = _top_k_top_p_gumbel_scratch(
        rows, vocab_size, device
    )

    sampled = gumbel_sample_top_k_top_p_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        candidate_ids,
        candidate_logits,
        out,
        min_p_pool=min_p_pool,
    )

    for row, token_id in enumerate(sampled.cpu().tolist()):
        pool_idx = int(req_pool_indices[row].item())
        allowed = _top_k_topp_minp_allowed_ids(
            logits[row],
            float(temperature_pool[pool_idx].item()),
            top_k,
            top_p,
            min_p,
        )
        assert token_id in allowed


def test_gumbel_top_k_top_p_large_vocab_samples_allowed_set(device: str) -> None:
    torch.manual_seed(2029)
    rows, vocab_size = 2, 32768
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.0
    logits[:, -1] = float("-inf")
    req_pool_indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    pool_rows = 3
    temperature_pool = torch.ones((pool_rows,), dtype=torch.float32, device=device)
    top_k_pool = torch.full((pool_rows,), 127, dtype=torch.int32, device=device)
    top_p_pool = torch.full((pool_rows,), 0.9, dtype=torch.float32, device=device)
    seed_pool = torch.arange(31, 31 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(9, 9 + pool_rows, dtype=torch.int64, device=device)
    candidate_ids, candidate_logits, out = _top_k_top_p_gumbel_scratch(
        rows, vocab_size, device
    )

    sampled = gumbel_sample_top_k_top_p_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        candidate_ids,
        candidate_logits,
        out,
    )

    for row, token_id in enumerate(sampled.cpu().tolist()):
        pool_idx = int(req_pool_indices[row].item())
        allowed = _top_k_topp_allowed_ids(
            logits[row],
            float(temperature_pool[pool_idx].item()),
            int(top_k_pool[pool_idx].item()),
            float(top_p_pool[pool_idx].item()),
        )
        assert token_id in allowed


def test_gumbel_top_k_top_p_masks_short_tail_block_candidates(device: str) -> None:
    rows, vocab_size = 1, 2050
    logits = torch.arange(vocab_size, dtype=torch.float32, device=device).unsqueeze(0)
    req_pool_indices = torch.tensor([1], dtype=torch.int32, device=device)
    pool_rows = 2
    temperature_pool = torch.ones((pool_rows,), dtype=torch.float32, device=device)
    top_k_pool = torch.full((pool_rows,), 100, dtype=torch.int32, device=device)
    top_p_pool = torch.ones((pool_rows,), dtype=torch.float32, device=device)
    seed_pool = torch.arange(71, 71 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(5, 5 + pool_rows, dtype=torch.int64, device=device)
    candidate_ids, candidate_logits, out = _top_k_top_p_gumbel_scratch(
        rows, vocab_size, device
    )

    sampled = gumbel_sample_top_k_top_p_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        candidate_ids,
        candidate_logits,
        out,
    )

    assert not torch.isnan(candidate_logits).any()
    allowed = _top_k_topp_allowed_ids(logits[0], 1.0, 100, 1.0)
    assert int(sampled.item()) in allowed


def _verify_top_k_top_p_scratch(rows: int, vocab_size: int, device: str):
    # The serving layout: 1024-token blocks with the CUDA-graph pad of 128.
    # Stale scratch that would win any merge it took part in proves that
    # each launch reads only candidates it wrote itself.
    candidate_ids, candidate_logits, out = _top_k_top_p_gumbel_scratch(
        rows, vocab_size, device, block_size=1024
    )
    candidate_ids.fill_(1)
    candidate_logits.fill_(float("inf"))
    return candidate_ids, candidate_logits, out


def test_gumbel_top_k_top_p_greedy_rows_take_the_lowest_id_argmax(
    device: str,
) -> None:
    torch.manual_seed(5031)
    n, vocab_size = 4, 5000
    rows = 2 * n
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 3.0
    best = logits.max() + 1.0
    logits[0, [300, 10]] = best  # a tie inside one vocab block
    logits[1, [4100, 1500]] = best  # a tie across blocks, one in the short tail
    logits[2, vocab_size - 1] = best
    req_pool_indices = torch.tensor([3, 1], dtype=torch.int32, device=device)
    # Top-p, min-p and temperature must not change a greedy (top_k 1) pick.
    pool_rows = 4
    temperature_pool = torch.tensor([1.0, 0.6, 1.0, 1.3], device=device)
    top_k_pool = torch.ones((pool_rows,), dtype=torch.int32, device=device)
    top_p_pool = torch.tensor([1.0, 0.5, 1.0, 1.0], device=device)
    min_p_pool = torch.tensor([0.0, 0.0, 0.0, 0.3], device=device)
    seed_pool = torch.arange(41, 41 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(3, 3 + pool_rows, dtype=torch.int64, device=device)
    candidate_ids, candidate_logits, out = _verify_top_k_top_p_scratch(
        rows, vocab_size, device
    )

    sampled = gumbel_sample_top_k_top_p_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        candidate_ids,
        candidate_logits,
        out,
        min_p_pool=min_p_pool,
        block_size=1024,
        top_k_pad=128,
        num_tokens_per_req=n,
    )

    # torch.argmax returns the first (lowest-id) maximum.
    torch.testing.assert_close(
        sampled, torch.argmax(logits, dim=-1).to(torch.int32), rtol=0, atol=0
    )
    assert sampled[:3].tolist() == [10, 1500, vocab_size - 1]


def test_gumbel_top_k_top_p_qrita_verify_idx_mapping_matches_expanded_rows(
    device: str,
) -> None:
    torch.manual_seed(5030)
    bs, n = 2, 3
    rows, vocab_size = bs * n, 1025
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.0
    req_pool_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    pool_rows = 5
    temperature_pool = torch.linspace(
        0.8, 1.2, pool_rows, dtype=torch.float32, device=device
    )
    top_k_pool = torch.full((pool_rows,), 64, dtype=torch.int32, device=device)
    top_p_pool = torch.full((pool_rows,), 0.85, dtype=torch.float32, device=device)
    seed_pool = torch.arange(701, 701 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(19, 19 + pool_rows, dtype=torch.int64, device=device)

    mapped_buffer, mapped_table, mapped_out = _qrita_gumbel_scratch(
        rows, vocab_size, device
    )
    mapped = gumbel_sample_top_k_top_p_qrita_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        mapped_buffer,
        mapped_table,
        mapped_out,
        num_tokens_per_req=n,
        num_programs=rows,
    ).clone()

    for row, token_id in enumerate(mapped.cpu().tolist()):
        pool_idx = int(req_pool_indices[row // n].item())
        allowed = _top_k_topp_allowed_ids(
            logits[row],
            float(temperature_pool[pool_idx].item()),
            int(top_k_pool[pool_idx].item()),
            float(top_p_pool[pool_idx].item()),
        )
        assert token_id in allowed

    expanded_req = torch.arange(rows, dtype=torch.int32, device=device)
    expanded_temperature = torch.empty((rows,), dtype=torch.float32, device=device)
    expanded_top_k = torch.empty((rows,), dtype=torch.int32, device=device)
    expanded_top_p = torch.empty((rows,), dtype=torch.float32, device=device)
    expanded_seed = torch.empty((rows,), dtype=torch.int64, device=device)
    expanded_offsets = torch.empty((rows,), dtype=torch.int64, device=device)
    for row in range(rows):
        pool_idx = int(req_pool_indices[row // n].item())
        expanded_temperature[row] = temperature_pool[pool_idx]
        expanded_top_k[row] = top_k_pool[pool_idx]
        expanded_top_p[row] = top_p_pool[pool_idx]
        expanded_seed[row] = seed_pool[pool_idx]
        expanded_offsets[row] = offsets_pool[pool_idx] + row % n

    expanded_buffer, expanded_table, expanded_out = _qrita_gumbel_scratch(
        rows, vocab_size, device
    )
    expanded = gumbel_sample_top_k_top_p_qrita_from_pools(
        logits,
        expanded_req,
        expanded_temperature,
        expanded_top_k,
        expanded_top_p,
        expanded_seed,
        expanded_offsets,
        expanded_buffer,
        expanded_table,
        expanded_out,
        num_programs=rows,
    ).clone()

    torch.testing.assert_close(mapped, expanded)


@pytest.mark.parametrize("parallel_attempts", [None, 3, 8])
@pytest.mark.parametrize("keep", [128, 8])
def test_gumbel_top_p_retry_distribution(
    device: str, parallel_attempts: int | None, keep: int
) -> None:
    # One stream of consecutive positions, including offsets within a verify row.
    rows, width, vocab_size = 8192, 4, 256
    logits = torch.zeros((rows, vocab_size), device=device)
    slots = torch.arange(rows // width, dtype=torch.int32, device=device)
    temperature = torch.ones_like(slots, dtype=torch.float32)
    top_p = torch.full_like(temperature, keep / vocab_size)
    seeds = torch.full_like(slots, 424242, dtype=torch.int64)
    offsets = slots.long() * width
    if parallel_attempts is None:
        samples = gumbel_sample_from_pools_generic(
            logits,
            slots,
            temperature,
            torch.full_like(slots, _TOP_K_DISABLED),
            top_p,
            seeds,
            offsets,
            torch.empty(rows, dtype=torch.int32, device=device),
            num_tokens_per_req=width,
        )
    else:
        block_size = 128
        samples = gumbel_sample_top_p_parallel_from_pools(
            logits,
            slots,
            temperature,
            top_p,
            seeds,
            offsets,
            *_top_p_parallel_scratch(
                rows, vocab_size, block_size, parallel_attempts, device
            ),
            block_size=block_size,
            num_attempts=parallel_attempts,
            num_tokens_per_req=width,
        )

    # Equal logits retain the lowest IDs. Reusing the next position's noise
    # inflates repeats, while falling back to argmax overweights token zero.
    assert ((samples >= 0) & (samples < keep)).all()
    expected = 1 / keep
    tolerance = 6 * (expected * (1 - expected) / rows) ** 0.5
    repeats = (samples[1:] == samples[:-1]).float().mean().item()
    assert abs(repeats - expected) < tolerance
    assert abs((samples == 0).float().mean().item() - expected) < tolerance


def test_gumbel_top_p_parallel_attempt_count_preserves_seeded_draws(
    device: str,
) -> None:
    # Compare consecutive decode positions with the same positions grouped
    # into verify rows. A small nucleus exercises retries past the fourth draw.
    rows, width, vocab_size = 512, 8, 4097
    rng = torch.Generator(device=device).manual_seed(1234)
    logits = torch.randn((rows, vocab_size), generator=rng, device=device)
    logits = (logits * 2).bfloat16().float()
    slots = torch.arange(rows, dtype=torch.int32, device=device)
    temperature = torch.ones(rows, device=device)
    top_p = torch.full_like(temperature, 0.1)
    seeds = torch.full_like(slots, 424242, dtype=torch.int64)
    offsets = slots.long() + 10000

    def sample(attempts: int, positions: int) -> torch.Tensor:
        return gumbel_sample_top_p_parallel_from_pools(
            logits,
            slots[::positions].contiguous(),
            temperature,
            top_p,
            seeds,
            offsets,
            *_top_p_parallel_scratch(rows, vocab_size, 1024, attempts, device),
            block_size=1024,
            num_attempts=attempts,
            num_tokens_per_req=positions,
        )

    def check_widths() -> None:
        expected = sample(3, 1)
        for attempts in (4, 1, 8):
            torch.testing.assert_close(
                sample(attempts, width), expected, rtol=0, atol=0
            )

    check_widths()

    # Put a CDF boundary across blocks. Each group of eight positions
    # shares the same probabilities and top-p, including a ragged last block.
    peaks = torch.randn((rows // width, 5), device=device, generator=rng)
    logits.fill_(-torch.inf)
    logits[:, ::1024] = peaks.repeat_interleave(width, dim=0)
    ranked = peaks.double().softmax(-1).sort(descending=True).values
    top_p.copy_(ranked[:, :3].sum(-1).repeat_interleave(width))
    check_widths()

    # Pruning equal logits must also use the rejected token's ID.
    logits.zero_()
    top_p.fill_(0.01)
    check_widths()


def test_gumbel_generic_min_p_retries_preserve_relative_weights(device: str) -> None:
    rows = 4096
    logits = torch.full((rows, 257), -2.0, device=device)
    # Only two tokens survive min-p, with odds 2:1 and little original mass.
    logits[:, 0] = 0.0
    logits[:, -1] = -0.69314718
    slots = torch.arange(rows, dtype=torch.int32, device=device)
    temperature = torch.ones(rows, device=device)
    samples = gumbel_sample_from_pools_generic(
        logits,
        slots,
        temperature,
        torch.full_like(slots, _TOP_K_DISABLED),
        torch.ones_like(temperature),
        torch.full_like(slots, 424242, dtype=torch.int64),
        slots.long(),
        torch.empty_like(slots),
        min_p_pool=torch.full_like(temperature, 0.4),
    )
    assert ((samples == 0) | (samples == 256)).all()
    assert abs((samples == 0).float().mean().item() - 2 / 3) < 0.04


def test_gumbel_top_p_parallel_samples_allowed_set(device: str) -> None:
    torch.manual_seed(456)
    rows, vocab_size = 6, 4097
    block_size, attempts = 512, 1
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.0
    logits[:, -1] = float("-inf")
    req_pool_indices = torch.tensor(
        [1, 2, 3, 4, 5, 6], dtype=torch.int32, device=device
    )
    pool_rows = 7
    temperature_pool = torch.linspace(
        0.7, 1.2, pool_rows, dtype=torch.float32, device=device
    )
    top_p_pool = torch.full((pool_rows,), 0.25, dtype=torch.float32, device=device)
    seed_pool = torch.arange(333, 333 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(11, 11 + pool_rows, dtype=torch.int64, device=device)
    first_scratch = _top_p_parallel_scratch(
        rows, vocab_size, block_size, attempts, device
    )
    second_scratch = _top_p_parallel_scratch(
        rows, vocab_size, block_size, attempts, device
    )

    first = gumbel_sample_top_p_parallel_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        *first_scratch,
        block_size=block_size,
        num_attempts=attempts,
    )
    second = gumbel_sample_top_p_parallel_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        *second_scratch,
        block_size=block_size,
        num_attempts=attempts,
    )

    torch.testing.assert_close(first, second)

    for row, token_id in enumerate(first.cpu().tolist()):
        pool_idx = int(req_pool_indices[row].item())
        allowed = _top_k_topp_allowed_ids(
            logits[row],
            float(temperature_pool[pool_idx].item()),
            vocab_size,
            float(top_p_pool[pool_idx].item()),
        )
        assert token_id in allowed


def test_gumbel_top_p_parallel_verify_idx_mapping_matches_expanded_rows(
    device: str,
) -> None:
    torch.manual_seed(987)
    bs, n, vocab_size = 2, 3, 521
    rows = bs * n
    block_size, attempts = 128, 3
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.0
    req_pool_indices = torch.tensor([2, 4], dtype=torch.int32, device=device)
    pool_rows = 6
    temperature_pool = torch.linspace(
        0.75, 1.25, pool_rows, dtype=torch.float32, device=device
    )
    top_p_pool = torch.full((pool_rows,), 0.8, dtype=torch.float32, device=device)
    seed_pool = torch.arange(700, 700 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(10, 10 + pool_rows, dtype=torch.int64, device=device)
    mapped_scratch = _top_p_parallel_scratch(
        rows, vocab_size, block_size, attempts, device
    )
    mapped = gumbel_sample_top_p_parallel_from_pools(
        logits,
        req_pool_indices,
        temperature_pool,
        top_p_pool,
        seed_pool,
        offsets_pool,
        *mapped_scratch,
        block_size=block_size,
        num_attempts=attempts,
        num_tokens_per_req=n,
    ).clone()

    expanded_req_pool_indices = torch.arange(
        1, rows + 1, dtype=torch.int32, device=device
    )
    expanded_temperature = torch.empty((rows + 1,), dtype=torch.float32, device=device)
    expanded_top_p = torch.empty((rows + 1,), dtype=torch.float32, device=device)
    expanded_seed = torch.empty((rows + 1,), dtype=torch.int64, device=device)
    expanded_offsets = torch.empty((rows + 1,), dtype=torch.int64, device=device)
    for row in range(rows):
        req_row = row // n
        spec_pos = row - req_row * n
        src_pool = int(req_pool_indices[req_row].item())
        dst_pool = row + 1
        expanded_temperature[dst_pool] = temperature_pool[src_pool]
        expanded_top_p[dst_pool] = top_p_pool[src_pool]
        expanded_seed[dst_pool] = seed_pool[src_pool]
        expanded_offsets[dst_pool] = offsets_pool[src_pool] + spec_pos
    expanded_scratch = _top_p_parallel_scratch(
        rows, vocab_size, block_size, attempts, device
    )
    expanded = gumbel_sample_top_p_parallel_from_pools(
        logits,
        expanded_req_pool_indices,
        expanded_temperature,
        expanded_top_p,
        expanded_seed,
        expanded_offsets,
        *expanded_scratch,
        block_size=block_size,
        num_attempts=attempts,
    ).clone()

    torch.testing.assert_close(mapped, expanded)


@pytest.mark.parametrize("parallel,vocab_size", [(False, 1025), (True, 4097)])
def test_gumbel_min_p_samples_allowed_set(
    device: str, parallel: bool, vocab_size: int
) -> None:
    torch.manual_seed(779)
    rows = 4
    logits = torch.randn((rows, vocab_size), dtype=torch.float32, device=device) * 2.0
    req_pool_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    pool_rows = 5
    temperature_pool = torch.linspace(
        0.7, 1.2, pool_rows, dtype=torch.float32, device=device
    )
    min_p_pool = torch.full((pool_rows,), 0.2, dtype=torch.float32, device=device)
    seed_pool = torch.arange(51, 51 + pool_rows, dtype=torch.int64, device=device)
    offsets_pool = torch.arange(7, 7 + pool_rows, dtype=torch.int64, device=device)
    out = torch.empty((rows,), dtype=torch.int32, device=device)

    if parallel:
        num_blocks = (vocab_size + 1023) // 1024
        local_ids = torch.empty((rows, num_blocks), dtype=torch.int32, device=device)
        local_scores = torch.empty(
            (rows, num_blocks), dtype=torch.float32, device=device
        )
        row_max = torch.empty((rows,), dtype=torch.float32, device=device)
        first = gumbel_sample_min_p_from_pools_parallel(
            logits,
            req_pool_indices,
            temperature_pool,
            min_p_pool,
            seed_pool,
            offsets_pool,
            local_ids,
            local_scores,
            row_max,
            out,
        ).clone()
        second = gumbel_sample_min_p_from_pools_parallel(
            logits,
            req_pool_indices,
            temperature_pool,
            min_p_pool,
            seed_pool,
            offsets_pool,
            local_ids,
            local_scores,
            row_max,
            out,
        ).clone()
    else:
        first = gumbel_sample_min_p_from_pools(
            logits,
            req_pool_indices,
            temperature_pool,
            min_p_pool,
            seed_pool,
            offsets_pool,
            out,
        ).clone()
        second = gumbel_sample_min_p_from_pools(
            logits,
            req_pool_indices,
            temperature_pool,
            min_p_pool,
            seed_pool,
            offsets_pool,
            out,
        ).clone()

    torch.testing.assert_close(first, second)
    for row, token_id in enumerate(first.cpu().tolist()):
        pool_idx = int(req_pool_indices[row].item())
        scaled = logits[row].float() / float(temperature_pool[pool_idx].item())
        probs = torch.softmax(scaled, dim=-1)
        threshold = float(min_p_pool[pool_idx].item()) * probs.max()
        assert probs[token_id] >= threshold


def _dspark_block_on_shards(base, anchors, embedding, projection, tp):
    """Run every shard's step kernel on one device and hand-gather the candidates."""
    rows, block, vocab = base.shape
    local = vocab // tp
    tiles = dspark_block_candidate_tiles(local)
    candidates = torch.empty(tp, rows, tiles, dtype=torch.int64, device=base.device)
    partials = torch.empty(tp, rows, tiles, dtype=torch.int64, device=base.device)
    out = torch.empty(rows, block, dtype=torch.int32, device=base.device)
    for step in range(block):
        for rank in range(tp):
            shard = slice(rank * local, (rank + 1) * local)
            dspark_block_greedy_step(
                base[:, :, shard].contiguous(),
                step,
                anchors,
                candidates,
                embedding,
                projection[shard].contiguous(),
                rank * local,
                local,
                partials[rank],
                out,
            )
        candidates.copy_(partials)
    dspark_block_greedy_resolve(candidates, out, block - 1)
    return out


@pytest.mark.parametrize("base_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("rows", "block", "vocab", "tp", "rank"),
    ((10, 5, 8 * 2048, 8, 256), (3, 4, 1000, 1, 32), (17, 3, 4096, 4, 64)),
)
def test_dspark_block_greedy_matches_the_full_vocabulary_argmax(
    rows: int,
    block: int,
    vocab: int,
    tp: int,
    rank: int,
    device: str,
    base_dtype: torch.dtype,
) -> None:
    torch.manual_seed(rows)
    embedding = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    projection = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    base = (torch.randn(rows, block, vocab, device=device) * 4).to(base_dtype)
    anchors = torch.randint(0, vocab, (rows,), device=device, dtype=torch.int32)

    out = _dspark_block_on_shards(base, anchors, embedding, projection, tp)

    expected = torch_dspark_block_greedy(base, anchors, embedding, projection)
    assert torch.equal(out.long(), expected)


def test_dspark_greedy_bf16_preserves_small_markov_bias_at_large_row_stride(
    device: str,
):
    if (
        torch.device(device).type != "cuda"
        or torch.cuda.mem_get_info()[0] < 6 * 1024**3
    ):
        pytest.skip("needs space for a 4 GiB allocation")
    vocab, rank = 512, 16
    base = torch.empty_strided(
        (2, 1, vocab), (1 << 31, vocab, 1), dtype=torch.bfloat16, device=device
    )
    base[0].zero_()
    base[0, 0, 4] = 2.0
    base[1].fill_(1.0)
    embedding = torch.ones(vocab, rank, device=device, dtype=torch.bfloat16)
    projection = torch.zeros_like(embedding)
    # Rounding the corrected logits back to BF16 would tie this row at 1.
    projection[7, 0] = 1.0 / 1024
    anchors = torch.zeros(2, dtype=torch.int32, device=device)
    tiles = dspark_block_candidate_tiles(vocab)
    candidates = torch.empty(1, 2, tiles, dtype=torch.int64, device=device)
    output = torch.empty(2, 1, dtype=torch.int32, device=device)
    dspark_block_greedy_step(
        base,
        0,
        anchors,
        candidates,
        embedding,
        projection,
        0,
        vocab,
        candidates[0],
        output,
    )
    dspark_block_greedy_resolve(candidates, output, 0)
    assert output[:, 0].tolist() == [4, 7]


def test_dspark_block_greedy_reads_strided_anchors(device: str) -> None:
    """The drafters hand over a column of their ``[rows, spec]`` token table.

    Every column of that table holds the row's bonus token, so a kernel that
    read the column as a contiguous vector would give rows after the first
    another row's anchor -- and a wrong bigram bias at step 0 -- while the
    first row, and any single-request batch, stayed correct.
    """
    torch.manual_seed(11)
    rows, block, vocab, rank, spec = 8, 3, 2048, 64, 6
    embedding = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    projection = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    base = torch.randn(rows, block, vocab, device=device) * 4
    table = torch.randint(0, vocab, (rows, 1), device=device, dtype=torch.int32)
    table = table.expand(rows, spec).contiguous()
    anchors = table[:, 0]
    assert anchors.stride(0) == spec

    out = _dspark_block_on_shards(base, anchors, embedding, projection, 2)

    expected = torch_dspark_block_greedy(
        base, anchors.contiguous(), embedding, projection
    )
    assert torch.equal(out.long(), expected)


def test_dspark_block_greedy_reads_rank_strided_candidates(device: str) -> None:
    """A gather padded to an even row count leaves a padding row after each
    rank's rows; the kernels must step over it, not read it as a candidate."""
    torch.manual_seed(5)
    rows, block, vocab, rank, tp = 3, 4, 4 * 1000, 32, 4
    local = vocab // tp
    tiles = dspark_block_candidate_tiles(local)
    embedding = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    projection = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    base = torch.randn(rows, block, vocab, device=device) * 4
    anchors = torch.randint(0, vocab, (rows,), device=device, dtype=torch.int32)
    # The padding row holds a key above every real candidate.
    padded = torch.full(
        (tp, rows + 1, tiles), (1 << 63) - 1, dtype=torch.int64, device=device
    )
    candidates = padded[:, :rows]
    partials = torch.empty(tp, rows, tiles, dtype=torch.int64, device=device)
    out = torch.empty(rows, block, dtype=torch.int32, device=device)
    for step in range(block):
        for shard_rank in range(tp):
            shard = slice(shard_rank * local, (shard_rank + 1) * local)
            dspark_block_greedy_step(
                base[:, :, shard].contiguous(),
                step,
                anchors,
                candidates,
                embedding,
                projection[shard].contiguous(),
                shard_rank * local,
                local,
                partials[shard_rank],
                out,
            )
        candidates.copy_(partials)
    dspark_block_greedy_resolve(candidates, out, block - 1)

    expected = torch_dspark_block_greedy(base, anchors, embedding, projection)
    assert torch.equal(out.long(), expected)


def test_dspark_block_greedy_breaks_ties_toward_the_lowest_token(device: str) -> None:
    """Rounded logits tie constantly; the winner must be the first maximum."""
    torch.manual_seed(1)
    vocab, rank = 4 * 700, 16
    embedding = torch.zeros(vocab, rank, device=device, dtype=torch.bfloat16)
    projection = torch.zeros(vocab, rank, device=device, dtype=torch.bfloat16)
    base = torch.randint(-3, 3, (6, 3, vocab), device=device).float()
    anchors = torch.zeros(6, device=device, dtype=torch.int64)

    out = _dspark_block_on_shards(base, anchors, embedding, projection, 4)

    assert torch.equal(out.long(), torch.argmax(base, dim=-1))
    # A shard's padding columns and its tokens past ``num_valid`` never win.
    tiles = dspark_block_candidate_tiles(vocab + 64)
    candidates = torch.empty(1, 6, tiles, dtype=torch.int64, device=device)
    padded = torch.full((6, 3, vocab + 64), 100.0, device=device)
    padded[:, :, :vocab] = base
    padded_projection = torch.zeros(vocab + 64, rank, device=device).to(torch.bfloat16)
    dspark_block_greedy_step(
        padded,
        0,
        anchors,
        candidates,
        embedding,
        padded_projection,
        0,
        vocab,
        candidates[0],
        out,
    )
    dspark_block_greedy_resolve(candidates, out, 0)
    assert torch.equal(out[:, 0].long(), torch.argmax(base[:, 0], dim=-1))


def test_dspark_block_greedy_clamps_out_of_range_anchors(device: str) -> None:
    vocab, rank, rows = 512, 16, 4
    embedding = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    projection = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    base = torch.randn(rows, 1, vocab, device=device)
    anchors = torch.tensor([-5, vocab + 9, 0, vocab - 1], device=device)

    out = _dspark_block_on_shards(base, anchors, embedding, projection, 1)

    expected = torch_dspark_block_greedy(
        base, anchors.clamp(0, vocab - 1), embedding, projection
    )
    assert torch.equal(out.long(), expected)


def test_dspark_block_greedy_rejects_mismatched_workspaces(device: str) -> None:
    vocab, rank, rows, block = 512, 16, 4, 2
    embedding = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    projection = torch.randn(vocab, rank, device=device).to(torch.bfloat16)
    base = torch.randn(rows, block, vocab, device=device)
    anchors = torch.zeros(rows, device=device, dtype=torch.int32)
    tiles = dspark_block_candidate_tiles(vocab)
    candidates = torch.empty(2, rows, tiles, dtype=torch.int64, device=device)
    partials = torch.empty(rows, tiles, dtype=torch.int64, device=device)
    out = torch.empty(rows, block, dtype=torch.int32, device=device)

    with pytest.raises(ValueError, match="candidates shape"):
        dspark_block_greedy_step(
            base,
            0,
            anchors,
            candidates[:, :, :-1],
            embedding,
            projection,
            0,
            vocab,
            partials,
            out,
        )
    with pytest.raises(ValueError, match="outside the block"):
        dspark_block_greedy_step(
            base,
            block,
            anchors,
            candidates,
            embedding,
            projection,
            0,
            vocab,
            partials,
            out,
        )
    with pytest.raises(ValueError, match="must be BF16"):
        dspark_block_greedy_step(
            base,
            0,
            anchors,
            candidates,
            embedding.float(),
            projection,
            0,
            vocab,
            partials,
            out,
        )
    with pytest.raises(ValueError, match="num_valid"):
        dspark_block_greedy_step(
            base,
            0,
            anchors,
            candidates,
            embedding,
            projection,
            0,
            vocab + 1,
            partials,
            out,
        )
    with pytest.raises(ValueError, match="output must be int32"):
        dspark_block_greedy_resolve(candidates, out.long(), 0)
    # A step that resolves candidates may not write its tiles over them.
    single = torch.empty(1, rows, tiles, dtype=torch.int64, device=device)
    dspark_block_greedy_step(
        base, 0, anchors, single, embedding, projection, 0, vocab, single[0], out
    )
    with pytest.raises(ValueError, match="must not overlap"):
        dspark_block_greedy_step(
            base, 1, anchors, single, embedding, projection, 0, vocab, single[0], out
        )


def _eighths(*shape: int, device: str) -> torch.Tensor:
    """BF16 multiples of 1/8 in [-1, 1]: their products and sums stay exact in FP32."""
    return (torch.randint(-8, 9, shape, device=device).float() / 8).to(torch.bfloat16)


def _markov_shard_logits_reference(base, previous, embedding, projection):
    previous = previous.long().clamp(0, embedding.shape[0] - 1)
    bias = torch.matmul(embedding[previous].float(), projection.float().T)
    return base + bias.to(base.dtype)


@pytest.mark.parametrize(
    ("rows", "columns", "rank"), ((5, 300, 512), (27, 2048, 64), (70, 448, 512))
)
def test_dspark_markov_shard_logits_matches_the_unfused_rounding(
    rows: int, columns: int, rank: int, device: str
) -> None:
    torch.manual_seed(rows)
    vocab = 1000
    embedding = _eighths(vocab, rank, device=device)
    projection = _eighths(columns, rank, device=device)
    base = _eighths(3, rows, columns, device=device)[1]
    table = torch.randint(0, vocab, (rows, 4), device=device, dtype=torch.int32)
    # Graph padding rows carry out-of-range tokens: both ends clamp.
    table[0, 2] = -5
    table[-1, 2] = vocab + 7
    out = torch.empty_like(base)

    dspark_markov_shard_logits(base, table[:, 2], embedding, projection, out)

    expected = _markov_shard_logits_reference(base, table[:, 2], embedding, projection)
    assert torch.equal(out, expected)


def test_dspark_markov_shard_logits_rounds_the_bias_before_the_add(
    device: str,
) -> None:
    # Random BF16 weights: only the FP32 accumulation order may differ, so
    # every logit lies within one BF16 rounding of the unfused one.
    torch.manual_seed(3)
    rows, columns, rank, vocab = 16, 640, 512, 4096
    embedding = (torch.randn(vocab, rank, device=device) * 0.05).to(torch.bfloat16)
    projection = (torch.randn(columns, rank, device=device) * 0.05).to(torch.bfloat16)
    base = torch.randn(rows, columns, device=device).to(torch.bfloat16)
    previous = torch.randint(0, vocab, (rows,), device=device)
    out = torch.empty_like(base)

    dspark_markov_shard_logits(base, previous, embedding, projection, out)

    expected = _markov_shard_logits_reference(base, previous, embedding, projection)
    torch.testing.assert_close(out, expected, rtol=2**-7, atol=2**-14)


def test_dspark_markov_shard_logits_rejects_mismatched_tensors(device: str) -> None:
    rows, columns, rank = 4, 256, 64
    embedding = _eighths(100, rank, device=device)
    projection = _eighths(columns, rank, device=device)
    base = _eighths(rows, columns, device=device)
    previous = torch.zeros(rows, dtype=torch.int32, device=device)
    out = torch.empty_like(base)
    with pytest.raises(ValueError, match="same 2D shape"):
        dspark_markov_shard_logits(base, previous, embedding, projection, out[:, 1:])
    with pytest.raises(ValueError, match="must be BF16"):
        dspark_markov_shard_logits(
            base.float(), previous, embedding, projection, out.float()
        )
    with pytest.raises(ValueError, match="projection must be"):
        dspark_markov_shard_logits(base, previous, embedding, projection[1:], out)
    with pytest.raises(ValueError, match="previous must be"):
        dspark_markov_shard_logits(base, previous[1:], embedding, projection, out)


def test_gumbel_generic_keeps_the_top_k_across_vocab_blocks(device: str) -> None:
    # The kernel scans the vocab in 2048-wide blocks and inserts only a row's
    # top-k candidates per block: the top-k spread over several blocks, with
    # ties, must still be the set it samples from.
    rows, vocab_size = 4, 3 * 2048 + 5
    logits = torch.zeros((rows, vocab_size), dtype=torch.float32, device=device)
    peaks = (100, 2100, 4200, 6146)  # one per block, the last in the tail
    logits[:, list(peaks)] = 20.0
    logits[:, 4300] = 20.0  # ties the third block's peak
    req_pool_indices = torch.arange(rows, dtype=torch.int32, device=device)
    top_k_pool = torch.tensor([1, 2, 3, 5], dtype=torch.int32, device=device)
    temperature_pool = torch.ones(rows, dtype=torch.float32, device=device)
    top_p_pool = torch.ones(rows, dtype=torch.float32, device=device)
    seed_pool = torch.arange(11, 11 + rows, dtype=torch.int64, device=device)
    offsets_pool = torch.zeros(rows, dtype=torch.int64, device=device)
    out = torch.empty((rows,), dtype=torch.int32, device=device)

    allowed = (
        {100},  # greedy: the lowest id among the tied maxima
        {100, 2100},
        {100, 2100, 4200},
        {100, 2100, 4200, 4300, 6146},
    )
    for offset in range(8):
        offsets_pool.fill_(offset)
        tokens = gumbel_sample_from_pools_generic(
            logits,
            req_pool_indices,
            temperature_pool,
            top_k_pool,
            top_p_pool,
            seed_pool,
            offsets_pool,
            out,
        ).tolist()
        for row, token in enumerate(tokens):
            assert token in allowed[row], (row, token)
