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

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import (
    DSADecodeTopKConfig,
    dsa_decode_topk,
    dsa_plan,
    dsa_quantize_index_query_mxfp4,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cuda.throwaway_decode import module
from utils import assert_no_cute_compile, assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)},
    reason="Requires Blackwell MXFP4 MMA",
)


def _verify(scores, seq, table, out, lens):
    visibility = (
        (seq[:, None] + torch.arange(-5, 1, device="cuda")).flatten().clamp_min(0)
    )
    torch.testing.assert_close(lens.long(), visibility.clamp_max(2048))
    valid = torch.arange(2048, device="cuda") < lens[:, None]
    assert (out[~valid] == -1).all()
    assert (out[valid] >= 0).all()
    inverse = table.argsort(dim=1).repeat_interleave(6, 0)
    pos = inverse.gather(1, out.clamp_min(0).long() // 64) * 64 + out % 64
    assert ((pos < visibility[:, None]) | ~valid).all()
    ordered = pos.masked_fill(~valid, scores.shape[1]).sort(1).values
    assert ((ordered[:, 1:] > ordered[:, :-1]) | ~valid[:, 1:]).all()
    chosen = scores.gather(1, pos).masked_fill(~valid, -torch.inf)
    mask = torch.arange(scores.shape[1], device="cuda") >= visibility[:, None]
    expected = scores.masked_fill(mask, -torch.inf).topk(2048).values
    torch.testing.assert_close(
        chosen.sort(1, descending=True).values, expected, atol=0, rtol=0
    )


def _cache(pages):
    keys = torch.randn(pages * 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    values, scales = dsa_quantize_index_query_mxfp4(keys)
    return torch.cat(
        (values.view(pages, -1), scales.view(torch.uint8).view(pages, -1)), dim=1
    ).view(-1, 68)


def _decode_config():
    return DSADecodeTopKConfig(
        page_size=64,
        index_heads=32,
        head_dim=128,
        topk=2048,
        q_dtype=torch.uint8,
        weights_dtype=torch.bfloat16,
        logits_dtype=torch.bfloat16,
        slot_order="selection",
        batch_invariant=False,
        forced_initial_local=False,
        topk_layout="global_slots",
        index_k_format="mxfp4",
        index_k_layout="packed",
    )


@pytest.mark.parametrize("pages", [1, 31, 32])
def test_short_page_table_selects_every_causal_slot(pages):
    width = pages * 64
    seq = torch.tensor([0, 3, width], device="cuda", dtype=torch.int32)
    table = torch.arange(pages, device="cuda", dtype=torch.int32).flip(0)
    table = table.repeat(len(seq), 1)
    rows = (seq[:, None] + seq.new_tensor(range(-5, 1))).clamp_min(0)
    plan = dsa_plan(
        config=_decode_config(), seq_lens_2d=rows, solution="cuda_throwaway"
    )
    q, scales = dsa_quantize_index_query_mxfp4(
        torch.ones(rows.numel(), 32, 128, device="cuda", dtype=torch.bfloat16)
    )
    padded = table.new_full((rows.numel(), 2049), -2)
    out, lens = dsa_decode_topk(
        q,
        torch.ones(rows.numel(), 32, device="cuda", dtype=torch.bfloat16),
        seq,
        table,
        plan=plan,
        q_scales=scales,
        softmax_scale=1.0,
        index_k_cache=_cache(pages),
        seq_lens_2d=rows,
        out=padded[:, :2048],
    )
    pos = torch.arange(2048, device="cuda")
    expected = (pages - 1 - pos // 64) * 64 + pos % 64
    assert torch.equal(lens, rows.flatten())
    assert torch.equal(out, torch.where(pos < lens[:, None], expected, -1))
    assert torch.equal(out, padded[:, :-1])
    assert (padded[:, -1] == -2).all()


def test_negative_nan_tail_does_not_publish_padding():
    pages = 132
    scores = torch.full((6, pages * 64), -1, dtype=torch.int16, device="cuda")
    table = torch.arange(pages, device="cuda", dtype=torch.int32)[None, :]
    seq = table.new_tensor([pages * 64 - 1])
    out = table.new_full((6, 2048), -1)
    lens = table.new_empty(6)
    module().select_slots(
        scores.view(torch.bfloat16), seq, table, out, lens, current_platform().sm_count
    )
    ends = seq + seq.new_tensor(range(-5, 1))
    assert (lens == 2048).all()
    assert ((out >= 0) & (out < ends[:, None])).all()
    assert (out.sort(1).values.diff(dim=1) > 0).all()


@pytest.mark.parametrize("batch", [2, 5, 8, 16, 21, 32, 64])
def test_paged_six_token_decode_replay(batch):
    import deep_gemm

    pages = 2049
    n = pages * 64
    torch.manual_seed(12)
    table = torch.rand(batch, pages, device="cuda").argsort(1).int()
    seq = torch.full((batch,), n, device="cuda", dtype=torch.int32)
    q, scales = dsa_quantize_index_query_mxfp4(
        torch.randn(batch * 6, 32, 128, device="cuda", dtype=torch.bfloat16)
    )
    weights = torch.randn(batch * 6, 32, device="cuda", dtype=torch.bfloat16)
    cache = _cache(pages)
    scores = torch.empty(batch * 6, n, device="cuda", dtype=torch.bfloat16)
    out = table.new_empty(batch * 6, 2048)
    lens = table.new_empty(batch * 6)

    config = _decode_config()
    rows = (seq[:, None] + seq.new_tensor(range(-5, 1))).clamp_min(0)
    plan = dsa_plan(config=config, seq_lens_2d=rows, solution="cuda_throwaway")
    assert plan.solution == "cuda_throwaway"

    def run():
        module().paged_scores(
            q, scales, cache, weights, seq, table, scores, plan.schedule
        )
        return dsa_decode_topk(
            q,
            weights,
            seq,
            table,
            softmax_scale=1.0,
            index_k_cache=cache,
            q_scales=scales,
            plan=plan,
            seq_lens_2d=rows,
            out=out,
            lens_out=lens,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    limits = [0, 1, 6, 2048, 2049, 2054, 4095, 65283, n - 1, n]
    for step in range(4):
        if step:
            seq.copy_(
                seq.new_tensor(
                    [limits[(j + step - 1) % len(limits)] for j in range(batch)]
                )
            )
            table.copy_(table.flip(1))
            weights.normal_()
        if step == 2:
            seq.fill_(2048)
        if step == 3:
            weights.zero_()
            seq[::3] = 0
            seq[1::3] = 2049
        scores.fill_(-torch.inf)
        out.fill_(-2)
        ends = (seq[:, None] + seq.new_tensor(range(-5, 1))).clamp_min(0).reshape(-1, 1)
        rows.copy_(ends.view(batch, 6))
        dsa_plan(config=config, seq_lens_2d=rows, solution="cuda_throwaway", out=plan)
        graph.replay()
        reference = dsa_plan(config=config, seq_lens_2d=rows, solution="deep_gemm")
        ref = deep_gemm.fp8_fp4_paged_mqa_logits(
            (q.view(torch.int8).unsqueeze(1), scales.unsqueeze(1)),
            cache.view(-1, 64, 1, 68),
            weights,
            ends,
            table.repeat_interleave(6, dim=0),
            reference.schedule,
            n,
            indices=torch.arange(
                batch, device="cuda", dtype=torch.int32
            ).repeat_interleave(6),
        )
        live = torch.arange(n, device="cuda") < ends
        if seq.max() <= 2048:
            assert scores.isneginf().all()
        else:
            torch.testing.assert_close(scores[live], ref[live], atol=0, rtol=0)
        _verify(ref, seq, table, out, lens)
    with assert_no_cute_compile(), assert_no_triton_compile():
        run()


def test_decode_short_row_pairs_replay():
    sms = current_platform().sm_count
    batch = (sms + 5) // 6
    pages = 132
    table = torch.rand(batch, pages, device="cuda").argsort(1).int()
    scores = torch.randn(batch * 6, pages * 64, device="cuda", dtype=torch.bfloat16)
    seq = table.new_full((batch,), 8192)
    out = table.new_empty(batch * 6, 2048)
    lens = table.new_empty(batch * 6)
    selector = module()
    selector.select_slots(scores, seq, table, out, lens, sms)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selector.select_slots(scores, seq, table, out, lens, sms)

    limits = [0, 3, 2048, 2049, 2053, 8191, 8192, 8193, 8197, 8198]
    for shift in (0, 1, 5):
        seq.copy_(
            seq.new_tensor([limits[(i + shift) % len(limits)] for i in range(batch)])
        )
        table.copy_(table.flip(1))
        scores.normal_()
        out.fill_(-2)
        lens.fill_(-2)
        graph.replay()
        _verify(scores, seq, table, out, lens)


def test_decode_far_page_address():
    page = (1 << 31) // 4352 + 1
    far = torch.empty(((page + 1) * 64, 68), device="cuda", dtype=torch.uint8)
    far[-64:].copy_(_cache(1))
    table = torch.full((1, 1), page, device="cuda", dtype=torch.int32)
    seq = table.new_full((1,), 64)
    q, scales = dsa_quantize_index_query_mxfp4(
        torch.randn(6, 32, 128, device="cuda", dtype=torch.bfloat16)
    )
    weights = torch.ones(6, 32, device="cuda", dtype=torch.bfloat16)
    ref = weights.new_zeros((6, 64))
    obs = torch.zeros_like(ref)
    schedule = table.new_tensor([[0, 0], [1, 0]])
    module().paged_scores(q, scales, far, weights, seq, table, obs, schedule)
    module().paged_scores(
        q,
        scales,
        far[-64:],
        weights,
        seq,
        table.zero_(),
        ref,
        schedule,
    )
    torch.testing.assert_close(obs, ref, atol=0, rtol=0)


@pytest.mark.parametrize("batch", [2, 4, 6, 8, 16, 21, 32, 64])
def test_decode_selector_exact_with_ties_and_outliers(batch):
    pages = 4096
    width = pages * 64
    table = torch.rand(batch, pages, device="cuda").argsort(1).int()
    seq = table.new_full((batch,), width - 3)
    scores = torch.empty(batch * 6, width, device="cuda", dtype=torch.bfloat16)
    out = table.new_full((batch * 6, 2048), -2)
    lens = table.new_full((batch * 6,), -2)
    torch.manual_seed(101)
    scores.uniform_(-8, -1)
    # Exercise a cutoff across zero, more equal scores than fit in the
    # shortlist, and high scores beyond the last causal token.
    scores[::4, :2050] = 1
    scores[1::4].zero_()
    scores[1::4, 100:1400] = 4
    scores[2::4, ::128] = 40
    # Split the winning positions across distant sampling strata.
    scores[3::4, :1024] = 12
    scores[3::4, -1100:-10] = 8
    scores[:, -3:] = 128
    module().select_slots(scores, seq, table, out, lens, current_platform().sm_count)
    _verify(scores, seq, table, out, lens)


@pytest.mark.parametrize("batch", [21, 64])
def test_decode_selector_skewed_candidates(batch):
    pages = 4096
    width = pages * 64
    torch.manual_seed(47)
    table = torch.rand(batch, pages, device="cuda").argsort(1).int()
    seq = table.new_full((batch,), width)
    scores = torch.rand(batch * 6, width, device="cuda", dtype=torch.bfloat16)
    out = table.new_full((batch * 6, 2048), -2)
    lens = table.new_full((batch * 6,), -2)

    # Concentrate candidates in one lane group and put the winners at the end.
    for offset in (0, 8, 16, 24):
        scores[:, offset::32] = 2
        scores[:, width - 65536 + offset :: 32] = 4
        module().select_slots(
            scores, seq, table, out, lens, current_platform().sm_count
        )
        _verify(scores, seq, table, out, lens)
        scores.uniform_()


@pytest.mark.parametrize("batch", [14, 18, 20])
def test_selector_replays_mixed_lengths_in_physical_row_order(batch):
    torch.manual_seed(802)
    pages = 8193
    width = pages * 64
    table = torch.rand(batch, pages, device="cuda").argsort(1).int()
    seq = table.new_full((batch,), width)
    scores = torch.randn(batch * 6, width, device="cuda", dtype=torch.bfloat16)
    out = table.new_full((batch * 6, 2048), -2)
    lens = table.new_full((batch * 6,), -2)
    kernels = module()
    sm_count = current_platform().sm_count
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.select_slots(scores, seq, table, out, lens, sm_count)

    mixed = seq.new_tensor([6, 65536, 65537, 262144, 262145, width, 8200, 2048])
    lengths = mixed.repeat(3)[:batch]
    for current in (seq.clone(), lengths, lengths.flip(0)):
        seq.copy_(current)
        lens.fill_(-2)
        out.fill_(-2)
        graph.replay()
        _verify(scores, seq, table, out, lens)
