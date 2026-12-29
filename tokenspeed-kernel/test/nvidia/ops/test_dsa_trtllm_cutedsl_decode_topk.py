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

"""Blackwell TRT-LLM CuTe DSL paged MQA logits (MXFP4 & FP8) decode top-k tests."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from utils import assert_no_cute_compile, is_nvidia

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")

from tokenspeed_kernel import platform  # noqa: E402

if not (
    platform.ArchVersion(10, 0)
    <= platform.current_platform().arch_version
    <= platform.ArchVersion(10, 7)
):
    pytest.skip("requires Blackwell/Rubin (SM100-SM107)", allow_module_level=True)

from ops import test_attention_dsa  # noqa: E402
from tokenspeed_kernel.ops.attention import dsa as dsa_ops  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa import trtllm_cutedsl  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (  # noqa: E402
    quantize_index_query_weights,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (  # noqa: E402
    cache_pack,
    cache_unpack,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import (  # noqa: E402
    UNIT_UE8M0_X4,
    encode_index_k_scale,
    index_k_scale_ue8m0,
    round_index_k_scale,
)
from tokenspeed_kernel.thirdparty.cute_dsl import (  # noqa: E402
    paged_mqa_logits as paged_mqa,
)

_PAGE, _DIM, _SCALE = 64, 128, 0.0123


def _mxfp4_plane(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    packed = cache_pack(keys, "index", None).view(-1, _PAGE, 68)
    pages = torch.cat(
        (
            packed[:, :, :64].reshape(-1, _PAGE * 64),
            packed[:, :, 64:].reshape(-1, _PAGE * 4),
        ),
        dim=1,
    ).contiguous()
    return pages.view(-1, 68), cache_unpack(packed.view(-1, 68), "index", None).float()


def _mxfp4_query(
    tokens: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn(tokens, heads, _DIM, device="cuda", dtype=torch.bfloat16) * 3
    codes, scales = dsa_ops.dsa_quantize_index_query_mxfp4(q)
    packed = cache_pack(q.reshape(-1, _DIM), "index", None)
    values = cache_unpack(packed, "index", None).float().view(tokens, heads, _DIM)
    return codes, scales, values


def _reference_scores(values, weights, keys):
    dots = torch.einsum("thd,nd->thn", values, keys)
    return _SCALE * (torch.relu(dots) * weights[:, :, None]).sum(1)


def _assert_deep_gemm_scores(scores, q, scales, plane, weights, rows, table):
    """Compare every causal logit before Top-K can hide rounding differences."""
    import deep_gemm

    reqs, q_len = rows.shape
    lengths = rows.reshape(-1, 1)
    req_ids = torch.arange(reqs, device="cuda", dtype=torch.int32).repeat_interleave(
        q_len
    )
    plan = deep_gemm.get_paged_mqa_logits_metadata(
        lengths, _PAGE, deep_gemm.get_num_sms(), indices=req_ids
    )
    capacity = table.shape[1] * _PAGE
    reference = deep_gemm.fp8_fp4_paged_mqa_logits(
        (q.unsqueeze(1), scales.unsqueeze(1)),
        plane.view(-1, _PAGE, 1, plane.shape[-1]),
        weights,
        lengths,
        table.repeat_interleave(q_len, dim=0).contiguous(),
        plan,
        capacity,
        indices=req_ids,
    )
    visible = rows - torch.arange(q_len - 1, -1, -1, device="cuda")
    mask = torch.arange(capacity, device="cuda") < visible.reshape(-1, 1)
    torch.testing.assert_close(
        scores[:, :capacity][mask], reference[:, :capacity][mask], rtol=0, atol=0
    )


def _assert_same_selection(
    got_slots: torch.Tensor,
    got_lens: torch.Tensor,
    want_slots: torch.Tensor,
    want_lens: torch.Tensor,
) -> None:
    torch.testing.assert_close(got_lens, want_lens, rtol=0, atol=0)
    for row in range(got_slots.shape[0]):
        n = int(got_lens[row])
        torch.testing.assert_close(
            got_slots[row, :n].sort().values,
            want_slots[row, :n].sort().values,
            rtol=0,
            atol=0,
        )
        assert (got_slots[row, n:] == -1).all()


@pytest.mark.parametrize("num_atoms,next_n_atom", [(1, 6), (2, 4)])
def test_schedule_matches_flattened_splits(num_atoms: int, next_n_atom: int) -> None:
    """Every CTA boundary, including idle CTAs, must name the next live split."""
    sms = platform.current_platform().sm_count
    arch = trtllm_cutedsl._trtllm_arch_tag()
    pattern = [0, 1, 4, 5, 255, 256, 257, 0, 513, 4097, 0]
    schedule = None
    for count in (1, 31, 32, 33, 65, 8192, 8193, 16384, 16385, 32771):
        # A strided last column, as passed by the grouped decode planner.
        lengths = [pattern[i % len(pattern)] for i in range(count)]
        rows = torch.zeros((count, 8), dtype=torch.int32, device="cuda")
        rows[:, -1] = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        schedule = paged_mqa.compute_paged_mqa_schedule(
            rows[:, -1],
            num_sms=sms,
            num_atoms=num_atoms,
            next_n_atom=next_n_atom,
            skip_scoring_up_to=0,
            enable_pdl=platform.pdl_enabled(),
            arch=arch,
            out=schedule,
        )

        # Enumerate the work directly, independent of the GPU scan and search.
        work = []
        for request, length in enumerate(lengths):
            for atom in range(num_atoms):
                visible = max(0, length - (num_atoms - 1 - atom) * next_n_atom)
                for split in range(0, visible, paged_mqa.SPLIT_KV):
                    work.append(
                        [request * num_atoms + atom, split // paged_mqa.SPLIT_KV]
                    )
        quota, extra = divmod(len(work), sms)
        work.append([count * num_atoms, 0])
        expected = [work[i * quota + min(i, extra)] for i in range(sms + 1)]
        assert schedule.tolist() == expected


def test_large_schedule_replays_with_empty_rows_and_int64_work() -> None:
    """The batch can exceed the prefix table and its total work can exceed int32."""
    count = 16385
    sms = platform.current_platform().sm_count
    lengths = torch.zeros(count, dtype=torch.int32, device="cuda")
    kwargs = dict(
        num_sms=sms,
        num_atoms=1,
        next_n_atom=6,
        skip_scoring_up_to=2048,
        enable_pdl=platform.pdl_enabled(),
        arch=trtllm_cutedsl._trtllm_arch_tag(),
    )
    out = paged_mqa.compute_paged_mqa_schedule(lengths[:1], **kwargs)
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        refreshed = paged_mqa.compute_paged_mqa_schedule(lengths, out=out, **kwargs)
    assert refreshed is out
    for length in (1 << 26, 0, 2048, 2049, 200000):
        lengths.fill_(length)
        graph.replay()
        splits = (length + paged_mqa.SPLIT_KV - 1) // paged_mqa.SPLIT_KV
        if length <= 2048:
            splits = 0
        quota, extra = divmod(count * splits, sms)
        expected = [
            list(divmod(i * quota + min(i, extra), splits)) if splits else [count, 0]
            for i in range(sms + 1)
        ]
        assert out.tolist() == expected

    # A single long request on a later lane must reactivate scoring.
    lengths.zero_()
    lengths[-1] = 2049
    graph.replay()
    assert out[0].tolist() == [count - 1, 0]


@pytest.mark.parametrize("fmt", ["fp8_scaled", "mxfp4"])
def test_large_kvp_batch_keeps_the_trtllm_scorer(fmt):
    # All requests can share one physical page. Planning reads only lengths.
    count = 8193
    lengths = torch.full((count, 1), _PAGE, dtype=torch.int32, device="cuda")
    pages = dsa_ops.DSAIndexCandidatePages(
        None, torch.zeros_like(lengths), torch.zeros_like(lengths), lengths, 1
    )
    packed = fmt == "mxfp4"
    q = torch.empty(
        (1, 32, 64 if packed else 128),
        device="cuda",
        dtype=torch.uint8 if packed else torch.bfloat16,
    ).expand(count, -1, -1)
    weights = torch.empty((count, 32), device="cuda", dtype=torch.bfloat16)
    plane = torch.empty(
        (_PAGE, 68 if packed else 132), device="cuda", dtype=torch.uint8
    )
    plan = dsa_ops.plan_dsa_decode_index_candidates(
        q,
        weights,
        plane,
        pages,
        page_size=_PAGE,
        topk=2048,
        logits_dtype=torch.bfloat16,
        index_k_format=fmt,
    )
    assert plan.kernel_plan.spec.solution == "trtllm_cutedsl"
    assert plan.schedule[0].tolist() == [0, 0]
    assert plan.schedule[-1].tolist() == [count, 0]


def test_mxfp4_multicast_grid_preserves_logits() -> None:
    """Compare the two local MQA schedules before any cross-rank exchange."""
    torch.manual_seed(710)
    reqs, group, width = 16, 6, 40 * 1024
    rows, columns = reqs * group, width // _PAGE
    q, scales, _ = _mxfp4_query(rows, 32)
    weights = torch.rand((rows, 32), device="cuda", dtype=torch.bfloat16)
    plane, _ = _mxfp4_plane(
        torch.randn((width, _DIM), device="cuda", dtype=torch.bfloat16)
    )
    table = torch.rand(reqs, columns, device="cuda").argsort(dim=1).int()
    physical = table.repeat_interleave(group, dim=0)
    positions = torch.arange(columns, device="cuda", dtype=torch.int32).expand_as(
        physical
    )
    lengths = torch.full((rows, 1), width, device="cuda", dtype=torch.int32)
    pages = dsa_ops.DSAIndexCandidatePages(None, physical, positions, lengths, group)

    def score():
        plan = dsa_ops.plan_dsa_decode_index_candidates(
            q,
            weights,
            plane,
            pages,
            page_size=_PAGE,
            topk=2048,
            logits_dtype=weights.dtype,
            index_k_format="mxfp4",
        )
        ordinary = plan.schedule
        reduced = plan.multicast_trt_schedule
        assert plan.schedule is ordinary and plan.multicast_trt_schedule is reduced
        if platform.current_platform().sm_count == 152:
            assert ordinary.shape == (153, 2) and reduced.shape == (151, 2)
        else:
            assert reduced is ordinary
        return tuple(
            trtllm_cutedsl._trtllm_candidate_logits(
                q,
                weights,
                plane,
                pages,
                query_group_size=group,
                page_size=_PAGE,
                softmax_scale=1.0,
                logits_dtype=weights.dtype,
                q_scales=scales,
                schedule=schedule,
            )
            for schedule in (ordinary, reduced)
        )

    score()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        reference, actual = score()
    for length in (width - 513, width):
        lengths.fill_(length)
        graph.replay()
        assert torch.isfinite(actual[:, :length]).all()
        assert torch.equal(reference[:, :length], actual[:, :length])


@pytest.mark.parametrize(
    "fmt,width,logits_dtype",
    [
        ("mxfp4", 6, torch.bfloat16),
        ("mxfp4", 8, torch.bfloat16),
        ("mxfp4", 8, torch.float32),
        ("fp8_scaled", 8, torch.float32),
    ],
)
def test_paged_logits_reuse_stages_across_queries(
    fmt: str, width: int, logits_dtype: torch.dtype
) -> None:
    """Exercise odd and even KV tile counts, empty rows and query changes in two CTAs."""
    arch = trtllm_cutedsl._trtllm_arch_tag()
    sms, heads, pages = 2, 32, 72
    lengths = torch.tensor(
        [0, 4353, 0, 1, 257, 513, 4, 128, 0, 17, 1025, 0],
        device="cuda",
        dtype=torch.int32,
    )
    rows = lengths.numel() * width
    pool = lengths.numel() * pages
    table = torch.arange(pool, dtype=torch.int32, device="cuda").view(-1, pages)
    schedule = paged_mqa.compute_paged_mqa_schedule(
        lengths,
        num_sms=sms,
        num_atoms=1,
        next_n_atom=width,
        skip_scoring_up_to=0,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
    )
    # Power-of-two operands make every visible dot product exact. Change
    # both the KV data and its scales on stage reuse, and Q scales per row.
    page = torch.arange(pool, dtype=torch.int32, device="cuda")
    row = torch.arange(rows, dtype=torch.int32, device="cuda")
    q_exp = -(row % 5)
    k_exp = -(page % 7)
    k_code = page % 5
    # E2M1 nibbles 1..5 encode 0.5, 1, 1.5, 2, 3.
    k_values = torch.tensor([0.5, 1, 1.5, 2, 3], device="cuda")[k_code]
    q_values = torch.exp2(q_exp.float())
    expected_k = k_values * torch.exp2(k_exp.float())
    if fmt == "mxfp4":
        q = torch.full((rows, heads, _DIM // 2), 0x22, dtype=torch.uint8, device="cuda")
        q_scales = ((q_exp + 127) * 0x01010101)[:, None].expand(-1, heads).contiguous()
        data = ((k_code + 1) * 0x11).byte()[:, None].expand(-1, _PAGE * _DIM // 2)
    else:
        q = (
            q_values[:, None, None]
            .expand(-1, heads, _DIM)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        data = (
            k_values.to(torch.float8_e4m3fn)
            .view(torch.uint8)[:, None]
            .expand(-1, _PAGE * _DIM)
        )
    scales = (k_exp + 127).byte()[:, None].expand(-1, _PAGE * 4)
    kv = torch.cat((data, scales), dim=1)
    weights = torch.ones((rows, heads), dtype=logits_dtype, device="cuda")
    options = dict(
        page_size=_PAGE,
        q_len_per_req=width,
        max_seq_len=pages * _PAGE,
        logits_dtype=weights.dtype,
        num_sms=sms,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
        schedule_meta=schedule,
    )
    visible = lengths[:, None] + torch.arange(1 - width, 1, device="cuda")
    valid = torch.arange(pages * _PAGE, device="cuda")[None, :] < visible.reshape(-1, 1)
    for shift in (0, 1, 9, 27):
        blocks = table.roll(shift, dims=1)
        if fmt == "mxfp4":
            scores = paged_mqa.fp4_paged_mqa_logits(
                q, q_scales, kv, weights, blocks, lengths, num_atoms=1, **options
            )
        else:
            scores = paged_mqa.fp8_paged_mqa_logits(
                q, kv, weights, blocks, lengths, kv_scale_is_ue8m0=True, **options
            )
        keys = (
            expected_k[blocks]
            .repeat_interleave(_PAGE, dim=1)
            .repeat_interleave(width, dim=0)
        )
        reference = (heads * _DIM) * q_values[:, None] * keys
        torch.testing.assert_close(
            scores[valid].float(), reference[valid], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "fmt,heads",
    [
        ("mxfp4", 32),
        ("mxfp4", 64),
        ("fp8_scaled", 16),
        ("fp8_scaled", 32),
        ("fp8_scaled", 64),
    ],
)
def test_default_decode_plan_and_scorer_across_widths(fmt: str, heads: int) -> None:
    if (
        heads == 64
        and fmt == "mxfp4"
        and platform.current_platform().arch_version > platform.ArchVersion(10, 3)
    ):
        pytest.skip("DeepGEMM MXFP4 is registered only through SM103")
    expected = "trtllm_cutedsl" if heads == 32 else "deep_gemm"
    for dtype in (torch.float32, torch.bfloat16):
        config = dsa_ops.DSADecodeTopKConfig(
            page_size=_PAGE,
            index_heads=heads,
            head_dim=_DIM,
            topk=2048,
            index_k_format=fmt,
            index_k_layout="packed",
            logits_dtype=dtype,
            q_dtype=torch.uint8 if fmt == "mxfp4" else torch.bfloat16,
            weights_dtype=dtype if fmt == "mxfp4" else torch.bfloat16,
            slot_order="selection",
            batch_invariant=False,
            forced_initial_local=False,
            topk_layout="global_slots",
        )
        plan = None
        address = None
        lengths = torch.tensor([65, 1024, 2500], dtype=torch.int32, device="cuda")
        for width in (*range(1, 9), 1, 8):
            rows = lengths[:, None].expand(-1, width).contiguous()
            refreshed = dsa_ops.dsa_plan(seq_lens_2d=rows, out=plan, config=config)
            assert refreshed.solution == expected
            if plan is not None:
                assert refreshed is plan
            plan = refreshed
            if heads == 32:
                if address is None:
                    address = plan.schedule.data_ptr()
                assert plan.schedule.data_ptr() == address
                assert plan.shape == (lengths.numel(), width)


@pytest.mark.parametrize("fmt", ["mxfp4", "fp8_scaled"])
@pytest.mark.parametrize(
    "width,pages,topk", [(6, 3, 512), (8, 32, 2048), (1, 4096, 2048), (6, 4096, 2048)]
)
def test_short_decode_maps_all_visible_keys(fmt, width, pages, topk):
    end = min(pages * _PAGE, topk)
    logits_dtype = torch.float32 if pages * _PAGE > topk else torch.bfloat16
    lengths = torch.tensor([0, 3, 67, end], dtype=torch.int32, device="cuda")
    rows = lengths.numel() * width
    row_bytes = 68 if fmt == "mxfp4" else 132
    plane = torch.zeros((pages * _PAGE, row_bytes), dtype=torch.uint8, device="cuda")
    table = torch.arange(pages, dtype=torch.int32, device="cuda").flip(0)
    table = table.expand(lengths.numel(), -1).contiguous()
    if fmt == "mxfp4":
        q, scales, _ = _mxfp4_query(rows, 32)
    else:
        q = torch.randn(rows, 32, _DIM, device="cuda", dtype=torch.bfloat16)
        scales = None
    ends = lengths[:, None].expand(-1, width).contiguous()
    decode_config = dsa_ops.DSADecodeTopKConfig(
        index_heads=32,
        head_dim=_DIM,
        page_size=_PAGE,
        topk=topk,
        index_k_format=fmt,
        index_k_layout="packed",
        logits_dtype=logits_dtype,
        q_dtype=q.dtype,
        weights_dtype=logits_dtype,
        batch_invariant=False,
        slot_order="selection",
        forced_initial_local=False,
        topk_layout="global_slots",
    )
    plan = dsa_ops.dsa_plan(
        config=decode_config, seq_lens_2d=ends, solution="trtllm_cutedsl"
    )
    # Every CTA starts at the end sentinel, even with a large page table.
    assert (plan.schedule[:, 0] == lengths.numel()).all()
    out = torch.empty((rows, topk + 1), device="cuda", dtype=torch.int32)[:, :topk]
    lens_out = torch.empty(rows, device="cuda", dtype=torch.int32)
    slots, counts = dsa_ops.dsa_decode_topk(
        q,
        torch.ones(rows, 32, dtype=logits_dtype, device="cuda"),
        lengths,
        table,
        softmax_scale=_SCALE,
        index_k_cache=plane,
        q_scales=scales,
        seq_lens_2d=ends.view(-1, 1),
        plan=plan,
        out=out,
        lens_out=lens_out,
    )
    assert slots.data_ptr() == out.data_ptr()
    assert counts.data_ptr() == lens_out.data_ptr()
    vis = (ends - width + 1 + torch.arange(width, device="cuda")).clamp_min(0).flatten()
    assert torch.equal(counts, vis)
    pos = torch.arange(topk, device="cuda")
    expected = (pages - 1 - pos // _PAGE) * _PAGE + pos % _PAGE
    assert torch.equal(slots, torch.where(pos < vis[:, None], expected, -1))


@pytest.mark.parametrize("q_len", range(1, 9))
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_mxfp4_decode_topk_matches_reference_and_deep_gemm(
    q_len: int, logits_dtype: torch.dtype
) -> None:
    heads = 32
    torch.manual_seed(100 + heads + q_len)
    # Mix zero (padded graph row), short (< q_len), non-page-aligned, non-256-aligned.
    seq_lens = torch.tensor(
        [0, 1, 3, 63, 64, 129, 777, 2500, 2048, 2049, 4100],
        device="cuda",
        dtype=torch.int32,
    )
    reqs = seq_lens.numel()
    max_seq = int(seq_lens.max().item())
    npages = (max_seq + _PAGE - 1) // _PAGE
    pool = reqs * npages + 8
    plane, keys = _mxfp4_plane(
        torch.randn(pool * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    table = torch.randint(0, pool, (reqs, npages), device="cuda", dtype=torch.int32)
    # Plant invalid page IDs past each row's valid pages to prove no OOB table reads.
    table_sentinel = table.clone()
    for r in range(reqs):
        vp = (int(seq_lens[r]) + _PAGE - 1) // _PAGE
        if vp < npages:
            table_sentinel[r, vp:] = -999999

    q, q_scales, values = _mxfp4_query(reqs * q_len, heads)
    weights = torch.randn(reqs * q_len, heads, device="cuda", dtype=torch.float32)
    if logits_dtype == torch.bfloat16:
        weights = weights.to(torch.bfloat16)
    seq_lens_2d = seq_lens.repeat_interleave(q_len).view(reqs, q_len).contiguous()

    config = dsa_ops.DSADecodeTopKConfig(
        batch_invariant=False,
        slot_order="selection",
        topk_layout="global_slots",
        forced_initial_local=False,
        page_size=_PAGE,
        index_k_format="mxfp4",
        index_k_layout="packed",
        index_heads=heads,
        head_dim=_DIM,
        topk=2048,
        logits_dtype=logits_dtype,
        q_dtype=q.dtype,
        weights_dtype=weights.dtype,
    )
    plan_trt = dsa_ops.dsa_plan(
        seq_lens_2d=seq_lens_2d,
        config=config,
    )
    assert plan_trt.solution == "trtllm_cutedsl"

    got_slots, got_lens = dsa_ops.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        table_sentinel,
        softmax_scale=_SCALE,
        index_k_cache=plane,
        q_scales=q_scales,
        seq_lens_2d=seq_lens_2d.reshape(-1, 1),
        plan=plan_trt,
    )
    # Direct score check against FP32 dequantized reference.
    arch = trtllm_cutedsl._trtllm_arch_tag()
    scaled_w = (
        weights * _SCALE
        if logits_dtype == torch.float32
        else (weights.float() * _SCALE).to(torch.bfloat16)
    )
    scores = paged_mqa.fp4_paged_mqa_logits(
        q.contiguous(),
        q_scales.contiguous(),
        plane.view(-1, _PAGE * 68),
        scaled_w.contiguous(),
        table_sentinel,
        seq_lens,
        page_size=_PAGE,
        q_len_per_req=q_len,
        max_seq_len=npages * _PAGE,
        logits_dtype=logits_dtype,
        num_sms=platform.current_platform().sm_count,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
        schedule_meta=plan_trt.schedule,
        num_atoms=1,
    )
    offsets = torch.arange(_PAGE, device="cuda")
    for row in range(reqs * q_len):
        req = row // q_len
        visible = max(0, int(seq_lens[req]) - (q_len - 1) + row % q_len)
        assert int(got_lens[row]) == min(2048, visible)
        if visible == 0:
            assert (got_slots[row] == -1).all()
            continue
        slots = (table[req].long()[:, None] * _PAGE + offsets).reshape(-1)[:visible]
        want = _reference_scores(
            values[row : row + 1], weights[row : row + 1].float(), keys[slots]
        )[0]
        got = scores[row, :visible].float()
        if logits_dtype == torch.float32:
            tol = 1e-5 * want.abs().max().item() + 1e-5
            assert (got - want).abs().max().item() <= tol
        else:
            # BF16 epilogue sums 32 signed head terms in BF16; bound rounding
            # against the uncancelled magnitude (exact bit-for-bit parity with
            # DeepGEMM BF16 is also checked below).
            dots = torch.einsum("thd,nd->thn", values[row : row + 1], keys[slots])
            mag = (
                _SCALE
                * (torch.relu(dots) * weights[row : row + 1].float().abs()[:, :, None])
                .sum(1)[0]
                .max()
                .item()
            )
            assert (got - want).abs().max().item() <= 3e-2 * mag + 1e-2
        chosen = got_slots[row, : int(got_lens[row])].long()
        assert torch.isin(chosen, slots).all()

    # DeepGEMM requires positive request lengths.
    nz = seq_lens > 0
    nz_idx = nz.nonzero().squeeze(-1)
    q_nz = q.view(reqs, q_len, heads, -1)[nz_idx].reshape(-1, heads, _DIM // 2)
    qs_nz = q_scales.view(reqs, q_len, heads)[nz_idx].reshape(-1, heads)
    w_nz = weights.view(reqs, q_len, heads)[nz_idx].reshape(-1, heads)
    sl_nz = seq_lens[nz_idx].contiguous()
    bt_nz = table[nz_idx].contiguous()
    sl2_nz = sl_nz.repeat_interleave(q_len).view(-1, q_len).contiguous()
    invariant_config = replace(config, batch_invariant=True)
    got_nz_slots, got_nz_lens = dsa_ops.dsa_decode_topk(
        q_nz,
        w_nz,
        sl_nz,
        bt_nz,
        softmax_scale=_SCALE,
        index_k_cache=plane,
        q_scales=qs_nz,
        seq_lens_2d=sl2_nz.reshape(-1, 1),
        plan=dsa_ops.dsa_plan(
            seq_lens_2d=sl2_nz,
            config=invariant_config,
            solution="trtllm_cutedsl",
        ),
    )
    # DeepGEMM MXFP4 is registered only through SM103.
    if logits_dtype == torch.float32 and (
        platform.current_platform().arch_version <= platform.ArchVersion(10, 3)
    ):
        plan_dg = dsa_ops.dsa_plan(
            seq_lens_2d=sl2_nz,
            config=invariant_config,
            solution="deep_gemm",
        )
        want_slots, want_lens = dsa_ops.dsa_decode_topk(
            q_nz,
            w_nz,
            sl_nz,
            bt_nz,
            softmax_scale=_SCALE,
            index_k_cache=plane,
            q_scales=qs_nz,
            seq_lens_2d=sl2_nz.reshape(-1, 1),
            plan=plan_dg,
        )
        _assert_same_selection(got_nz_slots, got_nz_lens, want_slots, want_lens)
    nz_scores = scores.view(reqs, q_len, -1)[nz_idx].flatten(0, 1)
    _assert_deep_gemm_scores(
        nz_scores,
        q_nz.view(torch.int8),
        qs_nz,
        plane,
        scaled_w.view(reqs, q_len, heads)[nz_idx].flatten(0, 1),
        sl2_nz,
        bt_nz,
    )
    torch.testing.assert_close(
        got_nz_lens, got_lens.view(reqs, q_len)[nz_idx].flatten(), rtol=0, atol=0
    )


@pytest.mark.parametrize("q_len", range(1, 9))
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_fp8_decode_topk_matches_deep_gemm(
    q_len: int, logits_dtype: torch.dtype
) -> None:
    heads = 32
    torch.manual_seed(200 + heads + q_len)
    seq_lens = torch.tensor(
        [64, 777, 2500, 2048, 2049, 4100], device="cuda", dtype=torch.int32
    )
    reqs = seq_lens.numel()
    npages = (int(seq_lens.max().item()) + _PAGE - 1) // _PAGE
    pool = reqs * npages + 4
    cache, _ = test_attention_dsa._pack_index_k_cache(
        torch.randn(pool * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16),
        _PAGE,
    )
    table = torch.randint(0, pool, (reqs, npages), device="cuda", dtype=torch.int32)
    q = torch.randn(reqs * q_len, heads, _DIM, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(reqs * q_len, heads, device="cuda", dtype=torch.bfloat16)
    sl2 = seq_lens.repeat_interleave(q_len).view(reqs, q_len).contiguous()

    config = dsa_ops.DSADecodeTopKConfig(
        slot_order="selection",
        topk_layout="global_slots",
        forced_initial_local=True,
        batch_invariant=True,
        page_size=_PAGE,
        index_k_format="fp8_scaled",
        index_k_layout="packed",
        index_heads=heads,
        head_dim=_DIM,
        topk=2048,
        logits_dtype=logits_dtype,
        q_dtype=q.dtype,
        weights_dtype=weights.dtype,
    )
    plan_trt = dsa_ops.dsa_plan(
        seq_lens_2d=sl2,
        config=config,
    )
    assert plan_trt.solution == "trtllm_cutedsl"
    got_slots, got_lens = dsa_ops.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        table,
        softmax_scale=_SCALE,
        index_k_cache=cache,
        seq_lens_2d=sl2.reshape(-1, 1),
        plan=plan_trt,
        initial_tokens=4,
        local_tokens=8,
    )
    # K3.1 supplies this signature directly from the write. Use deterministic
    # selection so ties cannot hide or mimic a second quantization.
    assert plan_trt.accepts_folded_fp8
    q_fp8, folded = quantize_index_query_weights(
        q, weights, _SCALE, weights_out=torch.empty_like(weights, dtype=logits_dtype)
    )
    writer_slots, writer_lens = dsa_ops.dsa_decode_topk(
        q_fp8,
        folded,
        seq_lens,
        table,
        softmax_scale=1.0,
        index_k_cache=cache,
        seq_lens_2d=sl2.reshape(-1, 1),
        plan=plan_trt,
        initial_tokens=4,
        local_tokens=8,
    )
    _assert_same_selection(writer_slots, writer_lens, got_slots, got_lens)
    if logits_dtype == torch.float32:
        plan_dg = dsa_ops.dsa_plan(
            seq_lens_2d=sl2,
            solution="deep_gemm",
            config=config,
        )
        want_slots, want_lens = dsa_ops.dsa_decode_topk(
            q,
            weights,
            seq_lens,
            table,
            softmax_scale=_SCALE,
            index_k_cache=cache,
            seq_lens_2d=sl2.reshape(-1, 1),
            plan=plan_dg,
            initial_tokens=4,
            local_tokens=8,
        )
        _assert_same_selection(got_slots, got_lens, want_slots, want_lens)
    scores = paged_mqa.fp8_paged_mqa_logits(
        q_fp8,
        cache.view(-1, _PAGE * 132),
        folded,
        table,
        seq_lens,
        page_size=_PAGE,
        q_len_per_req=q_len,
        max_seq_len=npages * _PAGE,
        logits_dtype=logits_dtype,
        kv_scale_is_ue8m0=index_k_scale_ue8m0(),
        num_sms=platform.current_platform().sm_count,
        enable_pdl=platform.pdl_enabled(),
        arch=trtllm_cutedsl._trtllm_arch_tag(),
        schedule_meta=plan_trt.schedule,
    )
    scales = torch.full(
        (reqs * q_len, heads), UNIT_UE8M0_X4, dtype=torch.int32, device="cuda"
    )
    _assert_deep_gemm_scores(scores, q_fp8, scales, cache, folded, sl2, table)
    # BF16 logits use FlashInfer. Compare its selection order before page lookup.
    if logits_dtype == torch.bfloat16:
        from tokenspeed_kernel.ops.attention.dsa.flashinfer import row_invariant_topk

        lengths = (sl2 - torch.arange(q_len - 1, -1, -1, device="cuda")).flatten()
        columns = torch.arange(scores.shape[1], device="cuda")
        scores.masked_fill_(
            (columns < 4) | (columns >= lengths[:, None] - 8), float("inf")
        )
        selected = torch.empty_like(got_slots)
        row_invariant_topk(scores, lengths, selected, config.topk)
    offsets = torch.arange(_PAGE, device="cuda")
    for row in range(reqs * q_len):
        req = row // q_len
        visible = int(seq_lens[req]) - (q_len - 1) + row % q_len
        assert int(got_lens[row]) == min(2048, visible)
        slots = (table[req].long()[:, None] * _PAGE + offsets).reshape(-1)[:visible]
        chosen = got_slots[row, : int(got_lens[row])].long()
        assert torch.isin(torch.cat((slots[:4], slots[-8:])), chosen).all()
        if logits_dtype == torch.bfloat16:
            assert torch.equal(chosen, slots[selected[row, : chosen.numel()].long()])


def test_no_recompilation_across_dynamic_shapes() -> None:
    """Changing batch size, sequence lengths, page-table width, and pool size
    must trigger zero CuTe DSL recompilations after initial warmup."""
    torch.manual_seed(7)
    heads, q_len = 32, 6
    arch = trtllm_cutedsl._trtllm_arch_tag()
    num_sms = platform.current_platform().sm_count

    fp8_config = dsa_ops.DSADecodeTopKConfig(
        index_k_format="fp8_scaled",
        q_dtype=torch.bfloat16,
        slot_order="selection",
        topk_layout="global_slots",
        forced_initial_local=False,
        batch_invariant=False,
        page_size=_PAGE,
        index_heads=heads,
        head_dim=_DIM,
        topk=2048,
        logits_dtype=torch.bfloat16,
        index_k_layout="packed",
        weights_dtype=torch.bfloat16,
    )
    mxfp4_config = replace(fp8_config, index_k_format="mxfp4", q_dtype=torch.uint8)

    def run_mxfp4(reqs: int, npages: int, extra_pool: int) -> None:
        pool = reqs * npages + extra_pool
        plane = torch.zeros((pool * _PAGE, 68), dtype=torch.uint8, device="cuda")
        q = torch.zeros((reqs * q_len, heads, 64), dtype=torch.uint8, device="cuda")
        q_sf = torch.full(
            (reqs * q_len, heads), 0x7F7F7F7F, dtype=torch.int32, device="cuda"
        )
        w = torch.ones((reqs * q_len, heads), dtype=torch.bfloat16, device="cuda")
        sl = torch.full((reqs,), npages * _PAGE - 7, dtype=torch.int32, device="cuda")
        bt = torch.arange(reqs * npages, dtype=torch.int32, device="cuda").view(
            reqs, npages
        )
        sl2 = sl.repeat_interleave(q_len).view(reqs, q_len).contiguous()
        plan = dsa_ops.dsa_plan(
            seq_lens_2d=sl2,
            config=mxfp4_config,
            solution="trtllm_cutedsl",
        )
        paged_mqa.fp4_paged_mqa_logits(
            q,
            q_sf,
            plane.view(-1, _PAGE * 68),
            w,
            bt,
            sl,
            page_size=_PAGE,
            q_len_per_req=q_len,
            max_seq_len=npages * _PAGE,
            logits_dtype=torch.bfloat16,
            num_sms=num_sms,
            enable_pdl=platform.pdl_enabled(),
            arch=arch,
            schedule_meta=plan.schedule,
            num_atoms=1,
        )

    def run_fp8(reqs: int, npages: int, extra_pool: int) -> None:
        pool = reqs * npages + extra_pool
        plane = torch.zeros((pool * _PAGE, 132), dtype=torch.uint8, device="cuda")
        q = torch.zeros(
            (reqs * q_len, heads, _DIM), dtype=torch.float8_e4m3fn, device="cuda"
        )
        w = torch.ones((reqs * q_len, heads), dtype=torch.bfloat16, device="cuda")
        sl = torch.full((reqs,), npages * _PAGE - 7, dtype=torch.int32, device="cuda")
        bt = torch.arange(reqs * npages, dtype=torch.int32, device="cuda").view(
            reqs, npages
        )
        sl2 = sl.repeat_interleave(q_len).view(reqs, q_len).contiguous()
        plan = dsa_ops.dsa_plan(
            seq_lens_2d=sl2,
            config=fp8_config,
            solution="trtllm_cutedsl",
        )
        paged_mqa.fp8_paged_mqa_logits(
            q,
            plane.view(-1, _PAGE * 132),
            w,
            bt,
            sl,
            page_size=_PAGE,
            q_len_per_req=q_len,
            max_seq_len=npages * _PAGE,
            logits_dtype=torch.bfloat16,
            kv_scale_is_ue8m0=index_k_scale_ue8m0(),
            num_sms=num_sms,
            enable_pdl=platform.pdl_enabled(),
            arch=arch,
            schedule_meta=plan.schedule,
        )

    # Warm up both kernels + schedule kernel once.
    run_mxfp4(4, 8, 2)
    run_fp8(4, 8, 2)
    torch.cuda.synchronize()

    with assert_no_cute_compile():
        for reqs, npages, extra in (
            (1, 4, 0),
            (17, 13, 5),
            (65, 33, 11),
            (130, 16, 3),
            (8193, 1, 0),
        ):
            run_mxfp4(reqs, npages, extra)
            run_fp8(reqs, npages, extra)
        torch.cuda.synchronize()


@pytest.mark.parametrize("q_len", [6, 8])
def test_cuda_graph_inplace_plan_refresh_and_replay(q_len: int) -> None:
    """In-place ``dsa_plan(..., out=plan)`` refreshes the captured buffer across
    varying sequence lengths (including zero) during CUDA graph replay."""
    torch.manual_seed(19)
    reqs, heads, npages = 4, 32, 48
    pool = reqs * npages
    plane, _ = _mxfp4_plane(
        torch.randn(pool * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    table = torch.arange(pool, device="cuda", dtype=torch.int32).view(reqs, npages)
    seq_lens = torch.tensor([2900, 777, 1500, 64], device="cuda", dtype=torch.int32)
    seq_lens_2d = seq_lens.repeat_interleave(q_len).view(reqs, q_len).contiguous()
    q, q_scales, _ = _mxfp4_query(reqs * q_len, heads)
    weights = torch.randn(reqs * q_len, heads, device="cuda", dtype=torch.bfloat16)

    config = dsa_ops.DSADecodeTopKConfig(
        slot_order="selection",
        topk_layout="global_slots",
        forced_initial_local=False,
        batch_invariant=False,
        index_heads=heads,
        head_dim=_DIM,
        topk=2048,
        page_size=_PAGE,
        index_k_format="mxfp4",
        index_k_layout="packed",
        logits_dtype=torch.bfloat16,
        q_dtype=q.dtype,
        weights_dtype=weights.dtype,
    )
    plan = dsa_ops.dsa_plan(
        seq_lens_2d=seq_lens_2d,
        config=config,
    )
    meta_ptr = plan.schedule.data_ptr()
    out = torch.empty((reqs * q_len, 2048), dtype=torch.int32, device="cuda")
    lens_out = torch.empty((reqs * q_len,), dtype=torch.int32, device="cuda")

    def step():
        dsa_ops.dsa_plan(seq_lens_2d=seq_lens_2d, out=plan, config=config)
        dsa_ops.dsa_decode_topk(
            q,
            weights,
            seq_lens,
            table,
            softmax_scale=_SCALE,
            index_k_cache=plane,
            q_scales=q_scales,
            seq_lens_2d=seq_lens_2d.reshape(-1, 1),
            plan=plan,
            out=out,
            lens_out=lens_out,
        )

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    torch.cuda.synchronize()

    # Mutate seq_lens in place (including a 0-length padded request) and replay.
    new_lens = torch.tensor([2400, 0, 2999, 512], device="cuda", dtype=torch.int32)
    seq_lens.copy_(new_lens)
    seq_lens_2d.copy_(new_lens[:, None].expand(reqs, q_len))
    q.bitwise_xor_(1)
    graph.replay()
    torch.cuda.synchronize()

    assert plan.schedule.data_ptr() == meta_ptr
    ref_out, ref_lens = dsa_ops.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        table,
        softmax_scale=_SCALE,
        index_k_cache=plane,
        q_scales=q_scales,
        seq_lens_2d=seq_lens_2d.reshape(-1, 1),
        plan=dsa_ops.dsa_plan(
            seq_lens_2d=seq_lens_2d,
            solution="trtllm_cutedsl",
            config=config,
        ),
    )
    # GVR top-k (batch_invariant=False) breaks ties at the threshold arbitrarily;
    # check exact counts, valid slot ranges, and exact sorted selected score values.
    torch.testing.assert_close(lens_out, ref_lens, rtol=0, atol=0)
    arch = trtllm_cutedsl._trtllm_arch_tag()
    scores = paged_mqa.fp4_paged_mqa_logits(
        q.contiguous(),
        q_scales.contiguous(),
        plane.view(-1, _PAGE * 68),
        (weights.float() * _SCALE).to(torch.bfloat16).contiguous(),
        table,
        seq_lens,
        page_size=_PAGE,
        q_len_per_req=q_len,
        max_seq_len=npages * _PAGE,
        logits_dtype=torch.bfloat16,
        num_sms=platform.current_platform().sm_count,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
        schedule_meta=plan.schedule,
        num_atoms=1,
    )
    for row in range(reqs * q_len):
        req = row // q_len
        n = int(lens_out[row])
        assert (out[row, n:] == -1).all()
        if n == 0:
            continue
        base_slot = req * npages * _PAGE
        got_local = (out[row, :n] - base_slot).long()
        ref_local = (ref_out[row, :n] - base_slot).long()
        visible = max(0, int(seq_lens[req]) - (q_len - 1) + row % q_len)
        assert ((got_local >= 0) & (got_local < visible)).all()
        torch.testing.assert_close(
            scores[row, got_local].sort().values,
            scores[row, ref_local].sort().values,
            rtol=0,
            atol=0,
        )


def test_int64_offsets_beyond_2_31() -> None:
    """Both kv_fused byte offsets (> 2^32) and logits element offsets (> 2^31)
    must remain exact without int32 wraparound."""
    torch.manual_seed(31)
    arch = trtllm_cutedsl._trtllm_arch_tag()
    num_sms = platform.current_platform().sm_count

    # 1) kv_fused > 4.5 GB: touch only the tail pages.
    big_pages = 1_050_000
    kv_big = torch.zeros((big_pages, _PAGE * 68), dtype=torch.uint8, device="cuda")
    tail = big_pages - 16
    tail_keys = torch.randn(16 * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    tail_plane, tail_unpacked = _mxfp4_plane(tail_keys)
    kv_big[tail:].copy_(tail_plane.view(16, _PAGE * 68))

    bt_big = torch.arange(tail, big_pages, dtype=torch.int32, device="cuda").view(1, 16)
    sl_big = torch.tensor([1024], dtype=torch.int32, device="cuda")
    q_big, qs_big, val_big = _mxfp4_query(6, 32)
    w_big = torch.randn((6, 32), dtype=torch.bfloat16, device="cuda")
    sched_big = paged_mqa.compute_paged_mqa_schedule(
        sl_big,
        num_sms=num_sms,
        num_atoms=1,
        next_n_atom=6,
        skip_scoring_up_to=0,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
    )
    scores_big = paged_mqa.fp4_paged_mqa_logits(
        q_big,
        qs_big,
        kv_big,
        (w_big.float() * _SCALE).to(torch.bfloat16),
        bt_big,
        sl_big,
        page_size=_PAGE,
        q_len_per_req=6,
        max_seq_len=1024,
        logits_dtype=torch.bfloat16,
        num_sms=num_sms,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
        schedule_meta=sched_big,
        num_atoms=1,
    )
    ref_big = _reference_scores(val_big, w_big.float(), tail_unpacked)
    assert (scores_big[5, :1024].float() - ref_big[5]).abs().max().item() <= (
        2e-2 * ref_big[5].abs().max().item() + 1e-2
    )
    del kv_big

    # 2) logits > 2^31 elements: 400 requests * 6 rows * 1,048,576 cols = 2.52e9 elems.
    reqs_lg, cols_lg = 400, 1_048_576
    bt_lg = torch.zeros((reqs_lg, 16), dtype=torch.int32, device="cuda")
    bt_lg[-1] = torch.arange(16, dtype=torch.int32, device="cuda")
    sl_lg = torch.zeros((reqs_lg,), dtype=torch.int32, device="cuda")
    sl_lg[-1] = 1024
    q_lg = torch.zeros((reqs_lg * 6, 32, 64), dtype=torch.uint8, device="cuda")
    qs_lg = torch.full((reqs_lg * 6, 32), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
    w_lg = torch.zeros((reqs_lg * 6, 32), dtype=torch.bfloat16, device="cuda")
    q_lg[-6:].copy_(q_big)
    qs_lg[-6:].copy_(qs_big)
    w_lg[-6:].copy_((w_big.float() * _SCALE).to(torch.bfloat16))
    sched_lg = paged_mqa.compute_paged_mqa_schedule(
        sl_lg,
        num_sms=num_sms,
        num_atoms=1,
        next_n_atom=6,
        skip_scoring_up_to=0,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
    )
    scores_lg = paged_mqa.fp4_paged_mqa_logits(
        q_lg,
        qs_lg,
        tail_plane.view(16, _PAGE * 68),
        w_lg,
        bt_lg,
        sl_lg,
        page_size=_PAGE,
        q_len_per_req=6,
        max_seq_len=cols_lg,
        logits_dtype=torch.bfloat16,
        num_sms=num_sms,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
        schedule_meta=sched_lg,
        num_atoms=1,
    )
    torch.testing.assert_close(
        scores_lg[-6:, :1024], scores_big[:, :1024], rtol=0, atol=0
    )


def test_fp8_ue8m0_scale_decoding_matches_raw_fp32() -> None:
    """Verify UE8M0 scale decoding matches raw FP32 scales bit for bit."""
    torch.manual_seed(55)
    arch = trtllm_cutedsl._trtllm_arch_tag()
    num_sms = platform.current_platform().sm_count
    reqs, q_len, heads, npages = 2, 6, 32, 16
    pool = reqs * npages
    k_fp8 = (torch.randn(pool, _PAGE, _DIM, device="cuda") * 2).to(torch.float8_e4m3fn)
    scales_f32 = round_index_k_scale(
        torch.rand(pool, _PAGE, device="cuda") * 4.0 + 0.05
    )
    scales_ue8m0 = encode_index_k_scale(scales_f32)
    kv_f32 = torch.cat(
        [
            k_fp8.view(torch.uint8).reshape(pool, _PAGE * _DIM),
            scales_f32.view(torch.uint8).reshape(pool, _PAGE * 4),
        ],
        dim=1,
    ).contiguous()
    kv_ue8m0 = torch.cat(
        [
            k_fp8.view(torch.uint8).reshape(pool, _PAGE * _DIM),
            scales_ue8m0.view(torch.uint8).reshape(pool, _PAGE * 4),
        ],
        dim=1,
    ).contiguous()
    q_fp8 = (torch.randn(reqs * q_len, heads, _DIM, device="cuda") * 2).to(
        torch.float8_e4m3fn
    )
    w = torch.randn(reqs * q_len, heads, device="cuda", dtype=torch.bfloat16)
    bt = torch.arange(pool, dtype=torch.int32, device="cuda").view(reqs, npages)
    sl = torch.tensor([1024, 777], dtype=torch.int32, device="cuda")
    sched = paged_mqa.compute_paged_mqa_schedule(
        sl,
        num_sms=num_sms,
        num_atoms=1,
        next_n_atom=q_len,
        skip_scoring_up_to=0,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
    )
    out_raw = paged_mqa.fp8_paged_mqa_logits(
        q_fp8,
        kv_f32,
        w,
        bt,
        sl,
        page_size=_PAGE,
        q_len_per_req=q_len,
        max_seq_len=1024,
        logits_dtype=torch.bfloat16,
        kv_scale_is_ue8m0=False,
        num_sms=num_sms,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
        schedule_meta=sched,
    )
    out_ue8m0 = paged_mqa.fp8_paged_mqa_logits(
        q_fp8,
        kv_ue8m0,
        w,
        bt,
        sl,
        page_size=_PAGE,
        q_len_per_req=q_len,
        max_seq_len=1024,
        logits_dtype=torch.bfloat16,
        kv_scale_is_ue8m0=True,
        num_sms=num_sms,
        enable_pdl=platform.pdl_enabled(),
        arch=arch,
        schedule_meta=sched,
    )
    torch.testing.assert_close(out_ue8m0, out_raw, rtol=0, atol=0)
