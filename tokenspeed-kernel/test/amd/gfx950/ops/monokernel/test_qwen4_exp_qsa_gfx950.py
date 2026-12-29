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

"""Qwen4-Exp QSA attention stages of the decode monokernel, at the
Qwen3.8-Flash-Next and Qwen4-35B-A3B dimensions."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import qwen4_exp_reference as qref  # noqa: E402
from monokernel_testing import (  # noqa: E402
    fill,
    payloads,
)
from qwen4_exp_reference import a16w8  # noqa: E402
from qwen4_exp_reference import fp8_rows  # noqa: E402
from qwen4_exp_reference import rotate  # noqa: E402
from qwen4_exp_reference import bf as _bf  # noqa: E402
from qwen4_exp_reference import cos_sin as _cos_sin  # noqa: E402
from qwen4_exp_reference import gemma as _gemma  # noqa: E402
from qwen4_exp_reference import index_norm as _index_norm  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (  # noqa: E402
    mailbox,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import qsa  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.layer import (  # noqa: E402
    qsa_plan,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    bf16_tiles,
)

HEAD, IDX = 256, 128
PAGE = 256
STEP = 7
TAG = launch_tag(STEP, 0)


@gluon.constexpr_function
def _score_pages(plan):
    return plan.plan.dims.score_pages


@gluon.jit
def _select(mb, length, PLAN: gl.constexpr):
    """One row's Q4 task of this CTA."""
    task, active = schedule.stage_task(PLAN, "q4")
    if active:
        qsa.topk_stage(mb, task, length, "q4")


@gluon.jit
def _qsa_kernel(scratch, step, qsa_weights, cache, trace_buf, PLAN: gl.constexpr):
    table = trace.allocate(trace_buf)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, table)
    weights = qsa.Weights(*qsa_weights)
    row = qsa.Cache(*cache)
    task, active = schedule.stage_task(PLAN, "q1")
    if active:
        qsa.projection_stage(mb, task, weights, "a_", "q1")
    task, active = schedule.stage_task(PLAN, "q2")
    if active:
        qsa.prologue_stage(mb, task, 0, weights, row, "q2")
    task, active = schedule.stage_task(PLAN, "q3")
    if active:
        qsa.score_stage(mb, task, 0, row, 1, _score_pages(PLAN), "q3")
    _select(mb, row.length(), PLAN)
    task, active = schedule.stage_task(PLAN, "q5")
    if active:
        qsa.attention_stage(mb, task, 0, row, 1, "q5")
    task, active = schedule.stage_task(PLAN, "q6")
    if active:
        qsa.merge_stage(mb, task, row, "q6")
    trace.flush(table, trace_buf)


# "qsa" compresses into a QSA page whose slot and element offset pass 2^31.
# "kv" puts the token's KV page (it is the page's first token) and the page
# before it past slot 2^31 (a 1-element slot stride keeps the cache at 4 GiB,
# the two pages far enough apart not to overlap): the token's K / V write and
# the gather of the earlier page address them.
# An FP8 E4M3 KV cache (unit scale) holds the k and v rounded once from FP32.
# At 140003 tokens a Q3 task scores two key tiles over pages it stages in
# LDS, and the top-k runs over five chunks. At 300003 tokens of the
# 1048576-position geometry a Q3 task scores three key tiles and the top-k
# runs over ten chunks.
@pytest.mark.parametrize(
    ("geo", "L", "far", "kv_dtype"),
    [
        (qref.FLASH_NEXT, 999, None, torch.bfloat16),
        (qref.FLASH_NEXT, 2601, None, torch.bfloat16),
        (qref.FLASH_NEXT, 2603, None, torch.bfloat16),
        (qref.FLASH_NEXT, 1023, "qsa", torch.bfloat16),
        (qref.FLASH_NEXT, 999, None, torch.float8_e4m3fn),
        (qref.FLASH_NEXT, 2603, None, torch.float8_e4m3fn),
        (qref.FLASH_NEXT, 140003, None, torch.float8_e4m3fn),
        # Weight-only FP8 projections (and an FP8 KV cache): the AttnFP8
        # checkpoint's QSA layer.
        pytest.param(qref.FLASH_NEXT, 2603, None, torch.float8_e4m3fn, id="fp8-proj"),
        (qref.QWEN4_35B, 999, None, torch.bfloat16),
        (qref.QWEN4_35B, 2603, None, torch.bfloat16),
        (qref.QWEN4_35B, 1023, "qsa", torch.bfloat16),
        (qref.QWEN4_35B, 2560, "kv", torch.bfloat16),
        (qref.QWEN4_35B, 36003, None, torch.bfloat16),
        (qref.QWEN4_35B_1M, 2603, None, torch.bfloat16),
        (qref.QWEN4_35B_1M, 36003, None, torch.bfloat16),
        (qref.QWEN4_35B_1M, 300003, None, torch.float8_e4m3fn),
        (qref.QWEN4_35B, 2603, None, torch.float8_e4m3fn),
        pytest.param(qref.QWEN4_35B, 2603, None, torch.bfloat16, id="qwen4-fp8-proj"),
    ],
)
def test_qsa_stages_match_tokenspeed_math(request, geo, L, far, kv_dtype):
    hidden, heads, qkv_n = geo.hidden, geo.heads, geo.qkv_n
    k_off, v_off = 2 * heads * HEAD, (2 * heads + 2) * HEAD
    dims = geo.qsa_dims()
    plan = qsa_plan(dims, False, 1, 1, "mxfp4", False).only(
        ("q1", "q2", "q3", "q4", "q5", "q6")
    )
    g = torch.Generator().manual_seed(L)
    dev = "cuda"
    mixed = (torch.randn(hidden, generator=g) * 0.5).bfloat16()
    # qkv_proj, then index_qk_proj.
    proj_w = (torch.randn(qkv_n + 640, hidden, generator=g) * 0.02).bfloat16().cuda()
    fp8_proj = "fp8-proj" in request.node.callspec.id
    proj_s = None
    if fp8_proj:
        proj_w, proj_s = fp8_rows(proj_w)
    q_norm_w = (torch.randn(HEAD, generator=g) * 0.1).bfloat16().cuda()
    k_norm_w = (torch.randn(HEAD, generator=g) * 0.1).bfloat16().cuda()
    iq_w = (1 + 0.1 * torch.randn(IDX, generator=g)).bfloat16().cuda()
    ik_w = (1 + 0.1 * torch.randn(IDX, generator=g)).bfloat16().cuda()
    max_pos = max(4096, -(-(L + 1) // PAGE) * PAGE)
    cos_sin = _cos_sin(max_pos)
    positions = torch.full((3, 1), L, dtype=torch.int64, device=dev)
    seq_len = torch.tensor([L + 1], dtype=torch.int32, device=dev)

    # Page tables: shuffled pages, page 0 unused (TokenSpeed's dummy page).
    n_pages = (max_pos + PAGE - 1) // PAGE
    full_table = (torch.randperm(n_pages, generator=g) + 1).int().cuda()
    slots = (n_pages + 1) * PAGE
    k_cache = torch.randn(slots, 2, HEAD, generator=g).to(kv_dtype).cuda()
    v_cache = torch.randn(slots, 2, HEAD, generator=g).to(kv_dtype).cuda()
    if far == "kv":
        assert L % PAGE == 0
        far_page = (1 << 23) + 1
        full_table[L // PAGE] = far_page
        full_table[L // PAGE - 1] = far_page + 4

        def far_view(values):
            # Slot s at element s (the rows overlap): the slots below the far
            # pages and the earlier far page hold random rows.
            flat = torch.zeros(
                (far_page + 5) * PAGE + 2 * HEAD, dtype=kv_dtype, device=dev
            )
            near = values.flatten()[: slots + 2 * HEAD]
            flat[: near.numel()] = near
            start = (far_page + 4) * PAGE
            flat[start:] = near[: flat.numel() - start]
            return flat.as_strided(((far_page + 5) * PAGE, 2, HEAD), (1, HEAD, 1))

        k_cache, v_cache = far_view(k_cache), far_view(v_cache)
    q_pages = (max_pos + 255) // 256
    qsa_table = (torch.randperm(q_pages, generator=g) + 1).int().cuda()
    compressed = (
        (torch.randn(q_pages + 1, 64, 1, IDX, generator=g) * 0.3).bfloat16().cuda()
    )
    if far == "qsa":
        far_page = (1 << 23) + 1
        qsa_table[L // 256] = far_page
        # Pages 256 elements apart keep the far page in a 4 GiB buffer.
        far = torch.zeros(far_page * 256 + 64 * IDX, dtype=torch.bfloat16, device=dev)
        compressed = far.as_strided((far_page + 1, 64, 1, IDX), (256, IDX, IDX, 1))
    r_pages = max_pos // 64
    recent_table = (torch.randperm(r_pages, generator=g) + 1).int().cuda()
    raw_key = (torch.randn(r_pages + 1, 4, 1, IDX, generator=g)).bfloat16().cuda()
    rope_position = torch.zeros(r_pages + 1, 3, dtype=torch.int64, device=dev)
    ring = int(recent_table[L // 64])
    # The ring page holds its block's first position once that token has
    # written it. The block's first token finds what was there before, which
    # must not index the rotary cache.
    rope_position[ring] = (1 << 40) if L % 4 == 0 else (L // 4) * 4
    raw_before = raw_key.clone()

    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=dev)
    fill(scratch, plan, "a_xbf", mixed.view(torch.int32).cuda(), TAG)
    _qsa_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), STEP, dtype=torch.int32, device=dev),
        (
            bf16_tiles(proj_w[:qkv_n].contiguous()),
            bf16_tiles(proj_w[qkv_n:].contiguous()),
            q_norm_w,
            k_norm_w,
            iq_w,
            ik_w,
            None if proj_s is None else proj_s[:qkv_n].contiguous(),
            None if proj_s is None else proj_s[qkv_n:].contiguous(),
        ),
        # One row: nothing uses the per-row strides.
        (
            cos_sin,
            positions,
            positions.stride(0),
            seq_len,
            full_table,
            0,
            PAGE,
            k_cache,
            v_cache,
            k_cache.stride(0),
            qsa_table,
            0,
            recent_table,
            0,
            compressed,
            compressed.stride(0),
            raw_key,
            raw_key.stride(0),
            rope_position,
            rope_position.stride(0),
            # No verify staging, draft scratch or accepted lengths: decode.
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0,  # seq_offset: one row
        ),
        None,
        plan.key,
        num_warps=8,
    )
    torch.cuda.synchronize()

    # Projection.
    got = (
        payloads(scratch, plan, "qp", (qkv_n + 640) // 2, TAG)
        .view(torch.bfloat16)
        .float()
    )
    if fp8_proj:
        # Against the regular FP8-weight GEMV: at most one BF16 step apart
        # (the FP32 sums run in another order).
        proj = a16w8(mixed[None].cuda(), proj_w, proj_s)[0].float()
        torch.testing.assert_close(got, proj, rtol=2**-7, atol=1e-5)
    else:
        proj = _bf(proj_w.float() @ mixed.cuda().float())
        torch.testing.assert_close(got, proj, rtol=1e-2, atol=1e-2)
    proj = got  # downstream stages run on the kernel's own projections

    slot = lambda t: int(full_table[t // PAGE]) * PAGE + t % PAGE  # noqa: E731
    q = torch.stack(
        [
            _bf(rotate(_gemma(proj[h * 512 : h * 512 + 256], q_norm_w), cos_sin, L))
            for h in range(heads)
        ]
    )
    k_new = torch.stack(
        [
            rotate(
                _gemma(proj[k_off + kh * 256 : k_off + 256 + kh * 256], k_norm_w),
                cos_sin,
                L,
            )
            for kh in range(2)
        ]
    )
    v_new = proj[v_off:qkv_n].view(2, HEAD)
    if kv_dtype == torch.bfloat16:
        torch.testing.assert_close(
            k_cache[slot(L)].float(), _bf(k_new), rtol=1e-2, atol=1e-2
        )
    else:
        # Rounded once from FP32: within half an E4M3 step (3 mantissa bits)
        # of the FP32 key.
        torch.testing.assert_close(
            k_cache[slot(L)].float(), k_new, rtol=2**-4 + 1e-3, atol=2**-9
        )
    assert torch.equal(v_cache[slot(L)].float(), v_new.to(kv_dtype).float())
    got_q = (
        payloads(scratch, plan, "qn", heads * HEAD // 2, TAG)
        .view(torch.bfloat16)
        .float()
        .view(heads, HEAD)
    )
    torch.testing.assert_close(got_q, q, rtol=1e-2, atol=1e-2)

    # Indexer: ring write, compression.
    k_raw = proj[qkv_n + 512 : qkv_n + 640]
    assert torch.equal(raw_key[ring, L % 4, 0].float(), k_raw)
    complete = (L + 1) // 4
    comp_ref = compressed.clone()
    if (L + 1) % 4 == 0:
        members = [raw_before[ring, (L - o) % 4, 0].float() for o in (3, 2, 1)] + [
            k_raw
        ]
        pooled = (((members[0] + members[1]) + members[2]) + members[3]) / 4.0
        start = (L // 4) * 4
        ck = _bf(rotate(_index_norm(pooled, ik_w), cos_sin, start))
        loc = int(qsa_table[L // 256]) * 256 + L % 256
        row = (loc // 256) * 64 + (loc % 256) // 4
        torch.testing.assert_close(
            compressed[row // 64, row % 64, 0].float(), ck, rtol=1e-2, atol=1e-2
        )
        comp_ref = compressed

    # Attended tokens.
    if complete > 512:
        iq = (
            payloads(scratch, plan, "iq", 256, TAG)
            .view(torch.bfloat16)
            .float()
            .view(4, IDX)
        )
        b = torch.arange(complete, device=dev)
        rows = qsa_table[b // 64].long() * 64 + b % 64
        keys = comp_ref.view(-1, IDX)[rows].float()
        score = torch.relu(keys @ iq.T).sum(-1)
        got_score = payloads(scratch, plan, "isc", complete, TAG).view(torch.float32)
        torch.testing.assert_close(got_score, score, rtol=1e-4, atol=1e-4)
        # Rank on the kernel's own scores: ties go to the lower block.
        host_score = got_score.tolist()
        order = sorted(range(complete), key=lambda b: (-host_score[b], b))
        sel = sorted(order[:512])
        assert payloads(scratch, plan, "sel", 512, TAG).tolist() == sel
        tokens = [4 * b + i for b in sel for i in range(4)]
    else:
        tokens = list(range(4 * complete))
    tokens += list(range(4 * complete, L + 1))
    kt = torch.stack([k_cache[slot(t)].float() for t in tokens])
    vt = torch.stack([v_cache[slot(t)].float() for t in tokens])
    outs = []
    for h in range(heads):
        kh = h // geo.group
        s = (kt[:, kh] @ q[h]) / 16.0
        p = torch.softmax(s, 0)
        a = _bf(p @ vt[:, kh])
        gate = proj[h * 512 + 256 : h * 512 + 512]
        outs.append(_bf(a * torch.sigmoid(gate)))
    ref = torch.cat(outs)
    obf = payloads(scratch, plan, "obf", heads * HEAD // 2, TAG).view(torch.bfloat16)
    torch.testing.assert_close(obf.float(), ref, rtol=1e-2, atol=2e-2)


TOPK_PLAN = qsa_plan(qref.QWEN4_35B.qsa_dims(), False, 1, 1, "mxfp4", False).only(
    ("q4",)
)
TOPK_PLAN_1M = qsa_plan(qref.QWEN4_35B_1M.qsa_dims(), False, 1, 1, "mxfp4", False).only(
    ("q4",)
)
# 24 chunks a row: three groups of chunks, which is no power of two.
TOPK_PLAN_786K = qsa_plan(
    dataclasses.replace(qref.QWEN4_35B, max_positions=786432).qsa_dims(),
    False,
    1,
    1,
    "mxfp4",
    False,
).only(("q4",))


@gluon.jit
def _topk_kernel(scratch, step, seq_len, PLAN: gl.constexpr):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    _select(mb, gl.load(seq_len), PLAN)


def _selected(plan, scores):
    """Q4's selection of a row of block ``scores``; every entry is of this
    launch."""
    blocks = scores.numel()
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    start = plan.offset("isc")
    words = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    scratch[start : start + blocks] = (launch_tag(STEP, 0) << 32) | words.cuda()
    seq_len = torch.tensor([blocks * 4 + 1], dtype=torch.int32, device="cuda")
    step = torch.full((1,), STEP, dtype=torch.int32, device="cuda")
    _topk_kernel[(plan.grid,)](scratch, step, seq_len, plan.key, num_warps=8)
    torch.cuda.synchronize()
    pairs = scratch[plan.offset("sel") : plan.offset("sel") + 512].cpu()
    assert torch.all((pairs >> 32) == launch_tag(STEP, 0))
    return (pairs & 0xFFFFFFFF).tolist()


def _tokenspeeds_blocks(scores):
    """The best 512 blocks (ties: the lower block) in ascending order."""
    best = torch.sort(scores.double(), descending=True, stable=True).indices[:512]
    return sorted(best.tolist())


# One chunk, exactly one chunk, a second chunk of one block, and many chunks;
# in the 1048576-position plan also 8 chunks and a block, a last chunk of
# fewer blocks than the top-k, and every chunk full.
@pytest.mark.parametrize(
    ("topk_plan", "blocks"),
    [
        *((TOPK_PLAN, blocks) for blocks in (600, 8192, 8193, 20000, 65536)),
        *(
            (TOPK_PLAN_1M, blocks)
            for blocks in (
                600,
                8193,
                65536,
                65537,
                65836,
                73729,
                140000,
                262144,
            )
        ),
    ],
    ids=lambda value: str(value) if isinstance(value, int) else "",
)
def test_topk_selects_tokenspeeds_blocks(topk_plan, blocks):
    """The best 512 blocks (ties: the lower block) in ascending order."""
    g = torch.Generator().manual_seed(blocks)
    # Few distinct scores, so ties cross chunk boundaries.
    scores = torch.randint(0, 40, (blocks,), generator=g).float() * 0.25
    assert _selected(topk_plan, scores) == _tokenspeeds_blocks(scores)


def _topk_scores(kind, blocks):
    """Block scores that take the chunks' shared radix passes down
    different ways."""
    g = torch.Generator().manual_seed(blocks)
    if kind == "equal":
        # Every block ties: the selection is the first 512 blocks.
        return torch.full((blocks,), 3.5)
    if kind == "distinct":
        # Both signs, distinct values: the passes run past the high digits.
        return torch.randn(blocks, generator=g) * 40
    if kind == "low-bits":
        # The scores differ in their lowest 12 bits only: all four passes.
        low = torch.randint(0, 4096, (blocks,), generator=g, dtype=torch.int32)
        return (torch.tensor(100.0).view(torch.int32) + low).view(torch.float32)
    if kind == "last-chunk":
        # The whole selection is in the last 600 blocks.
        scores = torch.rand(blocks, generator=g)
        scores[-600:] += 2 + torch.rand(600, generator=g)
        return scores
    if kind == "one-chunk-and-ties":
        # 300 blocks of the second chunk lead; 4000 blocks around the end
        # of the first chunk tie for the other 212 places.
        scores = torch.rand(blocks, generator=g)
        scores[6000:10000] = 7.0
        scores[12000:12300] = 9.0 + torch.rand(300, generator=g)
        return scores
    # Ties for the last places in every chunk: each chunk's 5 best blocks
    # lead, and 40 blocks in the middle of each chunk tie below them.
    scores = torch.rand(blocks, generator=g)
    for first in range(0, blocks - 4040, 8192):
        scores[first + 10 : first + 15] = 9.0 + torch.rand(5, generator=g)
        scores[first + 4000 : first + 4040] = 8.0
    return scores


_TOPK_KINDS = (
    "equal",
    "distinct",
    "low-bits",
    "last-chunk",
    "one-chunk-and-ties",
    "chunk-ties",
)


def _topk_cases(cases):
    """``(topk_plan, blocks, kind)`` params of ``(topk_plan, blocks, kinds)``
    cases, ids ``-{blocks}-{kind}``."""
    return [
        pytest.param(topk_plan, blocks, kind, id=f"-{blocks}-{kind}")
        for topk_plan, blocks, kinds in cases
        for kind in kinds
    ]


# Every kind at each plan's whole chunks (8, 32 and 24 chunks). The block
# counts that end in another chunk structure (2 chunks, 2 chunks and a
# block, 16 chunks, a partial chunk last of all or inside the last group)
# run the kinds whose selection or ties reach the last chunk, the one
# whose passes run past the high digits, and at 2 chunks the one whose
# second chunk holds the lead.
_TAIL_KINDS = ("distinct", "last-chunk", "chunk-ties")
_TWO_CHUNK_KINDS = (*_TAIL_KINDS, "one-chunk-and-ties")


@pytest.mark.parametrize(
    ("topk_plan", "blocks", "kind"),
    _topk_cases(
        [
            (TOPK_PLAN, 16384, _TWO_CHUNK_KINDS),
            (TOPK_PLAN, 65536, _TOPK_KINDS),
            (TOPK_PLAN_1M, 16385, _TWO_CHUNK_KINDS),
            (TOPK_PLAN_1M, 131072, _TAIL_KINDS),
            (TOPK_PLAN_1M, 260001, _TAIL_KINDS),
            (TOPK_PLAN_1M, 262144, _TOPK_KINDS),
            (TOPK_PLAN_786K, 140000, _TAIL_KINDS),
            (TOPK_PLAN_786K, 196608, _TOPK_KINDS),
        ]
    ),
)
def test_topk_ties_and_digits(topk_plan, blocks, kind):
    """The selection where blocks tie within and across chunks, where one
    chunk holds all of it, and where the scores differ in any digit."""
    scores = _topk_scores(kind, blocks)
    assert _selected(topk_plan, scores) == _tokenspeeds_blocks(scores)


TOPK_PLAN_ROWS = qsa_plan(
    qref.QWEN4_35B_1M.qsa_dims(), False, 4, 4, "mxfp4", False
).only(("q4",))


@gluon.constexpr_function
def _select_chunks(plan):
    return plan.plan.dims.select_chunks


@gluon.jit
def _topk_rows_kernel(scratch, step, seq_len, PLAN: gl.constexpr):
    """Q4 of every row of one request: row ``r`` is ``rows - 1 - r`` tokens
    short of ``seq_len``."""
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    task, active = schedule.stage_task(PLAN, "q4")
    if active:
        row, chunk, _ = schedule.row_task(PLAN, task, _select_chunks(PLAN))
        length = gl.load(seq_len) + row - (schedule.rows(PLAN) - 1)
        qsa.topk_stage(mb.row(row), chunk, length, "q4")


# The rows of a verify differ by a token: two rows end with a full chunk,
# the next two have one block more (a second chunk); at 131072 blocks the
# later rows start a 17th chunk.
@pytest.mark.parametrize("blocks", [8193, 131073])
def test_topk_rows_select_their_own_blocks(blocks):
    """Each row of a launch selects from its own blocks and scores."""
    plan = TOPK_PLAN_ROWS
    g = torch.Generator().manual_seed(blocks)
    scores = torch.randint(0, 4000, (4, blocks), generator=g).float() * 0.25
    lengths = [4 * blocks - 2 + r for r in range(4)]
    assert [length // 4 for length in lengths] == [blocks - 1] * 2 + [blocks] * 2
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    words = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    for r in range(4):
        start = r * plan.row_pairs + plan.offset("isc")
        scratch[start : start + blocks] = (launch_tag(STEP, 0) << 32) | words[r].cuda()
    seq_len = torch.tensor([lengths[-1]], dtype=torch.int32, device="cuda")
    step = torch.full((1,), STEP, dtype=torch.int32, device="cuda")
    _topk_rows_kernel[(plan.grid,)](scratch, step, seq_len, plan.key, num_warps=8)
    torch.cuda.synchronize()
    for r in range(4):
        start = r * plan.row_pairs + plan.offset("sel")
        pairs = scratch[start : start + 512].cpu()
        assert torch.all((pairs >> 32) == launch_tag(STEP, 0))
        row_scores = scores[r, : lengths[r] // 4]
        assert (pairs & 0xFFFFFFFF).tolist() == _tokenspeeds_blocks(row_scores)
