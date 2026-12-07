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
from utils import assert_no_triton_compile, is_cdna4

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
        qsa.score_stage(mb, task, row, "q3")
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
# LDS, and the top-k runs over five chunks of 8192 blocks. At 300003 tokens
# of the 1048576-position geometry a Q3 task scores three key tiles and the
# top-k runs over 19 chunks of 4096 blocks; at 600003, over 19 of 8192. The
# shorter contexts run chunks of 1024 blocks.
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
        (qref.QWEN4_35B_1M, 600003, None, torch.float8_e4m3fn),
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


@pytest.mark.parametrize(
    "kind",
    ["equal", "distinct", "low-bits", "last-chunk", "one-chunk-and-ties", "chunk-ties"],
)
@pytest.mark.parametrize(
    ("topk_plan", "blocks"),
    [
        (TOPK_PLAN, 16384),
        (TOPK_PLAN, 65536),
        (TOPK_PLAN_1M, 16385),
        (TOPK_PLAN_1M, 131072),
        (TOPK_PLAN_1M, 260001),
        (TOPK_PLAN_1M, 262144),
        (TOPK_PLAN_786K, 140000),
        (TOPK_PLAN_786K, 196608),
    ],
    ids=lambda value: str(value) if isinstance(value, int) else "",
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


@gluon.jit
def _score_kernel(scratch, step, cache, PLAN: gl.constexpr):
    """Q3 of every row of the launch."""
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    task, active = schedule.stage_task(PLAN, "q3")
    if active:
        qsa.score_stage(mb, task, qsa.Cache(*cache), "q3")


class _ScoreRequests:
    """Requests of ``chain`` rows each for Q3 alone: a compressed key cache
    with every request's blocks on its own shuffled pages, and each row's
    index queries and index key. A request ``lengths[i]`` tokens long has
    its last ``chain`` tokens in the launch (at most ``SCORE_ROWS``: one
    group)."""

    def __init__(self, geo, chain, lengths, seed):
        self.dims, self.chain, self.lengths = geo.qsa_dims(), chain, lengths
        g = torch.Generator().manual_seed(seed)
        pages = -(-max(lengths) // 256)
        count = len(lengths)
        # Page 0 is unused (TokenSpeed's dummy page).
        self.table = (
            (torch.randperm(count * pages, generator=g) + 1).int().view(count, pages)
        ).cuda()
        self.compressed = (
            (torch.randn(count * pages + 1, 64, 1, IDX, generator=g) * 0.3)
            .bfloat16()
            .cuda()
        )
        self.iq = (
            (torch.randn(count, chain, 4, IDX, generator=g) * 0.3).bfloat16().cuda()
        )
        self.ck = (torch.randn(count, chain, IDX, generator=g) * 0.3).bfloat16().cuda()

    def blocks(self, request, token):
        """The complete blocks of a row."""
        return (self.lengths[request] - self.chain + token + 1) // 4

    def launch(self, requests):
        """Q3 of ``requests`` in one launch: the scratch pairs of each row's
        score region, ``[rows, max_blocks]``."""
        chain, dev = self.chain, "cuda"
        rows = len(requests) * chain
        plan = qsa_plan(self.dims, False, rows, chain, "mxfp4", False).only(("q3",))
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=dev)
        for i, request in enumerate(requests):
            for t in range(chain):
                row = i * chain + t
                iq, ck = self.iq[request, t], self.ck[request, t]
                fill(scratch, plan, "iq", iq.view(torch.int32), TAG, row=row)
                fill(scratch, plan, "ck", ck.view(torch.int32), TAG, row=row)
        seq_len = torch.tensor(
            [self.lengths[r] for r in requests], dtype=torch.int32, device=dev
        )
        table = self.table[requests].contiguous()
        # Q3 reads the lengths, the QSA page tables and the compressed keys.
        positions = torch.zeros(3, rows, dtype=torch.int64, device=dev)
        none_table = torch.zeros(len(requests), 1, dtype=torch.int32, device=dev)
        kv = torch.zeros(1, 2, HEAD, dtype=torch.bfloat16, device=dev)
        raw_key = torch.zeros(1, 4, 1, IDX, dtype=torch.bfloat16, device=dev)
        rope_position = torch.zeros(1, 3, dtype=torch.int64, device=dev)
        _score_kernel[(plan.grid,)](
            scratch,
            torch.full((1,), STEP, dtype=torch.int32, device=dev),
            (
                torch.zeros(1, 64, device=dev),
                positions,
                positions.stride(0),
                seq_len,
                none_table,
                none_table.stride(0),
                PAGE,
                kv,
                kv,
                kv.stride(0),
                table,
                table.stride(0),
                none_table,
                none_table.stride(0),
                self.compressed,
                self.compressed.stride(0),
                raw_key,
                raw_key.stride(0),
                rope_position,
                rope_position.stride(0),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
            ),
            plan.key,
            num_warps=8,
        )
        torch.cuda.synchronize()
        start = plan.offset("isc")
        return torch.stack(
            [
                scratch[start + r * plan.row_pairs :][: self.dims.max_blocks]
                for r in range(rows)
            ]
        )

    def reference(self, request, token):
        """The row's block scores by TokenSpeed's math. The block that a
        token of the launch completes has that token's index key (the cache
        holds another key there)."""
        first = self.lengths[request] - self.chain
        blocks = self.blocks(request, token)
        b = torch.arange(blocks, device="cuda")
        slots = self.table[request][b // 64].long() * 64 + b % 64
        keys = self.compressed.view(-1, IDX)[slots].float()
        if blocks and 4 * blocks - 1 >= first:
            keys[-1] = self.ck[request, 4 * blocks - 1 - first].float()
        return torch.relu(keys @ self.iq[request, token].float().T).sum(-1)


def _check_scores(case, requests, pairs, alone):
    """``pairs`` of a launch of ``requests`` hold each row's scores of its
    own complete blocks and nothing else; ``alone`` has each request's rows
    from a launch of that request only."""
    tag = launch_tag(STEP, 0)
    for i, request in enumerate(requests):
        for t in range(case.chain):
            row = pairs[i * case.chain + t]
            blocks = case.blocks(request, t)
            # A request selects only among more than TOPK_BLOCKS blocks, and
            # the rows of a group share its tiles: the group has scores once
            # its last row has that many (the rows are one group).
            scored = blocks if case.blocks(request, case.chain - 1) > 512 else 0
            assert not torch.any(row[scored:]), (request, t)
            assert torch.all((row[:scored] >> 32) == tag), (request, t)
            if not scored:
                continue
            got = (row[:scored] & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
            torch.testing.assert_close(
                got, case.reference(request, t), rtol=1e-4, atol=1e-4
            )
            # A score depends neither on the other requests of the launch
            # nor on the task that computes it.
            assert torch.equal(row, alone[request][t]), (request, t)


# The tasks share out the blocks of all row groups, in group order:
# - 8 requests from no selection to 1040000 tokens: a task's run lies in one
#   group or crosses into the next, and the first group has no blocks;
# - 6 requests (their slots of staged pages round up to 8): three groups of
#   513 or 514 blocks between two long ones, where one task's run (1999
#   blocks from block 249875 of the first) spans all five; the last
#   group has no blocks;
# - rows of a request in one group, at every place of the launch's tokens in
#   a block: the block a token completes comes from that token's mailbox;
# - 2 and 3 requests of 2 to 4 rows; Qwen3.8 Flash Next's 262144 positions;
# - no request with more than TOPK_BLOCKS blocks: nothing to score.
@pytest.mark.parametrize(
    ("geo", "chain", "lengths"),
    [
        (
            qref.QWEN4_35B_1M,
            1,
            (400, 2100, 9000, 40001, 131075, 300003, 524288, 1040000),
        ),
        (qref.QWEN4_35B_1M, 1, (1000000, 2052, 2056, 2059, 1040000, 2048)),
        (qref.QWEN4_35B_1M, 4, (1040000,)),
        (qref.QWEN4_35B_1M, 4, (1040001,)),
        (qref.QWEN4_35B_1M, 4, (1040002,)),
        (qref.QWEN4_35B_1M, 4, (1040003,)),
        (qref.QWEN4_35B_1M, 4, (300003, 2054)),
        (qref.QWEN4_35B_1M, 3, (2051, 700001)),
        (qref.QWEN4_35B_1M, 2, (2048, 2049, 100000)),
        (qref.FLASH_NEXT, 1, (400, 2100, 9000, 40001, 131075, 250003, 262143, 5000)),
        (qref.QWEN4_35B, 4, (36003, 2600)),
        (qref.QWEN4_35B_1M, 1, (2051, 400, 2047, 1)),
    ],
    ids=lambda value: "" if isinstance(value, int) else getattr(value, "name", None),
)
def test_score_runs_share_the_blocks_of_all_groups(geo, chain, lengths):
    case = _ScoreRequests(geo, chain, lengths, seed=sum(lengths))
    requests = list(range(len(lengths)))
    alone = [case.launch([r]) for r in requests]
    _check_scores(case, requests, case.launch(requests), alone)


def test_score_stage_compiles_once_for_all_lengths():
    """The requests' lengths, and with them the run of every task and the
    groups it crosses, are runtime values: one kernel serves them all."""
    lengths = [
        (2049, 2052, 524288, 2060),
        (1040000, 400, 300003, 8191),
        (2048, 2047, 400, 1),
        (131073, 131072, 131071, 131070),
    ]
    cases = [_ScoreRequests(qref.QWEN4_35B_1M, 1, case, seed=7) for case in lengths]
    requests = list(range(4))
    alone = [[case.launch([r]) for r in requests] for case in cases]
    pairs = cases[0].launch(requests)
    _check_scores(cases[0], requests, pairs, alone[0])
    with assert_no_triton_compile(_score_kernel):
        for case, rows in zip(cases[1:], alone[1:], strict=True):
            _check_scores(case, requests, case.launch(requests), rows)
