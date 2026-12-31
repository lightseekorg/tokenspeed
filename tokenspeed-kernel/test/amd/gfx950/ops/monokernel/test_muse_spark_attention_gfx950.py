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

"""Muse Spark attention stages (head, attn, merge) of one rank, for one
decode row or the chained rows of a speculative verify."""

from __future__ import annotations

from types import SimpleNamespace

import muse_spark_reference as ref
import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import fill, payloads  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (
    attention,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    qkvg as qkvg_stage,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.layer import (  # noqa: E402
    FULL_SPLITS,
    SLIDING_SPLITS,
    attn_splits,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    Plan,
    launch_tag,
)

HEAD, HEADS, KV_HEADS, GROUP, PAGE = 64, 16, 2, 8, 64
QKVG = 2304
K_ROW, V_ROW, GATE_ROW = 1024, 1152, 1280


@gluon.jit
def attention_kernel(
    scratch,
    step,
    seq_len,
    slot,
    table,
    table_stride,
    k_cache,
    v_cache,
    cos_sin,
    proj,
    PLAN: gl.constexpr,
    SPLITS: gl.constexpr,
    WINDOW: gl.constexpr,
    ROPE: gl.constexpr,
    OWN: gl.constexpr,
):
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, 0), PLAN, None)
    task, active = schedule.stage_task(PLAN, "head")
    if active:
        # With OWN the launch projects its own q | k | v (the qkvg region),
        # and proj is unused.
        attention.head_stage(
            mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj, ROPE, OWN, "head"
        )
    pair = attention.paired_lengths(PLAN, seq_len, SPLITS)
    if attention.has_paired_splits(PLAN, SPLITS):
        # Two splits an attn task: one task a CTA, in one round.
        task, half, active = attention.attn_task(
            PLAN,
            gl.load(seq_len),
            attention.is_fp8(k_cache.dtype.element_ty),
        )
        if active:
            attention.attn_stage(
                mb,
                task,
                half,
                seq_len,
                pair,
                table,
                table_stride,
                k_cache,
                v_cache,
                cos_sin,
                proj,
                ROPE,
                OWN,
                SPLITS,
                WINDOW,
                "attn",
            )
    else:
        G: gl.constexpr = schedule.grid(PLAN)
        attn_task, attn_rounds = schedule.stage_rounds(PLAN, "attn")
        for i in range(attn_rounds):
            attention.attn_stage(
                mb,
                attn_task + i * G,
                0,
                seq_len,
                pair,
                table,
                table_stride,
                k_cache,
                v_cache,
                cos_sin,
                proj,
                ROPE,
                OWN,
                SPLITS,
                WINDOW,
                "attn",
            )
    task, active = schedule.stage_task(PLAN, "merge")
    if active:
        attention.merge_stage(mb, task, SPLITS, "merge")


def _row_pairs(regions) -> int:
    return Plan(grid=256, stages=(), regions=regions, rows=1, chain=1).row_pairs


def _plan(
    splits: int,
    rows: int,
    chain: int,
    merge_heads: int,
    *,
    paired: bool,
    layout: int | None = None,
    fixed_base: int | None = None,
) -> Plan:
    """The stages of ``rows`` rows (requests of ``chain`` tokens), with two
    splits an attn task where ``paired`` (``attention.stages``). A sliding
    layer's merge tasks of one q head take the zero-sentinel handoff where
    the layer's launches do (``attention.zs_handoff``); merge tasks of two
    and a full layer's do not. The regions and the fixed regions are sized
    for ``layout`` splits (``splits`` by default), the fixed regions from
    ``fixed_base`` (past the rows by default)."""
    layout = splits if layout is None else layout
    regions = qkvg_stage.REGIONS + attention.regions(layout, layout)
    return Plan(
        grid=256,
        stages=attention.stages(
            {"head": 0, "attn": 32, "merge": 18},
            splits,
            rows,
            chain,
            True,
            merge_heads,
            zs=splits == SLIDING_SPLITS
            and merge_heads == 1
            and attention.zs_handoff(rows, chain),
            paired=paired,
        ),
        regions=regions,
        rows=rows,
        chain=chain,
        external=("qkvg", "gate"),
        fixed=attention.fixed(layout),
        fixed_base=rows * _row_pairs(regions) if fixed_base is None else fixed_base,
    )


def _check_scratch_after(plan: Plan, scratch: torch.Tensor, fresh: bool) -> None:
    """A launch leaves ``part_zs`` zero (its merge tasks zero the words they
    read). On a ``fresh`` scratch a launch with zero-sentinel words also
    leaves the plain words' and the flags' regions zero: it stores no plain
    word and raises no flag."""
    at = plan.offset("part_zs")
    assert not scratch[at : at + dict(plan.fixed)["part_zs"]].any()
    if fresh and "part_zs" in plan.stage("attn").writes:
        for region in ("part", "pflag"):
            n = dict(plan.regions)[region]
            for row in range(plan.rows):
                start = plan.offset(region) + row * plan.row_pairs
                assert not scratch[start : start + n].any(), (region, row)


_LENGTHS = [
    (6, 2048, SLIDING_SPLITS),
    (3000, 2048, SLIDING_SPLITS),
    # Fewer keys than one chunk: only split 0 has cached keys, and the
    # last split, which takes the launch's tokens, has none.
    (6, 0, FULL_SPLITS),
    (3000, 0, FULL_SPLITS),
    (9000, 0, FULL_SPLITS),
]
# (rows, requests) of a launch in two halves: one decode row or a verify's 8
# chained rows, of one request or two. Each length runs one half with a BF16
# cache and the other with FP8, swapping from one length to the next: every
# length runs every (rows, requests), and each kind of layer every (rows,
# requests) with both cache dtypes (each a compiled specialization).
_LAUNCHES = (((1, 1), (8, 2)), ((1, 2), (8, 1)))


def _attention_cases() -> list:
    cases = []
    for i, (length, window, splits) in enumerate(_LENGTHS):
        for d, (kv_dtype, name) in enumerate(
            ((torch.bfloat16, "bf16"), (torch.float8_e4m3fn, "fp8"))
        ):
            for rows, requests in _LAUNCHES[(i + d) % 2]:
                cases.append(
                    pytest.param(
                        length,
                        window,
                        splits,
                        rows,
                        requests,
                        kv_dtype,
                        id=f"{length}-{window}-{splits}-{rows}-{requests}-{name}",
                    )
                )
    return cases


@pytest.mark.parametrize(
    "length, window, splits, rows, requests, kv_dtype", _attention_cases()
)
def test_attention_matches_the_regular_path_math(
    length, window, splits, rows, requests, kv_dtype
):
    """``requests`` requests of ``rows`` tokens each in one launch: each
    attends its own cache (its length and page table) and takes its own
    tokens' keys from the projection. An FP8 cache holds the regular path's
    unit-scale e4m3 bytes: the rows' K and V round once to it."""
    _check_attention(
        length,
        window,
        splits,
        rows,
        requests,
        kv_dtype,
        page_base=0,
        position_base=0,
        paired=False,
    )


# Long contexts, once each: the served shape (one request's verify on the
# FP8 cache, the key groups) at a long agentic context (~14 key chunks a
# split, the last one masked), a single decode row there (the splits without
# key groups), two requests over several key chunks a split, and just past
# LONG_KEYS on a BF16 cache, whose whole-page splits leave the last non-empty
# split a single (masked) chunk and the splits after it none: the key-group
# loop's first chunk, set up before the loop, is then also its last.
@pytest.mark.parametrize(
    "length,rows,requests,kv_dtype",
    [
        (230000, 8, 1, torch.float8_e4m3fn),
        (230000, 1, 1, torch.float8_e4m3fn),
        (50000, 8, 2, torch.bfloat16),
        (33000, 8, 1, torch.bfloat16),
    ],
)
def test_long_context_attention_matches_the_regular_path_math(
    length, rows, requests, kv_dtype
):
    _check_attention(
        length,
        0,
        FULL_SPLITS,
        rows,
        requests,
        kv_dtype,
        page_base=0,
        position_base=0,
        paired=False,
    )


# Two splits an attn task (attention.stages' paired) on a full layer: two
# requests of 8 chained tokens, so 64 tasks a request and KV head, a split a
# key group. Below LONG_KEYS the key groups take BF16 q and per-key copies;
# from it the long path's products and copies (an FP8 cache's FP8 scores, a
# BF16 cache's whole-page splits). The second request is 37 keys longer
# (_case). At 6 keys most tasks have none, at 8191 a task walks 1 chunk (the
# second request's 2), at 9000 2.
_PAIRED_CASES = [
    (length, kv_dtype)
    for length in (6, 3000, 8191, 9000)
    for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn)
] + [
    (33000, torch.bfloat16),
    (50000, torch.bfloat16),
    (230000, torch.float8_e4m3fn),
    # LONG_KEYS cached keys in an FP8 cache: the key groups' FP8 products.
    (int(attention.LONG_KEYS) + 1, torch.float8_e4m3fn),
    # LONG_SPLIT_KEYS - 1 cached keys in an FP8 cache, LONG_SPLIT_KEYS, then one
    # more. One request alone turns from the key groups to splits of whole
    # 256-key chunks: 3 or 4 an even split and 1 or 2 an odd one, then a chunk
    # of one key more.
    (int(attention.LONG_SPLIT_KEYS), torch.float8_e4m3fn),
    (int(attention.LONG_SPLIT_KEYS) + 1, torch.float8_e4m3fn),
    (int(attention.LONG_SPLIT_KEYS) + 2, torch.float8_e4m3fn),
    # WIDE_KEYS - 1 cached keys, then WIDE_KEYS: a split's keys turn from a key
    # group's into its own run of keys.
    (int(attention.WIDE_KEYS), torch.float8_e4m3fn),
    (int(attention.WIDE_KEYS) + 1, torch.float8_e4m3fn),
    (int(attention.WIDE_KEYS) + 1, torch.bfloat16),
]


@pytest.mark.parametrize("length,kv_dtype", _PAIRED_CASES)
def test_two_splits_an_attn_task_match_the_regular_path_math(length, kv_dtype):
    _check_attention(
        length,
        0,
        FULL_SPLITS,
        8,
        2,
        kv_dtype,
        page_base=0,
        position_base=0,
        paired=True,
    )


# One request of 8 chained tokens, two of its splits a task as above. At 3000
# keys a task's keys fit in key group 0 (group 1 holds only the last task's
# launch tokens).
@pytest.mark.parametrize("length,kv_dtype", _PAIRED_CASES)
def test_two_splits_an_attn_task_of_one_request_match_the_regular_path_math(
    length, kv_dtype
):
    _check_attention(
        length,
        0,
        FULL_SPLITS,
        8,
        1,
        kv_dtype,
        page_base=0,
        position_base=0,
        paired=True,
    )


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "lengths",
    [
        # Both request orders on the serial path, with zero, one and
        # two requests above the wide threshold.
        (62001, 109001),
        (109001, 62001),
        (128001, 195001),
        (195001, 128001),
        (210001, 187001),
        (187001, 210001),
        (9000, 9037),
        (33000, 33037),
        # The last length of the key groups with an FP8 cache, then the first of
        # _long_split in the request's own launch.
        (int(attention.LONG_SPLIT_KEYS), int(attention.LONG_SPLIT_KEYS) + 1),
        (int(attention.WIDE_KEYS) - 10, int(attention.WIDE_KEYS) + 27),
        (200000, 200037),
        # _case includes the first new token. Cross the wide threshold
        # with a short peer and the sharing margin with either peer first.
        (8001, int(attention.WIDE_KEYS)),
        (8001, int(attention.WIDE_KEYS) + 1),
        (int(attention.WIDE_KEYS) + 1, 8001),
        (120001, 280960),
        (120001, 280961),
        (280960, 120001),
        (280961, 120001),
        # Both requests wide. The shorter one's first round takes half.
        (260001, 300960),
        (260001, 300961),
        (300961, 260001),
        (8000, 400000),
        (400000, 8000),
        (200000, 400000),
        (400000, 200000),
    ],
)
def test_two_splits_an_attn_task_give_each_request_the_z_of_its_own_launch(
    lengths, kv_dtype
):
    """Two requests of 8 chained tokens in one launch with two splits an
    attn task publish, bit for bit, the z of each request's launch of its
    own (FULL_SPLITS splits, two a task): a request's tasks, keys and sums do
    not depend on the other request. From LONG_SPLIT_KEYS cached keys of an
    FP8 cache a launch of one request has other splits
    (``attention.has_long_splits``). The request is then compared with a
    launch of itself twice."""
    case = _case(lengths[0], 0, 8, 2, kv_dtype, 0, 0, second_length=lengths[1])
    cs_dev = _placed_at(case.cs, 0)
    plan = _plan(FULL_SPLITS, 16, 8, 2, paired=True)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    both, _, _ = _launch(case, plan, scratch, cs_dev, FULL_SPLITS, 5)
    for b in range(2):
        long = lengths[b] > int(attention.LONG_SPLIT_KEYS)
        copies = 2 if long and kv_dtype == torch.float8_e4m3fn else 1
        plan = _plan(FULL_SPLITS, 8 * copies, 8, copies, paired=True)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        own = _only_request(case, b, copies)
        alone, _, _ = _launch(own, plan, scratch, cs_dev, FULL_SPLITS, 5)
        for t in range(8):
            assert torch.equal(both[8 * b + t], alone[t]), (b, t)


@pytest.mark.parametrize(
    "length",
    [9000, int(attention.LONG_KEYS) + 1, int(attention.LONG_SPLIT_KEYS) + 1],
)
def test_a_projection_handed_on_by_the_launch_before_gives_the_same_z(length):
    """One request of 8 chained tokens on an FP8 cache whose attn tasks load
    q | k | v from the buffer that the launch before filled publishes, bit for
    bit, the z of a launch that projects its own: below LONG_KEYS cached keys,
    from there, and from LONG_SPLIT_KEYS."""
    case = _case(length, 0, 8, 1, torch.float8_e4m3fn, 0, 0)
    cs_dev = _placed_at(case.cs, 0)
    plan = _plan(FULL_SPLITS, 8, 8, 1, paired=True)
    z = {}
    for own in (True, False):
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        z[own], _, _ = _launch(case, plan, scratch, cs_dev, FULL_SPLITS, 5, own=own)
    for row in range(8):
        assert torch.equal(z[False][row], z[True][row]), row


# The first page whose first element lies past 2^31 elements of a cache.
FAR_PAGE = (1 << 31) // (PAGE * KV_HEADS * HEAD) + 1


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "length,window,splits",
    [
        (3000, 2048, SLIDING_SPLITS),
        (9000, 0, FULL_SPLITS),
        # From LONG_KEYS cached keys a full layer's 8-token chains take the
        # key groups: a BF16 cache's whole-page copies (_issue_page), an FP8
        # cache's FP8 scores.
        (int(attention.LONG_KEYS) + 1000, 0, FULL_SPLITS),
    ],
)
def test_attention_reaches_pages_past_2_31_cache_elements(
    length, window, splits, kv_dtype
):
    """Pages and slots at the far end of a large cache: every page of the
    launch starts past 2^31 elements, so a page or slot offset computed in
    int32 reads and writes the wrong place. Only the far end is filled.
    Each launch is two requests of 8 chained tokens."""
    _check_attention(
        length,
        window,
        splits,
        8,
        2,
        kv_dtype,
        page_base=FAR_PAGE,
        position_base=0,
        paired=False,
    )


def test_long_splits_reach_pages_past_2_31_cache_elements():
    """The same for one request from LONG_SPLIT_KEYS cached keys of an FP8
    cache, whose waves copy their own pages (kv_waves)."""
    _check_attention(
        int(attention.LONG_SPLIT_KEYS) + 1,
        0,
        FULL_SPLITS,
        8,
        1,
        torch.float8_e4m3fn,
        page_base=FAR_PAGE,
        position_base=0,
        paired=True,
    )


# The first position whose RoPE row lies past 2^31 elements of the table.
FAR_POSITION = (1 << 31) // HEAD


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_sliding_attention_reaches_rope_rows_past_2_31_elements(kv_dtype):
    """Positions at the far end of a large RoPE table: every row's RoPE row
    (read by the head and attn stages) starts past 2^31 elements, so a row
    offset computed in int32 reads the wrong place. A sliding layer reads
    only its window's pages; only those and the rows' RoPE rows are filled."""
    _check_attention(
        3000,
        2048,
        SLIDING_SPLITS,
        8,
        2,
        kv_dtype,
        page_base=0,
        position_base=FAR_POSITION,
        paired=False,
    )


def _case(
    length,
    window,
    rows,
    requests,
    kv_dtype,
    page_base,
    position_base,
    *,
    second_length: int | None = None,
):
    """The inputs of a launch of ``requests`` requests of ``rows`` tokens (see
    :func:`_check_attention`)."""
    assert position_base % PAGE == 0
    assert position_base == 0 or (window and length >= window)
    g = torch.Generator().manual_seed(length + window)
    # Requests have disjoint pages.
    lengths = [position_base + length + 37 * b for b in range(requests)]
    if second_length is not None:
        assert requests == 2
        lengths[1] = position_base + second_length
    ends = [n + rows - 1 for n in lengths]
    skip = position_base // PAGE
    used = [(e + PAGE - 1) // PAGE - skip for e in ends]
    pages = sum(used) + 3
    perm = torch.randperm(pages, generator=g) + 1
    tables, at = [], 0
    for u in used:
        live = perm[at : at + u].to(torch.int32)
        tables.append(torch.cat([torch.zeros(skip, dtype=torch.int32), live]))
        at += u
    width = skip + max(used)
    table = torch.zeros(requests, width, dtype=torch.int32)
    for b, t in enumerate(tables):
        table[b, : len(t)] = t
    k_cache = torch.randn(pages + 2, PAGE, KV_HEADS, HEAD, generator=g).to(kv_dtype)
    v_cache = torch.randn(pages + 2, PAGE, KV_HEADS, HEAD, generator=g).to(kv_dtype)
    R = requests * rows
    qkvg = torch.randn(R, QKVG, generator=g).to(torch.bfloat16)
    cs = ref.rope_rows(position_base, max(ends) + 1 - position_base)
    positions = torch.cat([torch.arange(n - 1, n - 1 + rows) for n in lengths])
    slots = torch.cat(
        [
            tables[b][positions[b * rows : (b + 1) * rows] // PAGE].long() * PAGE
            + positions[b * rows : (b + 1) * rows] % PAGE
            for b in range(requests)
        ]
    )
    return SimpleNamespace(
        window=window,
        rows=rows,
        requests=requests,
        page_base=page_base,
        lengths=lengths,
        tables=tables,
        table=table,
        width=width,
        k_cache=k_cache,
        v_cache=v_cache,
        qkvg=qkvg,
        cs=cs,
        positions=positions,
        slots=slots,
    )


def _only_request(case, b, copies):
    """Request ``b`` of ``case`` (:func:`_case`) as a launch of its own, as
    ``copies`` equal requests: its rows, its page table row and its slots, on
    the same cache and RoPE rows."""
    at = slice(b * case.rows, (b + 1) * case.rows)
    return SimpleNamespace(
        **{
            **vars(case),
            "requests": copies,
            "lengths": case.lengths[b : b + 1] * copies,
            "tables": case.tables[b : b + 1] * copies,
            "table": case.table[b : b + 1].repeat(copies, 1),
            "qkvg": case.qkvg[at].repeat(copies, 1),
            "positions": case.positions[at].repeat(copies),
            "slots": case.slots[at].repeat(copies),
        }
    )


def _launch(case, plan, scratch, cs_dev, splits, step, *, own=True):
    """One launch of ``case`` under ``plan`` on ``scratch`` at ``step``, on a
    copy of the cache with stale values in the cache slots of the launch's
    tokens. The launch projects its own q | k | v (``own``), or reads them
    from the buffer of a launch before. Returns z of every row and the cache
    copy."""
    tag = launch_tag(step, 0)
    kc, vc = (_placed_at(c, case.page_base) for c in (case.k_cache, case.v_cache))
    # The projection's two K halves: each half of the value (exact), so
    # their FP32 sum is the BF16 value.
    proj = torch.zeros(plan.rows, 2 * GATE_ROW, dtype=torch.int32, device="cuda")
    for row in range(plan.rows):
        for region, part in (
            ("qkvg", case.qkvg[row, :GATE_ROW]),
            ("gate", case.qkvg[row, GATE_ROW:]),
        ):
            half = (part.float() / 2).view(torch.int32)
            values = torch.cat([half, half]).cuda()
            if region == "qkvg" and not own:
                proj[row] = values
            else:
                fill(scratch, plan, region, values, tag, row=row)
    page_base = case.page_base
    attention_kernel[(plan.grid,)](
        scratch,
        torch.full((1,), step, dtype=torch.int32, device="cuda"),
        (case.positions + 1).to(torch.int32).cuda(),
        (case.slots + page_base * PAGE).to(torch.int32).cuda(),
        (case.table + page_base * (case.table != 0)).to(torch.int32).cuda(),
        case.width,
        kc,
        vc,
        cs_dev,
        proj,
        plan.key,
        splits,
        case.window,
        case.window != 0,
        own,
        num_warps=8,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    z = [
        payloads(scratch, plan, "z", HEADS * HEAD // 2, tag, row=row).cpu()
        for row in range(plan.rows)
    ]
    return z, kc, vc


def _check_attention(
    length,
    window,
    splits,
    rows,
    requests,
    kv_dtype,
    page_base,
    position_base,
    *,
    paired,
):
    """One launch of ``requests`` requests of ``rows`` tokens against the
    regular path's math; the cache's pages are numbered from ``page_base``
    (the pages below it are allocated and never touched). The requests'
    positions start at ``position_base`` (a multiple of ``PAGE``): the
    positions below it have no pages and no RoPE rows, so a layer that
    attends them is not checked. With ``paired`` an attn task takes two splits
    (:func:`_plan`). The launch runs twice, with merge tasks of one q head
    and of two (the layer's merge past 8 rows): both publish the same z, bit
    for bit. On a sliding layer, from chains of 3 tokens up to 8 rows, the
    first hands off through zero-sentinel words and the second through
    plain words and flags."""
    case = _case(length, window, rows, requests, kv_dtype, page_base, position_base)
    lengths, tables, slots = case.lengths, case.tables, case.slots
    k_cache, v_cache, qkvg, cs = case.k_cache, case.v_cache, case.qkvg, case.cs
    R = requests * rows
    cs_dev = _placed_at(cs, position_base)
    # z of every row, of the launch whose merge tasks take 1 and 2 q heads.
    # Each launch gets its own copy of the cache, so both see the same
    # inputs. The cache checks below read the second launch's copy.
    z = {}
    for merge_heads in (1, 2):
        plan = _plan(splits, R, rows, merge_heads, paired=paired)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        z[merge_heads], kc, vc = _launch(case, plan, scratch, cs_dev, splits, 5)
        _check_scratch_after(plan, scratch, fresh=True)
        del scratch
    for row in range(R):
        assert torch.equal(z[1][row], z[2][row]), row

    for b in range(requests):
        # Reference: the regular path's math with its BF16 rounding points.
        # The cache slots of the launch's tokens hold stale values: the
        # kernel must take those keys from the projection.
        _, k, v, _, z_exact, z_error = ref.attention_z(
            qkvg[b * rows : (b + 1) * rows],
            k_cache.view(-1, KV_HEADS, HEAD),
            v_cache.view(-1, KV_HEADS, HEAD),
            tables[b],
            lengths[b],
            window,
            cs[lengths[b] - 1 - position_base :],
            long_splits=paired and requests == 1,
        )
        for t in range(rows):
            row = b * rows + t
            # z_error: the kernel's BF16 softmax weights, FP32 sums and two
            # BF16 roundings (the attention output and z).
            err = (z[1][row].view(torch.bfloat16).float() - z_exact[t]).abs()
            assert torch.all(err <= z_error[t]), float((err / z_error[t]).max())
            # The cache gets the rotated k and the raw v of each row's token.
            slot = slots[row] + page_base * PAGE
            got_k = kc.view(-1, KV_HEADS, HEAD)[slot].cpu()
            got_v = vc.view(-1, KV_HEADS, HEAD)[slot].cpu()
            # FP32 norm sums in another order: within one step of k's dtype
            # (BF16 2^-7, e4m3 2^-3).
            step_k = 2**-7 if kv_dtype == torch.bfloat16 else 2**-3
            torch.testing.assert_close(
                got_k.float(), k[t].float(), rtol=step_k, atol=1e-2
            )
            assert torch.equal(got_v.view(torch.uint8), v[t].view(torch.uint8))


# Launches that share one scratch, in this order: (full, rows, requests), as
# the layer launches them. 8 rows of a sliding layer hand off through
# zero-sentinel words (its merge on CTAs with and without an attn task). A
# full layer, 16 rows and one row do not, and must leave part_zs alone.
_SHARED = (
    (False, 8, 1),
    (True, 8, 1),
    (False, 8, 2),
    (True, 1, 1),
    (True, 8, 1),
    (False, 8, 1),
)


def _shared_runs(launches) -> list:
    """The ``(plan, case, RoPE table, splits)`` of each of ``launches``
    (``_SHARED``'s fields) as the layer runs them, on one scratch laid out
    alike for all: the regions sized for the full layer's splits, the fixed
    regions past the rows of every launch."""
    regions = qkvg_stage.REGIONS + attention.regions(FULL_SPLITS, FULL_SPLITS)
    fixed_base = max(r * q for _, r, q in launches) * _row_pairs(regions)
    runs = []
    for full, rows, requests in launches:
        R = rows * requests
        splits = attn_splits(full)
        plan = _plan(
            splits,
            R,
            rows,
            2 if R > 8 else 1,
            paired=full and rows == 8,
            layout=FULL_SPLITS,
            fixed_base=fixed_base,
        )
        window = 0 if full else 2048
        case = _case(3000, window, rows, requests, torch.bfloat16, 0, 0)
        runs.append((plan, case, _placed_at(case.cs, 0), splits))
    return runs


def test_launches_of_every_kind_in_a_row_share_one_scratch():
    """Launches of both kinds of layer and of 8, 16 and 1 rows, one after
    another on one scratch, publish the z of the same launch on a fresh
    scratch, and each leaves part_zs zero: a word that one launch left set
    would read as stored in the next. The stale pairs of the launches before
    carry other tags."""
    runs = _shared_runs(_SHARED)
    shared = torch.zeros(
        max(plan.scratch_pairs for plan, *_ in runs), dtype=torch.int64, device="cuda"
    )
    for step, (plan, case, cs_dev, splits) in enumerate(runs, 10):
        fresh = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        want, _, _ = _launch(case, plan, fresh, cs_dev, splits, step)
        _check_scratch_after(plan, fresh, fresh=True)
        del fresh
        got, _, _ = _launch(case, plan, shared, cs_dev, splits, step)
        _check_scratch_after(plan, shared, fresh=False)
        for row in range(plan.rows):
            assert torch.equal(got[row], want[row]), (step, row)


@pytest.mark.parametrize(
    "before", [(True, 8, 1), (False, 8, 2)], ids=["full", "sliding-16-rows"]
)
def test_a_plain_lse_word_with_the_bits_of_a_tag_is_no_lse_pair(before):
    """Full layers and 16 rows of a sliding one store their LSE as plain FP32
    words, 8 rows of a sliding one as tagged pairs. At step 2**24 the tag has
    the bits of an FP32 value just above 2, which an LSE can have: with every
    LSE word of the launch before at that value, the 8-row launch still waits
    for its own LSE and publishes the z of the same launch on a fresh
    scratch. (Its merge tasks on CTAs without an attn task poll long before
    the attn tasks put.)"""
    (first, *first_run), (plan, *run) = _shared_runs((before, (False, 8, 1)))
    assert "part_zs" not in first.stage("attn").writes
    assert "part_zs" in plan.stage("attn").writes
    shared = torch.zeros(first.scratch_pairs, dtype=torch.int64, device="cuda")
    _launch(first_run[0], first, shared, *first_run[1:], 5)
    step = 2**24
    for row in range(first.rows):
        at = first.offset("lse") + row * first.row_pairs
        words = shared[at : at + dict(first.regions)["lse"]].view(torch.int32)
        assert words.any(), row
        words[words != 0] = launch_tag(step, 0)
    fresh = torch.zeros_like(shared)
    want, _, _ = _launch(run[0], plan, fresh, *run[1:], step)
    got, _, _ = _launch(run[0], plan, shared, *run[1:], step)
    for row in range(plan.rows):
        assert torch.equal(got[row], want[row]), row


def _placed_at(t: torch.Tensor, first: int) -> torch.Tensor:
    """``t``'s rows (a cache's pages, a RoPE table's rows) on the device as
    rows from ``first`` on of a tensor that large; the rows below stay
    unwritten."""
    if not first:
        return t.clone().cuda()
    out = torch.empty((first + t.shape[0], *t.shape[1:]), dtype=t.dtype, device="cuda")
    out[first:] = t.cuda()
    return out
