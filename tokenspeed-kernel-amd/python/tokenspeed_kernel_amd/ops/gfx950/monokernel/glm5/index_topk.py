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
"""GLM-5.3 index selection in one launch: score the index keys, keep the top 2048.

A row scores every cached index key of its request against its index query (32
weighted heads) and keeps the 2048 best. The regular path
(``gluon_dsa_decode_topk_standard_gfx950``) scores into global memory and
selects in one or two more launches. Here the scores never leave the
workgroup that computed them, and one hand-off carries the candidates:

* **Score** (``topk_score.py``, every task). A request's keys are dealt to the
  tasks. A task scores its keys for all rows of the request in LDS and sends
  each row's selector the best of them.
* **Select** (``topk_select.py``, one task a row). The selector finds the
  2048th of the listed keys in LDS and writes the slots.

The scores have the regular path's bits, except that a score which is not
finite counts as the greatest or, if it is not a number, the lowest finite one.

Ties: a higher score wins, and of equal scores the lower position in the
request. The selection thus does not depend on where the pool holds the pages
or on the other requests of the batch. The regular path keeps the same keys
except among those whose score equals the 2048th one, where it goes by its own
listing order.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import sparse_mla
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims, topk_score
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.index_plane import (
    HEADS,
    KEY_DIM,
    PAGE,
    PAGE_BYTES,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.topk_score import (
    NW,
    TASKS,
    score_stage,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.topk_select import (
    TOPK,
    select_stage,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

MAX_REQS = 2  # more gain too little: ops/README.md
MAX_CHAIN = 6  # most token rows of a request
MAX_PAGES = 2**24  # of a request: positions and slots are int32
WORDS = topk_score.WORDS


def _launch_metadata(grid, kernel, args):
    """Count every page of the block tables as full: the key counts are on the
    GPU. Two operations per multiply-add of the head scores."""
    rows = args["REQS"] * args["CHAIN"]
    pages = args["REQS"] * args["table_width"]
    keys = pages * int(PAGE)
    return {
        "name": f"{kernel.name} (rows={rows}, pages<={pages})",
        "flops8": 2 * args["CHAIN"] * keys * int(HEADS) * int(KEY_DIM),
        "bytes": pages * int(PAGE_BYTES) + rows * int(TOPK) * 4,
    }


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=("weight_stride", "table_width", "out_stride"),
    # In a batch that also prefills, the decode requests start at any row.
    do_not_specialize_on_alignment=(
        "weights",
        "seq_lens",
        "block_table",
        "out",
        "lens_out",
    ),
)
def gluon_glm5_index_topk_gfx950(wbuf, q, q_scales, keys, weights, seq_lens, block_table, out, lens_out, weight_stride, table_width, out_stride, model_scale, trace_buf, PLAN: gl.constexpr, REQS: gl.constexpr, CHAIN: gl.constexpr,):  # fmt: skip
    """The index selection of one layer as a launch of its own."""
    stamps = trace.allocate(trace_buf)
    # The plan has no tagged regions: the mailbox carries its poll bounds.
    mb = mailbox.Mailbox(wbuf, gl.full([], 0, gl.int32), PLAN, stamps)
    gl.static_assert(schedule.stage_tasks(PLAN, "score") == TASKS)
    task, _ = schedule.stage_task(PLAN, "score")
    row, selects = schedule.stage_task(PLAN, "select")
    ranges = gl.allocate_shared_memory(gl.int64, [32], topk_score.flat())
    lens = score_stage(
        mb, wbuf, task, q, q_scales, keys, weights, weight_stride, seq_lens,
        block_table, table_width, model_scale, ranges, REQS, CHAIN,
    )  # fmt: skip
    if selects:
        gl.barrier()
        source = topk_score.MemoryQueries(q, q_scales, weights, weight_stride, None)
        select_stage(
            mb, wbuf, row, source, keys, block_table, table_width, lens, ranges, out,
            lens_out, out_stride, model_scale, REQS, CHAIN,
        )  # fmt: skip
    trace.flush(stamps, trace_buf)


def index_topk_plan(rows: int, chain: int) -> Plan:
    """The stand-alone launch's plan. A layer launch that hosts these stages
    keeps their names and tasks and moves the bases, but both stay on one CTA:
    a selector starts from the lengths and the score ranges of its CTA's score
    task."""
    return Plan(
        grid=dims.GRID,
        stages=(
            Stage("score", dims.GRID, 0),
            Stage("select", rows, 0),
        ),
        regions=(),
        rows=rows,
        chain=chain,
    )


def _fits_formats(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    page_size: int,
    topk: int,
) -> bool:
    """:func:`fits_index_topk` for what does not change from batch to batch."""
    row_bytes = int(PAGE_BYTES) // int(PAGE)
    return (
        (page_size, topk) == (int(PAGE), int(TOPK))
        and q.dtype == torch.float8_e4m3fn
        and q_scales is not None
        and q_scales.dtype == torch.float32
        and weights.dtype == torch.bfloat16
        and seq_lens.dtype == block_table.dtype == torch.int32
        and index_k_cache.dtype == torch.uint8
        and tuple(q.shape[1:]) == (int(HEADS), int(KEY_DIM))
        and q_scales.shape == weights.shape == q.shape[:2]
        and block_table.dim() == 2
        and index_k_cache.dim() == 2
        and index_k_cache.shape[1] in (int(PAGE_BYTES), row_bytes)
        # Whole pages, whose scales load as FP32 words: the regular path raises
        # for any other cache.
        and index_k_cache.numel() % int(PAGE_BYTES) == 0
        and index_k_cache.storage_offset() % 4 == 0
        # The memory layouts. Pairs of weights load as words, so their rows
        # start at even elements.
        and all(
            t.is_contiguous()
            for t in (q, q_scales, seq_lens, block_table, index_k_cache)
        )
        and weights.stride(1) == 1
        and weights.stride(0) % 2 == weights.storage_offset() % 2 == 0
        and sparse_mla._device_compute_units(q.device.index) == dims.GRID
    )


def _fits_shapes(
    q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    q_len_per_req: int,
) -> bool:
    """:func:`fits_index_topk` for what changes from batch to batch."""
    reqs, width = seq_lens.numel(), block_table.shape[1]
    return (
        0 < q.shape[0] == reqs * q_len_per_req <= dims.MAX_ROWS
        and q_len_per_req <= MAX_CHAIN
        and reqs <= min(MAX_REQS, block_table.shape[0])
        # Narrower tables take another regular selection, one launch as well.
        and width * int(PAGE) > sparse_mla._MULTI_CTA_ONEBLOCK_MAX_COLS
        and width <= MAX_PAGES
    )


def fits_index_topk(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    q_len_per_req: int,
) -> bool:
    """Whether :func:`launch_gluon_glm5_index_topk_gfx950` serves these
    inputs, by their shapes and formats alone. The regular path serves the
    others."""
    return _fits_formats(
        q,
        q_scales,
        weights,
        seq_lens,
        block_table,
        index_k_cache,
        page_size=page_size,
        topk=topk,
    ) and _fits_shapes(q, seq_lens, block_table, q_len_per_req)


def _call(reqs, chain, tensors, softmax_scale, trace_buf):
    """The launch's grid, arguments and keyword arguments."""
    wbuf, q, q_scales, weights, seq_lens, block_table, index_k_cache = tensors[:7]
    out, lens_out = tensors[7:]
    if wbuf.dtype != torch.int64 or wbuf.numel() < WORDS:
        raise ValueError(f"wbuf must hold {WORDS} int64 words")
    plan = index_topk_plan(reqs * chain, chain)
    args = (
        wbuf,
        q,
        q_scales,
        index_k_cache.view(torch.float8_e4m3fn),
        weights,
        seq_lens,
        block_table,
        out,
        lens_out,
        weights.stride(0),
        block_table.shape[1],
        out.stride(0),
        float(softmax_scale),
        trace_buf,
        plan.key,
        reqs,
        chain,
    )
    return (plan.grid,), args, dict(num_warps=int(NW), **extern_compile_options())


def compile_gluon_glm5_index_topk_gfx950(
    wbuf: torch.Tensor,
    q: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    softmax_scale: float,
    reqs: int,
    q_len_per_req: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    trace_buf: torch.Tensor | None,
):
    """Compile the launch that :func:`launch_gluon_glm5_index_topk_gfx950` runs
    for ``reqs`` requests of ``q_len_per_req`` rows, run nothing, and return the
    compiled kernel. Only the formats of the tensors matter, not their
    lengths."""
    tensors = (wbuf, q, q_scales, weights, seq_lens, block_table, index_k_cache)
    grid, args, kwargs = _call(
        reqs, q_len_per_req, (*tensors, out, lens_out), softmax_scale, trace_buf
    )
    return gluon_glm5_index_topk_gfx950.warmup(*args, grid=grid, **kwargs)


def launch_gluon_glm5_index_topk_gfx950(
    wbuf: torch.Tensor,
    q: torch.Tensor,
    q_scales: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    softmax_scale: float,
    q_len_per_req: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    trace_buf: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select each row's 2048 best index keys, for inputs that
    :func:`fits_index_topk`.

    Args:
        wbuf: The int64 hand-off words, at least :data:`WORDS`, zero before
            the first launch. Every launch leaves them zero, so launches of
            any shape on one stream share them. The caller makes and zeroes
            them outside a captured graph.
        q: FP8 E4M3 index queries ``[rows, 32, 128]``.
        q_scales: Their FP32 scales ``[rows, 32]``.
        weights: BF16 head weights ``[rows, 32]``, whose rows may lie apart.
        seq_lens: int32 keys of each request, those of its last row.
        block_table: int32 pages ``[requests, pages]`` of each request.
        index_k_cache: The ``fp8_scaled`` index-K plane.
        softmax_scale: Factor of every score.
        q_len_per_req: Rows of a request, its consecutive tokens. Row ``j``
            sees the first ``seq_len - (q_len_per_req - 1) + j`` keys.
        out: int32 ``[rows, 2048]`` selected slots, in an order that only the
            inputs decide; -1 past a row's count.
        lens_out: int32 ``[rows]`` counts.
        trace_buf: None, or a benchmark's stage stamps (``trace.py``).

    Returns:
        ``(out, lens_out)``.
    """
    tensors = (wbuf, q, q_scales, weights, seq_lens, block_table, index_k_cache)
    grid, args, kwargs = _call(
        seq_lens.numel(),
        q_len_per_req,
        (*tensors, out, lens_out),
        softmax_scale,
        trace_buf,
    )
    gluon_glm5_index_topk_gfx950[grid](*args, **kwargs)
    return out, lens_out


def _allocate_words(row_bucket: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    del row_bucket  # one buffer serves every row count
    return (torch.zeros(WORDS, dtype=torch.int64, device=device),)


def launch_dsa_decode_topk_gfx950(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    q_len_per_req: int,
    index_k_cache: torch.Tensor,
    q_scales: torch.Tensor | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    plan: object | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    slot_order: str,
    warm_variants: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The decode top-k over the standard paged index-K cache: one launch for
    the inputs that :func:`fits_index_topk`, and otherwise the regular path,
    ``sparse_mla.launch_gluon_dsa_decode_topk_standard_gfx950``, whose
    arguments these are.

    With ``warm_variants`` this also compiles the one launch for every number
    of requests that it serves, at this batch's rows a request and at one: a
    server warms up with one batch size, but fewer requests may decode beside a
    prefill later, and a draft selects for one row a request after a prompt.

    The hand-off words persist by stream in the region of the regular path's
    workspaces, so that a captured graph replays their address."""
    tensors = (q, q_scales, weights, seq_lens, block_table, index_k_cache)
    fits = slot_order == "selection" and _fits_formats(
        *tensors, page_size=page_size, topk=topk
    )
    if fits and warm_variants:
        (wbuf,) = sparse_mla._persistent_topk_workspace(1, q.device, _allocate_words)
        slots = torch.empty((1, int(TOPK)), dtype=torch.int32, device=q.device)
        for reqs in range(1, MAX_REQS + 1):
            for chain in sorted({1, q_len_per_req}):
                if chain > MAX_CHAIN:
                    continue  # the regular path serves these
                compile_gluon_glm5_index_topk_gfx950(
                    wbuf,
                    *tensors,
                    softmax_scale=softmax_scale,
                    reqs=reqs,
                    q_len_per_req=chain,
                    out=slots,
                    lens_out=slots[0],
                    trace_buf=None,
                )
    if not (fits and _fits_shapes(q, seq_lens, block_table, q_len_per_req)):
        return sparse_mla.launch_gluon_dsa_decode_topk_standard_gfx950(
            q,
            weights,
            seq_lens,
            block_table,
            page_size=page_size,
            topk=topk,
            softmax_scale=softmax_scale,
            q_len_per_req=q_len_per_req,
            index_k_cache=index_k_cache,
            q_scales=q_scales,
            seq_lens_2d=seq_lens_2d,
            plan=plan,
            out=out,
            lens_out=lens_out,
            slot_order=slot_order,
        )
    rows = q.shape[0]
    if out is None:
        out = torch.empty((rows, int(TOPK)), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((rows,), dtype=torch.int32, device=q.device)
    (wbuf,) = sparse_mla._persistent_topk_workspace(1, q.device, _allocate_words)
    return launch_gluon_glm5_index_topk_gfx950(
        wbuf,
        q,
        q_scales,
        weights,
        seq_lens,
        block_table,
        index_k_cache,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
        trace_buf=None,
    )
