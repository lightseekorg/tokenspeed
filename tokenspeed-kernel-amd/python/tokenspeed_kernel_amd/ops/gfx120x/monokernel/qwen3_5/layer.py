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

"""The decode monokernels of Qwen3.5 decoder layers (up to ``MAX_ROWS``
requests, one token each).

The full-attention layer (:func:`gluon_qwen3_5_attention_layer_gfx120x`) has
its own first launch (:mod:`attention`) and shares the Gated DeltaNet
layer's second one.

The layer runs as two persistent launches (``PART`` 1-2) of one kernel,
with 16 warps and ``waves_per_eu=8`` so two CTAs fit a WGP (64 resident CTAs):
the input norm, ``b1`` and ``b3``; then ``c1`` through ``m2``. The compiler
sizes each part's registers on its own, so the recurrence's head state does
not lower the MLP's occupancy. The parts share the launch tag, so the second
reads the mailbox regions the first wrote. ``b3`` starts on the CTAs after
``b1``'s last round, so a head runs as soon as its inputs land.

A layer of one row runs both parts in one launch (``PART`` 0) on
``COMPUTE_CTAS`` compute CTAs, one per WGP, and the CTAs of the other WGPs
only read (``mx.read_tasks``): they bring the weights into the memory-side
cache just ahead of the compute CTAs, also while those hand a stage's
output on, so the memory bus stays busy through the layer.

Stages, in plan order (every CTA walks them; :mod:`gdn`, :mod:`..mx`):

* input norm (every CTA): ``x + residual`` normalized into the CTA's MXFP4
  activation (:func:`..norm.add_gemma_rmsnorm`); the BF16 sum stays in
  registers as the attention residual.
* ``b1``: ``in_proj_qkvzba`` with the causal conv, to ``qkvzba``.
* ``b3``: the gated delta rule and gated norm per value head, to ``o``.
* ``c1``: ``out_proj``, to the row buffer ``attn_row`` (flags ``attn``).
* post-attention norm (every CTA, recomputing the attention residual from
  the layer's inputs) into the activation; each CTA stores its share of the
  new residual.
* ``m1``: ``gate_up_proj`` with SwiGLU, to ``mlp`` (MXFP4).
* ``m2``: ``down_proj``, stored to the layer's output row.
"""

from __future__ import annotations

import functools

import torch
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mailbox, mx, norm
from tokenspeed_kernel_amd.ops.gfx120x.monokernel.qwen3_5 import attention, gdn
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

HIDDEN = gl.constexpr(5120)
INTERMEDIATE = gl.constexpr(17408)
VALUE = gl.constexpr(6144)  # output projection input of both layers


GRID = 64
# The compute CTAs of a one-row launch, one per WGP: the other five WGPs hold
# the readers (see the module docstring).
COMPUTE_CTAS = 27
# The mailbox regions of a launch with readers (``mx.read_tasks``): each
# reader's position in the next launch's first weight (first, so both
# layers' plans have it in the same place), the compute CTAs' progress and
# their done flags.
_READER_REGIONS = (("rpos", GRID), ("progress", 1), ("done", GRID))
# Above this many tokens a one-row launch's attention tasks run on all its
# CTAs (``attention.attention``).
SPREAD_TOKENS = gl.constexpr(2048)


@functools.cache
def delta_plan(grid: int, rows: int) -> Plan:
    """The plan of a Gated DeltaNet layer launch of ``rows`` rows (one
    request each) on ``grid`` CTAs."""
    h, i = int(HIDDEN), int(INTERMEDIATE)
    return Plan(
        grid=grid,
        stages=(
            Stage("b1", int(gdn.PROJ) // 32, 0, writes=("qkvzba",)),
            Stage(
                "b3",
                rows * int(gdn.VALUE_HEADS),
                (int(gdn.PROJ) // 32) % grid,
                reads=("qkvzba",),
                writes=("o",),
            ),
            Stage("c1", h // 32, 0, reads=("o",), writes=("attn",)),
            Stage("m1", i // 32, 0, reads=("attn",), writes=("mlp",)),
            Stage("m2", h // 32, 0, reads=("mlp",)),
        ),
        regions=_READER_REGIONS
        + gdn.regions()
        + (("attn", h // 32), ("mlp", mx.region_pairs(i))),
        rows=rows,
        chain=1,
    )


@gluon.jit(do_not_specialize=("layer",))
def gluon_qwen3_5_delta_layer_gfx120x(
    scratch,
    step,
    layer,
    x,
    residual,
    out,
    residual_out,
    attn_row,
    next_proj,
    sink,
    norms,
    gemvs,
    projection_ctx,
    recurrence_ctx,
    eps,
    PLAN: gl.constexpr,
    PART: gl.constexpr,
):
    """Part ``PART`` of one Gated DeltaNet decoder layer, or both parts with
    ``PART`` 0 (see the module docstring).

    ``attn_row`` is a BF16 ``[HIDDEN]`` buffer for the output projection.
    Each part ends by warming a task of the next launch's first GEMV
    (:func:`..mx.warm`): ``out_proj``, then ``next_proj``, the next layer's
    ``in_proj_qkvzba``; ``sink`` is a 2-element int32 buffer for it.

    ``norms`` is ``(input_norm, post_attention_norm)`` weights; ``gemvs`` is
    ``(w, scale)`` int32 / UE8M0 pairs of ``in_proj_qkvzba``, ``out_proj``,
    ``gate_up_proj`` and ``down_proj``. ``projection_ctx`` and
    ``recurrence_ctx`` are :func:`gdn.projection_epilogue`'s and
    :func:`gdn.recurrence`'s operands.
    """
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN)
    READERS: gl.constexpr = _readers(PLAN)
    if READERS:
        if mailbox.is_reader(PLAN):
            _read_first(mb, gemvs[0], sink, gdn.PROJ)
            _read_rest(mb, gemvs, next_proj, sink, gdn.PROJ)
    if gl.program_id(0) < schedule.grid(PLAN):
        if PART != 2:
            if PART == 0:
                act = mx.allocate_activation(schedule.rows(PLAN), INTERMEDIATE)
            else:
                act = mx.allocate_activation(schedule.rows(PLAN), HIDDEN)
            first = _input_norm(
                mb, act, x, residual, norms[0], eps, "b1", gemvs[0], gemvs[1], gdn.PROJ
            )
            mx.gemv(
                mb,
                "b1",
                act,
                gemvs[0],
                gemvs[1],
                gdn.PROJ,
                HIDDEN,
                gdn.projection_epilogue,
                "qkvzba",
                projection_ctx,
                first=first,
                PROGRESS=0 if READERS else -1,
            )
            gdn.recurrence(mb, "b3", recurrence_ctx)
            if not READERS:
                mx.warm(gemvs[2], sink, HIDDEN, VALUE)
        if PART != 1:
            if PART == 2:
                act = mx.allocate_activation(schedule.rows(PLAN), INTERMEDIATE)
            _post_attention(
                mb,
                act,
                x,
                residual,
                out,
                residual_out,
                attn_row,
                next_proj,
                sink,
                norms,
                gemvs,
                eps,
            )


@gluon.constexpr_function
def _readers(plan):
    """The reader CTAs of a launch of ``plan`` (see ``mailbox.is_reader``)."""
    return GRID - 2 * schedule.grid(plan) if schedule.grid(plan) < GRID else 0


@gluon.constexpr_function
def _read_stages(proj):
    """``mx.read_tasks``'s stages of a layer whose first GEMV has ``proj``
    rows: its four GEMVs and the next layer's first one. The next layer is
    of either kind: the rows that both first weights have."""
    h, i = int(HIDDEN), int(INTERMEDIATE)
    return (
        (proj // 32, h, 0),
        (h // 32, int(VALUE), 0),
        (i // 32, h, i),
        (h // 32, i, 0),
        (min(int(gdn.PROJ), int(attention.PROJ)) // 32, h, 0),
    )


@gluon.jit
def _read_first(mb, W, sink, PROJ: gl.constexpr, cache_ctx=None):
    """A reader CTA's first stage: the first GEMV's weight (``PROJ`` rows),
    then with ``cache_ctx`` (:func:`attention.attention`'s operands) the
    cached keys and values, just before attention needs them, unless the
    context is long and the reader takes an attention task itself
    (``SPREAD_TOKENS``)."""
    READERS: gl.constexpr = _readers(mb.plan)
    mx.read_tasks(mb, W, sink, 0, _read_stages(PROJ), READERS)
    if cache_ctx is not None:
        if gl.load(cache_ctx[9]) <= SPREAD_TOKENS:
            attention.read_cache(cache_ctx, sink, mailbox.reader(mb.plan), READERS)


@gluon.jit
def _read_rest(mb, gemvs, next_proj, sink, PROJ: gl.constexpr):
    """A reader CTA's other stages: the layer's weights in the order the
    compute CTAs take them (:func:`..mx.read_tasks`), then the next layer's
    first one."""
    READERS: gl.constexpr = _readers(mb.plan)
    STAGES: gl.constexpr = _read_stages(PROJ)
    mx.read_tasks(mb, gemvs[2], sink, 1, STAGES, READERS)
    mx.read_tasks(mb, gemvs[4], sink, 2, STAGES, READERS)
    mx.read_tasks(mb, gemvs[6], sink, 3, STAGES, READERS)
    mx.read_tasks(mb, next_proj, sink, 4, STAGES, READERS, LAST=True)


@gluon.jit
def _input_norm(
    mb, act, x, residual, weight, eps, stage: gl.constexpr, W, WS, N: gl.constexpr
):
    """Every row's input norm into ``act``; returns ``stage``'s first weight
    chunk (:func:`..mx.gemv_first`). The chunk's loads issue after the first
    row's own loads: a wave's loads return in order, so the norm would
    otherwise wait for the weights."""
    index, valid = norm.row_index(HIDDEN)
    for row in gl.static_range(schedule.rows(mb.plan)):
        at = row * HIDDEN + index
        h = gl.load(x + at, mask=valid, other=0.0).to(gl.float32)
        r = gl.load(residual + at, mask=valid, other=0.0).to(gl.float32)
        if row == 0:
            w = norm.load_weight(weight, HIDDEN)
            first = mx.gemv_first(mb, stage, W, WS, N, HIDDEN)
        norm.add_gemma_rmsnorm(h, r, weight, eps, act, row, HIDDEN, w)
    return first


@gluon.jit
def _post_attention(
    mb,
    act,
    x,
    residual,
    out,
    residual_out,
    attn_row,
    next_proj,
    sink,
    norms,
    gemvs,
    eps,
):
    """The second launch of either layer: ``c1`` through ``m2`` from the
    ``VALUE``-wide MXFP4 input of the output projection in region ``o``."""
    READERS: gl.constexpr = _readers(mb.plan)
    index, valid = norm.row_index(HIDDEN)
    first = mx.gemv_first(mb, "c1", gemvs[2], gemvs[3], HIDDEN, VALUE)
    mx.load_activation(mb, "o", act, VALUE)
    mx.gemv(
        mb,
        "c1",
        act,
        gemvs[2],
        gemvs[3],
        HIDDEN,
        VALUE,
        mx.put_row_bf16,
        "attn",
        (attn_row,),
        first=first,
        PROGRESS=1 if READERS else -1,
    )
    # Every CTA holds the new residual; each stores its own groups of it.
    mine = index // 32 % schedule.grid(mb.plan) == gl.program_id(0)
    for row in gl.static_range(schedule.rows(mb.plan)):
        at = row * HIDDEN + index
        r = gl.load(x + at, mask=valid, other=0.0).to(gl.float32)
        r += gl.load(residual + at, mask=valid, other=0.0).to(gl.float32)
        r = r.to(gl.bfloat16).to(gl.float32)
        h = norm.load_row(mb.row(row), "attn", attn_row + row * HIDDEN, HIDDEN)
        if row == 0:
            # After the first row's loads (see _input_norm).
            w = norm.load_weight(norms[1], HIDDEN)
            first = mx.gemv_first(
                mb, "m1", gemvs[4], gemvs[5], INTERMEDIATE, HIDDEN, PAIR=INTERMEDIATE
            )
        r = norm.add_gemma_rmsnorm(h, r, norms[1], eps, act, row, HIDDEN, w)
        gl.store(residual_out + at, r, mask=valid & mine)
    mx.gemv(
        mb,
        "m1",
        act,
        gemvs[4],
        gemvs[5],
        INTERMEDIATE,
        HIDDEN,
        mx.put_swiglu_mxfp4,
        "mlp",
        (),
        PAIR=INTERMEDIATE,
        first=first,
        PROGRESS=2 if READERS else -1,
    )
    first = mx.gemv_first(mb, "m2", gemvs[6], gemvs[7], HIDDEN, INTERMEDIATE)
    mx.load_activation(mb, "mlp", act, INTERMEDIATE)
    mx.gemv(
        mb,
        "m2",
        act,
        gemvs[6],
        gemvs[7],
        HIDDEN,
        INTERMEDIATE,
        mx.store_bf16,
        "",
        (out,),
        first=first,
        PROGRESS=3 if READERS else -1,
    )
    if READERS:
        mx.put_done(mb)
    else:
        mx.warm(next_proj, sink, gdn.PROJ, HIDDEN)


@functools.cache
def attention_plan(grid: int, rows: int) -> Plan:
    """The plan of a full-attention layer launch of ``rows`` rows (one
    request each) on ``grid`` CTAs."""
    h, i = int(HIDDEN), int(INTERMEDIATE)
    last = (int(attention.PROJ) // 32) % grid
    merged = int(attention.HEADS) - int(attention.GROUP)
    return Plan(
        grid=grid,
        stages=(
            Stage("a1", int(attention.PROJ) // 32, 0, writes=("qkv",)),
            # Attention starts on the CTAs after the projection's last round;
            # they have the tasks of a third round, if there is one.
            Stage(
                "a2",
                rows * int(attention.KV_HEADS) * int(attention.SPLITS),
                last,
                reads=("qkv",),
                writes=("part",),
            ),
            # With readers those CTAs merge the last KV head's heads, which
            # wait for the third round anyway.
            Stage(
                "a3",
                rows * int(attention.HEADS),
                (last - merged) % grid if grid < GRID else 0,
                reads=("qkv", "part"),
                writes=("o",),
            ),
            Stage("c1", h // 32, 0, reads=("o",), writes=("attn",)),
            Stage("m1", i // 32, 0, reads=("attn",), writes=("mlp",)),
            Stage("m2", h // 32, 0, reads=("mlp",)),
        ),
        regions=_READER_REGIONS
        + attention.regions()
        + (("attn", h // 32), ("mlp", mx.region_pairs(i))),
        rows=rows,
        chain=1,
    )


@gluon.jit(do_not_specialize=("layer",))
def gluon_qwen3_5_attention_layer_gfx120x(
    scratch,
    step,
    layer,
    x,
    residual,
    out,
    residual_out,
    attn_row,
    next_proj,
    sink,
    norms,
    gemvs,
    attention_ctx,
    eps,
    PLAN: gl.constexpr,
    PART: gl.constexpr,
):
    """Part ``PART`` of one full-attention decoder layer: the
    input norm, ``a1`` (``qkv_proj``), ``a2`` (attention, :func:`attention.attention`)
    and ``a3`` (:func:`attention.merge`); then ``c1`` through ``m2`` as in
    :func:`gluon_qwen3_5_delta_layer_gfx120x`, whose arguments these share.
    ``gemvs`` starts with ``qkv_proj`` and ``o_proj``; ``attention_ctx`` is
    :func:`attention.attention`'s operands.
    """
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN)
    READERS: gl.constexpr = _readers(PLAN)
    compute = gl.program_id(0) < schedule.grid(PLAN)
    if PART == 1:
        act = mx.allocate_activation(schedule.rows(PLAN), HIDDEN)
    else:
        act = mx.allocate_activation(schedule.rows(PLAN), INTERMEDIATE)
    if PART != 2:
        if READERS:
            if mailbox.is_reader(PLAN):
                _read_first(mb, gemvs[0], sink, attention.PROJ, attention_ctx)
        if compute:
            first = _input_norm(
                mb,
                act,
                x,
                residual,
                norms[0],
                eps,
                "a1",
                gemvs[0],
                gemvs[1],
                attention.PROJ,
            )
            mx.gemv(
                mb,
                "a1",
                act,
                gemvs[0],
                gemvs[1],
                attention.PROJ,
                HIDDEN,
                mx.put_row_bf16,
                "qkv",
                (attention_ctx[0],),
                first=first,
                PROGRESS=0 if READERS else -1,
            )
        # Every CTA: with readers, a long context's tasks run on all of them.
        attention.attention(mb, "a2", attention_ctx, SPREAD_TOKENS if READERS else 0)
        if compute:
            attention.merge(mb, "a3", attention_ctx)
            if not READERS:
                mx.warm(gemvs[2], sink, HIDDEN, VALUE)
    if READERS:
        if mailbox.is_reader(PLAN):
            _read_rest(mb, gemvs, next_proj, sink, attention.PROJ)
    if PART != 1:
        if compute:
            _post_attention(
                mb,
                act,
                x,
                residual,
                out,
                residual_out,
                attn_row,
                next_proj,
                sink,
                norms,
                gemvs,
                eps,
            )


# The most rows (requests) a launch serves.
MAX_ROWS = 2
# The launches' shared buffers, in bytes per row (:func:`workspace`).
_ROW = int(HIDDEN) * 2
_QKV = int(attention.PROJ) * 2
_PART = int(attention.KV_HEADS) * int(attention.SPLITS) * int(attention.GPAD) * 4
WORKSPACE_BYTES = MAX_ROWS * (2 * _ROW + _QKV + _PART * (int(attention.HEAD) + 1)) + 64


def scratch_pairs() -> int:
    """The int64 mailbox pairs that a launch of either layer needs."""
    return max(
        plan(grid, rows).scratch_pairs
        for plan in (delta_plan, attention_plan)
        for grid, rows in ((GRID, MAX_ROWS), (COMPUTE_CTAS, 1))
    )


def workspace(buffer: torch.Tensor) -> dict[str, torch.Tensor]:
    """Views of a zeroed uint8 ``[WORKSPACE_BYTES]`` buffer that every launch
    shares, ``MAX_ROWS`` rows each: the zero residual of the first layer, the
    output projection's rows, the ``qkv_proj`` rows, the attention partials,
    and the warm sink."""
    views, offset = {}, 0
    for name, dtype, shape in (
        ("zero", torch.bfloat16, (MAX_ROWS, int(HIDDEN))),
        ("attn_row", torch.bfloat16, (MAX_ROWS, int(HIDDEN))),
        ("qkv_row", torch.bfloat16, (MAX_ROWS, int(attention.PROJ))),
        ("part_o", torch.float32, (MAX_ROWS * _PART // 4 * int(attention.HEAD),)),
        ("part_lse", torch.float32, (MAX_ROWS * _PART // 4,)),
        ("sink", torch.int32, (2,)),
    ):
        size = dtype.itemsize * int(torch.Size(shape).numel())
        views[name] = buffer[offset : offset + size].view(dtype).view(shape)
        offset += size
    return views


def _layer_args(
    weights, scratch, step, layer, x, residual, out, residual_out, ws, next_proj
):
    residual = ws["zero"] if residual is None else residual
    gemvs = tuple(t for w in weights["gemvs"] for t in w)
    return (
        scratch,
        step,
        layer,
        x,
        residual,
        out,
        residual_out,
        ws["attn_row"],
        next_proj,
        ws["sink"],
        weights["norms"],
        gemvs,
    )


def launch_gluon_qwen3_5_delta_layer_gfx120x(
    weights,
    x,
    residual,
    out,
    residual_out,
    *,
    scratch,
    step,
    layer,
    buffer,
    next_proj,
    conv_state,
    ssm_state,
    state_in,
    state_out,
    eps,
):
    """Run one Gated DeltaNet decoder layer for 1 to ``MAX_ROWS`` rows, one
    request each: one launch for one row, else two.

    Args:
        weights: ``gemvs`` (``(int32 weight, UE8M0 scale)`` of
            ``in_proj_qkvzba``, ``out_proj``, ``gate_up_proj`` and
            ``down_proj``), ``norms`` (input and post-attention), ``conv_w``
            (``[QKV, 4]``), ``a_log``, ``dt_bias`` and ``norm_w``.
        x, residual: The layer's BF16 ``[rows, HIDDEN]`` input and residual
            (``None`` for the first layer: ``x`` is the residual).
        out, residual_out: The layer's output and new residual.
        scratch, step, layer: The mailbox buffer, the step counter and the
            layer index (the launch tag).
        buffer: The shared uint8 workspace (:func:`workspace`).
        next_proj: The int32 weight of the next layer's first GEMV, which
            the launch warms.
        conv_state, ssm_state: The layer's state pools (channel-major conv
            state ``[pages, QKV, CONV_WIDTH - 1]``, FP32 ``[pages, VALUE_HEADS,
            V, K]`` SSM state).
        state_in, state_out: Each row's int32 input and output page.
        eps: The RMS norms' epsilon.
    """
    ws = workspace(buffer)
    args = _layer_args(
        weights, scratch, step, layer, x, residual, out, residual_out, ws, next_proj
    )
    projection = (
        weights["conv_w"],
        conv_state,
        state_in,
        state_out,
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
    )
    recurrence = (
        weights["a_log"],
        weights["dt_bias"],
        weights["norm_w"],
        ssm_state,
        state_in,
        state_out,
        ssm_state.stride(0),
    )
    # One row runs as one launch (PART 0) with readers; two rows measured
    # slower that way and run the two parts on every CTA.
    plan = delta_plan(COMPUTE_CTAS if x.shape[0] == 1 else GRID, x.shape[0]).key
    for part in (0,) if x.shape[0] == 1 else (1, 2):
        gluon_qwen3_5_delta_layer_gfx120x[(GRID,)](
            *args,
            projection,
            recurrence,
            eps,
            plan,
            part,
            num_warps=16,
            waves_per_eu=8,
        )


def launch_gluon_qwen3_5_attention_layer_gfx120x(
    weights,
    x,
    residual,
    out,
    residual_out,
    *,
    scratch,
    step,
    layer,
    buffer,
    next_proj,
    positions,
    k_cache,
    v_cache,
    page_table,
    seq_lens,
    cache_loc,
    eps,
):
    """Run one full-attention decoder layer for 1 to ``MAX_ROWS`` rows, one
    request each: one launch for one row, else two.

    Args:
        weights: ``gemvs`` (``qkv_proj``, ``o_proj``, ``gate_up_proj``,
            ``down_proj``), ``norms``, ``q_norm``, ``k_norm`` and ``cos_sin``
            (the FP32 ``[positions, ROTARY]`` cos | sin table).
        x, residual: The layer's BF16 ``[rows, HIDDEN]`` input and residual.
        out, residual_out: The layer's output and new residual.
        scratch, step, layer: The mailbox buffer, the step counter and the
            layer index (the launch tag).
        buffer: The shared uint8 workspace (:func:`workspace`).
        next_proj: The int32 weight of the next layer's first GEMV, which
            the launch warms.
        positions: Each row's position.
        k_cache, v_cache: The layer's BF16 paged caches ``[pages, page_size,
            KV_HEADS, HEAD]``.
        page_table, seq_lens: The rows' page tables (``[rows, pages]``) and
            int32 lengths with the token.
        cache_loc: Each token's cache slot.
        eps: The RMS norms' epsilon.
    """
    ws = workspace(buffer)
    args = _layer_args(
        weights, scratch, step, layer, x, residual, out, residual_out, ws, next_proj
    )
    ctx = (
        ws["qkv_row"],
        weights["q_norm"],
        weights["k_norm"],
        weights["cos_sin"],
        positions,
        k_cache,
        v_cache,
        page_table,
        page_table.stride(0),
        seq_lens,
        cache_loc,
        ws["part_o"],
        ws["part_lse"],
        eps,
        k_cache.shape[1],
    )
    plan = attention_plan(COMPUTE_CTAS if x.shape[0] == 1 else GRID, x.shape[0]).key
    for part in (0,) if x.shape[0] == 1 else (1, 2):
        gluon_qwen3_5_attention_layer_gfx120x[(GRID,)](
            *args, ctx, eps, plan, part, num_warps=16, waves_per_eu=8
        )


__all__ = [
    "WORKSPACE_BYTES",
    "attention_plan",
    "delta_plan",
    "gluon_qwen3_5_attention_layer_gfx120x",
    "gluon_qwen3_5_delta_layer_gfx120x",
    "launch_gluon_qwen3_5_attention_layer_gfx120x",
    "launch_gluon_qwen3_5_delta_layer_gfx120x",
    "scratch_pairs",
    "workspace",
]
