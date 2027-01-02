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
"""One launch for the attention and the FFN of a GLM-5.3 decoder layer: the
attention's stages (``attn_layer.py``), then the FFN's (``ffn_layer.py``).

* :func:`gluon_glm5_layer_gfx950`: a layer that takes its token selection from
  an earlier one, from its input to the next layer's.
* :func:`gluon_glm5_layer_back_gfx950`: a layer that selects its own tokens,
  from the attention's core on. The launches before it leave the absorbed query,
  the selection and the rows' keys in the cache.

The rows between the two halves, un-normed, are the words of the region ``a``
(``ffn_input.row_regions``): each task of the output projection stores the
columns that it reduced, and the router and row tasks poll them. The router
tasks' weights go out while the output projection waits for the other ranks.
Every other hand-off is that of the half's own launch, with the same values: a
launch gives the bits of the attention launch followed by the FFN launch.

Each of the two has words and launch counters of its own. A launch clears the
words that the launch before it on the same counters left (``words.py``). A
launch of one half would count and clear only its half's, so the next joined
launch would take the other half's old words for new ones. The same holds
between the two, which have different regions.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    code_warm,
    mailbox,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_core,
    attn_layer,
    attn_out,
    attn_proj,
    attn_words,
    dims,
    ffn_experts,
    ffn_input,
    ffn_layer,
    tag,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan


def word_table(d: dims.Dims) -> words.WordTable:
    """The launch's words on the symmetric heap, one layout for every row
    count: both halves' regions and the rows between them."""
    return words.WordTable(
        attn_out.peer_regions(d)
        + ffn_layer.word_regions(d)
        + ffn_input.row_regions(d.hidden)
    )


@functools.cache
def layer_plan(d: dims.Dims, rows: int, chain: int) -> Plan:
    """The plan of a whole layer for ``rows`` token rows, requests of ``chain``
    tokens each."""
    return _join(attn_layer.attn_plan(d, rows, chain), ffn_layer.ffn_plan(d, rows))


@functools.cache
def layer_back_plan(d: dims.Dims, rows: int, chain: int) -> Plan:
    """:func:`layer_plan` for the launch from the core on."""
    return _join(attn_layer.back_plan(d, rows, chain), ffn_layer.ffn_plan(d, rows))


def _join(attention: Plan, ffn: Plan) -> Plan:
    """The stages of both plans, each on the CTAs that it has there, and the
    rows between them."""
    writes = {"o": ("a",)}
    reads = {"router": ("a",), "row": ("a",)}
    return replace(
        attention,
        stages=tuple(
            replace(
                stage,
                writes=stage.writes + writes.get(stage.name, ()),
                reads=stage.reads + reads.get(stage.name, ()),
            )
            for stage in attention.stages + ffn.stages
        ),
        regions=attention.regions + ffn.regions + (("a", 1),),
        peers=ffn.peers,
    )


@gluon.jit
def _publish(wbuf, A, task, rows, PLAN: gl.constexpr):
    """Store the columns ``rows`` that ``o`` task ``task`` reduced (words, from
    ``attn_out.o_reduce``) in the copy of the region ``a`` at word ``A``."""
    H: gl.constexpr = schedule.dims(PLAN).hidden
    TW: gl.constexpr = schedule.dims(PLAN).tile // 4
    L: gl.constexpr = rows.type.layout
    r = gl.arange(0, rows.shape[0], gl.SliceLayout(1, L))[:, None]
    w = gl.arange(0, rows.shape[1], gl.SliceLayout(0, L))[None, :]
    at = A + ffn_input.row_place(r, task * TW + gl.minimum(w, TW - 1), H)
    live = (r < schedule.rows(PLAN)) & (w < TW)
    words.store(wbuf + at, rows, live, "gpu")


def _launch_metadata(grid, kernel, args):
    """The figures of the two launches."""
    halves = [m.launch_metadata(grid, kernel, args) for m in (attn_layer, ffn_layer)]
    return {
        "name": kernel.name,
        "flops": sum(half["flops"] for half in halves),
        "bytes": sum(half["bytes"] for half in halves),
    }


@gluon.jit
def _launch(local_words, wbuf, counts, bases, first, stride, pops, cops, oops, query, norm, gate, bias, eops, trace_buf, stuck_buf, code_offset, code_quads, PLAN: gl.constexpr, RANK: gl.constexpr, SCALE: gl.constexpr, INPUT_EPS: gl.constexpr, LATENT_EPS: gl.constexpr, KV_WIDE: gl.constexpr, PLACES: gl.constexpr,):  # fmt: skip
    """The body of both kernels. ``query``: as for
    ``attn_layer.attention_stages``."""
    qa_in = attn_layer.first_loads(pops, PLAN)
    count = tag.load_count(counts)
    table = trace.allocate(trace_buf)
    copy = tag.copy_of(count)
    peers = mailbox.load_peers(bases, RANK, copy, schedule.world(PLAN))
    mb = mailbox.Mailbox(wbuf, tag.tag_of(count), PLAN, table, peers, stuck_buf)
    local = attn_words.Local(local_words, copy)
    o_ws = attn_layer.attention_stages(
        mb, local, qa_in, pops, None, cops, oops, query, first, stride, code_offset,
        code_quads, SCALE, INPUT_EPS, LATENT_EPS, KV_WIDE,
    )  # fmt: skip
    task, _ = schedule.stage_task(PLAN, "o")
    values, residual = attn_out.o_receive(mb, local, task, oops, "o")
    weights = ffn_layer.first_weights(gate, norm, PLAN)
    attn_out.o_send(mb, task, values, o_ws, first, stride, copy, RANK, "o")
    rows = attn_out.o_reduce(mb, task, residual, first, stride, copy)
    A = ffn_layer.own_copy(count, ffn_layer.place(PLACES, "a"))
    _publish(wbuf, A, task, rows, PLAN)
    mb.stamp("o", trace.END)
    gl.amd.hint.sched_barrier()
    ffn_layer.ffn_stages(
        mb, count, bases, None, weights, oops.out, norm, gate, bias, eops, RANK,
        PLACES,
    )  # fmt: skip
    tag.store_next(counts, count)
    trace.flush(table, trace_buf)


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=(
        "first",
        "stride",
        "kv_slots",
        "turns",
        "code_offset",
        "code_quads",
    ),
)
def gluon_glm5_layer_gfx950(
    local_words,
    wbuf,
    counts,
    bases,
    first,
    stride,
    proj_ops,
    core_ops,
    out_ops,
    kv_slots,
    turns,
    norm,
    gate,
    bias,
    expert_ops,
    trace_buf,
    stuck_buf,
    code_offset,
    code_quads,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    SCALE: gl.constexpr,
    INPUT_EPS: gl.constexpr,
    LATENT_EPS: gl.constexpr,
    KV_WIDE: gl.constexpr,
    PLACES: gl.constexpr,
):
    """One rank's launch of a whole layer.

    Args:
        local_words: int64 ``[attn_words.buffer_words(plan)]``, zero when made.
        wbuf: int64 words (:func:`word_table`) on the group's symmetric heap,
            zero when made.
        counts: int32 ``[grid]`` launch counters (``tag.py``) of these words.
        out_ops: The tensors of ``attn_out.OutOps``; ``out`` takes the next
            layer's un-normed input, and may be the layer's input ``x``.
        PLAN: The plan key (``layer_plan(...).key``).
        PLACES: ``(first word, words of a copy)`` of ``ffn_layer.REGIONS``.

    The other arguments are those of ``attn_layer.gluon_glm5_attn_gfx950`` and
    ``ffn_layer.gluon_glm5_ffn_gfx950``."""
    pops = attn_proj.ProjOps(*proj_ops, kv_slots, turns)
    cops = attn_core.CoreOps(*core_ops, kv_slots)
    oops = attn_out.OutOps(*out_ops)
    eops = ffn_experts.ExpertOps(*expert_ops)
    _launch(
        local_words, wbuf, counts, bases, first, stride, pops, cops, oops, None, norm,
        gate, bias, eops, trace_buf, stuck_buf, code_offset, code_quads, PLAN, RANK,
        SCALE, INPUT_EPS, LATENT_EPS, KV_WIDE, PLACES,
    )  # fmt: skip


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=("first", "stride", "kv_slots", "code_offset", "code_quads"),
)
def gluon_glm5_layer_back_gfx950(
    local_words,
    wbuf,
    counts,
    bases,
    first,
    stride,
    query,
    core_ops,
    out_ops,
    kv_slots,
    norm,
    gate,
    bias,
    expert_ops,
    trace_buf,
    stuck_buf,
    code_offset,
    code_quads,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    SCALE: gl.constexpr,
    KV_WIDE: gl.constexpr,
    PLACES: gl.constexpr,
):
    """One rank's launch of a layer from the attention's core on.

    Args:
        query: E4M3 ``[R, heads, 576]`` the absorbed query. The launch that
            made it has added the rows' keys to the cache.
        PLAN: The plan key (``layer_back_plan(...).key``).

    The other arguments are those of :func:`gluon_glm5_layer_gfx950`."""
    cops = attn_core.CoreOps(*core_ops, kv_slots)
    oops = attn_out.OutOps(*out_ops)
    eops = ffn_experts.ExpertOps(*expert_ops)
    _launch(
        local_words, wbuf, counts, bases, first, stride, None, cops, oops, query, norm,
        gate, bias, eops, trace_buf, stuck_buf, code_offset, code_quads, PLAN, RANK,
        SCALE, None, None, KV_WIDE, PLACES,
    )  # fmt: skip


def _call(
    kernel,
    plan: Plan,
    state: tuple[torch.Tensor, ...],
    attention_ops: tuple,
    others: tuple,
    options: dict[str, Any],
) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
    """Check a launch's tensors; ``kernel`` compiled for them, its arguments
    and its keyword arguments."""
    local_words, wbuf, counts, bases = state
    source, core_ops, out_ops = attention_ops
    layout = word_table(plan.dims)
    for name, buffer, size in (
        ("wbuf", wbuf, layout.words),
        ("local_words", local_words, attn_words.buffer_words(plan)),
    ):
        if buffer.numel() < size or buffer.dtype != torch.int64:
            raise ValueError(f"{name}: the launch needs {size} int64 words")
    shape = (plan.rows, plan.dims.hidden)
    residual, _, _, out = out_ops
    if tuple(residual.shape) != shape or tuple(out.shape) != shape:
        raise ValueError(f"the launch takes and gives rows of shape {shape}")
    kv_slots, turns = core_ops[0].shape[0], ()
    if plan.has_stage("qa"):
        turns = (source[-1].shape[0],)
        source = attn_proj.ProjTensors(*source)
    args = (
        local_words, wbuf, counts, bases, layout.offset("apart"),
        layout.copy_words("apart"), source, attn_core.CoreTensors(*core_ops), out_ops,
        kv_slots, *turns, *others,
    )  # fmt: skip
    kwargs = dict(
        PLAN=plan.key,
        **options,
        KV_WIDE=attn_core.cache_is_wide(kv_slots),
        PLACES=tuple(
            (layout.offset(name), layout.copy_words(name)) for name in ffn_layer.REGIONS
        ),
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    compiled = kernel.warmup(*args, 0, 0, grid=(plan.grid,), **kwargs)
    return compiled, (*args, *code_warm.text_range(compiled)), kwargs


def compile_gluon_glm5_layer_gfx950(
    plan: Plan,
    state: tuple[torch.Tensor, ...],
    attention_ops: tuple[tuple[torch.Tensor, ...], ...],
    ffn_ops: tuple,
    trace_buf: torch.Tensor | None,
    stuck_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
    input_eps: float,
    latent_eps: float,
):
    """Compile the launch that :func:`launch_gluon_glm5_layer_gfx950` runs for
    the same arguments, run nothing, and return the compiled kernel. A launch
    waits for its peers, so every rank compiles before the first one."""
    options = dict(
        RANK=rank, SCALE=softmax_scale, INPUT_EPS=input_eps, LATENT_EPS=latent_eps
    )
    return _call(
        gluon_glm5_layer_gfx950, plan, state, attention_ops,
        (*ffn_ops, trace_buf, stuck_buf), options,
    )[0]  # fmt: skip


def launch_gluon_glm5_layer_gfx950(
    plan: Plan,
    state: tuple[torch.Tensor, ...],
    attention_ops: tuple[tuple[torch.Tensor, ...], ...],
    ffn_ops: tuple,
    trace_buf: torch.Tensor | None,
    stuck_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
    input_eps: float,
    latent_eps: float,
) -> None:
    """Run one launch of a whole layer on this rank.

    Args:
        plan: :func:`layer_plan` of the row count.
        state: ``(local_words, wbuf, counts, bases)`` of the kernel, for
            launches of this kernel only.
        attention_ops: ``(proj_ops, core_ops, out_ops)`` of the kernel. The
            cache ``[slots, 576]`` is the first of ``core_ops`` and the rotary
            table the last of ``proj_ops``.
        ffn_ops: ``(norm, gate, bias, expert_ops)`` of the kernel.
        trace_buf, stuck_buf: None, or the kernel's record buffers.
        rank: This rank in the group.
        softmax_scale: The attention layer's scale.
        input_eps: The input norm's epsilon.
        latent_eps: The epsilon of the q and kv latent norms.
    """
    options = dict(
        RANK=rank, SCALE=softmax_scale, INPUT_EPS=input_eps, LATENT_EPS=latent_eps
    )
    _, args, kwargs = _call(
        gluon_glm5_layer_gfx950, plan, state, attention_ops,
        (*ffn_ops, trace_buf, stuck_buf), options,
    )  # fmt: skip
    gluon_glm5_layer_gfx950[(plan.grid,)](*args, **kwargs)


def compile_gluon_glm5_layer_back_gfx950(
    plan: Plan,
    state: tuple[torch.Tensor, ...],
    attention_ops: tuple[torch.Tensor | tuple[torch.Tensor, ...], ...],
    ffn_ops: tuple,
    trace_buf: torch.Tensor | None,
    stuck_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
):
    """:func:`compile_gluon_glm5_layer_gfx950` for the launch from the core
    on."""
    return _call(
        gluon_glm5_layer_back_gfx950, plan, state, attention_ops,
        (*ffn_ops, trace_buf, stuck_buf), dict(RANK=rank, SCALE=softmax_scale),
    )[0]  # fmt: skip


def launch_gluon_glm5_layer_back_gfx950(
    plan: Plan,
    state: tuple[torch.Tensor, ...],
    attention_ops: tuple[torch.Tensor | tuple[torch.Tensor, ...], ...],
    ffn_ops: tuple,
    trace_buf: torch.Tensor | None,
    stuck_buf: torch.Tensor | None,
    *,
    rank: int,
    softmax_scale: float,
) -> None:
    """Run one launch of a layer from the core on.

    Args:
        plan: :func:`layer_back_plan` of the row count.
        attention_ops: ``(query, core_ops, out_ops)`` of the kernel.

    The other arguments are those of :func:`launch_gluon_glm5_layer_gfx950`;
    ``state`` is for launches of this kernel only."""
    _, args, kwargs = _call(
        gluon_glm5_layer_back_gfx950, plan, state, attention_ops,
        (*ffn_ops, trace_buf, stuck_buf), dict(RANK=rank, SCALE=softmax_scale),
    )  # fmt: skip
    gluon_glm5_layer_back_gfx950[(plan.grid,)](*args, **kwargs)


__all__ = [
    "compile_gluon_glm5_layer_back_gfx950",
    "compile_gluon_glm5_layer_gfx950",
    "gluon_glm5_layer_back_gfx950",
    "gluon_glm5_layer_gfx950",
    "launch_gluon_glm5_layer_back_gfx950",
    "launch_gluon_glm5_layer_gfx950",
    "layer_back_plan",
    "layer_plan",
    "word_table",
]
