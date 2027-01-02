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
"""The front launch of a GLM-5.3 indexer layer: the layer input to all that the
index selection and the sparse core read.

The stages of the attention launch up to the absorbed query (``attn_proj.py``:
the fused latents with the input norm, the KV write, q_b and the absorption)
and beside them the index half (``index_proj.py``: the index query, its head
weights, and the write of the new index keys). The selection and the core are
launches of their own that follow this one.
"""

from __future__ import annotations

import functools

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
    attn_layer,
    attn_proj,
    attn_words,
    dims,
    index_proj,
    tag,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.index_plane import (
    PAGE,
    PAGE_BYTES,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

ORDER = ("code", "rms", "qa", "ikw", "kvn", "ik", "qb", "iqb", "abs", "iq")
# CTAs that first read the launch's code into the L2s (code_warm.py). None of
# them has a qa task, whose latents the later stages wait for.
CODE_TASKS = 8


def _qb_tasks(d: dims.Dims) -> int:
    """The tasks of q_b, with as many columns each as those of the index q_b:
    the queries wait for the last of both."""
    return int(attn_proj.QB_SLICES) * d.attn // int(index_proj.IQB_SPAN)


def fills_grid(d: dims.Dims) -> bool:
    """Whether q_b and the index q_b leave no CTA free, as at TP4."""
    return _qb_tasks(d) + index_proj.IQB_TASKS >= dims.GRID


def placement(d: dims.Dims, rows: int) -> dict[str, int]:
    """First CTA of each stage. qb and iqb, the longest wait for the latents,
    take CTAs of their own. The stages after them take the rest, and before
    those the same CTAs run the key's stages.

    Where the two fill the grid, qb takes the last CTAs, and only the
    absorption, which waits for qb and ends last, shares them. All other
    weights go to iqb's CTAs: a poll waits for every load before it. The last
    CTAs also hold kvn and the code's reads, which would delay iqb.
    Where among qb's CTAs the absorption starts is a measured choice."""
    qb, iqb = _qb_tasks(d), index_proj.IQB_TASKS
    ikw = int(index_proj.IKW_SLICES) * int(index_proj.IKW_TILES)
    if fills_grid(d):
        first = iqb // 2
        places = {
            "iqb": 0, "iq": 0, "ikw": first, "ik": first + ikw, "qb": iqb,
            "abs": iqb + int(attn_proj.ABS_TASKS),
        }  # fmt: skip
    else:
        late = qb + iqb
        places = {
            "ikw": late,
            "ik": late + ikw,
            "iqb": qb,
            "abs": late,
            "iq": late + int(attn_proj.ABS_TASKS) + d.heads,
        }
    return attn_layer.placement(d, rows) | places


def every_stage(d: dims.Dims, rows: int, base: dict[str, int]) -> tuple[Stage, ...]:
    """The attention's and the indexer's stages from their CTAs ``base``."""
    attention = attn_layer.stages(d, rows, base, _qb_tasks(d))
    return attention + index_proj.stages(rows, base)


@functools.cache
def index_front_plan(d: dims.Dims, rows: int, chain: int) -> Plan:
    """The plan of ``rows`` token rows, requests of ``chain`` tokens each."""
    if not 1 <= rows <= dims.MAX_ROWS:
        raise ValueError(f"a launch serves 1 to {dims.MAX_ROWS} rows, got {rows}")
    every = every_stage(d, rows, placement(d, rows))
    stages, regions = attn_layer.cut(
        every, attn_layer.regions(d) + index_proj.regions(), ORDER
    )
    by_name = {s.name: s for s in stages}
    by_name["code"] = Stage("code", CODE_TASKS, dims.GRID - CODE_TASKS)
    return Plan(
        grid=dims.GRID,
        stages=tuple(by_name[name] for name in ORDER),
        regions=regions,
        rows=rows,
        chain=chain,
        dims=d,
    )


def weight_bytes(proj: attn_proj.ProjTensors, index: index_proj.IndexTensors) -> int:
    """The bytes of the projections' weights and scales that a launch reads."""
    weights = [proj.w_qkv, proj.s_qkv, proj.w_qb, proj.s_qb, proj.w_kc]
    weights += [index.w_iq, index.s_iq, index.w_ik]
    return sum(w.nbytes for w in weights)


def _launch_metadata(grid, kernel, args):
    return {
        "name": f"{kernel.name} (rows={args['PLAN'].plan.rows})",
        "bytes": weight_bytes(args["proj_ops"], args["index_ops"]),
    }


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=(
        "kv_slots",
        "turns",
        "plane_slots",
        "index_turns",
        "code_offset",
        "code_quads",
    ),
)
def gluon_glm5_index_front_gfx950(
    local_words,
    counts,
    proj_ops,
    index_ops,
    query,
    kv_slots,
    turns,
    plane_slots,
    index_turns,
    trace_buf,
    code_offset,
    code_quads,
    PLAN: gl.constexpr,
    INPUT_EPS: gl.constexpr,
    LATENT_EPS: gl.constexpr,
    KEY_EPS: gl.constexpr,
):
    """The front launch of an indexer layer.

    Args:
        local_words: int64 [attn_words.buffer_words(plan)], zero when made.
        counts: int32 [grid] the launch counters (``tag.py``).
        proj_ops, index_ops: attn_proj.ProjTensors and
            index_proj.IndexTensors.
        query: E4M3 [R, heads, 576] the absorbed query, which this writes.
        kv_slots, turns: The slots of the KV cache and the positions of the
            attention's rotary table, the last fields of ProjOps.
        plane_slots, index_turns: The same of the index plane and the
            indexer's rotary table, the last fields of IndexOps.
        trace_buf: None, or int64 [grid, trace.EVENTS, num_warps].
        code_offset, code_quads: This binary's ``code_warm.text_range``.
        PLAN: The plan key (``index_front_plan(...).key``).
        INPUT_EPS, LATENT_EPS, KEY_EPS: The epsilon of the input norm, of the
            two latent norms, and of the index key's norm.
    """
    pops = attn_proj.ProjOps(*proj_ops, kv_slots, turns)
    iops = index_proj.IndexOps(*index_ops, plane_slots, index_turns, KEY_EPS)
    # The order of the loads is the attention launch's (attn_layer.py).
    qa_in = attn_layer.first_loads(pops, PLAN)
    count = tag.load_count(counts)
    table = trace.allocate(trace_buf)
    copy = tag.copy_of(count)
    mb = mailbox.Mailbox(local_words, tag.tag_of(count), PLAN, table)
    local = attn_words.Local(local_words, copy)
    attn_layer.attention_stages(
        mb, local, qa_in, pops, iops, None, None, query, 0, 0, code_offset,
        code_quads, None, INPUT_EPS, LATENT_EPS, None,
    )  # fmt: skip
    t_iq, iq = schedule.stage_task(PLAN, "iq")
    if iq:
        index_proj.iq_stage(mb, local, t_iq, iops, "iq")
    tag.store_next(counts, count)
    trace.flush(table, trace_buf)


def _call(plan, operands, trace_buf, options):
    """The compiled launch, its arguments and its keyword arguments."""
    local_words, counts, proj_ops, index_ops, query = operands
    proj = attn_proj.ProjTensors(*proj_ops)
    index = index_proj.IndexTensors(*index_ops)
    plane = index.plane
    if plane.shape[1] != int(PAGE_BYTES) or not plane.is_contiguous():
        raise ValueError(f"index plane pages of {tuple(plane.shape[1:])} bytes")

    def args(code):
        return (
            local_words, counts, proj, index, query, proj.kv.shape[0],
            proj.cos_sin.shape[0], plane.shape[0] * int(PAGE),
            index.cos_sin.shape[0], trace_buf, *code,
        )  # fmt: skip

    kwargs = dict(
        PLAN=plan.key,
        INPUT_EPS=options["input_eps"],
        LATENT_EPS=options["latent_eps"],
        KEY_EPS=options["key_eps"],
        num_warps=dims.NUM_WARPS,
        **extern_compile_options(),
    )
    kernel = gluon_glm5_index_front_gfx950.warmup(
        *args((0, 0)), grid=(plan.grid,), **kwargs
    )
    return kernel, args(code_warm.text_range(kernel)), kwargs


def compile_gluon_glm5_index_front_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    input_eps: float,
    latent_eps: float,
    key_eps: float,
):
    """Compile the launch that :func:`launch_gluon_glm5_index_front_gfx950`
    runs for the same arguments, run nothing, and return the compiled
    kernel."""
    options = dict(input_eps=input_eps, latent_eps=latent_eps, key_eps=key_eps)
    return _call(plan, operands, trace_buf, options)[0]


def launch_gluon_glm5_index_front_gfx950(
    plan: Plan,
    operands: tuple,
    trace_buf: torch.Tensor | None,
    *,
    input_eps: float,
    latent_eps: float,
    key_eps: float,
):
    """Run one front launch and return the compiled kernel.

    Args:
        plan: :func:`index_front_plan` of the row count.
        operands: ``(local_words, counts, proj_ops, index_ops, query)`` of
            the kernel. A padding row may have a position or a slot outside
            the rotary tables, the KV cache or the index plane.
        trace_buf: None, or the kernel's trace buffer.
        input_eps: The input norm's epsilon.
        latent_eps: The epsilon of the q and kv latent norms.
        key_eps: The epsilon of the index key's LayerNorm.
    """
    options = dict(input_eps=input_eps, latent_eps=latent_eps, key_eps=key_eps)
    kernel, args, kwargs = _call(plan, operands, trace_buf, options)
    gluon_glm5_index_front_gfx950[(plan.grid,)](*args, **kwargs)
    return kernel


__all__ = [
    "ORDER",
    "compile_gluon_glm5_index_front_gfx950",
    "gluon_glm5_index_front_gfx950",
    "index_front_plan",
    "launch_gluon_glm5_index_front_gfx950",
]
