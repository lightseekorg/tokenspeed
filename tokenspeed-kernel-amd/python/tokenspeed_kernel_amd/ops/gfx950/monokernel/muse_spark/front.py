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

"""Fused front monokernel for Muse Spark BF16 boundary layers (L0 and L61).

Runs everything before the external BF16 expert kernels (``stage1 | stage2``)
in one persistent launch: ``code`` -> [``qkvg`` (L0)] -> ``gate`` + ``head`` +
``attn`` -> ``merge`` -> ``oproj`` -> ``tail1`` + ``tail2`` -> ``router`` +
``topk`` || ``pool`` -> ``xnorm``.

Outputs match ``launch_gluon_bf16_moe_routes_decode_gfx950`` and the separate
tail launch directly:
  * ``pooled_out``: contiguous BF16 ``[rows, 4096]`` (pre-expert RMS-normed).
  * ``topk_ids``: contiguous int32 ``[rows, 8]`` global expert IDs.
  * ``topk_weights``: contiguous float32 ``[rows, 8]`` normalized route weights.
  * ``h_mid``: contiguous float32 ``[rows, 8192]``, the whole ``h'`` residual
    rows on every rank.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import (
    code_warm,
    mailbox,
    mx,
    schedule,
    trace,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (
    attention,
    attn_tail,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import layer as layer_mod
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (
    moe_experts,
    moe_pool,
    moe_route,
    moe_tail,
    qkvg,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.dims import (
    HIDDEN,
    OWNED,
    POOLED,
    PRE_EPS,
    WORLD,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.layer import (
    CODE_TASKS,
    GRID,
    HANDED_ON_HEAD_BASE,
    MAX_ROWS,
    PAIRED_HEAD_BASE,
    WAVES,
    WINDOW,
    _bases,
    _gate_halves,
    _head,
    _head_after_attn,
    _merge_heads,
    _paired_splits,
    attn_splits,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
    Plan,
    Stage,
)

XNORM_BASE = 192  # off pool's CTAs (64..127) and topk's CTAs (0..15)


@gluon.jit
def xnorm_stage(mb, task, pre_gain, pooled_out, h_mid_out, STAGE: gl.constexpr):
    """BF16 sibling of :func:`moe_experts.xq_stage`: poll pooled BF16 rows
    from ``cg``, apply the pre-expert RMS norm (``PRE_EPS``, ``pre_gain``),
    store contiguous BF16 ``[rows, 4096]`` to ``pooled_out``, and gather the
    all-rank FP32 residual ``[rows, 8192]`` from ``ffz`` into ``h_mid_out``."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = moe_experts.xq_rows(R)
    KSPLIT: gl.constexpr = moe_experts.KSPLIT
    K_SLICE: gl.constexpr = moe_experts.K_SLICE
    H_SLICE: gl.constexpr = HIDDEN // KSPLIT  # 512 FP32 cols per ks
    ks = task % KSPLIT
    grp = task // KSPLIT
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = moe_experts._cg_layout(nw)
    gr = gl.arange(0, G, gl.SliceLayout(1, gl.SliceLayout(2, cl)))[:, None, None]
    q = gl.arange(0, KSPLIT, gl.SliceLayout(0, gl.SliceLayout(2, cl)))[None, :, None]
    j = gl.arange(0, K_SLICE // 2, gl.SliceLayout(0, gl.SliceLayout(1, cl)))
    c = ks * K_SLICE + 2 * j
    gain_lo = gl.load(pre_gain + c)
    gain_hi = gl.load(pre_gain + c + 1)
    pair = q * (K_SLICE // 2) + j[None, None, :]
    (got,) = mb.poll_many(("cg",), (mb.row_offset(grp * G + gr) + pair,))
    mb.stamp(STAGE, trace.READY)
    lo = mx.bf16_half(got, 0)
    hi = mx.bf16_half(got, 1)
    inv = gl.rsqrt(
        gl.sum(gl.sum(lo * lo + hi * hi, axis=1), axis=1) / POOLED + PRE_EPS
    )[:, None]
    mine = q == ks
    lo = gl.sum(gl.where(mine, lo, 0.0), axis=1) * inv * gain_lo[None, :]
    hi = gl.sum(gl.where(mine, hi, 0.0), axis=1) * inv * gain_hi[None, :]
    x = gl.reshape(gl.join(lo, hi), [G, K_SLICE]).to(gl.bfloat16)
    mb.stamp(STAGE, trace.COMPUTED)
    xl: gl.constexpr = x.type.layout
    xr = grp * G + gl.arange(0, G, gl.SliceLayout(1, xl))[:, None]
    xc = ks * K_SLICE + gl.arange(0, K_SLICE, gl.SliceLayout(0, xl))[None, :]
    gl.store(
        pooled_out + xr.to(gl.int64) * POOLED + xc,
        x,
        mask=(xr < R) & (xc >= 0),
    )
    # Gather whole [rows, 8192] FP32 h_mid from ffz (already landed during pool)
    # and rearm ffz back to 0 so subsequent launches see clean zero-sentinels.
    hl: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    hc = gl.arange(0, H_SLICE, hl)
    col = ks * H_SLICE + hc
    for dr in gl.static_range(G):
        r = grp * G + dr
        if r < R:
            at = r * attn_tail.FFZ_ROW_WORDS + attn_tail.FFZ_AH_AT + col
            (hw,) = mb.poll_mixed(("ffz",), (at,))
            gl.store(
                h_mid_out + r.to(gl.int64) * HIDDEN + col,
                hw.to(gl.float32, bitcast=True),
            )
            gl.barrier()
            mb.rearm_zs("ffz", at)
    mb.stamp(STAGE, trace.END)


@lru_cache(maxsize=64)
def front_plan(
    *,
    full: bool,
    rows: int,
    chain: int,
    own_qkvg: bool,
) -> Plan:
    """Build the persistent plan for a boundary layer's fused front launch."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be in 1..{MAX_ROWS}, got {rows}")
    if rows % chain != 0:
        raise ValueError(f"chain {chain} must divide rows {rows}")

    splits = attn_splits(full)
    paired = _paired_splits(full, rows, chain)
    wide_only = full and not paired
    gate_halves = _gate_halves(full, rows, chain)
    head_last = (not own_qkvg) and (not full) and rows > 8 and gate_halves == 1

    front_bases = _bases(rows, False, "head", "attn", "merge", wide_only=wide_only)
    if head_last:
        front_bases = {**front_bases, "head": HANDED_ON_HEAD_BASE}
    elif paired:
        tasks = rows // chain * int(attention.KV_HEADS) * splits // 2
        front_bases = {**front_bases, "head": PAIRED_HEAD_BASE, "attn": GRID - tasks}
    elif not full and rows == chain and 2 < rows <= 8:
        front_bases = {
            **front_bases,
            "head": front_bases["attn"] + int(attention.KV_HEADS) * splits,
        }

    head, *attn, merge = attention.stages(
        front_bases,
        splits,
        rows,
        chain,
        own_qkvg,
        _merge_heads(rows),
        zs=not full and attention.zs_handoff(rows, chain),
        paired=paired,
    )

    rp = triton.next_power_of_2(rows)
    xnorm_tasks = int(moe_experts.KSPLIT) * (rp // moe_experts.xq_rows(rows))

    stages = (
        (Stage("code", CODE_TASKS, 0),)
        + qkvg.stages(
            _bases(rows, False, "qkvg", "gate", wide_only=wide_only),
            own_qkvg,
            gate_halves,
        )
        + ((*attn, head, merge) if head_last else (head, *attn, merge))
        + tuple(
            (
                Stage(
                    st.name,
                    st.tasks,
                    st.base,
                    reads=st.reads,
                    writes=tuple(w for w in st.writes if w != "hp"),
                )
                if st.name == "tail2"
                else st
            )
            for st in attn_tail.stages(
                _bases(rows, False, "oproj", "tail", wide_only=wide_only), rows
            )
        )
        + tuple(
            (
                Stage(st.name, st.tasks, st.base, reads=st.reads, writes=())
                if st.name == "topk"
                else st
            )
            for st in moe_route.stages(
                _bases(rows, False, "router", "topk", wide_only=wide_only), rows
            )
        )
        + moe_pool.stages(_bases(rows, False, "pool", wide_only=wide_only), rows)
        + (
            Stage(
                "xnorm",
                xnorm_tasks,
                XNORM_BASE,
                reads=("cg", "ffz"),
                clears=("ffz",),
            ),
        )
    )

    # Keep the exact same region layout as layer_plan so L61/L0 front can
    # share the target monokernels' Iris scratch without alternating-copy overlap.
    return Plan(
        grid=GRID,
        stages=stages,
        regions=layer_mod._regions(rows, False),
        rows=rows,
        chain=chain,
        world=int(WORLD),
        peers=(
            layer_mod.PEERS
            + moe_tail.FIXED_PEERS
            + moe_tail.RZ_PEERS
            + moe_tail.CMBZ_PEERS
        ),
        flags=layer_mod.FLAGS,
        fixed=layer_mod.FIXED,
        fixed_base=layer_mod.FIXED_BASE,
        flag_poll_loop=rows > 8,
        words=layer_mod.WORDS,
    )


def _front_launch_metadata(grid, kernel, args):
    return {"name": "gluon_muse_spark_front_gfx950"}


@gluon.jit(
    launch_metadata=_front_launch_metadata,
    do_not_specialize=(
        "layer",
        "table_stride",
        "code_offset",
        "code_quads",
    ),
)
def gluon_muse_spark_front_gfx950(
    scratch,
    step,
    layer,
    peer_bases,
    attn_ops,
    table_stride,
    router_w,
    router_bias,
    w_pool,
    pre_exp_gain,
    pooled_out,
    topk_ids_out,
    topk_weights_out,
    h_mid_out,
    code_offset,
    code_quads,
    proj_in,
    trace_buf,
    stuck_rec,
    PLAN: gl.constexpr,
    RANK: gl.constexpr,
    SPLITS: gl.constexpr,
    WIN: gl.constexpr,
    ROPE: gl.constexpr,
):
    """Persistent fused front launch for Muse Spark BF16 layers (L0 and L61)."""
    trace_table = trace.allocate(trace_buf)
    peers = mailbox.load_peers(peer_bases, RANK, layer & 1, WORLD)
    mb = mailbox.Mailbox(
        scratch, mailbox.launch_tag(step, layer), PLAN, trace_table, peers, stuck_rec
    )
    code_task, code_active = schedule.stage_task(PLAN, "code")
    if code_active:
        code_warm.code_warm_stage(
            mb,
            code_task,
            schedule.stage_tasks(PLAN, "code"),
            scratch,
            code_offset,
            code_quads,
            "code",
        )

    (
        w_qkvg,
        a_in,
        seq_len,
        slot,
        page_table,
        k_cache,
        v_cache,
        cos_sin,
        w_o,
        h_in,
        alpha1,
        beta1,
        pre_gain,
    ) = attn_ops

    OWN: gl.constexpr = schedule.has_stage(PLAN, "qkvg")
    if OWN:
        task, active = schedule.stage_task(PLAN, "qkvg")
        if active:
            qkvg.qkvg_stage(mb, task, w_qkvg, a_in, HIDDEN, "qkvg")

    pair = attention.paired_lengths(PLAN, seq_len, SPLITS)
    length = gl.load(seq_len)
    HEAD_FIRST: gl.constexpr = (not OWN) and qkvg.gate_halves(PLAN) == 2
    HEAD_LAST: gl.constexpr = _head_after_attn(PLAN)
    if HEAD_FIRST:
        task, active = schedule.stage_task(PLAN, "head")
        if active:
            _head(
                mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj_in, ROPE, OWN
            )
    task, active = schedule.stage_task(PLAN, "gate")
    if active:
        qkvg.gate_stage(mb, task, w_qkvg, a_in, HIDDEN, "gate")
    if not (HEAD_FIRST or HEAD_LAST):
        task, active = schedule.stage_task(PLAN, "head")
        if active:
            _head(
                mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj_in, ROPE, OWN
            )

    if attention.has_paired_splits(PLAN, SPLITS):
        FP8: gl.constexpr = attention.is_fp8(k_cache.dtype.element_ty)
        task, half, active = attention.attn_task(PLAN, length, FP8)
        if active:
            attention.attn_stage(
                mb,
                task,
                half,
                seq_len,
                pair,
                page_table,
                table_stride,
                k_cache,
                v_cache,
                cos_sin,
                proj_in,
                ROPE,
                OWN,
                SPLITS,
                WIN,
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
                page_table,
                table_stride,
                k_cache,
                v_cache,
                cos_sin,
                proj_in,
                ROPE,
                OWN,
                SPLITS,
                WIN,
                "attn",
            )

    if HEAD_LAST:
        task, active = schedule.stage_task(PLAN, "head")
        if active:
            _head(
                mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj_in, ROPE, OWN
            )

    task, active = schedule.stage_task(PLAN, "merge")
    if active:
        attention.merge_stage(mb, task, SPLITS, "merge")

    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        attn_tail.oproj_stage(mb, task, w_o, RANK, "oproj")

    task, active = schedule.stage_task(PLAN, "tail1")
    if active:
        attn_tail.tail_stages(
            mb,
            task,
            h_in,
            alpha1,
            beta1,
            pre_gain,
            None,
            RANK,
            h_mid_out=h_mid_out,
        )

    task, active = schedule.stage_task(PLAN, "router")
    if active:
        moe_route.router_stage(
            mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK, "router"
        )

    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        moe_route.topk_stage(
            mb,
            task,
            router_bias,
            "topk",
            topk_ids_out=topk_ids_out,
            topk_weights_out=topk_weights_out,
        )

    task, active = schedule.stage_task(PLAN, "pool")
    if active:
        moe_pool.pool_stage(mb, task, w_pool, RANK, "pool")

    task, active = schedule.stage_task(PLAN, "xnorm")
    if active:
        xnorm_stage(mb, task, pre_exp_gain, pooled_out, h_mid_out, "xnorm")

    trace.flush(trace_table, trace_buf)


def launch_gluon_muse_spark_front_gfx950(
    *,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer: int,
    peer_bases: torch.Tensor,
    attn_ops: tuple,
    table_stride: int,
    router_w: torch.Tensor,
    router_bias: torch.Tensor,
    w_pool: torch.Tensor,
    pre_exp_gain: torch.Tensor,
    pooled_out: torch.Tensor,
    topk_ids_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    h_mid_out: torch.Tensor,
    proj_in: torch.Tensor | None,
    full: bool,
    rows: int,
    chain: int,
    rank: int,
    own_qkvg: bool,
    trace_buf: torch.Tensor | None = None,
    stuck_rec: torch.Tensor | None = None,
    compile_only: bool = False,
):
    """Launch ``gluon_muse_spark_front_gfx950``."""
    plan = front_plan(full=full, rows=rows, chain=chain, own_qkvg=own_qkvg)
    proj_arg = scratch.view(torch.int32) if proj_in is None else proj_in

    def _kargs(code: tuple[int, int]) -> tuple:
        return (
            scratch,
            step,
            layer,
            peer_bases,
            attn_ops,
            table_stride,
            router_w,
            router_bias,
            w_pool,
            pre_exp_gain,
            pooled_out,
            topk_ids_out,
            topk_weights_out,
            h_mid_out,
            *code,
            proj_arg,
            trace_buf,
            stuck_rec,
            plan.key,
            rank,
            attn_splits(full),
            0 if full else WINDOW,
            not full,
        )

    kernel = gluon_muse_spark_front_gfx950.warmup(
        *_kargs((0, 0)),
        num_warps=WAVES,
        grid=(plan.grid,),
        **extern_compile_options(),
    )
    if compile_only:
        return kernel
    gluon_muse_spark_front_gfx950[(plan.grid,)](
        *_kargs(code_warm.text_range(kernel)),
        num_warps=WAVES,
        **extern_compile_options(),
    )
    return kernel


__all__ = [
    "front_plan",
    "gluon_muse_spark_front_gfx950",
    "launch_gluon_muse_spark_front_gfx950",
    "xnorm_stage",
]
