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

"""Sparse MoE stages (TokenSpeed ``Qwen3_5MoeSparseMoeBlock``).

``out = sum_k w_k E_k(x) + sigmoid(g . x) S(x)`` over the top ``TOP_K`` of
``EXPERTS`` routed experts (softmax weights renormalized over the ``TOP_K``)
and the shared expert ``S``. The plan's dimensions (``dims.Dims``) give
``EXPERTS``, ``TOP_K``, the intermediate width ``INTER`` of every expert
and ``HIDDEN`` (Qwen3.8-Flash-Next: 512, 10, 640, 2560; Qwen4-35B-A3B: 256,
8, 512, 2048). A rank is one of the ``TOP_K`` routed experts of a row, or
rank ``TOP_K``, the shared expert; an intermediate has ``RB = INTER / 32``
blocks of 32 columns. ``E(x) = W_down (silu(W_gate x) * W_up x)``. The weights are
MXFP4, and the stages quantize ``x`` and the intermediate to MXFP4, as
TokenSpeed's W4A4 expert pipeline and MXFP4 dense projections do. Their
roundings differ in one place: a routed expert rounds ``silu(gate)`` to BF16
before the product, the shared expert does not. Each expert's output is
rounded to BF16. The block output joins the residual streams with the MLP
mixer's inject logits: ``h_b + bf16(out) * 2 sigmoid(inject_b)``.

Every task serves every row of the launch, or (M4 and M5 in parts,
:func:`expert_parts`) every row of its half of them:

* router (M3), ``EXPERTS / 8 + 1`` blocks of 8 router rows (BF16); the last
  block is the shared expert gate. Past 2 rows, the tasks of a block split
  the rows (:func:`router_rows`). M3 publishes the logits as BF16.
* expert up (M4), ``TOP_K RB`` routed tasks: rank ``r`` x 32 intermediate
  columns, then the shared expert's tasks (:func:`shared_blocks` blocks of
  32 columns each). A task polls its input rows first (M2 published them
  before M3 ran). Then it routes (:func:`routing`, the CTA's waves together).
  Then it streams units of weights, two in flight: a routed task's unit is
  a row's expert, a shared task's unit is a block, read once for every row.
  A routed task keeps each row's result in its own MFMA rows of one
  accumulator, so one epilogue publishes ``silu(gate) * up`` of every row
  as MXFP4 blocks. In parts, the shared expert's blocks are the tasks of
  a stage of their own (M4S, :func:`shared_up_stage`).
* expert down (M5), ``HIDDEN / 16`` tasks of 16 hidden columns. A task
  routes again and polls every row's ``TOP_K + 1`` intermediates. Its chains are the (row, rank) down
  projections, 16 per rank-3 MFMA whose batch dimension is the chain. The
  epilogue combines each row's chains in rank order (the same order at any
  row count) and writes the layer's output streams.

The stages read routed experts in place from TokenSpeed's N16 MoE banks
(``preprocess_n16_mxfp4_weights``), whose scales use the ``"n32"`` cells of
``mx._scale_bytes``. The shared expert's weights are the
dense projections' preshuffled tiles, with scale copies in the same cells.
Its gate / up blocks alternate like the banks' (``weights.alternate_gate_up``).
Thus every M4 rank reads its weights the same way.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import dims as _dims

# Bits of the expert in a routing key (dims.Dims: at most 512 experts).
EXPERT_BITS = gl.constexpr(9)


def regions(dims: _dims.Dims) -> tuple[tuple[str, int], ...]:
    """The mailbox regions of M3 to M5."""
    return (
        ("lg", dims.experts // 2),  # router logits, BF16 pairs
        ("sg", 1),  # shared expert gate logit (f32)
        # MXFP4 words of each rank's intermediate, [RANKS, INTER / 8], and
        # its exponents, [RANKS, INTER / 32].
        ("dn4", dims.ranks * dims.inter // 8),
        ("dne", dims.up_blocks),
    )


def expert_parts(rows: int, dims: _dims.Dims) -> int:
    """Parts of the rows that M4 and M5 serve side by side. A task's time
    grows with its rows, and the routed M4 tasks and M5's tasks each take
    about half the grid. Thus an even row count runs as two halves, each
    with its own routed M4 tasks and M5 tasks, when both sets fit the grid
    twice. The shared expert, read once for every row, then has its own
    stage (``m4s``)."""
    fits = 2 * max(dims.top_k * dims.rank_blocks, dims.column_tasks) <= _dims.GRID
    return 2 if rows % 2 == 0 and fits else 1


def shared_blocks(rows: int) -> int:
    """32-column blocks of the shared expert per M4 task. Past one row, a
    task reads its weights once for every row, so it takes more blocks, as
    many as the MFMA's 16 rows hold (a block per ``next_power_of_2(rows)``
    rows, at most 4)."""
    if rows <= 2:
        return rows
    return min(4, 16 // triton.next_power_of_2(rows))


def up_tasks(rows: int, dims: _dims.Dims) -> int:
    """M4's tasks: ``RB`` per routed rank, then the shared expert's; or
    each part's routed tasks (:func:`expert_parts`)."""
    parts = expert_parts(rows, dims)
    if parts > 1:
        return parts * dims.top_k * dims.rank_blocks
    return dims.top_k * dims.rank_blocks + dims.rank_blocks // shared_blocks(rows)


def router_rows(rows: int) -> int:
    """Rows of one router task. Past two rows, two: the tasks of a block of
    experts split the rows, so a task's per-row work stays short. Past four
    rows, four, so the stage fits the grid in one round."""
    return rows if rows <= 2 else (2 if rows <= 4 else 4)


def stages(
    bases: dict[str, int],
    rows: int,
    X: str,
    W: str,
    OUT: tuple[str, ...],
    dims: _dims.Dims,
) -> tuple[Stage, ...]:
    """M3-M5 for ``rows`` rows, placed by ``bases``. ``X`` is the MLP
    mixer's region prefix and
    ``W`` is the region of the residual streams. M5 also publishes the output
    streams in the regions ``OUT`` (none or one)."""
    m3, m4s, m4, m5 = placement(bases, ("m3", "m4s", "m4", "m5"))
    parts = expert_parts(rows, dims)
    shared = (
        (
            Stage(
                "m4s",
                dims.rank_blocks,
                m4s,
                reads=(X + "x4", X + "xe"),
                writes=("dn4", "dne"),
            ),
        )
        if parts > 1
        else ()
    )
    return (
        Stage(
            "m3",
            dims.router_tasks * -(-rows // router_rows(rows)),
            m3,
            reads=(X + "xbf",),
            writes=("lg", "sg"),
        ),
        *shared,
        Stage(
            "m4",
            up_tasks(rows, dims),
            m4,
            reads=("lg", X + "x4", X + "xe"),
            writes=("dn4", "dne"),
        ),
        Stage(
            "m5",
            parts * dims.column_tasks,
            m5,
            reads=("lg", "dn4", "dne", W, X + "inj", "sg"),
            writes=OUT,
        ),
    )


@aggregate
class Weights:
    """The MoE block's weights (``weights.MoeWeights``)."""

    router_w: gl.tensor  # router, BF16 [EXPERTS, HIDDEN]
    gate_w: gl.tensor  # shared expert gate, BF16 [HIDDEN]
    # Routed experts' N16 gate / up bank [EXPERTS, 2 INTER, HIDDEN]
    # (16-row gate and up blocks alternate) and its "n32" scales.
    w13: gl.tensor
    s13: gl.tensor
    # The shared expert's gate / up [2 INTER, HIDDEN] preshuffled tiles and
    # "n32" scales, in the banks' block order (weights.alternate_gate_up).
    shared_gu: gl.tensor
    shared_gu_s: gl.tensor
    # Routed experts' N16 down bank [EXPERTS, HIDDEN, INTER] and its "n32"
    # scales.
    w2: gl.tensor
    s2: gl.tensor
    # The shared expert's down [HIDDEN, INTER] preshuffled tiles and "n32"
    # scale copy (W2_CELLS cells).
    shared_dn: gl.tensor
    shared_dn_s: gl.tensor


@gluon.constexpr_function
def _rank_layout(num_warps):
    """``[16]`` per-rank values, rank ``r`` on lane ``r`` of every wave."""
    return gl.BlockedLayout([1], [64], [num_warps], [0])


@gluon.jit
def _pick(values, k):
    """Rank ``k`` (a runtime scalar) of a :func:`_route_row` vector."""
    ranks = gl.arange(0, 16, values.type.layout)
    return gl.sum(gl.where(ranks == k, values, 0), axis=0)


@gluon.jit
def router_stage(mb, task, weights, X: gl.constexpr, STAGE: gl.constexpr):
    """M3 task ``task``: for rows ``RT h .. RT h + RT - 1`` (``RT`` =
    :func:`router_rows`, ``h = task // (EXPERTS / 8 + 1)``), the logits of
    experts ``8 b .. 8 b + 7`` (BF16, ``b = task % (EXPERTS / 8 + 1)``), or
    for the last block the shared expert gate logit (FP32).

    Args:
        weights: The block's :class:`Weights`.
        X: Region prefix of the MLP mixer (its BF16 row ``xbf``).
    """
    mb.stamp(STAGE, trace.START)
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    ROUTER_TASKS: gl.constexpr = D.router_tasks
    # A row as a power of two of values and of BF16 pairs.
    KH: gl.constexpr = triton.next_power_of_2(HIDDEN)
    R: gl.constexpr = schedule.rows(mb.plan)
    RT: gl.constexpr = _task_rows(mb.plan)
    RTP: gl.constexpr = triton.next_power_of_2(RT)
    block = task % ROUTER_TASKS
    row0 = task // ROUTER_TASKS * RT
    is_gate = block == ROUTER_TASKS - 1
    rl: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [gl.num_warps(), 1], [1, 0])
    r = gl.arange(0, 8, gl.SliceLayout(1, rl))
    k = gl.arange(0, KH, gl.SliceLayout(0, rl))
    rows = gl.where(
        is_gate,
        weights.gate_w + 0 * (r[:, None] * HIDDEN),
        weights.router_w + (block * 8 + r)[:, None] * HIDDEN,
    )
    w = gl.load(rows + k[None, :], mask=(k < HIDDEN)[None, :], other=0.0)
    gl.amd.hint.sched_barrier()
    # The task's BF16 rows (past the last row: the last row again): poll
    # compactly, then share them through LDS.
    pl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, gl.num_warps()], [1, 0])
    j = gl.arange(0, RTP, gl.SliceLayout(1, pl))[:, None]
    i = gl.arange(0, KH // 2, gl.SliceLayout(0, pl))[None, :]
    index = mb.row_offset(gl.minimum(row0 + j, R - 1)) + gl.minimum(i, HIDDEN // 2 - 1)
    (words,) = mb.poll_pairs((mb.pairs(X + "xbf", index),))
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    x_words = gl.allocate_shared_memory(gl.int32, [RTP * (KH // 2)], flat)
    x_words.store(gl.reshape(gl.where(i < HIDDEN // 2, words, 0), [RTP * (KH // 2)]))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    for t in gl.static_range(RT):
        row = row0 + t
        if row < R:
            x = x_words.slice(t * (KH // 2), KH // 2).reinterpret(
                gl.bfloat16, [KH], flat
            )
            x = x.load(gl.SliceLayout(0, rl))
            logit = gl.sum(w.to(gl.float32) * x.to(gl.float32)[None, :], axis=1)
            if is_gate:
                one = gl.arange(0, 1, lanes)
                mb.row(row).put(
                    "sg",
                    one,
                    gl.full([1], 0.0, gl.float32, lanes) + gl.max(logit, axis=0),
                )
            else:
                mx.put_bf16(mb.row(row), "lg", block * 4, logit)
    mb.stamp(STAGE, trace.COMPUTED)
    mb.stamp(STAGE, trace.END)


@gluon.constexpr_function
def _task_rows(plan):
    """:func:`router_rows` of a launch's plan (a copy: a compile-time
    function reads no plain Python function)."""
    rows = plan.plan.rows
    return rows if rows <= 2 else (2 if rows <= 4 else 4)


@gluon.jit
def _up_tiles(
    task,
    unit: gl.constexpr,
    routes,
    weights,
    R: gl.constexpr,
    C: gl.constexpr,
    PLAN: gl.constexpr,
):
    """Issue the weight loads of unit ``unit`` of M4 task ``task``
    (``routes`` from :func:`routing`): blocks ``4 q .. 4 q + 3`` (gate, up,
    gate, up rows of columns ``32 q ..``) of an expert. A routed rank's
    unit is a row: the row's expert, block ``q = task % RB``. A shared expert
    task's unit is its block ``q = C (task - TOP_K RB) + unit`` (its last
    block for the units past its ``C`` blocks).

    The shared expert's blocks alternate like the banks'. Thus every unit is
    one load sequence with a scalar base. A branch per rank would join two
    sequences' registers, and the copies there wait for the loads.
    """
    D: gl.constexpr = schedule.dims(PLAN)
    HIDDEN: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    TOP_K: gl.constexpr = D.top_k
    RB: gl.constexpr = D.rank_blocks
    W13_CELLS: gl.constexpr = D.w13_cells
    rank = task // RB
    routed = rank < TOP_K
    # Wave-uniform, so the loads take a scalar base (else every load becomes
    # a waterfall loop over the lanes' bases).
    row = _route_row(routes, _last_row(unit, R))[0]
    expert = wave_uniform_i32(_pick(row, rank)).to(gl.int64)
    q = task % RB
    if C > 1:
        # A shared task's units past its C blocks (more rows than blocks)
        # read its last block again, from L2: they keep the loads in range.
        q = gl.where(routed, q, (task - TOP_K * RB) * C + _last_row(unit, C))
    if routed:
        tiles, scales = mx.load_weight_tiles(
            weights.w13 + expert * (2 * INTER * HIDDEN // 2),
            weights.s13 + expert * (INTER // 16 * W13_CELLS * 256),
            nb0=q * 4,
            K=HIDDEN,
            kit0=0,
            KITS=D.hidden_kits,
            SPLIT=2,
            NW=4,
            GROUP=4,
            GROUP_STRIDE=0,
            SCALES="n32h",
        )
    else:
        tiles, scales = mx.load_weight_tiles(
            weights.shared_gu,
            weights.shared_gu_s,
            nb0=q * 4,
            K=HIDDEN,
            kit0=0,
            KITS=D.hidden_kits,
            SPLIT=2,
            NW=4,
            GROUP=4,
            GROUP_STRIDE=0,
            SCALES="n32h",
        )
    return tiles, scales


@gluon.jit
def _up_publish(mb, block, out):
    """SwiGLU of the GEMV result ``out [RP, 64]`` (a row per row) of
    intermediate block ``block`` (``32 (block % RB) ..`` of rank
    ``block // RB``), published as one MXFP4 block of ``dn4`` / ``dne`` per
    row."""
    D: gl.constexpr = schedule.dims(mb.plan)
    TOP_K: gl.constexpr = D.top_k
    RB: gl.constexpr = D.rank_blocks
    RP: gl.constexpr = out.shape[0]
    # Result column n is block n // 16: gate, up, gate, up. Round to BF16
    # like TokenSpeed's epilogues.
    out = gl.reshape(out.to(gl.bfloat16).to(gl.float32), [RP, 2, 2, 16])
    lay: gl.constexpr = out.type.layout
    i1 = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, lay))))
    gate = gl.sum(gl.where((i1 == 0)[None, None, :, None], out, 0.0), axis=2)
    up = gl.sum(gl.where((i1 == 1)[None, None, :, None], out, 0.0), axis=2)
    silu = gate / (1.0 + gl.exp(-gate))
    # The routed experts' epilogue rounds silu(gate) to BF16; the shared
    # expert's (an MXFP4 dense projection) does not.
    silu = gl.where(block < TOP_K * RB, silu.to(gl.bfloat16).to(gl.float32), silu)
    h = (silu * up).to(gl.bfloat16).to(gl.float32)
    mx.put_mxfp4_rows(mb, "dn4", "dne", block, gl.reshape(h, [RP, 32]))


@gluon.constexpr_function
def _batch_layouts(num_warps):
    """Rank-3 MFMA over a group of 16 M5 chains: 2 chains per wave."""
    mma = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[num_warps, 1, 1],
    )
    return mma, gl.DotOperandLayout(0, mma, 16), gl.DotOperandLayout(1, mma, 16)


@gluon.constexpr_function
def _batch_scale_layout(num_warps):
    """E8M0 scales ``[16 chains, 16 rows, 4 K groups]`` of :func:`_batch_layouts`.

    Waves own chains ``0 .. num_warps - 1`` and a register repeat adds
    ``num_warps`` (as the MFMA layout places its batch dimension).
    """
    warp_bits = num_warps.bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=[[1 << i, 0, 0] for i in range(warp_bits, 4)],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 0, 1], [0, 0, 2]],
        warp_bases=[[1 << i, 0, 0] for i in range(warp_bits)],
        block_bases=[],
        shape=[16, 16, 4],
    )


@gluon.constexpr_function
def _chain_groups(rows, ranks):
    """Groups of 16 M5 chains. Chain ``c < ranks rows`` is rank ``c % ranks``
    of row ``c // ranks`` (rank ``ranks - 1``: the shared expert)."""
    return (rows * ranks + 15) // 16


@gluon.constexpr_function
def _chain_slots(rows, ranks):
    """LDS rows per k-iteration of M5's intermediates (chain ``c``'s at row
    ``c``), a power of 2."""
    return triton.next_power_of_2(rows * ranks)


@gluon.jit
def _chain_rows(c, R: gl.constexpr, RANKS: gl.constexpr):
    """``(valid, row, rank)`` of chain ``c``."""
    valid = c < R * RANKS
    return valid, gl.where(valid, c // RANKS, 0), gl.where(valid, c % RANKS, 0)


@gluon.jit
def _chain_values(table, c, R: gl.constexpr, RANKS: gl.constexpr):
    """``table[c // RANKS, c % RANKS]`` (a :func:`routing` tensor) of each
    chain ``c [16]``, in the layout of ``c``."""
    rl: gl.constexpr = table.type.layout
    cj = gl.convert_layout(c, gl.SliceLayout(0, rl))
    _, row, rank = _chain_rows(cj, R, RANKS)
    rr = gl.arange(0, table.shape[0], gl.SliceLayout(1, rl))[:, None]
    picked = gl.gather(table, gl.zeros_like(table.to(gl.int32)) + rank[None, :], 1)
    # A thread holds every row of its rank (rows in registers).
    value = gl.sum(gl.where(rr == row[None, :], picked, 0), axis=0)
    return gl.convert_layout(value, c.type.layout)


@gluon.jit
def _down_tiles(
    task, group: gl.constexpr, experts, weights, R: gl.constexpr, PLAN: gl.constexpr
):
    """Issue the weight loads of chains ``16 group ..`` of M5 task ``task``
    (``experts`` from :func:`routing`). Chains past the last row load
    nothing."""
    D: gl.constexpr = schedule.dims(PLAN)
    HIDDEN: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    TOP_K: gl.constexpr = D.top_k
    RANKS: gl.constexpr = D.ranks
    bl: gl.constexpr = _batch_layouts(gl.num_warps())[2]
    rb = gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    kb = gl.arange(0, 64, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    nb = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    cb = group * 16 + rb
    eb = _chain_values(experts, cb, R, RANKS)
    used_b, _, rank_b = _chain_rows(cb, R, RANKS)
    routed = used_b & (rank_b < TOP_K)
    tile_base = gl.where(
        routed,
        (eb.to(gl.int64) * HIDDEN + task * 16) * (INTER // 2),
        task * 16 * (INTER // 2),
    )
    tile = (
        tile_base[:, None, None]
        + ((kb // 16) * 256 + kb % 16)[None, :, None]
        + (nb * 16)[None, None, :]
    )
    base_ptr = gl.where(
        routed[:, None, None], weights.w2 + tile, weights.shared_dn + tile
    )
    used = used_b[:, None, None]
    tiles = ()
    for i in gl.static_range(INTER // 128):
        tiles += (gl.load(base_ptr + i * 1024, mask=used, other=0),)
    return tiles


@gluon.jit
def _down_scale_words(
    task, group: gl.constexpr, experts, weights, R: gl.constexpr, PLAN: gl.constexpr
):
    """Issue the scale loads of chains ``16 group ..`` of M5 task ``task``:
    each chain's ``"n32"`` scale bytes of the task's 16 hidden columns are
    one ``256 W2_CELLS``-byte run (``W2_CELLS`` cells: 2 k-iterations x 2
    tasks per dword), so 16-byte loads fetch them. :func:`_down_inputs`
    stores them to LDS, and :func:`_down_chains` reads each step's bytes
    there."""
    D: gl.constexpr = schedule.dims(PLAN)
    HIDDEN: gl.constexpr = D.hidden
    TOP_K: gl.constexpr = D.top_k
    RANKS: gl.constexpr = D.ranks
    W2_CELLS: gl.constexpr = D.w2_cells
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [gl.num_warps(), 1], [1, 0])
    rw = gl.arange(0, 16, gl.SliceLayout(1, wl))
    col = gl.arange(0, 256, gl.SliceLayout(0, wl))[None, :]
    cw = group * 16 + rw
    ew = _chain_values(experts, cw, R, RANKS)
    used, _, rank = _chain_rows(cw, R, RANKS)
    run = (task // 2) * (W2_CELLS * 256 // 4)
    base = gl.where(
        (used & (rank < TOP_K))[:, None],
        weights.s2.to(gl.pointer_type(gl.int32), bitcast=True)
        + (ew.to(gl.int64) * (HIDDEN // 32 * W2_CELLS * 256 // 4) + run)[:, None],
        weights.shared_dn_s.to(gl.pointer_type(gl.int32), bitcast=True) + run,
    )
    return gl.load(
        base + col,
        mask=used[:, None] & (col < W2_CELLS * 64),
        other=0x7F7F7F7F,
    )


@gluon.constexpr_function
def _stream_layout(num_warps):
    """``[rows, 4, 16]`` (row, stream, column) with a BF16 pair per lane."""
    return gl.BlockedLayout([1, 1, 2], [1, 8, 8], [1, num_warps, 1], [2, 1, 0])


@gluon.jit
def block_inputs(mb, task, M: gl.constexpr, W: gl.constexpr):
    """Poll the inputs of M5 task ``task``'s epilogue for every row: the
    residual columns of region ``W``, and the MLP mixer's (prefix ``M``)
    inject gates and the shared expert gate. They are published before M4
    ends.

    Returns:
        ``(residual, mix, shared_gate)``: FP32 ``[RP, 4, 16]``
        (:func:`_stream_layout`), ``[RP, 4]`` and ``[RP]``.
    """
    got_h, got_g = mb.poll_pairs(block_pairs(mb, task, M, W))
    return block_values(task, got_h, got_g, schedule.dims(mb.plan).hidden)


@gluon.jit
def block_pairs(mb, task, M: gl.constexpr, W: gl.constexpr):
    """The two tensors of mailbox pairs that :func:`block_inputs` polls
    (``Mailbox.pairs``), for a caller that polls them with its own pairs in
    one round trip and then calls :func:`block_values`."""
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    HIDDEN: gl.constexpr = schedule.dims(mb.plan).hidden
    # Residual columns (a BF16 pair per lane), and the inject half-logits
    # ([row, stream, 0..1]) with the shared gate ([row, stream, 2..3]).
    sl: gl.constexpr = _stream_layout(NW)
    r = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, sl)))[:, None, None]
    b = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, sl)))[None, :, None]
    c = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, sl)))[None, None, :]
    column = b * HIDDEN + task * 16 + c
    gate_l: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1], [1, 4, 16], [1, 1, NW], [2, 1, 0]
    )
    gr = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, gate_l)))[:, None, None]
    gb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, gate_l)))[None, :, None]
    gh = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gate_l)))[None, None, :]
    gates = gl.where(
        gh < 2,
        mb.pairs(M + "inj", mb.row_offset(gr) + gh * 4 + gb),
        mb.pairs("sg", mb.row_offset(gr) + gb * 0),
    )
    return mb.pairs(W, mb.row_offset(r) + column // 2), gates


@gluon.jit
def block_values(task, got_h, got_g, HIDDEN: gl.constexpr):
    """:func:`block_inputs`'s result from the polled payloads of
    :func:`block_pairs`'s two tensors (``HIDDEN``: the plan's hidden size)."""
    NW: gl.constexpr = gl.num_warps()
    sl: gl.constexpr = _stream_layout(NW)
    b = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, sl)))[None, :, None]
    c = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, sl)))[None, None, :]
    column = b * HIDDEN + task * 16 + c
    gate_l: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1], [1, 4, 16], [1, 1, NW], [2, 1, 0]
    )
    gh = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gate_l)))[None, None, :]
    residual = mx.bf16_half(got_h, column)
    halves = gl.where(gh < 2, got_g.to(gl.float32, bitcast=True), 0.0)
    logit = gl.sum(halves, axis=2).to(gl.bfloat16).to(gl.float32)
    mix = gl.convert_layout(2.0 * mx.sigmoid(logit), gl.SliceLayout(2, sl))
    gate = gl.max(gl.where(gh == 2, got_g.to(gl.float32, bitcast=True), -1e30), axis=2)
    shared_gate = gl.convert_layout(
        mx.sigmoid(gl.max(gate, axis=1)), gl.SliceLayout(1, gl.SliceLayout(1, sl))
    )
    return residual, mix, shared_gate


@gluon.jit
def _down_inputs(mb, task, M: gl.constexpr, W: gl.constexpr, words):
    """Poll M5 task ``task``'s inputs for every row: :func:`block_inputs`,
    then each rank's intermediate (into LDS).

    The polls take two round trips, which bounds a thread's polled pairs
    (and their registers).

    Returns:
        ``(x_words, xs_smem, block, s_smem)``: LDS ``[8 S, 16]`` int32
        (MXFP4 words) and ``[8 S, 4]`` uint8 (k-iteration ``i``'s
        intermediate of chain ``c`` at LDS row ``i S + c``,
        ``S = _chain_slots(rows)``), :func:`block_inputs`, and the chains'
        scale runs.
    """
    D: gl.constexpr = schedule.dims(mb.plan)
    INTER: gl.constexpr = D.inter
    RANKS: gl.constexpr = D.ranks
    RB: gl.constexpr = D.rank_blocks
    KI: gl.constexpr = D.inter_kits
    R: gl.constexpr = schedule.rows(mb.plan)
    S: gl.constexpr = _chain_slots(R, RANKS)
    NW: gl.constexpr = gl.num_warps()
    # The residual and the gates are published before M4 ends: poll them
    # first.
    block = block_inputs(mb, task, M, W)
    # The words of k-iteration i ([S, 16]) and every k-iteration's exponents
    # ([8, S, 4], k-iterations KI to 7 padding). Padding polls the row's
    # pair 0, so it costs one cache line per instruction.
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [NW, 1], [1, 0])
    ok, row, rank = _chain_rows(gl.arange(0, S, gl.SliceLayout(1, wl)), R, RANKS)
    word = mb.row_offset(row)[:, None] + gl.where(
        ok[:, None],
        (rank * (INTER // 8))[:, None]
        + gl.arange(0, 16, gl.SliceLayout(0, wl))[None, :],
        0,
    )
    el: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 16, 4], [NW, 1, 1], [2, 1, 0])
    ei = gl.arange(0, 8, gl.SliceLayout(1, gl.SliceLayout(2, el)))[:, None, None]
    ec = gl.arange(0, S, gl.SliceLayout(0, gl.SliceLayout(2, el)))[None, :, None]
    ee = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, el)))[None, None, :]
    e_ok, e_row, e_rank = _chain_rows(ec, R, RANKS)
    e_ok = e_ok & (ei < KI)
    exponent = mb.row_offset(e_row) + gl.where(e_ok, e_rank * RB + ei * 4 + ee, 0)
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    x_words = gl.allocate_shared_memory(gl.int32, [8 * S, 16], flat)
    xs_smem = gl.allocate_shared_memory(gl.uint8, [8 * S, 4], flat)
    # Throttle: wave 0 waits for M4's exponents (each M4 task writes its
    # block's exponent after its words) before every wave polls the
    # intermediates.
    mb.row(R - 1).pre_poll_spread("dne", D.up_blocks)
    # The first poll reads k-iterations 0 and 1 with the exponents, each
    # later one up to 3 k-iterations.
    FIRST: gl.constexpr = min(2, KI)
    offsets = (mb.pairs("dn4", word),)
    for i in gl.static_range(1, FIRST):
        offsets += (mb.pairs("dn4", word + gl.where(ok[:, None], 16 * i, 0)),)
    got = mb.poll_pairs(offsets + (mb.pairs("dne", exponent),))
    for i in gl.static_range(FIRST):
        x_words.slice(i * S, S, 0).store(gl.where(ok[:, None], got[i], 0))
    got_e = got[FIRST]
    xs_smem.store(gl.reshape(gl.where(e_ok, got_e, 127).to(gl.uint8), [8 * S, 4]))
    for i0 in gl.static_range(FIRST, KI, 3):
        offsets = ()
        for i in gl.static_range(i0, min(i0 + 3, KI)):
            offsets += (mb.pairs("dn4", word + gl.where(ok[:, None], 16 * i, 0)),)
        got = mb.poll_pairs(offsets)
        for i in gl.static_range(i0, min(i0 + 3, KI)):
            x_words.slice(i * S, S, 0).store(gl.where(ok[:, None], got[i - i0], 0))
    # Each chain's scale run (from :func:`_down_scale_words`), a row each.
    s_smem = gl.allocate_shared_memory(
        gl.int32, [triton.next_power_of_2(len(words)) * 16, 256], flat
    )
    for g in gl.static_range(len(words)):
        s_smem.slice(g * 16, 16, 0).store(words[g])
    gl.barrier()
    return x_words, xs_smem, block, s_smem


@gluon.jit
def _down_chains(
    x_view, xs_smem, s_smem, loaded, task, R: gl.constexpr, PLAN: gl.constexpr
):
    """Every group's rank-batched MFMA chain (A rows from
    :func:`_down_inputs`' LDS, broadcast to every MFMA row; ``loaded`` from
    :func:`_down_tiles`)."""
    INTER: gl.constexpr = schedule.dims(PLAN).inter
    mma: gl.constexpr = _batch_layouts(gl.num_warps())[0]
    al: gl.constexpr = _batch_layouts(gl.num_warps())[1]
    sl: gl.constexpr = _batch_scale_layout(gl.num_warps())
    S: gl.constexpr = _chain_slots(R, schedule.dims(PLAN).ranks)
    a_full = gl.zeros([16, 16, 64], gl.uint8, al)
    as_full = gl.zeros([16, 16, 4], gl.uint8, sl)
    accs = ()
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    s_bytes = s_smem.reinterpret(gl.uint8, [s_smem.shape[0], 1024], flat)
    rs = gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, sl)))[:, None, None]
    ns = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, sl)))[None, :, None]
    gs = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, sl)))[None, None, :]
    byte = gs * 64 + ns * 4 + task % 2 + 0 * rs
    for g in gl.static_range(len(loaded)):
        tiles = loaded[g]
        run = s_bytes.slice(g * 16, 16, 0)
        acc = gl.zeros([16, 16, 16], gl.float32, mma)
        for i in gl.static_range(INTER // 128):
            x = x_view.slice(i * S + g * 16, 16, 0).load(gl.SliceLayout(1, al))
            a, _ = gl.broadcast(gl.expand_dims(x, 1), a_full)
            xs = xs_smem.slice(i * S + g * 16, 16, 0).load(gl.SliceLayout(1, sl))
            a_s, _ = gl.broadcast(gl.expand_dims(xs, 1), as_full)
            acc = gl.amd.cdna4.mfma_scaled(
                a,
                a_s,
                "e2m1",
                tiles[i],
                _step_scales(run, byte + (i // 2) * 256 + (i % 2) * 2, sl),
                "e2m1",
                acc,
            )
        accs += (acc,)
    return accs


@gluon.jit
def _step_scales(run, byte, layout: gl.constexpr):
    """The scale bytes at ``byte [16 chains, 16 rows, 4 K groups]`` of the
    chains' LDS runs ``run [16, 1024]``, in ``layout``."""
    flat = gl.reshape(byte, [16, 64])
    return gl.convert_layout(gl.reshape(run.gather(flat, 1), [16, 16, 4]), layout)


@gluon.jit
def down_epilogue(
    mb, task, accs, routes, block, out, OUT: gl.constexpr, ROUND_ROUTED: gl.constexpr
):
    """Every row of M5 task ``task`` from the chains' accumulators ``accs``
    (``[16 chains, 16, 16]`` FP32 each, MFMA row 0 used; chain ``c`` is rank
    ``c % RANKS`` of row ``c // RANKS``). ``block`` is :func:`block_inputs`. The
    shared expert's output is rounded to BF16; with ``ROUND_ROUTED``, so is
    each routed expert's. The epilogue:

    1. Combines each row's ranks with its weights (:func:`routing`) in rank
       order. The order does not depend on the row count, so a row's result
       is the same at any row count.
    2. Adds the result to the residual.
    3. Stores the layer's output streams ``out`` (BF16 ``[rows, 4 * HIDDEN]``).

    ``OUT`` names a region that also receives the output streams as BF16
    pairs (for stages after the layer in the same launch), or is ``""``.
    """
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    TOP_K: gl.constexpr = D.top_k
    RANKS: gl.constexpr = D.ranks
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    residual, mix, shared_gate = block
    # Each chain's result (every MFMA row agrees) through LDS.
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    G: gl.constexpr = triton.next_power_of_2(len(accs)) * 16
    chains = gl.allocate_shared_memory(gl.float32, [G, 16, 16], flat)
    cl: gl.constexpr = accs[0].type.layout
    batch = gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, cl)))[:, None, None]
    for g in gl.static_range(len(accs)):
        rounded = accs[g].to(gl.bfloat16).to(gl.float32)
        if ROUND_ROUTED:
            chains.slice(g * 16, 16, 0).store(rounded)
        else:
            shared = (g * 16 + batch) % RANKS == TOP_K
            chains.slice(g * 16, 16, 0).store(gl.where(shared, rounded, accs[g]))
    gl.barrier()
    sl: gl.constexpr = _stream_layout(NW)
    ol: gl.constexpr = gl.SliceLayout(1, sl)
    # MFMA row 0 of every row's 16 chains from its first, [rows x 16, 1, 16]
    # with a column's 16 chains in one thread.
    wl: gl.constexpr = gl.BlockedLayout(
        [16, 1, 1], [RP, 1, 64 // RP], [1, 1, NW], [2, 1, 0]
    )
    x = gl.arange(0, RP * 16, gl.SliceLayout(1, gl.SliceLayout(2, wl)))[:, None, None]
    n = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, wl)))[None, None, :]
    chain = gl.minimum((x // 16) * RANKS + x % 16, G - 1)
    window = gl.reshape(chains.gather(chain + 0 * n, 0), [RP, 16, 16])
    k = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, window.type.layout)))
    k = k[None, :, None]
    w = gl.convert_layout(routes[1], gl.SliceLayout(2, window.type.layout))
    routed = gl.sum(gl.where(k < TOP_K, window * w[:, :, None], 0.0), axis=1)
    shared = gl.sum(gl.where(k == TOP_K, window, 0.0), axis=1)
    routed = gl.convert_layout(routed, ol)
    shared = gl.convert_layout(shared, ol)
    routed = routed.to(gl.bfloat16).to(gl.float32)
    block = (routed + shared_gate[:, None] * shared).to(gl.bfloat16).to(gl.float32)
    streams = (residual + block[:, None, :] * mix[:, :, None]).to(gl.bfloat16)
    r = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, sl)))[:, None, None]
    bb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, sl)))[None, :, None]
    c = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, sl)))[None, None, :]
    gl.store(out + r * (4 * HIDDEN) + bb * HIDDEN + task * 16 + c, streams, mask=r < R)
    if OUT != "":
        streams = streams.to(gl.float32)
        for i in gl.static_range(4):
            stream = gl.sum(gl.where(bb == i, streams, 0.0), axis=1)
            mx.put_bf16_rows(mb, OUT, (i * HIDDEN + task * 16) // 2, stream)


@gluon.jit
def routing(mb):
    """Every row's top ``TOP_K`` of the router logits (ties: the lower
    expert) and their renormalized softmax weights.

    The key ``(monotone(bf16) << 9) | (511 - expert)`` orders by logit then
    by lower expert. Wave ``w < rows`` takes row ``w``: it polls the row's
    ``EXPERTS`` logits and picks the ``TOP_K`` largest keys in rank order
    (:func:`_top_keys`). The other waves skip both. The picks meet in LDS,
    and every wave then computes every row's softmax weights.

    Returns:
        ``(experts, weights)``: ``[rows, 16]`` by rank. Ranks past the top
        ``TOP_K`` hold expert 0 and weight 0. :func:`_route_row` reads one
        row.
    """
    D: gl.constexpr = schedule.dims(mb.plan)
    EXPERTS: gl.constexpr = D.experts
    TOP_K: gl.constexpr = D.top_k
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    NW: gl.constexpr = gl.num_warps()
    gl.static_assert(R <= NW, "one wave per row")
    # [waves, EXPERTS / 2 logit words]: each word holds experts 2 j and
    # 2 j + 1, a wave's 64 lanes over the words.
    wl: gl.constexpr = gl.BlockedLayout([1, EXPERTS // 128], [1, 64], [NW, 1], [1, 0])
    w = gl.arange(0, NW, gl.SliceLayout(1, wl))[:, None]
    j = gl.arange(0, EXPERTS // 2, gl.SliceLayout(0, wl))[None, :]
    lanes = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    active = (lanes // 64 < R).to(gl.int32)
    word = mb.poll_waves("lg", mb.row_offset(gl.minimum(w, R - 1)) + j, active)
    picks = _top_keys(
        (_key(word & 0xFFFF, 2 * j), _key((word >> 16) & 0xFFFF, 2 * j + 1)),
        active,
        TOP_K,
    )
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    shared = gl.allocate_shared_memory(gl.int32, [NW, 64], flat)
    shared.store(gl.reshape(picks, [NW, 64]))
    gl.barrier()
    # Every wave needs every row.
    rl: gl.constexpr = gl.BlockedLayout([RP, 1], [1, 64], [NW, 1], [1, 0])
    best = shared.slice(0, RP, 0).slice(0, 16, 1).load(rl)
    rank = gl.arange(0, 16, gl.SliceLayout(0, rl))[None, :]
    m = best >> 9
    logits = (gl.where(m >= 0x8000, m & 0x7FFF, m ^ 0xFFFF) << 16).to(
        gl.float32, bitcast=True
    )
    first = gl.max(gl.where(rank == 0, logits, float("-inf")), axis=1)
    weights = gl.where(rank < TOP_K, gl.exp(logits - first[:, None]), 0.0)
    normed = weights / gl.sum(weights, axis=1)[:, None]
    MASK: gl.constexpr = (1 << EXPERT_BITS) - 1
    experts = gl.where(rank < TOP_K, MASK - (best & MASK), 0)
    return experts, normed


@gluon.jit
def _key(bits, expert):
    """The ordering key of BF16 logit ``bits`` of ``expert``."""
    # BF16 bits to an order-preserving unsigned key.
    monotone = gl.where(bits >= 0x8000, bits ^ 0xFFFF, bits | 0x8000)
    MASK: gl.constexpr = (1 << EXPERT_BITS) - 1
    return (monotone << EXPERT_BITS) | (MASK - expert)


@gluon.jit
def _top_keys(keys, active, TOP_K: gl.constexpr):
    """Per wave: the ``TOP_K`` largest of the wave's ``keys`` (a tuple of
    tensors, distinct non-negative values), descending, in lanes
    ``0 .. TOP_K - 1`` of the returned :func:`mailbox.lane_layout` tensor;
    the other lanes hold 0. Waves whose ``active`` (lane layout) is zero
    skip the work and return zeros."""
    out = gl.inline_asm(
        _top_asm(TOP_K),
        _top_constraints(len(keys)),
        keys + (active,),
        _top_types(keys.type, gl.num_warps()),
    )
    return out[0]


@gluon.constexpr_function
def _top_constraints(groups):
    """Outputs: the picks, scratch (a VGPR, an SGPR, an SGPR pair) and the
    working copies of ``groups`` key tensors. Inputs: the key tensors (each
    repeated per element), the active flag (which also names the clobbers)."""
    return (
        ("=&v", "=&v", "=&s", "=&s")
        + ("=&v",) * groups
        + ("v",) * groups
        + ("v,~{vcc},~{scc}",)
    )


@gluon.constexpr_function
def _top_types(keys, num_warps):
    lane = gl.distributed_type(
        gl.int32, [64 * num_warps], mailbox.lane_layout(num_warps)
    )
    return [lane, lane, gl.int32, gl.int64] + list(keys.types)


@gluon.constexpr_function
def _top_asm(top_k):
    """The asm generator of :func:`_top_keys` for ``top_k`` rounds."""
    return _TopAsm(top_k).generate


class _TopAsm:
    """``gl.inline_asm`` passes an asm generator only its operands' names:
    this object carries the rounds, and its bound :meth:`generate` is the
    generator."""

    def __init__(self, top_k: int) -> None:
        self.top_k = top_k

    @gluon.constexpr_function
    def generate(self, outputs, inputs):
        return _top_asm_text(self.top_k, outputs, inputs)


@gluon.constexpr_function
def _top_asm_text(top_k, outputs, inputs):
    """``top_k`` rounds of a wave maximum. A round takes each lane's largest
    key, scans the lanes with DPP into lane 63, writes the maximum into
    lane ``round`` of the picks and clears the key that held it. As keys are
    distinct, exactly one key clears."""
    (pick,), (top,), (best,), (hit,) = outputs[:4]
    # The rounds clear keys in working copies: inputs are read-only.
    keys = [k for group in outputs[4:] for k in group]
    given = [k for group in inputs[:-1] for k in group]
    (active,) = inputs[-1]
    # Branch on SCC, not VCCZ (see mailbox._poll_asm).
    lines = [f"v_mov_b32 {k}, {g}" for k, g in zip(keys, given)]
    lines += [
        f"v_mov_b32 {pick}, 0",
        f"v_cmp_ne_u32 vcc, 0, {active}",
        "s_cmp_eq_u64 vcc, 0",
        "s_cbranch_scc1 2f",
    ]
    for r in range(top_k):
        rest = keys[1:]
        lines.append(f"v_mov_b32 {top}, {keys[0]}")
        while len(rest) >= 2:
            lines.append(f"v_max3_u32 {top}, {top}, {rest[0]}, {rest[1]}")
            rest = rest[2:]
        if rest:
            lines.append(f"v_max_u32 {top}, {top}, {rest[0]}")
        # DPP reads a VGPR that the previous VALU wrote: 2 wait states.
        for shift in (8, 4, 2, 1):
            lines += [
                "s_nop 1",
                f"v_max_u32_dpp {top}, {top}, {top} row_shr:{shift} "
                "row_mask:0xf bank_mask:0xf bound_ctrl:1",
            ]
        lines += [
            "s_nop 1",
            f"v_max_u32_dpp {top}, {top}, {top} row_bcast:15 row_mask:0xa bank_mask:0xf",
            "s_nop 1",
            f"v_max_u32_dpp {top}, {top}, {top} row_bcast:31 row_mask:0xc bank_mask:0xf",
            # v_readlane after a VALU write of its VGPR: 1 wait state; an SGPR
            # that v_readlane wrote, read as a VALU lane select: 4.
            "s_nop 1",
            f"v_readlane_b32 {best}, {top}, 63",
            "s_nop 3",
            f"v_writelane_b32 {pick}, {best}, {r}",
        ]
        if r + 1 < top_k:
            for k in keys:
                lines += [
                    f"v_cmp_ne_u32 {hit}, {best}, {k}",
                    f"v_cndmask_b32 {k}, 0, {k}, {hit}",
                ]
    lines.append("2:")
    return "\n".join(lines)


@gluon.jit
def _route_row(routes, r: gl.constexpr):
    """Row ``r`` of :func:`routing` as ``[16]`` per-rank vectors
    (:func:`_rank_layout`)."""
    experts, weights = routes
    rows = gl.arange(0, experts.shape[0], gl.SliceLayout(1, experts.type.layout))[
        :, None
    ]
    ranks: gl.constexpr = _rank_layout(gl.num_warps())
    return (
        gl.convert_layout(gl.sum(gl.where(rows == r, experts, 0), axis=0), ranks),
        gl.convert_layout(gl.sum(gl.where(rows == r, weights, 0.0), axis=0), ranks),
    )


@gluon.jit
def up_stage(mb, task, weights, X: gl.constexpr):
    """M4 task ``task``: rank ``task // 20``, intermediate columns
    ``32 (task % 20) ..`` of every row, published as MXFP4 blocks
    of ``dn4`` / ``dne``.

    Args:
        weights: The block's :class:`Weights`.
        X: Region prefix of the MLP mixer (its MXFP4 rows ``x4`` / ``xe``).
    """
    mb, task, _ = _part(mb, task, _routed_tasks(mb.plan))
    mb.stamp("m4", trace.START)
    x = _up_inputs(mb, X)
    routes = routing(mb)
    _up_finish(mb, task, routes, x, weights, 0, False)


@gluon.constexpr_function
def _routed_tasks(plan):
    return plan.plan.dims.top_k * plan.plan.dims.rank_blocks


@gluon.constexpr_function
def _column_tasks(plan):
    return plan.plan.dims.column_tasks


@gluon.constexpr_function
def _part_rows(plan):
    """Rows of a part of a launch's plan (:func:`expert_parts`): every row
    unless the plan has the shared expert's stage."""
    if plan.plan.has_stage("m4s"):
        # A copy of expert_parts (a compile-time function reads no plain
        # Python function): M5 has column_tasks tasks per part.
        parts = plan.plan.stage("m5").tasks // plan.plan.dims.column_tasks
        return plan.plan.rows // parts
    return plan.plan.rows


@gluon.constexpr_function
def _part_plan(plan):
    if plan.plan.has_stage("m4s"):
        return plan.plan.with_rows(_part_rows(plan)).key
    return plan


@gluon.constexpr_function
def fused(plan):
    """Whether a CTA's M4 and M5 tasks serve the same rows, so that it runs
    them as :func:`up_down_stage`: always without parts, else when task
    ``t`` of both is the same CTA and the same part."""
    if not plan.plan.has_stage("m4s"):
        return True
    up, down = plan.plan.stage("m4"), plan.plan.stage("m5")
    return up.base == down.base and _routed_tasks(plan) == _column_tasks(plan)


@gluon.jit
def _part(mb, task, TASKS: gl.constexpr):
    """``(mailbox, task, first row)`` of task ``task`` of a stage that runs
    ``TASKS`` tasks per part (:func:`expert_parts`) of the launch of ``mb``:
    the mailbox of the part's rows (a plan of those rows at the part's first
    row), the task within the part, and that first row."""
    if not schedule.has_stage(mb.plan, "m4s"):
        return mb, task, 0
    ROWS: gl.constexpr = _part_rows(mb.plan)
    first = (task // TASKS) * ROWS
    part = mailbox.Mailbox(
        mb.row(first).scratch, mb.tag, _part_plan(mb.plan), mb.trace, mb.peers, mb.stuck
    )
    return part, task % TASKS, first


@gluon.jit
def shared_up_stage(mb, block, weights, X: gl.constexpr):
    """M4S task ``block``: intermediate columns ``32 block ..`` of the shared
    expert for every row of the launch, published as MXFP4 blocks of
    ``dn4`` / ``dne`` (arguments as :func:`up_stage`). The stage exists when
    the routed tasks run in parts (:func:`expert_parts`). It needs no
    routing, so it starts when the MLP mixer's rows arrive."""
    D: gl.constexpr = schedule.dims(mb.plan)
    mb.stamp("m4s", trace.START)
    # The weights load before the rows' poll, which waits for them: they
    # are in registers when the rows arrive, and the task ends before the
    # routing does.
    tiles, scales = mx.load_weight_tiles(
        weights.shared_gu,
        weights.shared_gu_s,
        nb0=block * 4,
        K=D.hidden,
        kit0=0,
        KITS=D.hidden_kits,
        SPLIT=2,
        NW=4,
        GROUP=4,
        GROUP_STRIDE=0,
        SCALES="n32h",
    )
    x_smem, xs_smem = _up_inputs(mb, X)
    mb.stamp("m4s", trace.READY)
    RP: gl.constexpr = xs_smem.shape[0]
    own = mx.gemv_chain(x_smem, xs_smem, tiles, scales)
    _up_publish(mb, D.top_k * D.rank_blocks + block, mx.gemv_result(own, RP))
    mb.stamp("m4s", trace.COMPUTED)
    mb.stamp("m4s", trace.END)


@gluon.jit
def down_stage(
    mb, task, weights, out, M: gl.constexpr, W: gl.constexpr, OUT: gl.constexpr
):
    """M5 task ``task``: hidden columns ``16 task .. 16 task + 15`` of every
    row's block output, combined into the layer's output streams.

    Args:
        weights: The block's :class:`Weights`.
        out: The layer's output streams, BF16 ``[rows, 4 * HIDDEN]`` (global).
        M: Region prefix of the MLP mixer (its ``inj`` logits).
        W: Region of the residual streams (the output projection's ``w``).
        OUT: A region that also receives the output streams as BF16 pairs
            (for stages after the layer in the same launch), or ``""``.
    """
    HIDDEN: gl.constexpr = schedule.dims(mb.plan).hidden
    mb, task, first = _part(mb, task, _column_tasks(mb.plan))
    mb.stamp("m5", trace.START)
    routes = routing(mb)
    head = _down_issue(task, routes, weights, mb.plan)
    _down_finish(mb, task, routes, head, weights, out + first * (4 * HIDDEN), M, W, OUT)


@gluon.jit
def up_down_stage(
    mb,
    up_task,
    down_task,
    weights,
    out,
    X: gl.constexpr,
    M: gl.constexpr,
    W: gl.constexpr,
    OUT: gl.constexpr,
):
    """M4 task ``up_task`` then M5 task ``down_task`` on one CTA (arguments
    as :func:`up_stage` and :func:`down_stage`).

    Both tasks' expert weights depend only on the routing. Thus the CTA issues
    the weight loads of the first M5 rows before M4's last row computes. These
    loads stream while M4 finishes, not after.
    """
    HIDDEN: gl.constexpr = schedule.dims(mb.plan).hidden
    gl.static_assert(fused(mb.plan), "the tasks serve the same rows")
    DOWN_TASKS: gl.constexpr = _column_tasks(mb.plan)
    mb, up_task, first = _part(mb, up_task, _routed_tasks(mb.plan))
    down_task = down_task % DOWN_TASKS
    mb.stamp("m4", trace.START)
    x = _up_inputs(mb, X)
    routes = routing(mb)
    head = _up_finish(mb, up_task, routes, x, weights, down_task, True)
    mb.stamp("m5", trace.START)
    _down_finish(
        mb, down_task, routes, head, weights, out + first * (4 * HIDDEN), M, W, OUT
    )


@gluon.jit
def _up_inputs(mb, X: gl.constexpr):
    """Poll M4's input, the mixed rows (MLP mixer prefix ``X``), into LDS.

    M4 polls them before the routing and its weight loads. M2 published
    them before M3 ran, so the poll returns at once. Each row's GEMV then
    waits only for its own weights (a poll waits for every earlier load).
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    KITS: gl.constexpr = schedule.dims(mb.plan).hidden_kits
    x_smem, xs_smem, _ = mx.load_mxfp4_rows(mb, X + "x4", X + "xe", KITS, R, True)
    return x_smem, xs_smem


@gluon.jit
def _up_finish(
    mb,
    task,
    routes,
    x,
    weights,
    down_task,
    DOWN: gl.constexpr,
):
    """M4 task ``task`` for every row (``routes`` from :func:`routing`, ``x``
    from :func:`_up_inputs`). With ``DOWN``, it also issues the loads of the
    first chain group of M5 task ``down_task`` before the last GEMV (see
    :func:`_down_issue`) and returns them. Else it returns ``()``.
    """
    D: gl.constexpr = schedule.dims(mb.plan)
    TOP_K: gl.constexpr = D.top_k
    RB: gl.constexpr = D.rank_blocks
    R: gl.constexpr = schedule.rows(mb.plan)
    C: gl.constexpr = _shared_blocks(mb.plan)
    U: gl.constexpr = max(R, C)
    x_smem, xs_smem = x
    mb.stamp("m4", trace.READY)
    # Two units' weights are in flight. Units 0 and 1 load at once. Unit
    # u + 2 loads as soon as unit u computes (its registers are free then).
    # Each unit's GEMV runs every row (an MFMA has 16 rows anyway). A routed
    # task keeps row u of unit u and publishes once. A shared expert task
    # publishes every unit's block for every row.
    shared = task >= TOP_K * RB
    gl.static_assert(
        C * triton.next_power_of_2(R) <= 16, "a block per 16 // RP MFMA rows"
    )
    loaded = ()
    for u in gl.static_range(_up_ahead(U)):
        loaded += (_up_tiles(task, u, routes, weights, R, C, mb.plan),)
    head = ()
    if (U == 1) & DOWN:
        head = _down_issue(down_task, routes, weights, mb.plan)
    RP: gl.constexpr = xs_smem.shape[0]
    acc = mx.gemv_zero(2, 4)
    m = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, acc.type.layout)))
    units = ()
    for u in gl.static_range(U):
        tiles, scales = loaded[u]
        own = mx.gemv_chain(x_smem, xs_smem, tiles, scales)
        # Keep each unit's loads after the chain that frees their registers.
        gl.amd.hint.sched_barrier()
        if u + 2 < U:
            loaded += (_up_tiles(task, u + 2, routes, weights, R, C, mb.plan),)
        elif (u + 2 == U) & DOWN:
            # M5's first chains stream while M4's last unit computes.
            head = _down_issue(down_task, routes, weights, mb.plan)
        # MFMA row m keeps row m % RP of unit u: a routed task's row u, or
        # every row of a shared task's block m // RP. A shared task publishes
        # its blocks after its last load.
        units += (own,)
        acc = gl.where((m % RP == u)[None, :, None], own, acc)
    if C > 1:
        if shared:
            for k in gl.static_range(C):
                _up_publish(
                    mb,
                    TOP_K * RB + (task - TOP_K * RB) * C + k,
                    mx.gemv_result(units[k], RP),
                )
        else:
            _up_publish(mb, task, mx.gemv_result(acc, RP))
    else:
        _up_publish(mb, task, mx.gemv_result(acc, RP))
    mb.stamp("m4", trace.COMPUTED)
    mb.stamp("m4", trace.END)
    return head


@gluon.constexpr_function
def _last_row(unit, rows):
    return min(unit, rows - 1)


@gluon.constexpr_function
def _shared_blocks(plan):
    """:func:`shared_blocks` of a launch's plan (a copy: a compile-time
    function reads no plain Python function)."""
    rows = plan.plan.rows
    if rows <= 2:
        return rows
    return min(4, 16 // triton.next_power_of_2(rows))


@gluon.constexpr_function
def _up_ahead(rows):
    return min(rows, 2)


@gluon.constexpr_function
def _before_poll(groups):
    """M5 chain groups whose loads issue before the input poll."""
    return max(1, groups - 1)


# M5 runs the rows in passes of at most this many rows: a pass's chains,
# LDS and registers are those of a launch of that many rows, and the passes
# run one after another (a row's chains and epilogue do not depend on the
# other rows of its pass).
DOWN_PASS_ROWS = gl.constexpr(4)


@gluon.constexpr_function
def down_passes(plan):
    """M5's passes of :data:`DOWN_PASS_ROWS` rows of a launch's plan."""
    return -(-plan.plan.rows // DOWN_PASS_ROWS.value)


@gluon.constexpr_function
def pass_plan(plan, p):
    """The plan of M5's pass ``p``: ``plan`` itself for one pass, else the
    plan of the pass's rows. A mailbox of it at the pass's first row
    (:func:`pass_mailbox`) addresses those rows' regions."""
    first = p * DOWN_PASS_ROWS.value
    if plan.plan.rows <= DOWN_PASS_ROWS.value:
        return plan
    rows = min(DOWN_PASS_ROWS.value, plan.plan.rows - first)
    return plan.plan.with_rows(rows).key


@gluon.jit
def pass_mailbox(mb, p: gl.constexpr):
    """The mailbox of M5's pass ``p`` (:func:`pass_plan`)."""
    return mailbox.Mailbox(
        mb.row(p * DOWN_PASS_ROWS).scratch,
        mb.tag,
        pass_plan(mb.plan, p),
        mb.trace,
        mb.peers,
        mb.stuck,
    )


@gluon.jit
def pass_routes(routes, p: gl.constexpr, PLAN: gl.constexpr):
    """The rows of M5's pass ``p`` of :func:`routing`'s ``routes``, in its
    layout for the pass's rows (through LDS). ``PLAN`` is the launch's."""
    experts, weights = routes
    if down_passes(PLAN) > 1:
        RP: gl.constexpr = experts.shape[0]
        NP: gl.constexpr = triton.next_power_of_2(schedule.rows(pass_plan(PLAN, p)))
        flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        e_smem = gl.allocate_shared_memory(gl.int32, [RP, 16], flat, experts)
        w_smem = gl.allocate_shared_memory(gl.float32, [RP, 16], flat, weights)
        gl.barrier()
        rl: gl.constexpr = gl.BlockedLayout(
            [NP, 1], [1, 64], [gl.num_warps(), 1], [1, 0]
        )
        experts = e_smem.slice(p * DOWN_PASS_ROWS, NP, 0).load(rl)
        weights = w_smem.slice(p * DOWN_PASS_ROWS, NP, 0).load(rl)
    return experts, weights


@gluon.jit
def _down_issue(task, routes, weights, PLAN: gl.constexpr):
    """Issue M5 task ``task``'s weight and scale loads of the first chain
    group of its first pass (``PLAN``: the launch's plan)."""
    R: gl.constexpr = schedule.rows(pass_plan(PLAN, 0))
    first = pass_routes(routes, 0, PLAN)
    return (
        (
            _down_tiles(task, 0, first[0], weights, R, PLAN),
            _down_scale_words(task, 0, first[0], weights, R, PLAN),
        ),
    )


@gluon.jit
def _down_finish(
    mb,
    task,
    routes,
    head,
    weights,
    out,
    M: gl.constexpr,
    W: gl.constexpr,
    OUT: gl.constexpr,
):
    """M5 task ``task`` for every row, with the first chain groups' loads
    of the first pass (``head``) already issued. Each pass
    (:func:`pass_plan`) serves its rows as :func:`_down_pass`.
    """
    HIDDEN: gl.constexpr = schedule.dims(mb.plan).hidden
    for p in gl.static_range(down_passes(mb.plan)):
        first = ()
        if p == 0:
            first = head
        _down_pass(
            pass_mailbox(mb, p),
            task,
            pass_routes(routes, p, mb.plan),
            first,
            weights,
            out + p * DOWN_PASS_ROWS * (4 * HIDDEN),
            M,
            W,
            OUT,
        )


@gluon.jit
def _down_pass(
    mb,
    task,
    routes,
    head,
    weights,
    out,
    M: gl.constexpr,
    W: gl.constexpr,
    OUT: gl.constexpr,
):
    """M5 task ``task`` for every row of ``mb`` (a pass's mailbox), with
    the first chain groups' loads (``head``) already issued. The task issues
    every other group's loads, then polls every row's inputs. A poll waits
    for the loads, which land while the slowest M4 task finishes. Then the
    groups' chains run, and one epilogue serves every row.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    RANKS: gl.constexpr = schedule.dims(mb.plan).ranks
    G: gl.constexpr = _chain_groups(R, RANKS)
    loaded = ()
    words = ()
    for g in gl.static_range(len(head)):
        loaded += (head[g][0],)
        words += (head[g][1],)
    for g in gl.static_range(len(head), _before_poll(G)):
        loaded += (_down_tiles(task, g, routes[0], weights, R, mb.plan),)
    # Every group's scales load before the poll (they are small), and the
    # poll's barrier covers their LDS store.
    for g in gl.static_range(len(head), G):
        words += (_down_scale_words(task, g, routes[0], weights, R, mb.plan),)
    inputs = _down_inputs(mb, task, M, W, words)
    # The last group's weights issue after the poll, whose registers they
    # reuse. They stream while the first groups' chains run.
    for g in gl.static_range(_before_poll(G), G):
        loaded += (_down_tiles(task, g, routes[0], weights, R, mb.plan),)
    mb.stamp("m5", trace.READY)
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    x_view = inputs[0].reinterpret(gl.uint8, [8 * _chain_slots(R, RANKS), 64], flat)
    accs = _down_chains(x_view, inputs[1], inputs[3], loaded, task, R, mb.plan)
    mb.stamp("m5", trace.COMPUTED)
    down_epilogue(mb, task, accs, routes, inputs[2], out, OUT, True)
    mb.stamp("m5", trace.END)
