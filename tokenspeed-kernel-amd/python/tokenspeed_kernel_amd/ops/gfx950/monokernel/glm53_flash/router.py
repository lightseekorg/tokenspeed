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

"""The router and the expert selection of a GLM-5.3-Flash FFN launch, bit for
bit TokenSpeed's ``gluon_router_sigmoid_bias_topk_gfx950`` up to 32 rows.

* router, ``(H / K) x 3`` tasks: the MoE input ``x`` (the entry's words) of K
  slice ``s`` (every row) times 128 experts of the BF16 gate (task ``s * 3 +
  e``): one BF16 MFMA chain from zero over the slice, as the regular router's
  programs (512-wide slices up to 24 rows, 256-wide past them: its four- and
  eight-wave launch shapes; past 32 rows the regular path's hipBLASLt GEMM
  sums in another order). The FP32 partials go out as tagged pairs (``lg``).
* topk, a task a row: the regular router's routing (``_route_tile_topk``'s
  arithmetic): the slices summed in slice order and rounded to BF16, BF16
  sigmoid scores, the keys of ``score + bias`` (ties to the lower expert),
  the top 8 by the one-wave tournament, the scores renormalized and scaled by
  2.5 in BF16. The experts and the weights go out as tagged pairs (``rt``: 8
  experts, then 8 weights).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.router_sigmoid_topk import (
    _max_unique_key_rows,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import dims, seam
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

EXPERTS = gl.constexpr(dims.EXPERTS)
TOP_K = gl.constexpr(dims.TOP_K)
SCALE = gl.constexpr(dims.ROUTED_SCALE)
E_TILE = 128  # experts of a router task: 16 a wave
CHUNK = gl.constexpr(128)  # K of one LDS staging step of a router task
# The regular router runs 512-wide K slices while its four-wave programs all
# fit the CUs (up to 24 rows at 288 experts and 256 CUs), then 256-wide.
WIDE_ROWS = 24


def slice_k(rows: int) -> int:
    """K of a router task's partial."""
    return 512 if rows <= WIDE_ROWS else 256


@gluon.constexpr_function
def slice_n(rows):
    """:func:`slice_k` at compile time."""
    return 512 if int(rows) <= WIDE_ROWS else 256


def e_tiles() -> int:
    return -(-dims.EXPERTS // E_TILE)


def router_tasks(hidden: int, rows: int) -> int:
    return (hidden // slice_k(rows)) * e_tiles()


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    # Sized for the narrowest slices: every plan lays the scratch out alike.
    return (
        ("lg", (hidden // 256) * dims.EXPERTS),  # FP32 [slice][expert] a row
        ("rt", 2 * dims.TOP_K),  # experts, then FP32 weights a row
    )


def stages(bases: dict[str, int], rows: int, hidden: int) -> tuple[Stage, ...]:
    router, topk = placement(bases, ("router", "topk"))
    return (
        Stage(
            "router",
            router_tasks(hidden, rows),
            router,
            reads=("xw", "xflag"),
            writes=("lg",),
        ),
        Stage("topk", rows, topk, reads=("lg",), writes=("rt",)),
    )


@aggregate
class RouterOps:
    gate_w: gl.tensor  # BF16 [288, H] the router weight, row major
    bias: gl.tensor  # FP32 [288] e_score_correction_bias


@gluon.jit
def router_stage(mb, task, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of router, for every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RM: gl.constexpr = max(16, triton.next_power_of_2(R))  # MFMA rows
    NW: gl.constexpr = gl.num_warps()
    ET: gl.constexpr = 16 * NW
    NE: gl.constexpr = (EXPERTS + ET - 1) // ET
    BK: gl.constexpr = slice_n(R)
    s = task // NE
    e = task % NE
    k0 = s * BK
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, NW]
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    bk = gl.arange(0, CHUNK, layout=gl.SliceLayout(1, dot_b))[:, None]
    bn = e * ET + gl.arange(0, ET, layout=gl.SliceLayout(0, dot_b))[None, :]
    # The weight chunks issue before the poll.
    w = ()
    for c in gl.static_range(BK // CHUNK):
        w += (
            cdna4.buffer_load(
                ops.gate_w,
                bn * H + (k0 + c * CHUNK + bk),
                mask=(bk >= 0) & (bn < EXPERTS),
                other=0.0,
            ),
        )
    # Wave 0 alone spins on the rows' flags (the router's CTAs wait through
    # the seam and the entries).
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    q = gl.arange(0, 64 * NW, lanes)
    gl.static_assert(R <= 64, "wave 0 polls a row a lane")
    mb.poll_waves("xflag", gl.minimum(q, R - 1), seam.spin_waves(q, 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    xl: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [NW, 1], [1, 0])
    xr = gl.arange(0, RM, gl.SliceLayout(1, xl))
    xk = gl.arange(0, BK // 2, gl.SliceLayout(0, xl))
    xw = mb.load_words("xw", (2 * mb.row_offset(xr) + k0 // 2)[:, None] + xk[None, :])
    # Rows past the launch's are zero.
    xw = gl.where((xr < R)[:, None], xw, 0)
    lo = (xw << 16).to(gl.float32, bitcast=True)
    hi = (xw & -65536).to(gl.float32, bitcast=True)
    x = gl.reshape(gl.join(lo, hi), [RM, BK])
    x_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, BK], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    x_smem.store(x.to(gl.bfloat16))
    gl.barrier()
    acc = gl.zeros([RM, ET], gl.float32, mfma)
    for c in gl.static_range(BK // CHUNK):
        a = x_smem.slice(c * CHUNK, CHUNK, 1).load(dot_a)
        acc = cdna4.mfma(a, w[c], acc)
    cm = gl.arange(0, RM, layout=gl.SliceLayout(1, mfma))[:, None]
    cn = e * ET + gl.arange(0, ET, layout=gl.SliceLayout(0, mfma))[None, :]
    mb.put(
        "lg",
        mb.row_offset(cm) + s * EXPERTS + cn,
        acc,
        mask=(cm < R) & (cn < EXPERTS),
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def topk_stage(mb, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """The topk task of the row ``mb`` views: the regular router's
    ``_route_tile_topk`` on the row (every wave holds the row)."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    NW: gl.constexpr = gl.num_warps()
    SPLIT: gl.constexpr = H // slice_n(R)
    E: gl.constexpr = EXPERTS
    EP: gl.constexpr = 64 * NW
    gl.static_assert(EP >= E, "a lane an expert")
    # A thread holds every slice of its expert: the slices add in order.
    lk: gl.constexpr = gl.BlockedLayout([1, SPLIT], [64, 1], [NW, 1], [1, 0])
    ex = gl.arange(0, EP, gl.SliceLayout(1, lk))
    sl = gl.arange(0, SPLIT, gl.SliceLayout(0, lk))
    bias = gl.load(ops.bias + gl.minimum(ex, E - 1)).to(gl.float32)
    # Wave 0 spins on a spread of the partials first (the topk CTAs wait
    # through the router).
    mb.pre_poll_spread("lg", SPLIT * E)
    got = mb.poll("lg", sl[None, :] * E + gl.minimum(ex, E - 1)[:, None]).to(
        gl.float32, bitcast=True
    )
    mb.stamp(STAGE, trace.READY)
    logits = gl.sum(gl.where(sl[None, :] == 0, got, 0.0), axis=1)
    for k in gl.static_range(1, SPLIT):
        logits += gl.sum(gl.where(sl[None, :] == k, got, 0.0), axis=1)
    logits = logits.to(gl.bfloat16).to(gl.float32)
    scores = gl.fdiv(1.0, 1.0 + gl.exp(-logits)).to(gl.bfloat16)
    choice_bits = (scores.to(gl.float32) + bias).to(gl.uint32, bitcast=True)
    choice_bits ^= gl.where((choice_bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(
        gl.uint32
    )
    low = ((E - 1 - ex).to(gl.uint32) << 16) | scores.to(gl.uint16, bitcast=True).to(
        gl.uint32
    )
    key = (choice_bits.to(gl.uint64) << 32) | low.to(gl.uint64)
    key = gl.where(ex < E, key, 0)
    key_smem = gl.allocate_shared_memory(
        gl.uint64, [EP], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    key_smem.store(key)
    gl.barrier()
    # The regular tournament (one expert a lane in each of G groups), every
    # wave on the row.
    V: gl.constexpr = 1
    G: gl.constexpr = (E + 64 - 1) // 64
    l3: gl.constexpr = gl.BlockedLayout([1, 1, V], [1, 64, 1], [NW, 1, 1], [2, 1, 0])
    lanes_l: gl.constexpr = gl.SliceLayout(2, l3)
    TKP: gl.constexpr = 8
    zeros = gl.zeros([NW, 64, V], gl.uint64, l3)
    keys = ()
    for g in gl.static_range(G):
        kg = key_smem.slice(g * 64, 64).load(gl.SliceLayout(0, gl.SliceLayout(2, l3)))
        keys += (gl.broadcast(kg[None, :, None], zeros)[0],)
    tcol = gl.arange(0, TKP, layout=gl.SliceLayout(0, lanes_l))[None, :]
    selected = gl.zeros([NW, TKP], gl.uint64, lanes_l)
    for r in gl.static_range(TOP_K):
        lane_best = gl.max(keys[0], axis=2)
        for g in gl.static_range(1, G):
            lane_best = gl.maximum(lane_best, gl.max(keys[g], axis=2))
        best = _max_unique_key_rows(lane_best)
        selected = gl.where(tcol == r, best, selected)
        if r + 1 < TOP_K:
            remaining = ()
            for g in gl.static_range(G):
                remaining += (gl.where(keys[g] == best[:, :, None], 0, keys[g]),)
            keys = remaining
    topk_l: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    selected = gl.convert_layout(selected, topk_l)
    wrow = gl.arange(0, NW, layout=gl.SliceLayout(1, topk_l))[:, None]
    tcol = gl.arange(0, TKP, layout=gl.SliceLayout(0, topk_l))[None, :]
    ids = (E - 1 - ((selected >> 16) & 0xFFFF)).to(gl.int32)
    weights = (
        (selected & 0xFFFF).to(gl.uint16).to(gl.bfloat16, bitcast=True).to(gl.float32)
    )
    weights = gl.where(tcol < TOP_K, weights, 0.0)
    # BF16 like the reference on BF16 logits: the sum, the division and the
    # scaling each round to BF16.
    denom = gl.sum(weights, axis=1, keep_dims=True).to(gl.bfloat16)
    weights = gl.div_rn(weights, denom.to(gl.float32)).to(gl.bfloat16)
    weights = (weights.to(gl.float32) * SCALE).to(gl.bfloat16).to(gl.float32)
    live = (wrow == 0) & (tcol < TOP_K)
    mb.put("rt", tcol + wrow * 0, ids, mask=live)
    mb.put("rt", TOP_K + tcol + wrow * 0, weights, mask=live)
    mb.stamp(STAGE, trace.END)
