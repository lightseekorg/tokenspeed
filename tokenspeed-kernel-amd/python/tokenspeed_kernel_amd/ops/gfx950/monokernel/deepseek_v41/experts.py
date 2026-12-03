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

"""The routed MXFP4 experts of a DeepSeek V4.1 layer and the MoE output's
all-reduce, bit for bit TokenSpeed's gfx950 A4W4 slot-parallel direct decode
(``decode_stage1`` / ``decode_stage2``) and the regular all-reduce fold.

Every rank holds its ``inter`` of each expert's intermediate columns (MoE TP,
EP 1). The stages read the regular path's gdot128-shuffled weights and
CDNA4-swizzled scales in place, through the regular kernels' tile loaders.

* up, ``rows x 6 x (2 inter / 64)`` tasks: route ``k`` of row ``r``, 64 of
  the interleaved gate / up columns. One scaled-MFMA chain over the 40 K
  tiles in order (``decode_stage1``'s), then SwiGLU and the MXFP4
  quantization of the 32 intermediate values (its epilogue). Stores the
  E2M1 bytes and the exponent as words under one flag (``hw``).
* down, ``rows x (H / 32)`` tasks: 32 output columns of row ``r``. Each
  route's chain over the intermediate's K tiles, rounded to BF16 and times
  the route weight rounded to BF16, added in route order
  (``decode_stage2``'s slot-parallel finalize), rounded to BF16, plus the
  shared expert's output (``torch.add``'s rounding): this rank's partial of
  the MoE output, to every rank's ``mpart`` with one flag a task.
* red, ``H / 32`` tasks: the ranks' partials of 32 columns folded in rank
  order (FP32, rounded once) for every row: the launch's output.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_common import (
    _direct_mxfp4_load_weight_tile,
    _direct_mxfp4_mfma,
    _direct_mxfp4_mfma_layouts,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage1 import (
    _direct_swiglu_reduce,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
    dims,
    moe_input,
    seam,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

TOP_K = gl.constexpr(dims.TOP_K)
LIMIT = gl.constexpr(dims.SWIGLU_LIMIT)
M_DUP = gl.constexpr(4)  # MFMA rows: the route's row in each
UP_N = gl.constexpr(64)  # interleaved gate / up columns of an up task
DOWN_N = gl.constexpr(32)  # output columns of a down task
KP = gl.constexpr(64)  # packed bytes of a K tile (128 values)
KS = gl.constexpr(4)  # scale groups of a K tile
# Prefetched K tiles of an up task's weights.
UP_DEPTH = gl.constexpr(8)


def up_blocks(inter: int) -> int:
    return 2 * inter // int(UP_N)


def chain_words(inter: int) -> int:
    """Words of a route's intermediate in ``hw``: the E2M1 bytes, then a
    word an exponent."""
    return inter // 8 + inter // 32


def regions(hidden: int, inter: int) -> tuple[tuple[str, int], ...]:
    return (
        ("hw", -(-dims.TOP_K * chain_words(inter) // 2)),  # words
        ("hflag", dims.TOP_K * up_blocks(inter)),  # a flag an up task
        ("mpart", 4 * hidden // 4),  # [source rank][H / 2 words] (words)
        ("mflag", 4 * (hidden // int(DOWN_N))),  # [source rank][down task]
    )


PEERS = ("mpart", "mflag")
FLAGS = ("mflag",)


def stages(
    bases: dict[str, int], rows: int, hidden: int, inter: int
) -> tuple[Stage, ...]:
    up, down, red = placement(bases, ("up", "down", "red"))
    return (
        Stage(
            "up",
            rows * dims.TOP_K * up_blocks(inter),
            up,
            reads=("rt", "xw", "xflag"),
            writes=("hw", "hflag"),
        ),
        Stage(
            "down",
            rows * (hidden // int(DOWN_N)),
            down,
            reads=("rt", "hw", "hflag", "sd"),
            writes=("mpart", "mflag"),
        ),
        Stage("red", hidden // int(DOWN_N), red, reads=("mpart", "mflag")),
    )


@aggregate
class ExpertOps:
    w13: gl.tensor  # uint8 [E, H / 2, 2 inter] gdot128-shuffled
    w13_scale: gl.tensor  # uint8 CDNA4-swizzled [E, ., .]
    w2: gl.tensor  # uint8 [E, inter / 2 (padded), H] gdot128-shuffled
    w2_scale: gl.tensor  # uint8 CDNA4-swizzled
    x_out: gl.tensor  # BF16 [R, H] the launch's output
    w13_stride_e: gl.tensor | gl.constexpr  # bytes between experts of w13
    w13s_stride_e: gl.tensor | gl.constexpr
    w13s_stride_lin: gl.tensor | gl.constexpr
    w13s_stride_nb: gl.tensor | gl.constexpr
    w2_stride_e: gl.tensor | gl.constexpr
    w2s_stride_e: gl.tensor | gl.constexpr
    w2s_stride_lin: gl.tensor | gl.constexpr
    w2s_stride_nb: gl.tensor | gl.constexpr


@gluon.jit
def _route(mb, k):
    """Row ``mb``'s route ``k``: its expert (wave-uniform) and FP32 weight."""
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    i = gl.arange(0, 2, lanes)
    got = mb.poll("rt", k + i * TOP_K)
    expert = gl.sum(gl.where(i == 0, got, 0), axis=0)
    weight = gl.sum(gl.where(i == 1, got, 0), axis=0).to(gl.float32, bitcast=True)
    return wave_uniform_i32(expert), weight


@gluon.jit
def up_stage(mb, task, ops, H: gl.constexpr, INTER: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of up."""
    mb.stamp(STAGE, trace.START)
    NB: gl.constexpr = 2 * INTER // UP_N
    chain = task // NB
    nb = task % NB
    r = chain // TOP_K
    k = chain % TOP_K
    mr = mb.row(r)
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(M_DUP, UP_N, KS, gl.num_warps())
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_scale_l: gl.constexpr = layouts[3]
    b_scale_l: gl.constexpr = layouts[4]
    am = gl.arange(0, M_DUP, gl.SliceLayout(1, dot_a))[:, None]
    ak = gl.arange(0, KP, gl.SliceLayout(0, dot_a))[None, :]
    bk = gl.arange(0, KP, gl.SliceLayout(1, dot_b))[:, None]
    bn = gl.arange(0, UP_N, gl.SliceLayout(0, dot_b))[None, :]
    asm = gl.arange(0, M_DUP, gl.SliceLayout(1, a_scale_l))[:, None]
    ask = gl.arange(0, KS, gl.SliceLayout(0, a_scale_l))[None, :]
    bsn = gl.arange(0, UP_N, gl.SliceLayout(1, b_scale_l))[:, None]
    bsk = gl.arange(0, KS, gl.SliceLayout(0, b_scale_l))[None, :]
    n_cols = nb * UP_N + bn
    n_cols_s = nb * UP_N + bsn
    expert, _ = _route(mr, k)
    w_off = expert.to(gl.int64) * ops.w13_stride_e
    s_off = expert.to(gl.int64) * ops.w13s_stride_e
    NKT: gl.constexpr = H // 128
    K_PACKED: gl.constexpr = H // 2
    N_PHYS: gl.constexpr = 2 * INTER
    DEPTH: gl.constexpr = UP_DEPTH
    weights = ()
    for kt in gl.static_range(DEPTH):
        weights += (
            _direct_mxfp4_load_weight_tile(
                kt,
                bk,
                bsk,
                ops.w13,
                ops.w13_scale,
                w_off,
                s_off,
                n_cols,
                n_cols_s,
                ops.w13s_stride_lin,
                ops.w13s_stride_nb,
                N_PHYS,
                H,
                2 * INTER,
                K_PACKED,
                KP,
                KS,
                False,
            ),
        )
    # The MoE input of every row.
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    q = gl.arange(0, triton.next_power_of_2(H // moe_input.COLUMNS), lanes)
    mb.poll_flags("xflag", gl.minimum(q, H // moe_input.COLUMNS - 1))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    xb = mr._words("xw").to(gl.pointer_type(gl.uint8), bitcast=True)
    a_base = 4 * moe_input.x4_word(H) + ak + am * 0
    s_base = 4 * moe_input.x4s_word(H) + ask + asm * 0
    acc = gl.zeros((M_DUP, UP_N), dtype=gl.float32, layout=mfma)
    for kt in gl.static_range(NKT):
        if kt + DEPTH < NKT:
            weights += (
                _direct_mxfp4_load_weight_tile(
                    kt + DEPTH,
                    bk,
                    bsk,
                    ops.w13,
                    ops.w13_scale,
                    w_off,
                    s_off,
                    n_cols,
                    n_cols_s,
                    ops.w13s_stride_lin,
                    ops.w13s_stride_nb,
                    N_PHYS,
                    H,
                    2 * INTER,
                    K_PACKED,
                    KP,
                    KS,
                    False,
                ),
            )
        a = gl.amd.cdna4.buffer_load(xb, a_base + kt * KP, cache=".cv")
        a_s = gl.amd.cdna4.buffer_load(xb, s_base + kt * KS, cache=".cv")
        acc = _direct_mxfp4_mfma(acc, a, weights[kt][0], a_s, weights[kt][1])
    mb.stamp(STAGE, trace.COMPUTED)
    out = _direct_swiglu_reduce(acc, 1.0, LIMIT, 0.0, UP_N // 2)
    packed, scale = _mxfp4_quantize_tile(out)
    words = mx.pack_bytes(packed)  # [M_DUP, 4]
    wl: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [gl.num_warps(), 1], [1, 0])
    words = gl.convert_layout(words, wl)
    wr = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    wj = gl.arange(0, 4, gl.SliceLayout(0, wl))[None, :]
    CW: gl.constexpr = INTER // 8 + INTER // 32
    mr.store_words("hw", k * CW + nb * 4 + wj + wr * 0, words, mask=wr == 0)
    sl: gl.constexpr = gl.BlockedLayout([1, 1], [64, 1], [gl.num_warps(), 1], [1, 0])
    scale = gl.convert_layout(scale.to(gl.int32), sl)
    sr = gl.arange(0, M_DUP, gl.SliceLayout(1, sl))[:, None]
    sj = gl.arange(0, 1, gl.SliceLayout(0, sl))[None, :]
    mr.store_words("hw", k * CW + INTER // 8 + nb + sj + sr * 0, scale, mask=sr == 0)
    mr.raise_flag("hflag", k * NB + nb)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def down_stage(
    mb,
    task,
    ops,
    H: gl.constexpr,
    INTER: gl.constexpr,
    RANK: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Task ``task`` of down."""
    mb.stamp(STAGE, trace.START)
    NB: gl.constexpr = H // DOWN_N
    r = task // NB
    cb = task % NB
    mr = mb.row(r)
    layouts: gl.constexpr = _direct_mxfp4_mfma_layouts(
        M_DUP, DOWN_N, KS, gl.num_warps()
    )
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_scale_l: gl.constexpr = layouts[3]
    b_scale_l: gl.constexpr = layouts[4]
    am = gl.arange(0, M_DUP, gl.SliceLayout(1, dot_a))[:, None]
    ak = gl.arange(0, KP, gl.SliceLayout(0, dot_a))[None, :]
    bk = gl.arange(0, KP, gl.SliceLayout(1, dot_b))[:, None]
    bn = gl.arange(0, DOWN_N, gl.SliceLayout(0, dot_b))[None, :]
    asm = gl.arange(0, M_DUP, gl.SliceLayout(1, a_scale_l))[:, None]
    ask = gl.arange(0, KS, gl.SliceLayout(0, a_scale_l))[None, :]
    bsn = gl.arange(0, DOWN_N, gl.SliceLayout(1, b_scale_l))[:, None]
    bsk = gl.arange(0, KS, gl.SliceLayout(0, b_scale_l))[None, :]
    n_cols = cb * DOWN_N + bn
    n_cols_s = cb * DOWN_N + bsn
    K_PACKED: gl.constexpr = INTER // 2
    NKT: gl.constexpr = (K_PACKED + KP - 1) // KP
    # Every route's expert and weight, then every route's weight tiles.
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    i = gl.arange(0, 2 * 8, lanes)
    got = mr.poll("rt", gl.minimum(i, 2 * TOP_K - 1))
    tiles = ()
    gates = ()
    for k in gl.static_range(TOP_K):
        expert = wave_uniform_i32(gl.sum(gl.where(i == k, got, 0), axis=0))
        gate = gl.sum(gl.where(i == TOP_K + k, got, 0), axis=0).to(
            gl.float32, bitcast=True
        )
        gates += (gate,)
        w_off = expert.to(gl.int64) * ops.w2_stride_e
        s_off = expert.to(gl.int64) * ops.w2s_stride_e
        for kt in gl.static_range(NKT):
            tiles += (
                _direct_mxfp4_load_weight_tile(
                    kt,
                    bk,
                    bsk,
                    ops.w2,
                    ops.w2_scale,
                    w_off,
                    s_off,
                    n_cols,
                    n_cols_s,
                    ops.w2s_stride_lin,
                    ops.w2s_stride_nb,
                    H,
                    INTER,
                    H,
                    K_PACKED,
                    KP,
                    KS,
                    False,
                ),
            )
    # The row's intermediates (every route's) and the shared expert's output.
    NF: gl.constexpr = TOP_K * (2 * INTER // UP_N)
    f = gl.arange(0, triton.next_power_of_2(NF), lanes)
    mr.poll_flags("hflag", gl.minimum(f, NF - 1))
    pl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [gl.num_warps(), 1], [1, 0])
    sc = gl.arange(0, DOWN_N // 2, gl.SliceLayout(0, pl))[None, :]
    sm = gl.arange(0, M_DUP, gl.SliceLayout(1, pl))[:, None]
    sd = mr.poll("sd", cb * (DOWN_N // 2) + sc + sm * 0)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    hb = mr._words("hw").to(gl.pointer_type(gl.uint8), bitcast=True)
    CW: gl.constexpr = INTER // 8 + INTER // 32
    total = gl.zeros((M_DUP, DOWN_N), dtype=gl.float32, layout=mfma)
    for k in gl.static_range(TOP_K):
        acc = gl.zeros((M_DUP, DOWN_N), dtype=gl.float32, layout=mfma)
        for kt in gl.static_range(NKT):
            kpa = kt * KP + ak
            ksa = kt * KS + ask
            a = gl.amd.cdna4.buffer_load(
                hb, 4 * k * CW + kpa + am * 0, mask=kpa < K_PACKED, other=0, cache=".cv"
            )
            a_s = gl.amd.cdna4.buffer_load(
                hb,
                4 * (k * CW + INTER // 8 + ksa) + asm * 0,
                mask=ksa < INTER // 32,
                other=127,
                cache=".cv",
            )
            t = tiles[k * NKT + kt]
            acc = _direct_mxfp4_mfma(acc, a, t[0], a_s, t[1])
        partial = acc.to(gl.bfloat16)
        total += (partial * gates[k].to(gl.bfloat16)).to(gl.float32)
    mb.stamp(STAGE, trace.COMPUTED)
    routed = total.to(gl.bfloat16).to(gl.float32)
    shared = gl.join(
        (sd << 16).to(gl.float32, bitcast=True),
        (sd & -65536).to(gl.float32, bitcast=True),
    )
    shared = gl.convert_layout(gl.reshape(shared, [M_DUP, DOWN_N]), mfma)
    moe = routed + shared
    word = _row_words(moe)
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [gl.num_warps(), 1], [1, 0])
    word = gl.convert_layout(word, wl)
    wr = gl.arange(0, M_DUP, gl.SliceLayout(1, wl))[:, None]
    wc = gl.arange(0, DOWN_N // 2, gl.SliceLayout(0, wl))[None, :]
    W: gl.constexpr = schedule.world(mb.plan)
    index = RANK * (H // 2) + cb * (DOWN_N // 2) + wc + wr * 0
    for p in gl.static_range(W):
        mr.store_words_peer("mpart", p, index, word, mask=wr == 0)
    mr.raise_flag_peers("mflag", RANK * NB + cb)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _row_words(values):
    """FP32 ``[M, N]`` rounded to BF16, as pair words ``[M, N / 2]``."""
    M: gl.constexpr = values.shape[0]
    N: gl.constexpr = values.shape[1]
    NW: gl.constexpr = gl.num_warps()
    flat: gl.constexpr = gl.BlockedLayout([1, 2], [16, 4], [NW, 1], [1, 0])
    pairs: gl.constexpr = gl.BlockedLayout([1, 1, 2], [16, 4, 1], [NW, 1, 1], [2, 1, 0])
    v = gl.convert_layout(values.to(gl.bfloat16), flat)
    v = gl.convert_layout(gl.reshape(v, [M, N // 2, 2]), pairs)
    lo, hi = gl.split(v)
    return (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
    )


@gluon.jit
def red_stage(mb, task, ops, H: gl.constexpr, STAGE: gl.constexpr):
    """Task ``task`` of red: columns ``32 task ..`` of every row."""
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = triton.next_power_of_2(R)
    W: gl.constexpr = schedule.world(mb.plan)
    NB: gl.constexpr = H // DOWN_N
    fl: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [gl.num_warps(), 1], [1, 0])
    fr = gl.arange(0, RP, gl.SliceLayout(1, fl))[:, None]
    fs = gl.arange(0, W, gl.SliceLayout(0, fl))[None, :]
    mb.poll_flags("mflag", mb.row_offset(fr) + fs * NB + task)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    wl: gl.constexpr = seam._words_layout(gl.num_warps())
    wr = gl.arange(0, RP, gl.SliceLayout(1, wl))
    wc = gl.arange(0, 16, gl.SliceLayout(0, wl))
    cl: gl.constexpr = seam._cols_layout(gl.num_warps())
    total = gl.zeros([RP, 32], gl.float32, cl)
    for p in gl.static_range(W):
        got = mb.load_words(
            "mpart",
            (2 * mb.row_offset(wr) + p * (H // 2))[:, None] + (task * 16 + wc)[None, :],
        )
        total += seam._words_to_cols(got)
    r = gl.arange(0, RP, gl.SliceLayout(1, cl))
    c = task * 32 + gl.arange(0, 32, gl.SliceLayout(0, cl))
    gl.store(
        ops.x_out + (r * H)[:, None] + c[None, :],
        total.to(gl.bfloat16),
        mask=(r < R)[:, None],
    )
    mb.stamp(STAGE, trace.END)
