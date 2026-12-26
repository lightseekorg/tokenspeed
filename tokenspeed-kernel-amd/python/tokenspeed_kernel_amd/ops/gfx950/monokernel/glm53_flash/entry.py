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

"""The sublayer entries of a GLM-5.3-Flash FFN launch: a task a row forms
the sublayer's mixes from the seam's (join's) partial sums and the
sublayer's input from the row's streams, as ``gluon_mhc_pre_decode_gfx950``
does one CTA a token.

* ent, a task a row (the FFN sublayer): the mixes ``pre`` / ``post`` /
  ``comb`` (sigmoid, softmax and 20 Sinkhorn steps with the hardware
  reciprocal, on lane-local 4x4 tiles), to global memory and as tagged pairs
  (``fmx``, the join's); the collapse ``y = bf16(pre0 res'0 + .. + pre3
  res'3)``, its RMSNorm ``x = bf16((y rsqrt(mean(y^2) + eps)) w)``; ``x`` to
  global memory (the tests'), and under the row's flag (``xflag``) the FFN's
  input: a MoE layer's as words (``xw``, the router's) and as the A4W4
  prep's MXFP4 rows into the experts' workspace (packed E2M1 ``[R, H / 2]``,
  quad-major E8M0 ``[R, 4, H / 128]``); a dense layer's as group-128 E4M3
  codes and FP32 scales (ent2's form, below), written through for the dense
  MLP (``dense.py``).
* ent2 (a tail), a task a row (the next layer's attention sublayer): the
  same mixes and input from the join's partials and streams, with the input's
  group-128 E4M3 codes and FP32 scales (the reciprocal form of
  ``gluon_mhc_pre_decode_fp8_group128_gfx950``), to global memory. Before a
  DSA tail (``dsa.py``) the input and its codes are written through under the
  row's flag (``axflag``).

The mixes' projection (the seams' partials) and the norm's sum of squares add
in another order than the regular kernel, so a rare input value sits a BF16
step or two off.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile_impl,
    scaled_downcast_layout,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.seam import _rcp
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import dims, seam
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HC = gl.constexpr(dims.HC)
MIXES = gl.constexpr(dims.MIXES)
SP = seam.SP
SINKHORN_ITERS = gl.constexpr(20)
# Rows a launch serves at most (the row flags of xflag).
FLAG_ROWS = 64


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    return (
        ("fmx", int(MIXES)),  # the FFN sublayer's pre, post, comb a row
        ("xw", hidden // 4),  # the MoE input as BF16 words a row
        ("xflag", FLAG_ROWS),  # row 0: a flag a row's MoE input
        ("axflag", FLAG_ROWS),  # row 0: a flag a row's attention input (ent2)
    )


def stages(
    bases: dict[str, int], rows: int, hidden: int, dense: bool
) -> tuple[Stage, ...]:
    """ent; a MoE layer's also writes the router's words, a dense layer's
    only codes."""
    (ent,) = placement(bases, ("ent",))
    writes = ("fmx", "xflag") if dense else ("fmx", "xw", "xflag")
    return (Stage("ent", rows, ent, reads=("sp",), writes=writes),)


def tail_stages(
    bases: dict[str, int], rows: int, hidden: int, publish: bool
) -> tuple[Stage, ...]:
    """ent2; with ``publish`` (a DSA tail) it raises the rows'
    ``axflag``."""
    (ent2,) = placement(bases, ("ent2",))
    writes = ("axflag",) if publish else ()
    return (Stage("ent2", rows, ent2, reads=("sp2",), writes=writes),)


@aggregate
class EntryOps:
    """A sublayer entry's operands (global memory)."""

    res: gl.tensor  # BF16 [R, 4, H] the streams the seam (join) wrote
    hc_scale: gl.tensor  # FP32 [3]
    hc_base: gl.tensor  # FP32 [24]
    norm_w: gl.tensor  # BF16 [H] the sublayer's norm
    pre_out: gl.tensor  # FP32 [R, 4]
    post_out: gl.tensor  # FP32 [R, 4]
    comb_out: gl.tensor  # FP32 [R, 4, 4]
    x_out: gl.tensor  # BF16 [R, H] the sublayer's input
    # A MoE layer's ent: uint8 [R, H / 2] MXFP4 and [R, H / 32] E8M0 scales;
    # a dense layer's ent and ent2: E4M3 [R, H] codes, FP32 [R, H / 128].
    q_out: gl.tensor
    s_out: gl.tensor


@gluon.constexpr_function
def _publishes(input_form, flag):
    """Whether an entry writes its E4M3 codes through under a flag."""
    return input_form == "fp8" and flag != ""


@gluon.jit
def entry_stage(
    mb,
    row,
    ops,
    H: gl.constexpr,
    HC_RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    NORM_EPS: gl.constexpr,
    STAGE: gl.constexpr,
    SPR: gl.constexpr,
    FFN: gl.constexpr,
    INPUT: gl.constexpr,
    FLAG: gl.constexpr,
):
    """The entry task of row ``row``: with ``FFN`` the FFN sublayer's (ent),
    whose mixes the join reads (``fmx``), else the next layer's attention
    sublayer's (ent2). ``INPUT``: the input's form, ``"mxfp4"`` (a MoE
    layer's: the router's words and the A4W4 prep's MXFP4) or ``"fp8"``
    (group-128 E4M3 codes and FP32 scales). ``FLAG``: the region whose row
    flag publishes the input written through (``xflag`` for the FFN's
    stages, ``axflag`` for a DSA tail's), or ``""`` for none (ent2 before a
    regular attention)."""
    mb.stamp(STAGE, trace.START)
    mbr = mb.row(row)
    T: gl.constexpr = H // seam.COLUMNS
    TP: gl.constexpr = triton.next_power_of_2(T)
    NW: gl.constexpr = gl.num_warps()
    # The tasks' partials as [task, 4, 4] tiles (the head mixes' rows 0 and
    # 1, the comb mixes, the squares), as gluon_mhc_pre_decode_gfx950 sums
    # its split partials: the 4x4 matrices sit on 16 lanes of every wave, so
    # the Sinkhorn steps' sums are lane shuffles, not cross-wave reductions.
    l3: gl.constexpr = gl.BlockedLayout(
        [TP // (4 * NW), 1, 1], [4, 4, 4], [NW, 1, 1], [2, 1, 0]
    )
    ml: gl.constexpr = gl.SliceLayout(0, l3)
    t3 = gl.arange(0, TP, gl.SliceLayout(1, gl.SliceLayout(2, l3)))[:, None, None]
    rr = gl.arange(0, 4, gl.SliceLayout(1, ml))[:, None]
    cc = gl.arange(0, 4, gl.SliceLayout(0, ml))[None, :]
    one = rr * 4 + cc
    scale0 = gl.load(ops.hc_scale)
    scale1 = gl.load(ops.hc_scale + 1)
    scale2 = gl.load(ops.hc_scale + 2)
    head_base = gl.load(ops.hc_base + one, mask=rr < 2, other=0.0)
    comb_base = gl.load(ops.hc_base + 8 + one)
    hl: gl.constexpr = gl.BlockedLayout([8], [64], [NW], [0])
    dims_ = gl.arange(0, H, layout=hl)
    w = gl.load(ops.norm_w + dims_).to(gl.float32)
    tt = gl.minimum(t3, T - 1) * SP
    m3 = one[None, :, :]
    # Partial 1 + j is mix j (head rows 2, 3 read the comb's, unused), SP - 1
    # the squares. Wave 0 spins on a spread of them first (the entries' CTAs
    # wait through the seam).
    mbr.pre_poll_spread(SPR, T * SP)
    head_p, comb_p, sq_p = mbr.poll_many(
        (SPR, SPR, SPR), (tt + 1 + m3, tt + 9 + m3, tt + SP - 1 + m3 * 0)
    )
    # The partial sums imply the streams landed (the seam waits before it
    # puts them): read the row past the caches.
    base = row * (HC * H) + dims_
    s0 = cdna4.buffer_load(ops.res, base, cache=".cv").to(gl.float32)
    s1 = cdna4.buffer_load(ops.res, base + H, cache=".cv").to(gl.float32)
    s2 = cdna4.buffer_load(ops.res, base + 2 * H, cache=".cv").to(gl.float32)
    s3 = cdna4.buffer_load(ops.res, base + 3 * H, cache=".cv").to(gl.float32)
    mb.stamp(STAGE, trace.READY)
    live = t3 < T
    head = gl.sum(gl.where(live, head_p.to(gl.float32, bitcast=True), 0.0), axis=0)
    comb = gl.sum(gl.where(live, comb_p.to(gl.float32, bitcast=True), 0.0), axis=0)
    sq = gl.sum(gl.where(live, sq_p.to(gl.float32, bitcast=True), 0.0), axis=0)
    inv = gl.rsqrt(sq / (HC * H) + HC_RMS_EPS)
    head_scale = gl.where(rr == 0, scale0, scale1)
    head = 1.0 / (1.0 + gl.exp(-(head * inv * head_scale + head_base)))
    gl.store(ops.pre_out + row * HC + one, head + HC_EPS, mask=rr == 0)
    gl.store(ops.post_out + row * HC + one - 4, head * 2.0, mask=rr == 1)
    if FFN:
        mbr.put("fmx", one, gl.where(rr == 0, head + HC_EPS, head * 2.0), mask=rr < 2)
    pre = gl.where(rr == 0, head + HC_EPS, 0.0)
    pre0 = gl.sum(gl.sum(gl.where(cc == 0, pre, 0.0), axis=1), axis=0)
    pre1 = gl.sum(gl.sum(gl.where(cc == 1, pre, 0.0), axis=1), axis=0)
    pre2 = gl.sum(gl.sum(gl.where(cc == 2, pre, 0.0), axis=1), axis=0)
    pre3 = gl.sum(gl.sum(gl.where(cc == 3, pre, 0.0), axis=1), axis=0)
    # The decode pre-mapping's collapse and RMSNorm.
    acc = pre0 * s0
    acc += pre1 * s1
    acc += pre2 * s2
    acc += pre3 * s3
    normed = acc.to(gl.bfloat16).to(gl.float32)
    variance = gl.sum(normed * normed, axis=0) / H
    x = (normed * gl.rsqrt(variance + NORM_EPS) * w).to(gl.bfloat16)
    # Codes published under a flag are written through; so is the BF16
    # input with them (a DSA tail reads it too).
    PUBLISH: gl.constexpr = _publishes(INPUT, FLAG)
    if PUBLISH:
        gl.store(ops.x_out + row * H + dims_, x, cache_modifier=".wt")
    else:
        gl.store(ops.x_out + row * H + dims_, x)
    G: gl.constexpr = H // 128
    xg = gl.reshape(x.to(gl.float32), [G, 128])
    if INPUT == "mxfp4":
        # The router's BF16 words.
        pairs = gl.reshape(x, [H // 2, 2])
        lo, hi = gl.split(pairs)
        word = (lo.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
            hi.to(gl.int16, bitcast=True).to(gl.int32) << 16
        )
        wj = gl.arange(0, H // 2, layout=word.type.layout)
        mb.store_words("xw", 2 * mb.row_offset(row) + wj, word)
        # The A4W4 prep's MXFP4 (``_store_mxfp4_tile`` with QUAD_MAJOR),
        # written through for the experts' stage on other XCDs.
        ql: gl.constexpr = scaled_downcast_layout(G, 128, NW)
        packed, scale = _mxfp4_quantize_tile_impl(gl.convert_layout(xg, ql))
        q_l: gl.constexpr = packed.type.layout
        qg = gl.arange(0, G, gl.SliceLayout(1, q_l))[:, None]
        qj = gl.arange(0, 64, gl.SliceLayout(0, q_l))[None, :]
        cdna4.buffer_store(
            packed, ops.q_out, row * (H // 2) + qg * 64 + qj, cache=".wt"
        )
        s_l: gl.constexpr = scale.type.layout
        sg = gl.arange(0, G, gl.SliceLayout(1, s_l))[:, None]
        sj = gl.arange(0, 4, gl.SliceLayout(0, s_l))[None, :]
        cdna4.buffer_store(
            scale, ops.s_out, row * (H // 32) + sj * (H // 128) + sg, cache=".wt"
        )
        mb.raise_flag(FLAG, row)
    else:
        # Group-128 E4M3 codes and FP32 scales, the reciprocal form.
        fl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [NW, 1], [1, 0])
        xg = gl.convert_layout(xg, fl)
        amax = gl.max(gl.abs(xg), axis=1)
        scale = gl.maximum(amax, 1e-10) / 448.0
        inverse = 1.0 / scale
        codes = gl.minimum(gl.maximum(xg * inverse[:, None], -448.0), 448.0)
        fg = gl.arange(0, G, gl.SliceLayout(1, fl))
        fj = gl.arange(0, 128, gl.SliceLayout(0, fl))
        if PUBLISH:
            cdna4.buffer_store(
                codes.to(gl.float8e4nv),
                ops.q_out,
                row * H + fg[:, None] * 128 + fj[None, :],
                cache=".wt",
            )
            gl.store(ops.s_out + row * G + fg, scale, cache_modifier=".wt")
            mb.raise_flag(FLAG, row)
        else:
            cdna4.buffer_store(
                codes.to(gl.float8e4nv),
                ops.q_out,
                row * H + fg[:, None] * 128 + fj[None, :],
            )
            gl.store(ops.s_out + row * G + fg, scale)
    mb.stamp(STAGE, trace.COMPUTED)
    comb = comb * inv * scale2 + comb_base
    row_max = gl.max(comb, axis=1)
    comb = gl.exp(comb - row_max[:, None])
    row_sum = gl.sum(comb, axis=1)
    comb = comb * _rcp(row_sum)[:, None] + HC_EPS
    col_sum = gl.sum(comb, axis=0)
    comb = comb * _rcp(col_sum + HC_EPS)[None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=1)
        comb = comb * _rcp(row_sum + HC_EPS)[:, None]
        col_sum = gl.sum(comb, axis=0)
        comb = comb * _rcp(col_sum + HC_EPS)[None, :]
    gl.store(ops.comb_out + row * (HC * HC) + one, comb)
    if FFN:
        mbr.put("fmx", 2 * HC + one, comb)
    mb.stamp(STAGE, trace.END)
