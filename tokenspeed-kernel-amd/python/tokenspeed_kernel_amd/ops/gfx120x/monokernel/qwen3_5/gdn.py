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

"""Gated DeltaNet decode stages of TokenSpeed's ``Qwen3_5GatedDeltaNet`` (one token).

* projection: the MXFP4 ``in_proj_qkvzba`` GEMV (:func:`mx.gemv`) with
  :func:`projection_epilogue`. Tasks of the ``q | k | v`` channels apply the
  depthwise causal conv and SiLU, as ``causal_conv1d_update`` does: the
  BF16 products of the window and the weight summed in FP32, in window order.
  The channel's conv state ``[s0, s1, s2]`` becomes ``[s1, s2, x]`` in the
  output page. Tasks of ``z``, ``b`` and ``a`` publish the BF16 projection.
  Region ``qkvzba`` holds one value per pair.
* recurrence: one task per value head, as ``gdn_decode_step`` and the gated
  RMS norm do. The task L2-normalizes the head's q and k, decays the head's
  FP32 state ``[V, K]`` (K last) by ``exp(g)``, applies the delta rule and
  reads ``o = S q``, rounded to BF16. Then ``rms(o) * w * silu(z)``, rounded
  to BF16, is published as the MXFP4 input of ``out_proj`` (four groups per
  head). Reductions run in another order than the regular kernels, so values
  agree to rounding, not bit for bit.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mailbox, mx
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule

KEY_HEADS = gl.constexpr(16)
VALUE_HEADS = gl.constexpr(48)
HEAD = gl.constexpr(128)
QKV = gl.constexpr(10240)  # conv channels: q | k | v
VALUE = gl.constexpr(6144)  # z
PROJ = gl.constexpr(16480)  # q | k | v | z | b | a
CONV_WIDTH = gl.constexpr(4)
# Offsets of q, k, v, z, b and a in region ``qkvzba``.
Q = gl.constexpr(0)
K_ = gl.constexpr(2048)
V_ = gl.constexpr(4096)
Z = gl.constexpr(10240)
B = gl.constexpr(16384)
A = gl.constexpr(16432)
EPS = gl.constexpr(1e-6)


def regions() -> tuple[tuple[str, int], ...]:
    """The stages' mailbox regions (pairs per row)."""
    return (("qkvzba", int(PROJ)), ("o", mx.region_pairs(int(VALUE))))


@gluon.jit
def projection_epilogue(mb, region: gl.constexpr, task, y, N: gl.constexpr, ctx, row):
    """:func:`mx.gemv` epilogue of ``in_proj_qkvzba``.

    ``ctx`` is ``(conv_weight, conv_state, slot_in, slot_out, page_stride,
    channel_stride, tap_stride)``: the BF16 ``[QKV, 4]`` conv weight, the BF16
    conv state pool, the request's int32 input and output page (-1 for none), and
    the pool's strides (elements).
    """
    conv_w, conv_state, slot_in, slot_out, page, channel_stride, tap = ctx
    slot_in = gl.load(slot_in + row)
    slot_out = gl.load(slot_out + row)
    L: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    y = gl.convert_layout(y, L)
    channel = task * 32 + gl.arange(0, 32, L)
    if task * 32 < QKV:
        taps = conv_state + slot_in.to(gl.int64) * page + channel * channel_stride
        has_in = slot_in >= 0
        s0 = gl.load(taps, mask=has_in, other=0.0)
        s1 = gl.load(taps + tap, mask=has_in, other=0.0)
        s2 = gl.load(taps + 2 * tap, mask=has_in, other=0.0)
        # Each product rounds to BF16 (BF16 operands), the sum is FP32.
        acc = gl.zeros([32], gl.float32, L)
        acc += (s0 * gl.load(conv_w + channel * CONV_WIDTH)).to(gl.float32)
        acc += (s1 * gl.load(conv_w + channel * CONV_WIDTH + 1)).to(gl.float32)
        acc += (s2 * gl.load(conv_w + channel * CONV_WIDTH + 2)).to(gl.float32)
        acc += (y * gl.load(conv_w + channel * CONV_WIDTH + 3)).to(gl.float32)
        out = acc / (1 + gl.exp(-acc))
        new = conv_state + slot_out.to(gl.int64) * page + channel * channel_stride
        has_out = slot_out >= 0
        gl.store(new, s1, mask=has_out)
        gl.store(new + tap, s2, mask=has_out)
        gl.store(new + 2 * tap, y, mask=has_out)
        mb.put(region, channel, out.to(gl.bfloat16).to(gl.float32))
    else:
        mb.put(region, channel, y.to(gl.float32))


@gluon.jit
def _pairs(mb, index):
    """One relaxed read of region ``qkvzba``'s pairs at ``index``."""
    at = mb.scratch + schedule.region(mb.plan, "qkvzba") + index
    return gl.atomic_load(at, sem="relaxed", scope="gpu")


@gluon.jit
def _values(pairs):
    return (pairs & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True)


@gluon.jit
def _poll_values(mb, region: gl.constexpr, index):
    return mb.poll(region, index).to(gl.float32, bitcast=True)


@gluon.jit
def recurrence(mb, stage: gl.constexpr, ctx):
    """This CTA's tasks of stage ``stage`` (one per row and value head), from region
    ``qkvzba`` to region ``o``.

    ``ctx`` is ``(a_log, dt_bias, norm_weight, ssm_state, slot_in, slot_out,
    page_stride)``: FP32 ``[VALUE_HEADS]`` ``A_log`` and ``dt_bias``, the BF16
    ``[HEAD]`` gated norm weight, the FP32 state pool (``[.., VALUE_HEADS, V,
    K]`` pages ``page_stride`` elements apart) and the rows' int32 pages.
    """
    a_log, dt_bias, norm_w, ssm, pages_in, pages_out, page = ctx
    gl.static_assert(gl.num_warps() == 16, "the head layout spans 16 warps")
    SL: gl.constexpr = gl.BlockedLayout([2, 16], [4, 8], [16, 1], [1, 0])
    VL: gl.constexpr = gl.SliceLayout(1, SL)
    KL: gl.constexpr = gl.SliceLayout(0, SL)
    v = gl.arange(0, HEAD, VL)
    k = gl.arange(0, HEAD, KL)
    one = gl.arange(0, 1, VL)
    lane = gl.arange(0, HEAD, gl.BlockedLayout([1], [32], [16], [0]))
    # A head's four groups over a warp's lanes, four values per thread.
    QL: gl.constexpr = gl.BlockedLayout([1, 1, 4], [4, 4, 2], [16, 1, 1], [2, 1, 0])
    group = gl.arange(0, 4, gl.SliceLayout(1, gl.SliceLayout(2, QL)))
    word = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, QL)))
    task, rounds = schedule.stage_rounds(mb.plan, stage)
    for _ in range(rounds):
        row = task // VALUE_HEADS
        hv = task % VALUE_HEADS
        h = hv // (VALUE_HEADS // KEY_HEADS)
        slot_in = gl.load(pages_in + row)
        slot_out = gl.load(pages_out + row)
        mb_row = mb.row(row)
        # The state needs no mailbox input: its load issues first.
        head = hv.to(gl.int64) * HEAD * HEAD + v[:, None] * HEAD + k[None, :]
        state = gl.load(
            ssm + slot_in.to(gl.int64) * page + head, mask=slot_in >= 0, other=0.0
        )
        # ``z`` and ``a`` come from the projection's last rounds: one light
        # poll waits for both. ``b``, ``q``, ``k`` and ``v`` are then read in one
        # round trip, one pair per thread (wide pairs of q and k would cost
        # 64 registers next to the state).
        iz = Z + hv * HEAD + v
        ia = A + hv + one
        expected = mb.tag.to(gl.int64) & 0xFFFFFFFF
        pz, pa = _pairs(mb_row, iz), _pairs(mb_row, ia)
        retries = 0
        while (mailbox._stale(pz, expected) + mailbox._stale(pa, expected)) > 0:
            gl.inline_asm("s_sleep 32")
            retries += 1
            if retries > mailbox.MAX_RETRIES:
                gl.inline_asm("s_trap 2")
            pz, pa = _pairs(mb_row, iz), _pairs(mb_row, ia)
        z = _values(pz)
        x = gl.sum(gl.load(dt_bias + hv + one), 0) + gl.sum(_values(pa), 0)
        softplus = gl.where(x <= 20.0, gl.log(1.0 + gl.exp(x)), x)
        g = -gl.exp(gl.sum(gl.load(a_log + hv + one), 0)) * softplus
        ib = B + hv + one
        iq = Q + h * HEAD + lane
        ik = K_ + h * HEAD + lane
        iv = V_ + hv * HEAD + lane
        pb, pv = _pairs(mb_row, ib), _pairs(mb_row, iv)
        pq, pk = _pairs(mb_row, iq), _pairs(mb_row, ik)
        retries = 0
        while (
            mailbox._stale(pb, expected)
            + mailbox._stale(pq, expected)
            + mailbox._stale(pk, expected)
            + mailbox._stale(pv, expected)
        ) > 0:
            gl.inline_asm("s_sleep 32")
            retries += 1
            if retries > mailbox.MAX_RETRIES:
                gl.inline_asm("s_trap 2")
            pb, pv = _pairs(mb_row, ib), _pairs(mb_row, iv)
            pq, pk = _pairs(mb_row, iq), _pairs(mb_row, ik)
        beta = 1.0 / (1.0 + gl.exp(-gl.sum(_values(pb), 0)))
        q = gl.convert_layout(_values(pq), KL)
        kk = gl.convert_layout(_values(pk), KL)
        vv = gl.convert_layout(_values(pv), VL)
        q = q / gl.sqrt(gl.sum(q * q, 0) + 1e-6) * (1.0 / gl.sqrt(HEAD * 1.0))
        kk = kk / gl.sqrt(gl.sum(kk * kk, 0) + 1e-6)
        state *= gl.exp(g)
        vv = (vv - gl.sum(state * kk[None, :], 1)) * beta
        state += vv[:, None] * kk[None, :]
        o = gl.sum(state * q[None, :], 1).to(gl.bfloat16).to(gl.float32)
        gl.store(ssm + slot_out.to(gl.int64) * page + head, state, mask=slot_out >= 0)
        rstd = 1.0 / gl.sqrt(gl.sum(o * o, 0) / HEAD + EPS)
        w = gl.load(norm_w + v).to(gl.float32)
        y = (o * rstd * w * (z * (1.0 / (1.0 + gl.exp(-z))))).to(gl.bfloat16)
        q_words, q_scale = mx.quantize(
            gl.convert_layout(gl.reshape(y.to(gl.float32), [4, 4, 8]), QL)
        )
        groups = hv * 4 + group
        mb_row.put("o", groups[:, None] * 4 + word[None, :], q_words)
        mb_row.put("o", VALUE // 8 + groups, q_scale)
        task += schedule.grid(mb.plan)


__all__ = ["projection_epilogue", "recurrence", "regions"]
