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

"""Short TP1 verify prepass, using the W8 buffers and the current proposal law."""

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton


@triton.jit
def _pack_inputs(
    rows,
    starts,
    ids,
    positions,
    mrope,
    dst,
    out_ids,
    out_pos,
    out_rope,
    stride,
    T: tl.constexpr,
    BOUNDS: tl.constexpr,
):
    i = tl.arange(0, 64)
    row = tl.load(rows + i, i < T, 0)
    tl.store(out_ids + i, tl.load(ids + row, i < T, 0), i < T)
    tl.store(out_pos + i, tl.load(positions + row, i < T, 0), i < T)
    for axis in tl.static_range(3):
        x = tl.load(mrope + axis * stride + row, i < T, 0)
        tl.store(out_rope + axis * T + i, x, i < T)
    tl.store(dst + i, tl.load(starts + i, i < BOUNDS, 0), i < BOUNDS)


def pack_inputs(ib, layout):
    """Pack only the short W8 vectors. Preserve candidate and request buffers."""
    ids, pos, rope = ib.input_ids_buf, ib.positions_buf, ib.mrope_positions_buf
    rows, starts = layout.source_rows, layout.query_start_loc
    if not (
        ids.ndim == pos.ndim == rows.ndim == starts.ndim == 1
        and rope.ndim == 2
        and rope.shape[0] == 3
        and rope.stride(1) == 1
        and 0 < rows.numel() <= 64
        and 0 < starts.numel() <= 9
        and all(x.is_contiguous() for x in (ids, pos, rows, starts))
    ):
        return None
    t = rows.numel()
    offsets = ib.input_start_offsets_buf.new_empty(starts.shape)
    out_ids, out_pos, out_rope = (
        ids.new_empty(t),
        pos.new_empty(t),
        rope.new_empty((3, t)),
    )
    _pack_inputs[(1,)](
        rows,
        starts,
        ids,
        pos,
        rope,
        offsets,
        out_ids,
        out_pos,
        out_rope,
        rope.stride(0),
        t,
        starts.numel(),
        num_warps=2,
    )
    return {
        "input_ids_buf": out_ids,
        "positions_buf": out_pos,
        "mrope_positions_buf": out_rope,
        "input_start_offsets_buf": offsets,
    }


@triton.jit
def _predict(
    peak,
    sel,
    excl,
    valid,
    eligible,
    coefficients,
    features,
    surprise,
    logits,
    pred,
    observed,
    BS: tl.constexpr,
    slots,
    top_k,
    temperature,
    active,
    single,
):
    r = tl.arange(0, 8)
    k = tl.arange(0, 8)
    idx = r[:, None] * 7 + k[None, :]
    mask = (r[:, None] < BS) & (k[None, :] < 7)
    q = tl.load(peak + idx, mask, 0.0)
    if slots is not None:
        # A dense law has excluded mass max(1 - peak, 0). Both endpoint
        # values, non-finite peaks and sentinels break the observable prefix.
        e = tl.maximum(1.0 - q, 0.0)
        ok = ((q > 0.0) & (q < 1.0)).to(tl.int32)
        slot = tl.load(slots + r, r < BS, 0)
        greedy = (tl.load(top_k + slot, r < BS, 1) == 1) | (
            tl.load(temperature + slot, r < BS, 0.0) <= 0.0
        )
        alive = ~greedy
        if single is not None:
            alive &= tl.load(active + r, r < BS, 0).to(tl.int1)
            alive &= ~tl.load(single + r, r < BS, 0).to(tl.int1)
    else:
        ok = tl.load(valid + idx, mask, 0).to(tl.int32)
        alive = tl.load(eligible + r, r < BS, 0).to(tl.int1)
        e = tl.load(excl + idx, mask, 0.0)
    invalid = 1 - ok
    missed = tl.cumsum(invalid, 1)
    use = alive[:, None] & (missed == 0)
    alt = tl.maximum(tl.maximum(e, 1.0 - q), 1e-4)
    odds = tl.div_rn(tl.maximum(q, 1e-4), alt)
    f = tl.where(use, tl.clamp(libdevice.log(odds), -7.0, 7.0), 0.62)

    # Each feature may use the surprise at the previous position only.
    prev = mask & (k[None, :] > 0)
    q0 = tl.load(peak + idx - 1, prev, 0.0)
    s0 = tl.load(sel + idx - 1, prev, 0.0)
    ratio = tl.div_rn(q0, tl.maximum(s0, 1e-12))
    prev_use = alive[:, None] & (missed == invalid) & (s0 > 0)
    z = tl.where(
        prev_use, tl.clamp(libdevice.log(tl.maximum(ratio, 1.0)), 0.0, 20.0), 0.0
    )
    a = tl.load(coefficients)
    b = tl.load(coefficients + 1)
    c = tl.load(coefficients + 2 + k, k < 7, 0.0)
    logit = (a * f + b * z) + c[None, :]
    p = tl.div_rn(tl.full((8, 8), 1.0, tl.float32), 1.0 + libdevice.exp(-logit))
    tl.store(features + idx, f, mask)
    tl.store(surprise + idx, z, mask)
    tl.store(logits + idx, logit, mask)
    tl.store(pred + idx, tl.where(use, p, 1.0), mask)
    tl.store(observed + r, alive & (tl.sum(ok, 1) == 7), r < BS)


@triton.jit
def _layout(
    survival,
    active,
    forced,
    starts,
    source,
    live,
    scatter,
    BS: tl.constexpr,
    CAP: tl.constexpr,
    PROTECT: tl.constexpr,
):
    # Position-major priority is identical to the stable argsort in prefix_lengths.
    i = tl.arange(0, 64)
    r = i // 8
    k = i % 8
    real = (r < BS) & (k < 7)
    on = tl.load(active + r, r < BS, 0).to(tl.int1)
    p = tl.load(survival + r * 7 + k, real, 0.0)
    if PROTECT:
        p = tl.where(k == 0, p + 2.0, p)
    if forced is not None:
        reserve = tl.load(forced + r, r < BS, 0).to(tl.int1)
        p = tl.where(reserve, 4.0, p)
    p = tl.where(real & on, tl.where(p != p, float("inf"), p), -1.0)
    tie = k * 8 + r
    prior = (p[:, None] > p[None, :]) | (
        (p[:, None] == p[None, :]) & (tie[:, None] < tie[None, :])
    )
    rank = tl.sum(prior.to(tl.int32), 0)
    remaining = CAP - tl.sum((on & (k == 0)).to(tl.int32), 0)
    keep = on & (((rank < remaining) & real) | (k == 7))
    lens = tl.sum(tl.reshape(keep.to(tl.int32), (8, 8)), 1)
    upto = tl.cumsum(lens, 0)
    row = tl.arange(0, 8)
    total = tl.sum(lens, 0)
    tl.store(starts, 0)
    tl.store(starts + 1 + row, upto, row < BS)
    # Write selected rows directly. A separate, disjoint store clears any graph padding.
    offset = (upto - lens)[:, None] + row[None, :]
    indices = row[:, None] * 8 + row[None, :]
    tl.store(source + offset, indices, row[None, :] < lens[:, None])
    tl.store(source + i, 0, (i >= total) & (i < CAP))
    tl.store(live + i, i < total, i < CAP)
    if scatter is not None:
        tl.store(scatter + indices, tl.minimum(offset, CAP - 1), indices < BS * 8)


def predict(
    online,
    peak,
    sel,
    excl,
    valid,
    eligible,
    *,
    slots=None,
    top_k=None,
    temperature=None,
    active=None,
    single=None,
):
    bs = peak.shape[0]
    _predict[(1,)](
        peak,
        sel,
        excl,
        valid,
        eligible,
        online.params,
        online.features,
        online.surprise,
        online.logits,
        online.pred_a,
        online.has_q,
        bs,
        slots,
        top_k,
        temperature,
        active,
        single,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return online.pred_a[:bs]


def publish(pred, active, force, protect, layout):
    # Keep the exact FP32 product order used by the native torch implementation.
    survival = pred.clamp(1e-5, 1 - 1e-4).cumprod(1)
    _layout[(1,)](
        survival,
        active,
        force,
        layout.query_start_loc,
        layout.source_rows,
        layout.live_rows,
        layout.scatter_rows,
        pred.shape[0],
        layout.query_capacity,
        protect,
        num_warps=2,
    )


def supported(peak, sel, excl, valid, eligible, active, forced, layout):
    bs = peak.shape[0]
    if not (peak.is_cuda and 0 < bs <= 8 and peak.shape == (bs, 7)):
        return False
    if layout is not None and not (bs <= layout.query_capacity <= 8 * bs):
        return False
    return (
        all(x.dtype == torch.float32 and x.is_contiguous() for x in (peak, sel, excl))
        and all(x.is_contiguous() for x in (valid, eligible, active))
        and (forced is None or forced.is_contiguous())
    )


def prepare_dense(state, q, slots, tokens, pools, buffers, layout):
    """Fuse dense validity and eligibility into the W8 score kernel."""
    bs = slots.numel()
    if not (
        0 < bs <= 8 and q.ndim == 3 and q.shape[1] == 8 and q.dtype == torch.float32
    ):
        return False
    active = (
        buffers.active_request_mask_buf if state.uses_input_mask else state.active
    )[:bs]
    single = (
        buffers.force_single_token_verify_buf[:bs] if state.uses_input_mask else None
    )
    if not all(
        x is None or (x.ndim == 1 and x.is_contiguous() and x.device == q.device)
        for x in (
            slots,
            pools.top_k,
            pools.temperature,
            active,
            single,
            state.force_full_width,
        )
    ):
        return False
    if layout is not None and not (bs <= layout.query_capacity <= 8 * bs):
        return False
    from tokenspeed_kernel.ops.sampling.packed_verify import proposal_row_maxima

    peak, sel = proposal_row_maxima(q, slots, tokens)
    pred = predict(
        state.online,
        peak,
        sel,
        None,
        None,
        None,
        slots=slots,
        top_k=pools.top_k,
        temperature=pools.temperature,
        active=active,
        single=single,
    )
    if layout is not None:
        publish(pred, active, state.force_full_width, state.protect_first_draft, layout)
    return True
