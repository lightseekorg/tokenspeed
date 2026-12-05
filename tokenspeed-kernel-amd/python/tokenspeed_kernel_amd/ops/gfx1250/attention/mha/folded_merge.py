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

"""Key-split merge of the folded Triton MHA decode on GFX1250."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

cdna5 = gl.amd.cdna5


@gluon.jit(do_not_specialize=["kv_splits"])
def gluon_mha_folded_merge_gfx1250(
    mid_o,
    mid_lse,
    out,
    lse_out,
    sinks,
    kv_splits,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_lse_b,
    stride_lse_h,
    stride_ob,
    stride_oh,
    MAX_SPLITS: gl.constexpr,
    BLOCK_DV: gl.constexpr,
    Lv: gl.constexpr,
    HAS_SINK: gl.constexpr,
    RETURN_LSE: gl.constexpr,
):
    """Merge one (query row, head)'s key-split partials by their base-2
    log-sum-exp; a row with no key in reach gets a zero output and ``-inf``.

    Every split's log-sum-exp loads in one round trip and every live split's
    partial in a second, where a loop over the splits waits on each in turn.
    """
    row = gl.program_id(0).to(gl.int64)
    head = gl.program_id(1)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, BLOCK_DV // 32], [1, 32], [gl.num_warps(), 1], [1, 0]
    )
    splits = gl.arange(0, MAX_SPLITS, layout=gl.SliceLayout(1, layout))
    dims = gl.arange(0, BLOCK_DV, layout=gl.SliceLayout(0, layout))
    lse = cdna5.buffer_load(
        mid_lse + row * stride_lse_b + head * stride_lse_h,
        splits,
        mask=splits < kv_splits,
        other=float("-inf"),
    )
    e_max = gl.max(lse, axis=0)
    live = lse > float("-inf")
    weight = gl.where(
        live, gl.exp2(lse - gl.where(e_max == float("-inf"), 0.0, e_max)), 0.0
    )
    part = cdna5.buffer_load(
        mid_o + row * stride_mid_ob + head * stride_mid_oh,
        splits[:, None] * stride_mid_os + dims[None, :],
        mask=live[:, None] & (dims[None, :] < Lv),
        other=0.0,
    )
    acc = gl.sum(weight[:, None] * part, axis=0)
    e_sum = gl.sum(weight, axis=0)
    if HAS_SINK:
        # Sinks are natural-log logits.
        sink = gl.load(sinks + head).to(gl.float32) * 1.4426950408889634
        sink_max = gl.maximum(e_max, sink)
        acc = acc * gl.exp2(e_max - sink_max)
        e_sum = e_sum * gl.exp2(e_max - sink_max) + gl.exp2(sink - sink_max)
        e_max = sink_max
    has_keys = e_sum > 0.0
    cdna5.buffer_store(
        gl.where(has_keys, acc / gl.where(has_keys, e_sum, 1.0), 0.0).to(
            out.dtype.element_ty
        ),
        out + row * stride_ob + head * stride_oh,
        dims,
        mask=dims < Lv,
    )
    if RETURN_LSE:
        gl.store(
            lse_out + row * gl.num_programs(1) + head,
            gl.where(
                has_keys,
                (e_max + gl.log2(gl.where(has_keys, e_sum, 1.0))) * 0.6931471805599453,
                -float("inf"),
            ),
        )


def launch_gluon_mha_folded_merge_gfx1250(
    att_out: torch.Tensor,
    att_lse: torch.Tensor,
    o: torch.Tensor,
    lse_out: torch.Tensor | None,
    sinks: torch.Tensor | None,
    kv_splits: int,
) -> None:
    """Merge ``att_out`` ``[rows, heads, splits, Lv]`` FP32 partials and their
    ``att_lse`` ``[rows, heads, max_splits]`` base-2 log-sum-exps into ``o``
    ``[rows, heads, Lv]`` (and the natural-log ``lse_out`` ``[rows, heads]``)."""
    rows, heads, _, lv = att_out.shape
    if rows == 0:
        return
    gluon_mha_folded_merge_gfx1250[(rows, heads)](
        att_out,
        att_lse,
        o,
        o if lse_out is None else lse_out,
        o if sinks is None else sinks,
        kv_splits,
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_lse.stride(0),
        att_lse.stride(1),
        o.stride(0),
        o.stride(1),
        MAX_SPLITS=att_lse.shape[2],
        BLOCK_DV=triton.next_power_of_2(lv),
        Lv=lv,
        HAS_SINK=sinks is not None,
        RETURN_LSE=lse_out is not None,
        num_warps=4,
    )


__all__ = ["launch_gluon_mha_folded_merge_gfx1250"]
