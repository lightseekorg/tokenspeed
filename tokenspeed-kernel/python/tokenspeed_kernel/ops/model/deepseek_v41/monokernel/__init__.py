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

"""DeepSeek V4.1 decode monokernels (``docs/design/monokernel.md``).

The FFN launch runs a decoder layer's FFN half as one persistent launch a
tensor-parallel rank: the attention output's all-reduce, the attention
sublayer's mHC post, the FFN sublayer's mixes and norm, the router, the
shared and routed experts and the MoE output's all-reduce. The runtime packs
a layer once after loading (:func:`prepare_deepseek_v41_ffn`) and runs it each
decode step (:func:`deepseek_v41_ffn_decode`). The prepare function returns
None when no kernel of this platform serves the layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "FusedFfnLayer",
    "deepseek_v41_ffn_compile",
    "deepseek_v41_ffn_decode",
    "prepare_deepseek_v41_ffn",
]


@dataclass(frozen=True)
class FusedFfnLayer:
    """A decoder layer's FFN half packed for its monokernel.

    Attributes:
        decode: The selected launch kernel.
        compile: The selected compile-only kernel (same arguments).
        weights: The kernel's packed operands (opaque to the caller).
        scratch_pairs: int64 mailbox pairs the widest launch needs, on the
            TP group's symmetric heap. One buffer serves every layer.
        max_rows: The most token rows a launch serves.
    """

    decode: Any
    compile: Any
    weights: Any
    scratch_pairs: int
    max_rows: int


def _select(mode: str, max_rows: int, override: str | None):
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    return select_kernel(
        "monokernel", mode, signature, traits={"rows": max_rows}, override=override
    )


def prepare_deepseek_v41_ffn(
    *,
    max_rows: int,
    tensors: dict[str, Any],
    world: int,
    override: str | None = None,
) -> FusedFfnLayer | None:
    """Pack a DeepSeek V4.1 decoder layer's FFN half for its monokernel.

    Args:
        max_rows: The most token rows a decode step will launch it with.
        tensors: The layer's weights by role, as the regular path holds them:

            * ``hc_fn``, ``hc_scale``, ``hc_base``: the FFN sublayer's mHC
              mixing projection (FP32 ``[24, 4 H]``), scales ``[3]`` and
              biases ``[24]``;
            * ``norm``: the FFN norm's BF16 weight ``[H]``;
            * ``gate``: the router's BF16 weight ``[E, H]``; ``bias``: its
              FP32 ``e_score_correction_bias`` ``[E]``;
            * ``shared``: the shared expert's E4M3 ``gate_up`` ``[2 I, H]``
              and UE8M0 scales ``[2 I, H / 32]``, its ``down`` ``[H, I]`` and
              scales ``[H, I / 32]`` (this rank's ``I``);
            * ``experts``: the routed experts' MoE layer (its gfx950 Gluon
              MXFP4 weights, read in place);
            * ``constants``: ``rms_eps``, ``hc_eps``, ``sinkhorn_iters``,
              ``routed_scale``, ``swiglu`` (``(alpha, limit, beta)``) and
              ``top_k``, checked against the kernel's.
        world: Ranks of the tensor-parallel group.
        override: Optional registered kernel name to force.

    Returns:
        The packed layer, or None when no monokernel serves it here.
    """
    try:
        prepare = _select("deepseek_v41_ffn_prepare", max_rows, override)
        decode = _select("deepseek_v41_ffn_decode", max_rows, override)
        compile_ = _select("deepseek_v41_ffn_compile", max_rows, override)
    except NoKernelFoundError:
        if override is not None:
            raise
        return None
    packed = prepare(tensors=tensors, max_rows=max_rows, world=world)
    if packed is None:
        return None
    weights, scratch_pairs = packed
    return FusedFfnLayer(
        decode=decode,
        compile=compile_,
        weights=weights,
        scratch_pairs=scratch_pairs,
        max_rows=max_rows,
    )


def deepseek_v41_ffn_decode(
    layer: FusedFfnLayer,
    *,
    attn_part: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    residual_out: torch.Tensor,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    out: torch.Tensor,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer_index: int,
    parity: int,
    bases: torch.Tensor,
    rank: int,
) -> None:
    """One decode step of a packed layer's FFN half (every rank of the TP
    group runs it at once).

    Args:
        layer: From :func:`prepare_deepseek_v41_ffn`.
        attn_part: This rank's BF16 attention output partial ``[rows, H]``
            (``wo_b``'s output, not reduced); ``rows <= layer.max_rows``.
        residual: BF16 ``[rows, 4, H]`` residual streams entering the layer.
        post, comb, pre: The attention sublayer's FP32 mixes ``[rows, 4]``,
            ``[rows, 4, 4]`` (``[input stream, output stream]``), ``[rows,
            4]``.
        residual_out: BF16 ``[rows, 4, H]``: the streams after the attention
            sublayer's post.
        pre_out, post_out, comb_out: The FFN sublayer's mixes, as ``pre``,
            ``post``, ``comb``.
        out: BF16 ``[rows, H]``: the MoE output, all-reduced.
        scratch: int64 mailbox pairs on the TP group's symmetric heap, at least
            ``layer.scratch_pairs``. Nothing clears it.
        step: int32 ``[1]`` device step counter (moves once a forward).
        layer_index: The layer's launch slot, below 64.
        parity: The peer regions' copy: alternates from one launch to the
            next on every rank.
        bases: int64 ``[world]`` symmetric heap bases of the group.
        rank: This rank in the group.
    """
    layer.decode(
        weights=layer.weights,
        attn_part=attn_part,
        residual=residual,
        post=post,
        comb=comb,
        pre=pre,
        residual_out=residual_out,
        pre_out=pre_out,
        post_out=post_out,
        comb_out=comb_out,
        out=out,
        scratch=scratch,
        step=step,
        layer_index=layer_index,
        parity=parity,
        bases=bases,
        rank=rank,
    )


def deepseek_v41_ffn_compile(
    layer: FusedFfnLayer, rows: int, device: torch.device, rank: int
) -> None:
    """Compile rank ``rank``'s launch of ``rows`` rows without running it,
    so every rank holds its binary before the first launch that waits on the
    others."""
    layer.compile(weights=layer.weights, rows=rows, device=device, rank=rank)


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.model.deepseek_v41.monokernel.gluon  # noqa: E402,F401
