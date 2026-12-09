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

"""Qwen3.5 dense decode monokernels for Qwen3.8-27B (``README.md`` in this
package).

The runtime packs a layer once after weight loading
(:func:`prepare_qwen3_5_delta_layer`, :func:`prepare_qwen3_5_attention_layer`)
and runs it per step (:func:`qwen3_5_delta_layer_decode`,
:func:`qwen3_5_attention_layer_decode`). A prepare function returns None when
the platform has no monokernel for the layer's projection shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "FusedDecodeLayer",
    "prepare_qwen3_5_attention_layer",
    "prepare_qwen3_5_delta_layer",
    "qwen3_5_attention_layer_decode",
    "qwen3_5_delta_layer_decode",
]


@dataclass(frozen=True)
class FusedDecodeLayer:
    """A decoder layer packed for its monokernel.

    Attributes:
        decode: The selected kernel. The ``*_decode`` function calls it.
        weights: The kernel's packed weights (opaque to the caller).
        scratch_pairs: int64 mailbox pairs the kernel needs. One scratch
            buffer serves every layer of a step.
        workspace_bytes: Bytes of the zeroed uint8 workspace that every
            layer of a step shares.
        first_weights: The weights the launch reads first, for the launch
            before it to warm (``warm`` of the ``*_decode`` functions).
    """

    decode: Any
    weights: Any
    scratch_pairs: int
    workspace_bytes: int
    first_weights: torch.Tensor


def _prepare(kind: str, max_rows: int, tensors, override) -> FusedDecodeLayer | None:
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    try:
        prepare, decode = (
            select_kernel(
                "monokernel",
                f"{kind}_{mode}",
                signature,
                traits={"rows": max_rows},
                override=override,
            )
            for mode in ("prepare", "decode")
        )
    except NoKernelFoundError:
        if override is not None:
            raise
        return None
    packed = prepare(tensors=tensors)
    if packed is None:
        return None
    weights, scratch_pairs, workspace_bytes, first = packed
    return FusedDecodeLayer(decode, weights, scratch_pairs, workspace_bytes, first)


def prepare_qwen3_5_delta_layer(
    *, max_rows: int, tensors: dict[str, Any], override: str | None = None
) -> FusedDecodeLayer | None:
    """Pack a Qwen3.5 dense Gated DeltaNet decoder layer for its monokernel.

    Args:
        max_rows: The most token rows a decode step runs the layer with.
        tensors: The layer's weights by role: ``in_proj_qkvzba``,
            ``out_proj``, ``gate_up_proj`` and ``down_proj`` as checkpoint
            order MXFP4 ``(uint8 [N, K / 2] weight, UE8M0 [N, K / 32]
            scale)``, ``input_norm`` and ``post_attention_norm`` (Gemma
            weights), ``conv_w`` (BF16 ``[channels, width]``), FP32 ``a_log``
            and ``dt_bias``, and ``norm_w`` (the gated norm's weight).
        override: Optional registered kernel name to force.

    Returns:
        The packed layer, or None when no monokernel serves ``max_rows`` and
        these projection shapes here.
    """
    return _prepare("qwen3_5_delta_layer", max_rows, tensors, override)


def prepare_qwen3_5_attention_layer(
    *, max_rows: int, tensors: dict[str, Any], override: str | None = None
) -> FusedDecodeLayer | None:
    """Pack a Qwen3.5 dense full-attention decoder layer for its monokernel.

    Args:
        max_rows: As :func:`prepare_qwen3_5_delta_layer`.
        tensors: ``qkv_proj`` (per head ``[q | gate]``, then k and v),
            ``o_proj``, ``gate_up_proj`` and ``down_proj`` as MXFP4 pairs,
            the two layer norms, ``q_norm`` and ``k_norm`` (Gemma weights)
            and ``cos_sin`` (the FP32 ``[positions, rotary_dim]`` cos | sin
            table of the NeoX rotary embedding).
        override: Optional registered kernel name to force.

    Returns:
        As :func:`prepare_qwen3_5_delta_layer`.
    """
    return _prepare("qwen3_5_attention_layer", max_rows, tensors, override)


def qwen3_5_delta_layer_decode(
    layer: FusedDecodeLayer,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor,
    residual_out: torch.Tensor,
    *,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer_index: int,
    workspace: torch.Tensor,
    warm: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_in: torch.Tensor,
    state_out: torch.Tensor,
    eps: float,
) -> None:
    """One decode step of a packed Gated DeltaNet layer.

    Args:
        layer: From :func:`prepare_qwen3_5_delta_layer`.
        x, residual: The BF16 ``[rows, hidden]`` layer input and residual
            (``residual`` None for the first layer).
        out, residual_out: The layer's output and new residual.
        scratch: int64 mailbox scratch of at least ``layer.scratch_pairs``.
        step: int32 step counter that changes between steps (read on device).
        layer_index: Decoder layer index, below 64.
        workspace: Zeroed uint8 buffer of ``layer.workspace_bytes``.
        warm: The next launch's ``first_weights``.
        conv_state, ssm_state: The layer's state pools (pages first).
        state_in, state_out: int32 ``[rows]`` input and output state pages.
        eps: The RMS norms' epsilon.
    """
    layer.decode(
        layer.weights,
        x,
        residual,
        out,
        residual_out,
        scratch=scratch,
        step=step,
        layer=layer_index,
        buffer=workspace,
        next_proj=warm,
        conv_state=conv_state,
        ssm_state=ssm_state,
        state_in=state_in,
        state_out=state_out,
        eps=eps,
    )


def qwen3_5_attention_layer_decode(
    layer: FusedDecodeLayer,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor,
    residual_out: torch.Tensor,
    *,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer_index: int,
    workspace: torch.Tensor,
    warm: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cache_loc: torch.Tensor,
    eps: float,
) -> None:
    """One decode step of a packed full-attention layer.

    Args:
        layer: From :func:`prepare_qwen3_5_attention_layer`.
        x, residual, out, residual_out, scratch, step, layer_index, workspace,
            warm, eps: As :func:`qwen3_5_delta_layer_decode`'s.
        positions: int64 ``[rows]`` token positions.
        k_cache, v_cache: The layer's BF16 paged caches ``[pages,
            page_size, kv_heads, head_dim]``.
        page_table: int32 ``[rows, pages]`` page table.
        seq_lens: int32 ``[rows]`` lengths with the token.
        cache_loc: int64 ``[rows]`` slots the token's key and value go to.
    """
    layer.decode(
        layer.weights,
        x,
        residual,
        out,
        residual_out,
        scratch=scratch,
        step=step,
        layer=layer_index,
        buffer=workspace,
        next_proj=warm,
        positions=positions,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        seq_lens=seq_lens,
        cache_loc=cache_loc,
        eps=eps,
    )


import tokenspeed_kernel.ops.model.qwen3_5.monokernel.gluon  # noqa: E402,F401
