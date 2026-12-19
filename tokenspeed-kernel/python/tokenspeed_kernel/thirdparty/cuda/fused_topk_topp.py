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

"""Fused TopK + TopP renormalization kernel wrapper.

Matches the result of flashinfer's ``top_k_renorm_prob`` followed by
``top_p_renorm_prob(..., is_deterministic=True)`` in one launch sequence.
"""

import functools

import torch
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cuda._prebuilt import load_prebuilt_library


@functools.cache
def _load_fused_topk_topp_module():
    return load_prebuilt_library("fused_topk_topp")


# Persistent per-device side streams used to overlap the top-p radix with the
# top-k radix on the main stream. Streams must be pre-created OUTSIDE CUDA
# graph capture (cudaStreamCreate is illegal inside capture), so callers that
# replay the kernel from a captured graph have to register them up front via
# ``prepare_for_device`` — typically from the sampling backend's ``__init__``.
_side_streams: dict[torch.device, torch.cuda.Stream] = {}
# Side streams of renorms captured into CUDA-graph conditional bodies, created
# with the ones above. A side stream that joined the enclosing capture stays in
# that capture sequence, and each conditional body is a capture sequence of its
# own, so the two kinds of call never share a side stream.
_conditional_body_side_streams: dict[torch.device, torch.cuda.Stream] = {}


def prepare_for_device(device: torch.device | str | int) -> None:
    """Pre-create the side streams used by ``fused_topk_topp_renorm``.

    Idempotent. Must be called for the device before the first invocation that
    happens inside a CUDA graph capture region, so the stream handles are
    stable across the captured replays.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return
    for streams in (_side_streams, _conditional_body_side_streams):
        if device not in streams:
            streams[device] = torch.cuda.Stream(device=device)


def _get_side_stream_handle(device: torch.device, *, conditional_body: bool) -> int:
    """Return the raw ``cudaStream_t`` of one of the device's side streams.

    The streams are created on first use outside a capture region.

    Args:
        device: CUDA device the renorm runs on.
        conditional_body: Whether to return the stream reserved for calls
            captured into CUDA-graph conditional bodies.

    Returns:
        The stream handle as an int64, or 0 to signal "no side stream" when
        the stream would have to be created inside a capture.
    """
    streams = _conditional_body_side_streams if conditional_body else _side_streams
    stream = streams.get(device)
    if stream is not None:
        return int(stream.cuda_stream)
    if torch.cuda.is_current_stream_capturing():
        return 0
    prepare_for_device(device)
    return int(streams[device].cuda_stream)


def fused_topk_topp_workspace_size(batch_size: int, vocab_size: int) -> int:
    """Workspace size (in bytes) required by ``fused_topk_topp_renorm``."""
    return int(
        _load_fused_topk_topp_module().fused_topk_topp_workspace_size(
            int(batch_size), int(vocab_size)
        )
    )


def _launch_fused_topk_topp_renorm(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    workspace: torch.Tensor | None,
    out: torch.Tensor | None,
    enable_pdl: bool | None,
    *,
    in_place_skip: bool,
    conditional_body: bool,
) -> torch.Tensor:
    """Launch fused TopK + TopP renormalization on the selected side stream.

    Args:
        probs: ``[bs, V]`` float32 softmax probabilities.
        top_ks: ``[bs]`` int32 top-k limits or ``1 << 30`` for top-p only.
        top_ps: ``[bs]`` float32 top-p limits in ``(0, 1]``.
        workspace: Optional pre-allocated uint8 scratch buffer.
        out: Optional pre-allocated ``[bs, V]`` float32 output tensor.
        enable_pdl: Whether to enable PDL; ``None`` uses the platform default.
        in_place_skip: Whether to renormalize ``probs`` in place while skipping
            greedy rows and rows that cut nothing.
        conditional_body: Whether to use the side stream reserved for
            CUDA-graph conditional bodies.

    Returns:
        ``[bs, V]`` float32 renormalized probabilities (``out`` when given, or
        ``probs`` under ``in_place_skip``).
    """
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    if out is None:
        out = probs if in_place_skip else torch.empty_like(probs)
    if workspace is None:
        ws_bytes = fused_topk_topp_workspace_size(probs.size(0), probs.size(1))
        workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=probs.device)
    side_handle = _get_side_stream_handle(
        probs.device, conditional_body=conditional_body
    )
    _load_fused_topk_topp_module().fused_topk_topp_renorm(
        probs,
        top_ks,
        top_ps,
        out,
        workspace,
        side_handle,
        enable_pdl,
        in_place_skip,
    )
    return out


def fused_topk_topp_renorm(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    workspace: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    enable_pdl: bool | None = None,
    *,
    in_place_skip: bool,
) -> torch.Tensor:
    """Fused TopK + TopP renormalization on the ordinary side stream.

    Args:
        probs:  ``[bs, V]`` float32, softmax'd probabilities.
        top_ks: ``[bs]`` int32. K in ``[1, V)`` plus the sentinel ``K = 1 << 30``
                which routes the row through the radix top-p path.
        top_ps: ``[bs]`` float32. P in ``(0, 1]``.
        workspace: optional pre-allocated uint8 scratch buffer; if omitted, a
                   fresh one is allocated via the CUDA caching allocator.
        out: optional pre-allocated ``[bs, V]`` float32 output; if omitted, a
             fresh one is allocated.
        enable_pdl: whether to use Programmatic Dependent Launch attributes.
                    ``None`` uses the global platform default.
        in_place_skip: renormalize ``probs`` in place (``out`` None or
            ``probs``), neither reading nor writing greedy rows (top-k 1) and
            rows that cut nothing (top-k off, top-p >= 1); False writes every
            row to ``out``: greedy rows one-hot, uncut rows renormalized.
            Uncut rows skip radix selection in both modes; False retains
            the apply stage's FP32 reduction and normalization rounding.

    Returns:
        ``[bs, V]`` float32. Non-kept positions are 0; kept positions are
        renormalized so each row sums to 1.
    """
    return _launch_fused_topk_topp_renorm(
        probs,
        top_ks,
        top_ps,
        workspace,
        out,
        enable_pdl,
        in_place_skip=in_place_skip,
        conditional_body=False,
    )


def fused_topk_topp_renorm_in_conditional(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    workspace: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    enable_pdl: bool | None = None,
    *,
    in_place_skip: bool,
) -> torch.Tensor:
    """Fused TopK + TopP renormalization for CUDA-graph conditional bodies.

    Uses the per-device side stream reserved for conditional bodies so the
    top-p radix never joins a capture sequence other than the body's.

    Args:
        probs: ``[bs, V]`` float32 softmax probabilities.
        top_ks: ``[bs]`` int32. K in ``[1, V)`` or the sentinel ``1 << 30``
            for the radix top-p path.
        top_ps: ``[bs]`` float32. P in ``(0, 1]``.
        workspace: Optional pre-allocated uint8 scratch buffer; if omitted, a
            fresh one is allocated via the CUDA caching allocator.
        out: Optional pre-allocated ``[bs, V]`` float32 output; if omitted,
            ``probs`` is used under ``in_place_skip`` or a fresh tensor is
            allocated.
        enable_pdl: Whether to use Programmatic Dependent Launch attributes;
            ``None`` uses the global platform default.
        in_place_skip: Renormalize ``probs`` in place while leaving greedy
            rows (top-k 1) and rows that cut nothing unread and unwritten;
            False writes every row to ``out``.

    Returns:
        ``[bs, V]`` float32 renormalized probabilities.
    """
    return _launch_fused_topk_topp_renorm(
        probs,
        top_ks,
        top_ps,
        workspace,
        out,
        enable_pdl,
        in_place_skip=in_place_skip,
        conditional_body=True,
    )
