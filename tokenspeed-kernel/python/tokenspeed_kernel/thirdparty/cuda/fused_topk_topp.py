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

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cuda._prebuilt import load_prebuilt_library

_logger = logging.getLogger(__name__)

# Process-wide one-shot flag so conditional CUDA-graph IF-node availability is
# logged once per worker instead of once per captured graph.
_if_node_capability_logged: bool = False

# Persistent per-device side streams used to overlap the top-p radix with the
# top-k radix on the main stream. Streams must be pre-created OUTSIDE CUDA
# graph capture (cudaStreamCreate is illegal inside capture), so callers that
# replay the kernel from a captured graph have to register them up front via
# ``prepare_for_device`` — typically from the sampling backend's ``__init__``.
_side_streams: dict[torch.device, torch.cuda.Stream] = globals().setdefault(
    "_side_streams", {}
)

# Context-local override keeping fused_topk_topp_renorm on the caller's stream
# inside CUDA graph conditional nodes (begin_capture_to_if_node), where forking
# onto a side stream already captured by the enclosing graph fails capture.
_single_stream_override: ContextVar[bool] = globals().setdefault(
    "_single_stream_override",
    ContextVar("fused_topk_topp_single_stream", default=False),
)


@contextmanager
def single_stream_fused_topk_topp() -> Iterator[None]:
    """Keep fused_topk_topp_renorm on the caller's CUDA stream in this scope.

    CUDA graph conditional-node capture (``begin_capture_to_if_node``) cannot
    fork onto a side stream that is already captured into the enclosing graph.
    While active, ``_get_side_stream_handle`` returns ``0`` so
    ``fused_topk_topp_renorm`` runs single-stream on the active stream without
    modifying ``_side_streams``.

    Yields:
        None. Restores the previous stream-selection mode on exit.
    """
    token = _single_stream_override.set(True)
    try:
        yield
    finally:
        _single_stream_override.reset(token)


def capturing_cuda_graph_for_if_node(
    device: torch.device,
) -> torch.cuda.CUDAGraph | None:
    """Return the capturing CUDA graph if native IF nodes are available.

    Queries capture state on ``device`` and logs once per process whether
    native NVIDIA CUDA 12.4+ conditional IF-node capture is active.

    Args:
        device: Accelerator device executing the conditional region.

    Returns:
        Active ``torch.cuda.CUDAGraph`` when capturing on NVIDIA CUDA 12.4+
        with PyTorch conditional-node support, or ``None`` otherwise.
    """
    global _if_node_capability_logged
    if device.type != "cuda" or torch.version.hip is not None:
        return None
    cuda_ver = torch.version.cuda
    if cuda_ver is None:
        return None
    parts = cuda_ver.split(".")
    if len(parts) < 2 or (int(parts[0]), int(parts[1])) < (12, 4):
        return None
    try:
        get_graph = torch.cuda.CUDAGraph.get_currently_capturing_graph
        _ = torch.cuda.CUDAGraph.begin_capture_to_if_node
        _ = torch.cuda.CUDAGraph.end_capture_to_conditional_node
    except AttributeError:
        if not _if_node_capability_logged:
            _if_node_capability_logged = True
            _logger.info(
                "PyTorch CUDA graph conditional IF-node API unavailable; "
                "capturing unconditional filter path."
            )
        return None
    if device.index is not None:
        with torch.cuda.device(device):
            capturing = torch.cuda.is_current_stream_capturing()
            graph = get_graph() if capturing else None
    else:
        capturing = torch.cuda.is_current_stream_capturing()
        graph = get_graph() if capturing else None
    if graph is not None and not _if_node_capability_logged:
        _if_node_capability_logged = True
        _logger.info(
            "Enabled native CUDA graph conditional IF-node capture for "
            f"CUDA {cuda_ver}."
        )
    return graph


def prepare_for_device(device: torch.device | str | int) -> None:
    """Pre-create the side stream used by ``fused_topk_topp_renorm`` for the
    given device. Idempotent. Must be called before the first invocation that
    happens inside a CUDA graph capture region, so the stream handle is stable
    across the captured replays.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return
    if device not in _side_streams:
        _side_streams[device] = torch.cuda.Stream(device=device)


def _get_side_stream_handle(device: torch.device) -> int:
    """Return the raw ``cudaStream_t`` handle for the device's side stream.

    Creates the side stream lazily when not currently inside a capture region.

    Args:
        device: CUDA device whose side stream handle should be fetched.

    Returns:
        Raw ``cudaStream_t`` integer handle, or ``0`` when
        ``single_stream_fused_topk_topp`` is active or when creating a new
        stream would occur inside CUDA graph capture.
    """
    if _single_stream_override.get():
        return 0
    stream = _side_streams.get(device)
    if stream is not None:
        return int(stream.cuda_stream)
    if torch.cuda.is_current_stream_capturing():
        return 0
    prepare_for_device(device)
    return int(_side_streams[device].cuda_stream)


def fused_topk_topp_workspace_size(batch_size: int, vocab_size: int) -> int:
    """Workspace size (in bytes) required by ``fused_topk_topp_renorm``."""
    return int(
        load_prebuilt_library("fused_topk_topp").fused_topk_topp_workspace_size(
            int(batch_size), int(vocab_size)
        )
    )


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
    """Fused TopK + TopP renormalization.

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
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    if out is None:
        out = probs if in_place_skip else torch.empty_like(probs)
    if workspace is None:
        ws_bytes = fused_topk_topp_workspace_size(probs.size(0), probs.size(1))
        workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=probs.device)
    side_handle = _get_side_stream_handle(probs.device)
    load_prebuilt_library("fused_topk_topp").fused_topk_topp_renorm(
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
