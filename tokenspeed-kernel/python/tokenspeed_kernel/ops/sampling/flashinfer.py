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

"""FlashInfer sampling kernels."""

from __future__ import annotations

from typing import Optional, Union

import torch
from tokenspeed_kernel.ops.sampling._deferred_target import DeferredTargetProbs
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.registry import error_fn
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_LARGE_VOCAB_TRITON_THRESHOLD = 24576
# At 32K the in-place verify path regresses filtered rows. Keep the usual
# softmax and out-of-place filter below the first larger measured vocabulary.
_IN_PLACE_VERIFY_MIN_VOCAB = 65536
_SUPPORTED_SOFTMAX_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_LARGE_VOCAB_SOFTMAX_SIGNATURES = {
    dtype: format_signature(logits=dense_tensor_format(dtype))
    for dtype in _SUPPORTED_SOFTMAX_DTYPES
}
_SPARSE_LARGE_VOCAB_SOFTMAX_SIGNATURE = format_signature(
    scores=dense_tensor_format(torch.float32)
)

min_p_sampling_from_probs = error_fn
softmax = error_fn
softmax_batch_invariant = error_fn
sparse_softmax_batch_invariant = error_fn
top_k_renorm_prob = error_fn
top_k_top_p_sampling_from_probs = error_fn
top_k_top_p_sampling_from_logits = error_fn
top_p_renorm_prob = error_fn
top_p_renorm_probs = error_fn

if current_platform().is_nvidia:
    try:
        from flashinfer.sampling import (
            min_p_sampling_from_probs,
            top_k_renorm_prob,
            top_k_top_p_sampling_from_logits,
            top_k_top_p_sampling_from_probs,
            top_p_renorm_prob,
            top_p_renorm_probs,
        )
    except ImportError:
        pass

    try:
        from tokenspeed_kernel.ops.sampling.triton import (
            large_vocab_softmax as _large_vocab_softmax_module,
        )
        from tokenspeed_kernel.thirdparty.cuda.flashinfer_softmax import (
            softmax as _cuda_softmax,
        )
        from tokenspeed_kernel.thirdparty.cuda.flashinfer_softmax import (
            sparse_softmax_batch_invariant as _cuda_sparse_softmax_batch_invariant,
        )
    except ImportError:
        pass
    else:
        del _large_vocab_softmax_module

        def softmax(
            logits: torch.Tensor,
            temperature: Optional[Union[float, torch.Tensor]] = None,
            enable_pdl: bool | None = None,
            skip_greedy_top_ks: torch.Tensor | None = None,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Compute FP32 ``softmax(logits / temperature)`` on CUDA.

            Vocabularies of at least 24,576 tokens dispatch through the kernel
            registry's ``large_vocab_softmax`` op (batch-invariant two-pass
            Triton); smaller vocabularies use the vendored CUDA kernel.
            """
            if not logits.is_cuda or logits.dim() != 2 or not logits.is_contiguous():
                raise ValueError("softmax expects contiguous 2D CUDA logits")
            if logits.dtype not in _SUPPORTED_SOFTMAX_DTYPES:
                raise ValueError(f"softmax: unsupported logits dtype {logits.dtype}")
            if isinstance(temperature, torch.Tensor):
                if (
                    not temperature.is_contiguous()
                    or temperature.dtype != torch.float32
                    or temperature.device != logits.device
                ):
                    raise ValueError(
                        "softmax temperature tensor must be contiguous fp32 on "
                        "the logits device"
                    )
                temp_arr: Optional[torch.Tensor] = temperature.view(-1)
                temp_val = 0.0
            else:
                temp_arr = None
                temp_val = 1.0 if temperature is None else float(temperature)

            if logits.shape[1] >= _LARGE_VOCAB_TRITON_THRESHOLD:
                resolved_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
                output = (
                    torch.empty_like(logits, dtype=torch.float32)
                    if out is None
                    else out
                )
                if (
                    not output.is_contiguous()
                    or output.dtype != torch.float32
                    or output.shape != logits.shape
                    or output.device != logits.device
                ):
                    raise ValueError(
                        f"softmax output must be contiguous fp32 matching "
                        f"{tuple(logits.shape)} on {logits.device}"
                    )
                if skip_greedy_top_ks is not None and (
                    not skip_greedy_top_ks.is_contiguous()
                    or skip_greedy_top_ks.dtype != torch.int32
                    or skip_greedy_top_ks.device != logits.device
                ):
                    raise ValueError(
                        "skip_greedy_top_ks must be contiguous int32 on the "
                        "logits device"
                    )
                kernel = select_kernel(
                    "sampling",
                    "large_vocab_softmax",
                    _LARGE_VOCAB_SOFTMAX_SIGNATURES[logits.dtype],
                )
                return kernel(
                    logits,
                    output,
                    temp_arr=temp_arr,
                    temp_val=float(temp_val),
                    skip_greedy_top_ks=skip_greedy_top_ks,
                    enable_pdl=resolved_pdl,
                )
            return _cuda_softmax(
                logits,
                temperature=temperature,
                enable_pdl=enable_pdl,
                skip_greedy_top_ks=skip_greedy_top_ks,
                out=out,
            )

        def softmax_batch_invariant(
            logits: torch.Tensor,
            *,
            temperature: torch.Tensor,
            enable_pdl: bool | None = None,
        ) -> torch.Tensor:
            """Normalize rows using the same reduction as a single request.

            Both the registered large-vocabulary Triton softmax (>= 24,576
            tokens) and the small-vocabulary CUDA kernel (< 24,576 tokens)
            reduce each row independently of batch size.
            """
            return softmax(logits, temperature=temperature, enable_pdl=enable_pdl)

        def sparse_softmax_batch_invariant(
            ids: torch.Tensor,
            scores: torch.Tensor,
            *,
            vocab_size: int,
            temperature: Optional[Union[float, torch.Tensor]] = None,
            enable_pdl: bool | None = None,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Normalize sparse ``[rows, K]`` candidate rows with the exact
            reduction order of :func:`softmax_batch_invariant`.

            Uses the registered ``sparse_large_vocab_softmax`` Triton kernel for
            vocabularies of at least 24,576 tokens (matching
            ``triton_large_vocab_softmax`` bit-for-bit) and the vendored CUDA
            ``sparse_softmax`` kernel for smaller vocabularies.
            """
            if not ids.is_cuda or ids.dim() != 2 or not ids.is_contiguous():
                raise ValueError(
                    "sparse_softmax_batch_invariant expects contiguous 2D CUDA ids"
                )
            if ids.dtype != torch.int32:
                raise ValueError(
                    f"sparse_softmax_batch_invariant ids must be int32, got {ids.dtype}"
                )
            if (
                not scores.is_cuda
                or scores.device != ids.device
                or scores.dim() != 2
                or not scores.is_contiguous()
                or scores.dtype != torch.float32
                or scores.shape != ids.shape
            ):
                raise ValueError(
                    "sparse_softmax_batch_invariant scores must be contiguous 2D FP32 "
                    f"matching {tuple(ids.shape)} on {ids.device}"
                )
            if vocab_size <= 0:
                raise ValueError(f"vocab_size must be positive, got {vocab_size}")
            if isinstance(temperature, torch.Tensor):
                if (
                    not temperature.is_contiguous()
                    or temperature.dtype != torch.float32
                    or temperature.device != ids.device
                ):
                    raise ValueError(
                        "sparse_softmax_batch_invariant temperature tensor must be "
                        "contiguous fp32 on the ids device"
                    )
                temp_arr: Optional[torch.Tensor] = temperature.view(-1)
                if temp_arr.numel() != scores.shape[0]:
                    raise ValueError(
                        f"temperature length {temp_arr.numel()} != rows {scores.shape[0]}"
                    )
                temp_val = 0.0
            else:
                temp_arr = None
                temp_val = 1.0 if temperature is None else float(temperature)

            if vocab_size >= _LARGE_VOCAB_TRITON_THRESHOLD:
                resolved_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
                output = (
                    torch.empty_like(scores, dtype=torch.float32)
                    if out is None
                    else out
                )
                kernel = select_kernel(
                    "sampling",
                    "sparse_large_vocab_softmax",
                    _SPARSE_LARGE_VOCAB_SOFTMAX_SIGNATURE,
                )
                return kernel(
                    ids,
                    scores,
                    output,
                    vocab_size=int(vocab_size),
                    temp_arr=temp_arr,
                    temp_val=float(temp_val),
                    enable_pdl=resolved_pdl,
                )
            return _cuda_sparse_softmax_batch_invariant(
                ids,
                scores,
                vocab_size=int(vocab_size),
                temperature=temperature,
                enable_pdl=enable_pdl,
                out=out,
            )


def try_verify_softmax(
    logits: torch.Tensor, temperatures: torch.Tensor, top_ks: torch.Tensor
) -> torch.Tensor | None:
    """Return large-vocabulary target probabilities with one-hot greedy rows.

    Args:
        logits: Contiguous CUDA verify logits of shape ``[rows, vocab]``.
        temperatures: Per-row FP32 temperatures.
        top_ks: Per-row int32 limits. A limit of one selects the first argmax.

    Returns:
        FP32 probabilities, or None when the regular softmax is required.
    """
    if (
        logits.shape[1] < _IN_PLACE_VERIFY_MIN_VOCAB
        or logits.dtype not in _SUPPORTED_SOFTMAX_DTYPES
    ):
        return None
    kernel = select_kernel(
        "sampling",
        "large_vocab_softmax",
        _LARGE_VOCAB_SOFTMAX_SIGNATURES[logits.dtype],
    )
    return kernel(
        logits,
        torch.empty_like(logits, dtype=torch.float32),
        temp_arr=temperatures,
        temp_val=0.0,
        skip_greedy_top_ks=None,
        verify_top_ks=top_ks,
        enable_pdl=pdl_enabled(),
    )


def verify_softmax_deferred_supports(logits: torch.Tensor) -> bool:
    """Return whether ``try_verify_softmax_deferred`` accepts ``logits``.

    Args:
        logits: Verify logits tensor to inspect.

    Returns:
        True when ``logits`` is a contiguous 2D CUDA FP16/BF16/FP32 tensor
        with vocabulary width at least ``_IN_PLACE_VERIFY_MIN_VOCAB``.
    """
    return (
        logits.is_cuda
        and logits.ndim == 2
        and logits.is_contiguous()
        and logits.shape[1] >= _IN_PLACE_VERIFY_MIN_VOCAB
        and logits.dtype in _SUPPORTED_SOFTMAX_DTYPES
    )


def try_verify_softmax_deferred(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> tuple[torch.Tensor, DeferredTargetProbs] | None:
    """Return filtered-only target probabilities plus deferred descriptors.

    Greedy rows (``top_k == 1``) and uncut stochastic rows (``top_k > 128``
    and ``top_p >= 1.0``) skip writing full FP32 probability rows in pass 2;
    only filtered rows are written into the returned probability tensor for
    in-place Top-K/Top-P renormalization.

    Args:
        logits: Contiguous 2D CUDA verify logits of shape ``[rows, vocab]``.
        temperatures: Contiguous 1D FP32 per-row temperatures ``[rows]``.
        top_ks: Contiguous 1D int32 per-row top-k limits ``[rows]``.
        top_ps: Contiguous 1D FP32 per-row top-p thresholds ``[rows]``.

    Returns:
        ``(probs, deferred)`` where ``probs`` holds materialized FP32 softmax
        rows for filtered rows only and ``deferred`` carries per-row
        descriptors for uncut and greedy rows, or ``None`` when the regular
        materialized path is required.
    """
    if not verify_softmax_deferred_supports(logits):
        return None
    kernel = select_kernel(
        "sampling",
        "large_vocab_softmax_deferred",
        _LARGE_VOCAB_SOFTMAX_SIGNATURES[logits.dtype],
    )
    return kernel(
        logits,
        torch.empty_like(logits, dtype=torch.float32),
        temp_arr=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=pdl_enabled(),
    )


def try_verify_softmax_deferred_uncut(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> tuple[torch.Tensor, DeferredTargetProbs] | None:
    """Return deferred target descriptors when every row is greedy or uncut.

    Launches only tile 0 per row in pass 2 without materializing any FP32
    probability row, allowing uncut batches to skip ``fused_topk_topp_renorm``.

    Args:
        logits: Contiguous 2D CUDA verify logits of shape ``[rows, vocab]``.
        temperatures: Contiguous 1D FP32 per-row temperatures ``[rows]``.
        top_ks: Contiguous 1D int32 per-row top-k limits ``[rows]``.
        top_ps: Contiguous 1D FP32 per-row top-p thresholds ``[rows]``.

    Returns:
        ``(probs, deferred)`` with uninitialized ``probs`` matching the
        downstream shape contract and populated ``deferred`` descriptors, or
        ``None`` when the regular path is required.
    """
    if not verify_softmax_deferred_supports(logits):
        return None
    kernel = select_kernel(
        "sampling",
        "large_vocab_softmax_deferred_uncut",
        _LARGE_VOCAB_SOFTMAX_SIGNATURES[logits.dtype],
    )
    return kernel(
        logits,
        torch.empty_like(logits, dtype=torch.float32),
        temp_arr=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=pdl_enabled(),
    )


__all__ = [
    "DeferredTargetProbs",
    "min_p_sampling_from_probs",
    "softmax",
    "softmax_batch_invariant",
    "sparse_softmax_batch_invariant",
    "top_k_renorm_prob",
    "top_k_top_p_sampling_from_logits",
    "top_k_top_p_sampling_from_probs",
    "top_p_renorm_prob",
    "top_p_renorm_probs",
    "try_verify_softmax",
    "try_verify_softmax_deferred",
    "try_verify_softmax_deferred_uncut",
    "verify_softmax_deferred_supports",
]
