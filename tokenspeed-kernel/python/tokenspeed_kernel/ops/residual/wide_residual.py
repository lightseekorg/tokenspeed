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

"""Wide residual stream operator entry points.

Wide residuals carry ``num_streams`` parallel residual streams packed along the
last dimension as ``[..., num_streams * hidden_size]`` (typically BF16 streams
with FP32 internal math):

- ``init`` repeats token embeddings ``num_streams`` times across streams.
- ``read`` computes ``sum_s sigmoid(read_logit[s]) * X_s`` in FP32, optionally
  rounding to ``norm_weight.dtype`` and applying RMSNorm.
- ``write`` computes ``X_s <- (1 - max_forget * sigmoid(-retention_logit[s])) * X_s
  + 2 * sigmoid(write_logit[s]) * U`` in FP32 and rounds back to ``streams.dtype``.
- ``write_read`` fuses a write (with optional ``extra_update`` added to ``U``)
  with one or two reads (each with optional RMSNorm) in a single launch.
- ``readout`` performs the final sigmoid-weighted mix followed by final RMSNorm.
"""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_format_signature

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _as_2d_rows(
    tensor: torch.Tensor, name: str
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Return a 2D ``[rows, width]`` view (preserving 2D row stride) and leading shape."""
    if tensor.ndim < 2:
        raise ValueError(
            f"{name} must have at least 2 dimensions [..., width], got {tuple(tensor.shape)}"
        )
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must be contiguous along the last dimension, got stride {tensor.stride()}"
        )
    leading = tuple(tensor.shape[:-1])
    if tensor.ndim == 2:
        return tensor, leading
    flat = tensor.reshape(-1, tensor.shape[-1])
    if flat.stride(-1) != 1:
        raise ValueError(
            f"{name} must have unit last-dimension stride after flattening"
        )
    return flat, leading


def _validate_gpu_float(tensor: torch.Tensor, name: str, device: torch.device) -> None:
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a GPU tensor")
    if tensor.device != device:
        raise ValueError(
            f"{name} device ({tensor.device}) must match streams device ({device})"
        )
    if tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"{name} dtype must be float16, bfloat16, or float32, got {tensor.dtype}"
        )


def _validate_logit(
    logit: torch.Tensor, num_streams: int, name: str, device: torch.device
) -> None:
    _validate_gpu_float(logit, name, device)
    if logit.ndim != 1 or logit.shape[0] != num_streams or not logit.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous with shape ({num_streams},), got "
            f"{tuple(logit.shape)} stride={logit.stride()}"
        )


def _validate_norm(
    norm_weight: torch.Tensor | None,
    eps: float | None,
    hidden_size: int,
    name: str,
    device: torch.device,
) -> None:
    if (norm_weight is None) != (eps is None):
        raise ValueError(
            f"{name} and its eps must be provided together or both be None"
        )
    if norm_weight is None:
        return
    assert eps is not None
    _validate_gpu_float(norm_weight, name, device)
    if (
        norm_weight.ndim != 1
        or norm_weight.shape[0] != hidden_size
        or not norm_weight.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous with shape ({hidden_size},), got "
            f"{tuple(norm_weight.shape)} stride={norm_weight.stride()}"
        )
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"RMSNorm eps must be finite and positive, got {eps}")


def _validate_max_forget(max_forget: float) -> None:
    # Above 1 the retention 1 - max_forget * sigmoid(-logit) can go negative.
    if not 0.0 <= max_forget <= 1.0:
        raise ValueError(f"max_forget must be in [0, 1], got {max_forget}")


def wide_residual_init(
    hidden_states: torch.Tensor,
    num_streams: int,
    *,
    output_dtype: torch.dtype | None = None,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Initialize wide residual streams by repeating ``hidden_states`` across streams.

    Args:
        hidden_states: GPU token embeddings shaped ``[..., hidden_size]`` with
            unit last-dimension stride.
        num_streams: Positive number of residual streams to replicate.
        output_dtype: Optional stream storage dtype (``float16``, ``bfloat16``,
            or ``float32``). Defaults to ``hidden_states.dtype``.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        Contiguous tensor shaped ``[..., num_streams * hidden_size]`` with dtype
        ``output_dtype`` (or ``hidden_states.dtype`` when omitted).
    """
    if num_streams < 1:
        raise ValueError(f"num_streams must be positive, got {num_streams}")
    flat, leading = _as_2d_rows(hidden_states, "hidden_states")
    _validate_gpu_float(flat, "hidden_states", flat.device)
    hidden_size = int(flat.shape[1])
    if hidden_size < 1:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    resolved_dtype = flat.dtype if output_dtype is None else output_dtype
    if resolved_dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"output_dtype must be float16, bfloat16, or float32, got {resolved_dtype}"
        )

    rows = int(flat.shape[0])
    if rows == 0:
        return flat.new_empty(
            (*leading, num_streams * hidden_size), dtype=resolved_dtype
        )

    traits = {
        "num_tokens": rows,
        "num_streams": num_streams,
        "hidden_size": hidden_size,
    }
    signature = dense_format_signature(("hidden_states",), (flat.dtype,))
    kernel = select_kernel(
        "residual",
        "wide_residual_init",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "wide_residual_init", kernel.name, flat.dtype, traits
    )
    with kernel_scope(
        "residual",
        "wide_residual_init",
        flat.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        result = kernel(flat, num_streams, resolved_dtype)
    return result.reshape(*leading, num_streams * hidden_size)


def wide_residual_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None,
    eps: float | None,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Mix wide residual streams with sigmoid weights and optional RMSNorm.

    Computes ``mix = sum_s sigmoid(read_logit[s]) * X_s`` in FP32. When
    ``norm_weight`` is provided, ``mix`` is rounded to ``norm_weight.dtype``
    before applying RMSNorm in FP32 and storing in ``norm_weight.dtype``;
    otherwise ``mix`` is stored in ``streams.dtype``.

    Args:
        streams: GPU residual streams shaped ``[..., num_streams * hidden_size]``.
        read_logit: Contiguous 1D read logits shaped ``[num_streams]``.
        norm_weight: Optional contiguous 1D RMSNorm weight ``[hidden_size]``.
            Pass ``None`` to skip RMSNorm.
        eps: Positive finite RMSNorm epsilon; required when ``norm_weight`` is
            not ``None`` and must be ``None`` otherwise.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        Contiguous tensor shaped ``[..., hidden_size]`` in ``norm_weight.dtype``
        when normalized, or ``streams.dtype`` otherwise.
    """
    flat, leading = _as_2d_rows(streams, "streams")
    _validate_gpu_float(flat, "streams", flat.device)
    if read_logit.ndim != 1 or read_logit.shape[0] < 1:
        raise ValueError(
            f"read_logit must be 1D with positive length, got {tuple(read_logit.shape)}"
        )
    num_streams = int(read_logit.shape[0])
    _validate_logit(read_logit, num_streams, "read_logit", flat.device)
    width = int(flat.shape[1])
    if width == 0 or width % num_streams != 0:
        raise ValueError(
            f"streams width ({width}) must be a positive multiple of num_streams ({num_streams})"
        )
    hidden_size = width // num_streams
    _validate_norm(norm_weight, eps, hidden_size, "norm_weight", flat.device)

    rows = int(flat.shape[0])
    out_dtype = norm_weight.dtype if norm_weight is not None else flat.dtype
    if rows == 0:
        return flat.new_empty((*leading, hidden_size), dtype=out_dtype)

    traits = {
        "num_tokens": rows,
        "num_streams": num_streams,
        "hidden_size": hidden_size,
        "fused_norm": norm_weight is not None,
    }
    signature = dense_format_signature(
        ("streams", "read_logit"), (flat.dtype, read_logit.dtype)
    )
    kernel = select_kernel(
        "residual",
        "wide_residual_read",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "wide_residual_read", kernel.name, flat.dtype, traits
    )
    with kernel_scope(
        "residual",
        "wide_residual_read",
        flat.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        result = kernel(flat, read_logit, norm_weight, eps)
    return result.reshape(*leading, hidden_size)


def wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    *,
    extra_update: torch.Tensor | None = None,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Write a sublayer update into all wide residual streams with retention gates.

    Computes for each stream ``s`` in FP32::

        X_new_s = (1 - max_forget * sigmoid(-retention_logit[s])) * X_s
                + 2 * sigmoid(write_logit[s]) * U

    where ``U = update`` (or ``update + extra_update`` in FP32 when
    ``extra_update`` is provided), and rounds back to ``streams.dtype``.

    Args:
        streams: GPU residual streams shaped ``[..., num_streams * hidden_size]``.
        update: GPU sublayer output shaped ``[..., hidden_size]``.
        write_logit: Contiguous 1D write gate logits shaped ``[num_streams]``.
        retention_logit: Contiguous 1D retention logits shaped ``[num_streams]``.
        max_forget: Non-negative finite upper bound on per-step forgetting
            (e.g. ``0.1``).
        extra_update: Optional second GPU update shaped ``[..., hidden_size]``
            summed with ``update`` in FP32 before writing (e.g. shortcut-MoE
            shared-expert output).
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        Contiguous updated residual streams with the same shape and dtype as
        ``streams``.
    """
    _validate_max_forget(max_forget)
    streams_flat, leading = _as_2d_rows(streams, "streams")
    update_flat, update_leading = _as_2d_rows(update, "update")
    _validate_gpu_float(streams_flat, "streams", streams_flat.device)
    _validate_gpu_float(update_flat, "update", streams_flat.device)
    if update_leading != leading:
        raise ValueError(
            f"update leading shape {update_leading} must match streams {leading}"
        )
    if write_logit.ndim != 1 or write_logit.shape[0] < 1:
        raise ValueError(
            f"write_logit must be 1D with positive length, got {tuple(write_logit.shape)}"
        )
    num_streams = int(write_logit.shape[0])
    hidden_size = int(update_flat.shape[1])
    if hidden_size < 1 or streams_flat.shape[1] != num_streams * hidden_size:
        raise ValueError(
            f"streams width ({streams_flat.shape[1]}) must equal "
            f"num_streams * hidden_size ({num_streams} * {hidden_size})"
        )
    _validate_logit(write_logit, num_streams, "write_logit", streams_flat.device)
    _validate_logit(
        retention_logit, num_streams, "retention_logit", streams_flat.device
    )

    extra_flat: torch.Tensor | None = None
    if extra_update is not None:
        extra_flat, extra_leading = _as_2d_rows(extra_update, "extra_update")
        _validate_gpu_float(extra_flat, "extra_update", streams_flat.device)
        if extra_leading != leading or extra_flat.shape[1] != hidden_size:
            raise ValueError(
                f"extra_update shape {tuple(extra_update.shape)} must match "
                f"update shape {tuple(update.shape)}"
            )

    rows = int(streams_flat.shape[0])
    if rows == 0:
        return streams_flat.new_empty((*leading, num_streams * hidden_size))

    traits = {
        "num_tokens": rows,
        "num_streams": num_streams,
        "hidden_size": hidden_size,
        "has_extra_update": extra_flat is not None,
    }
    signature = dense_format_signature(
        ("streams", "update"), (streams_flat.dtype, update_flat.dtype)
    )
    kernel = select_kernel(
        "residual",
        "wide_residual_write",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "wide_residual_write", kernel.name, streams_flat.dtype, traits
    )
    with kernel_scope(
        "residual",
        "wide_residual_write",
        streams_flat.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        result = kernel(
            streams_flat,
            update_flat,
            write_logit,
            retention_logit,
            max_forget,
            extra_flat,
        )
    return result.reshape(*leading, num_streams * hidden_size)


def wide_residual_write_read(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float | None,
    *,
    extra_update: torch.Tensor | None = None,
    read_logit2: torch.Tensor | None = None,
    norm_weight2: torch.Tensor | None = None,
    eps2: float | None = None,
    override: str | None = None,
    solution: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fuse a wide-residual write with one or two reads (and optional RMSNorm).

    Updates the streams identically to :func:`wide_residual_write` (rounding the
    new streams to ``streams.dtype``) and immediately performs one or two
    reads identically to :func:`wide_residual_read` in one kernel launch.

    Args:
        streams: GPU residual streams shaped ``[..., num_streams * hidden_size]``.
        update: GPU sublayer output shaped ``[..., hidden_size]``.
        write_logit: Contiguous 1D write gate logits shaped ``[num_streams]``.
        retention_logit: Contiguous 1D retention logits shaped ``[num_streams]``.
        max_forget: Non-negative finite upper bound on per-step forgetting.
        read_logit: Contiguous 1D read logits for the first read ``[num_streams]``.
        norm_weight: Optional contiguous 1D RMSNorm weight ``[hidden_size]`` for
            the first read, or ``None`` to skip normalization.
        eps: Positive finite RMSNorm epsilon for the first read, or ``None`` when
            ``norm_weight`` is ``None``.
        extra_update: Optional second GPU update shaped ``[..., hidden_size]``
            added to ``update`` in FP32 before writing.
        read_logit2: Optional contiguous 1D read logits ``[num_streams]`` for a
            second read (e.g. shortcut-MoE routed path).
        norm_weight2: Optional contiguous 1D RMSNorm weight ``[hidden_size]`` for
            the second read (only valid when ``read_logit2`` is given).
        eps2: Positive finite RMSNorm epsilon for the second read (paired with
            ``norm_weight2``).
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        ``(new_streams, read1, read2)`` where ``new_streams`` has ``streams``'s
        shape and dtype, ``read1`` has shape ``[..., hidden_size]``, and
        ``read2`` has shape ``[..., hidden_size]`` when ``read_logit2`` is
        provided or ``None`` otherwise.
    """
    _validate_max_forget(max_forget)
    streams_flat, leading = _as_2d_rows(streams, "streams")
    update_flat, update_leading = _as_2d_rows(update, "update")
    _validate_gpu_float(streams_flat, "streams", streams_flat.device)
    _validate_gpu_float(update_flat, "update", streams_flat.device)
    if update_leading != leading:
        raise ValueError(
            f"update leading shape {update_leading} must match streams {leading}"
        )
    if write_logit.ndim != 1 or write_logit.shape[0] < 1:
        raise ValueError(
            f"write_logit must be 1D with positive length, got {tuple(write_logit.shape)}"
        )
    num_streams = int(write_logit.shape[0])
    hidden_size = int(update_flat.shape[1])
    if hidden_size < 1 or streams_flat.shape[1] != num_streams * hidden_size:
        raise ValueError(
            f"streams width ({streams_flat.shape[1]}) must equal "
            f"num_streams * hidden_size ({num_streams} * {hidden_size})"
        )
    _validate_logit(write_logit, num_streams, "write_logit", streams_flat.device)
    _validate_logit(
        retention_logit, num_streams, "retention_logit", streams_flat.device
    )
    _validate_logit(read_logit, num_streams, "read_logit", streams_flat.device)
    _validate_norm(norm_weight, eps, hidden_size, "norm_weight", streams_flat.device)

    extra_flat: torch.Tensor | None = None
    if extra_update is not None:
        extra_flat, extra_leading = _as_2d_rows(extra_update, "extra_update")
        _validate_gpu_float(extra_flat, "extra_update", streams_flat.device)
        if extra_leading != leading or extra_flat.shape[1] != hidden_size:
            raise ValueError(
                f"extra_update shape {tuple(extra_update.shape)} must match "
                f"update shape {tuple(update.shape)}"
            )

    if read_logit2 is None:
        if norm_weight2 is not None or eps2 is not None:
            raise ValueError(
                "norm_weight2 and eps2 may only be provided when read_logit2 is given"
            )
    else:
        _validate_logit(read_logit2, num_streams, "read_logit2", streams_flat.device)
        _validate_norm(
            norm_weight2, eps2, hidden_size, "norm_weight2", streams_flat.device
        )

    rows = int(streams_flat.shape[0])
    out1_dtype = norm_weight.dtype if norm_weight is not None else streams_flat.dtype
    if rows == 0:
        new_streams = streams_flat.new_empty((*leading, num_streams * hidden_size))
        out1 = streams_flat.new_empty((*leading, hidden_size), dtype=out1_dtype)
        out2: torch.Tensor | None = None
        if read_logit2 is not None:
            out2_dtype = (
                norm_weight2.dtype if norm_weight2 is not None else streams_flat.dtype
            )
            out2 = streams_flat.new_empty((*leading, hidden_size), dtype=out2_dtype)
        return new_streams, out1, out2

    traits = {
        "num_tokens": rows,
        "num_streams": num_streams,
        "hidden_size": hidden_size,
        "has_extra_update": extra_flat is not None,
        "has_read2": read_logit2 is not None,
        "fused_norm1": norm_weight is not None,
        "fused_norm2": norm_weight2 is not None,
    }
    signature = dense_format_signature(
        ("streams", "update", "read_logit"),
        (streams_flat.dtype, update_flat.dtype, read_logit.dtype),
    )
    kernel = select_kernel(
        "residual",
        "wide_residual_write_read",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "wide_residual_write_read", kernel.name, streams_flat.dtype, traits
    )
    with kernel_scope(
        "residual",
        "wide_residual_write_read",
        streams_flat.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        new_streams_flat, out1_flat, out2_flat = kernel(
            streams_flat,
            update_flat,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            norm_weight,
            eps,
            extra_flat,
            read_logit2,
            norm_weight2,
            eps2,
        )
    return (
        new_streams_flat.reshape(*leading, num_streams * hidden_size),
        out1_flat.reshape(*leading, hidden_size),
        None if out2_flat is None else out2_flat.reshape(*leading, hidden_size),
    )


def wide_residual_readout(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Compute the final wide-residual sigmoid mix followed by final RMSNorm.

    Args:
        streams: GPU residual streams shaped ``[..., num_streams * hidden_size]``.
        read_logit: Contiguous 1D readout logits shaped ``[num_streams]``.
        norm_weight: Contiguous 1D final RMSNorm weight shaped ``[hidden_size]``.
        eps: Positive finite final RMSNorm epsilon.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        Contiguous normalized hidden states shaped ``[..., hidden_size]`` with
        dtype ``norm_weight.dtype``.
    """
    flat, leading = _as_2d_rows(streams, "streams")
    _validate_gpu_float(flat, "streams", flat.device)
    if read_logit.ndim != 1 or read_logit.shape[0] < 1:
        raise ValueError(
            f"read_logit must be 1D with positive length, got {tuple(read_logit.shape)}"
        )
    num_streams = int(read_logit.shape[0])
    _validate_logit(read_logit, num_streams, "read_logit", flat.device)
    width = int(flat.shape[1])
    if width == 0 or width % num_streams != 0:
        raise ValueError(
            f"streams width ({width}) must be a positive multiple of num_streams ({num_streams})"
        )
    hidden_size = width // num_streams
    _validate_norm(norm_weight, eps, hidden_size, "norm_weight", flat.device)

    rows = int(flat.shape[0])
    if rows == 0:
        return flat.new_empty((*leading, hidden_size), dtype=norm_weight.dtype)

    traits = {
        "num_tokens": rows,
        "num_streams": num_streams,
        "hidden_size": hidden_size,
    }
    signature = dense_format_signature(
        ("streams", "read_logit", "norm_weight"),
        (flat.dtype, read_logit.dtype, norm_weight.dtype),
    )
    kernel = select_kernel(
        "residual",
        "wide_residual_readout",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "wide_residual_readout", kernel.name, flat.dtype, traits
    )
    with kernel_scope(
        "residual",
        "wide_residual_readout",
        flat.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        result = kernel(flat, read_logit, norm_weight, eps)
    return result.reshape(*leading, hidden_size)


__all__ = [
    "wide_residual_init",
    "wide_residual_read",
    "wide_residual_readout",
    "wide_residual_write",
    "wide_residual_write_read",
]
