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

"""Portable Triton kernels for wide residual streams."""

from __future__ import annotations

import itertools

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Widest hidden dimension held in one row-reduction Triton block.
TRITON_WIDE_RESIDUAL_MAX_HIDDEN_SIZE = 65536


def _cartesian_signatures(roles: tuple[str, ...]) -> frozenset:
    return frozenset(
        format_signature(
            **{
                role: dense_tensor_format(dtype)
                for role, dtype in zip(roles, dtypes, strict=True)
            }
        )
        for dtypes in itertools.product(_FLOAT_DTYPES, repeat=len(roles))
    )


_INIT_SIGNATURES = _cartesian_signatures(("hidden_states",))
_READ_SIGNATURES = _cartesian_signatures(("streams", "read_logit"))
_WRITE_SIGNATURES = _cartesian_signatures(("streams", "update"))
_WRITE_READ_SIGNATURES = _cartesian_signatures(("streams", "update", "read_logit"))
_READOUT_SIGNATURES = _cartesian_signatures(("streams", "read_logit", "norm_weight"))


@triton.jit
def _rms_norm_store_row(
    mix,
    weight_ptr,
    out_row_ptr,
    cols,
    mask,
    eps,
    HIDDEN_SIZE: tl.constexpr,
):
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(w.dtype).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    out = (x * tl.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)
    tl.store(out_row_ptr + cols, out, mask=mask)


@triton.jit(
    do_not_specialize=["hidden_row_stride", "out_row_stride"],
)
def _wide_residual_init_kernel(
    hidden_ptr,
    out_ptr,
    hidden_row_stride,
    out_row_stride,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = cols < HIDDEN_SIZE
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    in_row_ptr = hidden_ptr + row * hidden_row_stride
    out_row_ptr = out_ptr + row * out_row_stride
    x = tl.load(in_row_ptr + cols, mask=mask, other=0.0)
    x_out = x.to(out_ptr.dtype.element_ty)
    for s in tl.static_range(NUM_STREAMS):
        tl.store(out_row_ptr + s * HIDDEN_SIZE + cols, x_out, mask=mask)


@triton.jit(
    do_not_specialize=[
        "streams_row_stride",
        "update_row_stride",
        "extra_update_row_stride",
        "out_row_stride",
        "max_forget",
    ],
)
def _wide_residual_write_kernel(
    streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    out_ptr,
    streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out_row_stride,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    HAS_EXTRA_UPDATE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = cols < HIDDEN_SIZE
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    in_row_ptr = streams_ptr + row * streams_row_stride
    out_row_ptr = out_ptr + row * out_row_stride
    u = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_EXTRA_UPDATE:
        u = u + tl.load(
            extra_update_ptr + row * extra_update_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
        r_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
        write_scale = 2.0 * tl.sigmoid(w_logit)
        retention = tl.fma(tl.sigmoid(-r_logit), -max_forget, 1.0)
        x_new = tl.fma(u, write_scale, x.to(tl.float32) * retention).to(x.dtype)
        tl.store(out_row_ptr + s * HIDDEN_SIZE + cols, x_new, mask=mask)


@triton.jit(
    do_not_specialize=[
        "streams_row_stride",
        "new_streams_row_stride",
        "update_row_stride",
        "extra_update_row_stride",
        "out1_row_stride",
        "out2_row_stride",
        "max_forget",
        "eps1",
        "eps2",
    ],
)
def _wide_residual_fused_kernel(
    streams_ptr,
    new_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit1_ptr,
    norm_weight1_ptr,
    out1_ptr,
    read_logit2_ptr,
    norm_weight2_ptr,
    out2_ptr,
    streams_row_stride,
    new_streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    max_forget,
    eps1,
    eps2,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_WRITE: tl.constexpr,
    HAS_EXTRA_UPDATE: tl.constexpr,
    HAS_NORM1: tl.constexpr,
    HAS_READ2: tl.constexpr,
    HAS_NORM2: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    in_row_ptr = streams_ptr + row * streams_row_stride
    if HAS_WRITE:
        out_streams_row_ptr = new_streams_ptr + row * new_streams_row_stride
        u = tl.load(
            update_ptr + row * update_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        if HAS_EXTRA_UPDATE:
            u = u + tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

    mix1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    if HAS_READ2:
        mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        if HAS_WRITE:
            w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
            r_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
            write_scale = 2.0 * tl.sigmoid(w_logit)
            retention = tl.fma(tl.sigmoid(-r_logit), -max_forget, 1.0)
            x = tl.fma(u, write_scale, x.to(tl.float32) * retention).to(x.dtype)
            tl.store(out_streams_row_ptr + s * HIDDEN_SIZE + cols, x, mask=mask)
        x_f32 = x.to(tl.float32)
        f1 = tl.sigmoid(tl.load(read_logit1_ptr + s).to(tl.float32))
        mix1 = tl.fma(f1, x_f32, mix1)
        if HAS_READ2:
            f2 = tl.sigmoid(tl.load(read_logit2_ptr + s).to(tl.float32))
            mix2 = tl.fma(f2, x_f32, mix2)

    out1_row_ptr = out1_ptr + row * out1_row_stride
    if HAS_NORM1:
        _rms_norm_store_row(
            mix1, norm_weight1_ptr, out1_row_ptr, cols, mask, eps1, HIDDEN_SIZE
        )
    else:
        tl.store(out1_row_ptr + cols, mix1.to(out1_ptr.dtype.element_ty), mask=mask)

    if HAS_READ2:
        out2_row_ptr = out2_ptr + row * out2_row_stride
        if HAS_NORM2:
            _rms_norm_store_row(
                mix2, norm_weight2_ptr, out2_row_ptr, cols, mask, eps2, HIDDEN_SIZE
            )
        else:
            tl.store(out2_row_ptr + cols, mix2.to(out2_ptr.dtype.element_ty), mask=mask)


def _pdl_launch_config() -> tuple[bool, dict[str, bool]]:
    use_pdl = pdl_enabled() and current_platform().is_nvidia
    return use_pdl, ({"launch_pdl": True} if use_pdl else {})


def _row_block_and_warps(hidden_size: int) -> tuple[int, int]:
    if hidden_size > TRITON_WIDE_RESIDUAL_MAX_HIDDEN_SIZE:
        raise ValueError(
            f"hidden_size={hidden_size} exceeds Triton wide-residual row limit "
            f"{TRITON_WIDE_RESIDUAL_MAX_HIDDEN_SIZE}"
        )
    block_size = max(16, triton.next_power_of_2(hidden_size))
    num_warps = min(max(block_size // 256, 4), 16)
    return block_size, num_warps


def _tile_block_cols(hidden_size: int) -> int:
    return min(1024, max(16, triton.next_power_of_2(hidden_size)))


@register_kernel(
    "residual",
    "wide_residual_init",
    name="triton_wide_residual_init",
    solution="triton",
    signatures=_INIT_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_wide_residual_init(
    hidden_states: torch.Tensor,
    num_streams: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Repeat ``[rows, hidden_size]`` into ``[rows, num_streams * hidden_size]``."""
    num_tokens, hidden_size = hidden_states.shape
    out = torch.empty(
        (num_tokens, num_streams * hidden_size),
        dtype=output_dtype,
        device=hidden_states.device,
    )
    if num_tokens == 0:
        return out
    block_cols = _tile_block_cols(hidden_size)
    use_pdl, pdl_kwargs = _pdl_launch_config()
    grid = (num_tokens, triton.cdiv(hidden_size, block_cols))
    _wide_residual_init_kernel[grid](
        hidden_states,
        out,
        hidden_states.stride(0),
        out.stride(0),
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_COLS=block_cols,
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return out


@register_kernel(
    "residual",
    "wide_residual_write",
    name="triton_wide_residual_write",
    solution="triton",
    signatures=_WRITE_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    extra_update: torch.Tensor | None,
) -> torch.Tensor:
    """Apply retention and write gates across all wide-residual streams."""
    num_tokens, width = streams.shape
    hidden_size = update.shape[1]
    num_streams = write_logit.shape[0]
    out = torch.empty(
        (num_tokens, width),
        dtype=streams.dtype,
        device=streams.device,
    )
    if num_tokens == 0:
        return out
    block_cols = _tile_block_cols(hidden_size)
    use_pdl, pdl_kwargs = _pdl_launch_config()
    has_extra = extra_update is not None
    extra_tensor = extra_update if has_extra else update
    grid = (num_tokens, triton.cdiv(hidden_size, block_cols))
    _wide_residual_write_kernel[grid](
        streams,
        update,
        extra_tensor,
        write_logit,
        retention_logit,
        out,
        streams.stride(0),
        update.stride(0),
        extra_tensor.stride(0),
        out.stride(0),
        float(max_forget),
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_COLS=block_cols,
        HAS_EXTRA_UPDATE=has_extra,
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return out


def _launch_fused_read_or_write_read(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit1: torch.Tensor,
    norm_weight1: torch.Tensor | None,
    eps1: float | None,
    read_logit2: torch.Tensor | None,
    norm_weight2: torch.Tensor | None,
    eps2: float | None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    num_tokens, width = streams.shape
    num_streams = read_logit1.shape[0]
    hidden_size = width // num_streams
    has_write = update is not None
    has_extra = extra_update is not None
    has_norm1 = norm_weight1 is not None
    has_read2 = read_logit2 is not None
    has_norm2 = norm_weight2 is not None

    new_streams = (
        torch.empty((num_tokens, width), dtype=streams.dtype, device=streams.device)
        if has_write
        else None
    )
    out1 = torch.empty(
        (num_tokens, hidden_size),
        dtype=norm_weight1.dtype if has_norm1 else streams.dtype,
        device=streams.device,
    )
    out2 = (
        torch.empty(
            (num_tokens, hidden_size),
            dtype=norm_weight2.dtype if has_norm2 else streams.dtype,
            device=streams.device,
        )
        if has_read2
        else None
    )
    if num_tokens == 0:
        return new_streams, out1, out2

    block_size, num_warps = _row_block_and_warps(hidden_size)
    use_pdl, pdl_kwargs = _pdl_launch_config()

    new_streams_arg = new_streams if has_write else streams
    update_arg = update if has_write else streams
    extra_arg = extra_update if has_extra else update_arg
    write_logit_arg = write_logit if has_write else read_logit1
    retention_logit_arg = retention_logit if has_write else read_logit1
    norm_weight1_arg = norm_weight1 if has_norm1 else streams
    read_logit2_arg = read_logit2 if has_read2 else read_logit1
    norm_weight2_arg = norm_weight2 if has_norm2 else norm_weight1_arg
    out2_arg = out2 if has_read2 else out1

    _wide_residual_fused_kernel[(num_tokens,)](
        streams,
        new_streams_arg,
        update_arg,
        extra_arg,
        write_logit_arg,
        retention_logit_arg,
        read_logit1,
        norm_weight1_arg,
        out1,
        read_logit2_arg,
        norm_weight2_arg,
        out2_arg,
        streams.stride(0),
        new_streams_arg.stride(0),
        update_arg.stride(0),
        extra_arg.stride(0),
        out1.stride(0),
        out2_arg.stride(0),
        float(max_forget),
        0.0 if eps1 is None else float(eps1),
        0.0 if eps2 is None else float(eps2),
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        HAS_WRITE=has_write,
        HAS_EXTRA_UPDATE=has_extra,
        HAS_NORM1=has_norm1,
        HAS_READ2=has_read2,
        HAS_NORM2=has_norm2,
        ENABLE_PDL=use_pdl,
        num_warps=num_warps,
        **pdl_kwargs,
    )
    return new_streams, out1, out2


@register_kernel(
    "residual",
    "wide_residual_read",
    name="triton_wide_residual_read",
    solution="triton",
    signatures=_READ_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_wide_residual_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float | None,
) -> torch.Tensor:
    """Mix wide-residual streams with sigmoid weights and optional RMSNorm."""
    _, out, _ = _launch_fused_read_or_write_read(
        streams=streams,
        update=None,
        extra_update=None,
        write_logit=None,
        retention_logit=None,
        max_forget=0.0,
        read_logit1=read_logit,
        norm_weight1=norm_weight,
        eps1=eps,
        read_logit2=None,
        norm_weight2=None,
        eps2=None,
    )
    return out


@register_kernel(
    "residual",
    "wide_residual_write_read",
    name="triton_wide_residual_write_read",
    solution="triton",
    signatures=_WRITE_READ_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_wide_residual_write_read(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float | None,
    extra_update: torch.Tensor | None,
    read_logit2: torch.Tensor | None,
    norm_weight2: torch.Tensor | None,
    eps2: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fuse a wide-residual write with one or two reads (and optional RMSNorm)."""
    new_streams, out1, out2 = _launch_fused_read_or_write_read(
        streams=streams,
        update=update,
        extra_update=extra_update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        max_forget=max_forget,
        read_logit1=read_logit,
        norm_weight1=norm_weight,
        eps1=eps,
        read_logit2=read_logit2,
        norm_weight2=norm_weight2,
        eps2=eps2,
    )
    assert new_streams is not None
    return new_streams, out1, out2


@register_kernel(
    "residual",
    "wide_residual_readout",
    name="triton_wide_residual_readout",
    solution="triton",
    signatures=_READOUT_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_wide_residual_readout(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Mix wide-residual streams and apply final RMSNorm."""
    _, out, _ = _launch_fused_read_or_write_read(
        streams=streams,
        update=None,
        extra_update=None,
        write_logit=None,
        retention_logit=None,
        max_forget=0.0,
        read_logit1=read_logit,
        norm_weight1=norm_weight,
        eps1=eps,
        read_logit2=None,
        norm_weight2=None,
        eps2=None,
    )
    return out


__all__ = [
    "TRITON_WIDE_RESIDUAL_MAX_HIDDEN_SIZE",
    "triton_wide_residual_init",
    "triton_wide_residual_read",
    "triton_wide_residual_readout",
    "triton_wide_residual_write",
    "triton_wide_residual_write_read",
]
