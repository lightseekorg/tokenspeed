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

"""Format signatures the attention variants build from their call tensors."""

from __future__ import annotations

import torch
from tokenspeed_kernel.signature import (
    MXFP8_BLOCK_SCALE,
    FormatSignature,
    dense_tensor_format,
    format_signature,
    tensor_format,
)

# One UE8M0 scale per 32 consecutive head_dim elements (MXFP8).
MXFP8_ATTENTION_BLOCK_SCALE = MXFP8_BLOCK_SCALE


def attention_format_signature(**roles: torch.Tensor) -> FormatSignature:
    """Signature of dense, unscaled roles stored in each tensor's dtype."""
    return format_signature(
        **{role: dense_tensor_format(tensor.dtype) for role, tensor in roles.items()}
    )


def mxfp8_attention_format_signature(**roles: torch.Tensor) -> FormatSignature:
    """Signature of MXFP8 roles block-scaled by ``MXFP8_ATTENTION_BLOCK_SCALE``."""
    return format_signature(
        **{
            role: tensor_format(
                "mxfp8", tensor.dtype, scale=MXFP8_ATTENTION_BLOCK_SCALE
            )
            for role, tensor in roles.items()
        }
    )


def blockscaled_attention_signature_and_scales(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
) -> tuple[FormatSignature, dict[str, torch.Tensor | None]]:
    """Pick the dense or MXFP8 signature of a paged-KV-cache attention call.

    Args:
        q, k_cache, v_cache: The query and the paged K/V cache.
        q_scale, k_scale, v_scale: MXFP8 block scales. q_scale selects the
            MXFP8 signature for all three roles and requires k_scale and
            v_scale; without q_scale the signature is dense.

    Returns:
        ``(signature, scale_kwargs)``: the signature to select a kernel with,
        and the three scales as given, keyed by name, for the kernel call.
    """
    if q_scale is not None:
        assert (
            k_scale is not None and v_scale is not None
        ), "MXFP8 attention requires q_scale, k_scale, and v_scale together"
        signature = mxfp8_attention_format_signature(
            q=q, k_cache=k_cache, v_cache=v_cache
        )
    else:
        signature = attention_format_signature(q=q, k_cache=k_cache, v_cache=v_cache)
    return signature, dict(q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)


__all__ = [
    "MXFP8_ATTENTION_BLOCK_SCALE",
    "attention_format_signature",
    "blockscaled_attention_signature_and_scales",
    "mxfp8_attention_format_signature",
]
