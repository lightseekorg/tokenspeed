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

"""Operations for the explicitly selected FlashInfer private-state layout."""

import torch
from tokenspeed_kernel.ops.attention.gdn._triton.fp16_history import (
    accept_fp16_history,
    prepare_fp16_history,
    publish_fp16_history,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform


def validate_fp16_history(
    state: torch.Tensor,
    heads: int,
    value_heads: int,
    key_dim: int,
    value_dim: int,
    width: int,
    capacity: int,
) -> None:
    """Check that the FlashInfer retained verifier supports a configuration.

    Args:
        state: Public recurrent-state pool; it must be BF16.
        heads: Key heads.
        value_heads: Value heads, 1 to 4 per key head.
        key_dim: Key head dimension; it must be 128.
        value_dim: Value head dimension; it must be 128.
        width: Candidates per verify round, 2 to 8.
        capacity: Retained history entries per slot, ``width`` to 16.

    Raises:
        ValueError: The configuration or the current platform, which must be
            NVIDIA SM107, is unsupported.
    """
    platform = current_platform()
    if (
        not platform.is_nvidia
        or platform.arch_version != ArchVersion(10, 7)
        or state.dtype != torch.bfloat16
        or key_dim != 128
        or value_dim != 128
        or value_heads % heads
        or not 1 <= value_heads // heads <= 4
        or not 2 <= width <= 8
        or not width <= capacity <= 16
    ):
        raise ValueError(
            "FlashInfer retained GDN requires SM107, public BF16, 128-dimensional heads, "
            "1..4 value heads per key head, verify width 2..8 and capacity up to 16"
        )


def select_history_rows(mask: torch.Tensor, selected: torch.Tensor) -> None:
    """List the rows set in a mask.

    Args:
        mask: Boolean ``[rows]`` device vector.
        selected: INT32 ``[>= rows + 1]`` output on the same device. Receives
            the set rows in ascending order, then their count at index
            ``rows``.
    """
    from tokenspeed_kernel.ops.attention.gdn.triton import _gdn_selected_requests

    _gdn_selected_requests[(1,)](mask, selected, mask.numel(), 128)


__all__ = [
    "accept_fp16_history",
    "prepare_fp16_history",
    "publish_fp16_history",
    "select_history_rows",
    "validate_fp16_history",
]
