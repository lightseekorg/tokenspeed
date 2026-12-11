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


"""Shared validation and output masking for argmax implementations."""

import torch as _torch


def _validate_argmax_mask(logits: _torch.Tensor, active_mask: _torch.Tensor) -> None:
    if logits.ndim != 2 or active_mask.shape != (logits.shape[0],):
        raise ValueError("active_mask requires 2D logits and one bool per row")
    if active_mask.dtype != _torch.bool or active_mask.device != logits.device:
        raise ValueError("active_mask must be bool on the logits device")


def _mask_argmax_result(
    result: _torch.Tensor, active_mask: _torch.Tensor | None
) -> _torch.Tensor:
    if active_mask is not None:
        result.masked_fill_(~active_mask, 0)
    return result
