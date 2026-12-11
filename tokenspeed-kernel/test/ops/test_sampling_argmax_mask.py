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

"""The argmax mask preserves the selected leaf, output buffer, and CPU fallback."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling import argmax
from tokenspeed_kernel.registry import KernelRegistry, register_kernel
from tokenspeed_kernel.signature import format_signatures


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rows", [0, 1, 5])
@pytest.mark.parametrize("out_dtype", [torch.int32, torch.int64])
def test_argmax_mask_fallback_and_output(device, rows, out_dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    logits = torch.randn(rows, 17, device=device)
    mask = torch.arange(rows, device=device) % 2 == 0
    output = torch.empty(rows, device=device, dtype=out_dtype)
    actual = argmax(logits, active_mask=mask, out=output)
    assert actual.data_ptr() == output.data_ptr()
    assert torch.equal(
        actual, torch.where(mask, torch.argmax(logits, -1), 0).to(out_dtype)
    )


def test_mask_does_not_replace_explicit_unmasked_leaf():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    name = "test_argmax_mask_torch_nan"

    @register_kernel(
        "sampling",
        "argmax",
        name=name,
        solution=name,
        signatures=format_signatures("logits", "dense", {torch.float32}),
    )
    def torch_nan_argmax(logits, *, out=None):
        result = torch.argmax(logits, -1)
        if out is not None:
            out.copy_(result)
            return out
        return result

    try:
        logits = torch.randn(3, 8192, device="cuda")
        logits[:, 7] = float("nan")
        mask = torch.tensor([True, False, True], device="cuda")
        output = torch.empty(3, device="cuda", dtype=torch.int32)
        actual = argmax(logits, out=output, active_mask=mask, override=name)
        assert torch.equal(
            actual, torch.tensor([7, 0, 7], device="cuda", dtype=torch.int32)
        )
        assert actual.data_ptr() == output.data_ptr()
    finally:
        KernelRegistry.get().unregister(name)


@pytest.mark.parametrize("mask", [torch.ones(2), torch.ones(3, dtype=torch.bool)])
def test_argmax_rejects_invalid_mask(mask):
    with pytest.raises(ValueError, match="active_mask"):
        argmax(torch.zeros(2, 8), active_mask=mask)
