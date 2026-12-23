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

"""GFX950 Gluon sqrt-softplus top-k routing against the Triton kernel."""

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.moe._triton.sqrt_softplus_topk import (  # noqa: E402
    triton_sqrt_softplus_topk,
)
from tokenspeed_kernel_amd.ops.gfx950.moe import (  # noqa: E402
    launch_gluon_sqrt_softplus_topk_gfx950,
)


def _check(logits, routing, renormalize):
    """Compare with the Triton kernel on a contiguous copy of the logits."""
    experts = logits.shape[-1]
    generator = torch.Generator(device="cuda").manual_seed(experts)
    bias = table = ids = None
    if routing == "bias":
        bias = torch.randn(experts, device="cuda", generator=generator) * 0.1
    elif routing == "hash":
        table = torch.randint(
            0, experts, (1000, 6), device="cuda", generator=generator
        ).int()
        ids = torch.randint(
            0, 1000, (logits.shape[0],), device="cuda", generator=generator
        )
    weights, topk_ids, _ = launch_gluon_sqrt_softplus_topk_gfx950(
        logits, 6, renormalize, bias, table, ids, False, 1.5
    )
    expected_weights, expected_ids, _ = triton_sqrt_softplus_topk(
        logits.contiguous(), 6, renormalize, bias, table, ids, False, 1.5, torch.float32
    )
    # The kernels may order equal-choice slots differently; compare by expert.
    ids_sorted, order = topk_ids.long().sort(dim=1)
    expected_sorted, expected_order = expected_ids.long().sort(dim=1)
    assert torch.equal(ids_sorted, expected_sorted)
    torch.testing.assert_close(
        weights.gather(1, order),
        expected_weights.gather(1, expected_order),
        rtol=1e-6,
        atol=1e-7,
    )


# Every compiled variant (dtype, experts, renormalization, routing) at one row
# and at many: a program serves one row, so the row count only sizes the grid.
@pytest.mark.parametrize("routing", ["plain", "bias", "hash"])
@pytest.mark.parametrize("renormalize", [False, True], ids=["raw", "renorm"])
@pytest.mark.parametrize("experts", [256, 384])
@pytest.mark.parametrize("tokens", [1, 4097])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_sqrt_softplus_topk_matches_triton(
    dtype, tokens, experts, renormalize, routing
):
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    logits = torch.randn(tokens, experts, device="cuda", generator=generator)
    _check(logits.to(dtype), routing, renormalize)


def test_sqrt_softplus_topk_row_offsets_past_int32():
    # A row stride of 2^23 elements puts the last of 300 rows past 2^31
    # elements. Only the rows are written; the rest stays uninitialized.
    experts, tokens, row_stride = 384, 300, 1 << 23
    storage = torch.empty(tokens * row_stride, device="cuda", dtype=torch.bfloat16)
    logits = storage.as_strided((tokens, experts), (row_stride, 1))
    generator = torch.Generator(device="cuda").manual_seed(0)
    logits.copy_(torch.randn(tokens, experts, device="cuda", generator=generator))
    _check(logits, "bias", True)
