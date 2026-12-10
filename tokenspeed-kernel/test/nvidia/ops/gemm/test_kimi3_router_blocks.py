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

"""Router expert blocks, as a column-split rank projects them, against the whole router."""

import pytest
import torch
from tokenspeed_kernel.ops.gemm import (
    KIMI3_HIDDEN_SIZE,
    KIMI3_ROUTER_SIZE,
    kimi3_router_projection,
)
from tokenspeed_kernel.platform import current_platform

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
if not (current_platform().is_nvidia and current_platform().is_hopper_plus):
    pytest.skip("the cuBLAS FP32-out router needs Hopper-plus", allow_module_level=True)


def _inputs(m: int):
    torch.manual_seed(m)
    hidden = torch.randn(m, KIMI3_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(
        KIMI3_ROUTER_SIZE, KIMI3_HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16
    )
    return hidden, weight * KIMI3_HIDDEN_SIZE**-0.5


def _blocks(hidden: torch.Tensor, weight: torch.Tensor, ranks: int) -> torch.Tensor:
    width = KIMI3_ROUTER_SIZE // ranks
    return torch.cat(
        [
            kimi3_router_projection(hidden, weight.narrow(0, r * width, width))
            for r in range(ranks)
        ],
        dim=-1,
    )


@pytest.mark.parametrize("ranks", [4, 8, 16])
@pytest.mark.parametrize("m", [5, 128, 512, 1281, 8192])
def test_router_blocks_match_the_whole_router(m: int, ranks: int) -> None:
    hidden, weight = _inputs(m)
    blocks = _blocks(hidden, weight, ranks)
    whole = kimi3_router_projection(hidden, weight)
    reference = (hidden.double() @ weight.double().t()).float()
    assert blocks.dtype == torch.float32 and blocks.shape == whole.shape
    # Another GEMM tiling: both differ from FP64 only by FP32 accumulation order.
    torch.testing.assert_close(blocks, reference, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(whole, reference, rtol=1e-4, atol=1e-4)
    # Selection is where a logit difference would matter.
    generator = torch.Generator(device="cuda").manual_seed(m)
    bias = torch.randn(KIMI3_ROUTER_SIZE, device="cuda", generator=generator) * 1e-3
    picked = torch.topk(blocks.sigmoid() + bias, 16, dim=-1).indices.sort(-1).values
    expected = torch.topk(whole.sigmoid() + bias, 16, dim=-1).indices.sort(-1).values
    # Experts 16 and 17 may swap only where their exact margin is within both errors.
    exact = reference.double().sigmoid()
    error = (blocks.double().sigmoid() - exact).abs().amax(-1)
    error += (whole.double().sigmoid() - exact).abs().amax(-1)
    top17 = torch.topk(exact + bias.double(), 17, dim=-1).values
    clear = top17[:, 15] - top17[:, 16] > 2 * error
    assert torch.equal(picked[clear], expected[clear])
    assert (~clear).sum().item() <= max(1, m // 10)


@pytest.mark.parametrize("m", [128, 8192])
def test_router_block_bits_do_not_depend_on_the_weight_view(m: int) -> None:
    """A view of the shared weight gives the bits the block's own storage gives."""
    hidden, weight = _inputs(m)
    width = KIMI3_ROUTER_SIZE // 8
    first = kimi3_router_projection(hidden, weight.narrow(0, 3 * width, width))
    again = kimi3_router_projection(hidden, weight[3 * width : 4 * width].clone())
    assert torch.equal(first, again)
