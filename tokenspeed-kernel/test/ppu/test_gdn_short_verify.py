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

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn import gdn_chain_verify
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize(
    ("width", "dimension"), [(1, 128), (3, 128), (4, 128), (4, 256)]
)
def test_chain_verify_short_rows_preserve_results_across_value_tiles(
    device, width, dimension
):
    """A whole batch and its two halves read the same pages across the large tier."""
    batch = 16
    heads, value_heads = 8, 24
    generator = torch.Generator(device=device).manual_seed(31)

    def random_tensor(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    q, k = [
        random_tensor((batch, width, heads, dimension), torch.bfloat16)
        for _ in range(2)
    ]
    v = random_tensor((batch, width, value_heads, dimension), torch.bfloat16)
    a, b = [random_tensor((batch, width, value_heads), torch.float32) for _ in range(2)]
    A_log, dt_bias = [random_tensor((value_heads,), torch.float32) for _ in range(2)]
    pool = random_tensor((batch + 1, value_heads, dimension, dimension), torch.bfloat16)
    pages = (
        torch.randperm(batch, device=device, dtype=torch.int32, generator=generator) + 1
    )
    pages[2] = -1

    def run(rows):
        return gdn_chain_verify(
            q[rows],
            k[rows],
            v[rows],
            a=a[rows],
            b=b[rows],
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=pool,
            num_householder=1,
            decay_lower_bound=None,
            initial_state_indices=pages[rows],
            scale=None,
            use_qk_l2norm=True,
            solution="triton",
        )

    halves = torch.cat([run(slice(0, 8)), run(slice(8, 16))])
    assert torch.equal(run(slice(None)), halves)
