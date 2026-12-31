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

"""Bitwise, selection, no-recompile, and int64-offset tests for the column block add."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.residual import column_block_add_
from tokenspeed_kernel.ops.residual._triton.column_block_add import (
    _column_block_add_kernel,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_format_signature
from utils import assert_no_triton_compile

platform = current_platform()

pytestmark = pytest.mark.skipif(
    not (platform.is_nvidia or platform.is_amd),
    reason="the column block add's Triton kernel requires an NVIDIA or AMD GPU",
)

HIDDEN = 7168
WIDTH = 896


def _wide(rows: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, HIDDEN), device="cuda", generator=g).to(dtype)


def _sources(rows: int, dtype: torch.dtype, start: int) -> dict[str, torch.Tensor]:
    """A contiguous source, like a junction's columns, and a column block of a wider tensor, like the residual's."""
    contiguous = _wide(rows, dtype, 2)[:, :WIDTH].contiguous()
    block = _wide(rows, dtype, 3)[:, start : start + WIDTH]
    return {"contiguous": contiguous, "column block": block}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rows", [1, 17, 256, 8192])
@pytest.mark.parametrize("start", [0, 3 * WIDTH, HIDDEN - WIDTH])
def test_matches_torch_bit_for_bit(dtype, rows, start):
    for name, source in _sources(rows, dtype, start).items():
        wide = _wide(rows, dtype, 1)
        expected = wide.clone()
        expected[:, start : start + WIDTH] += source
        returned = column_block_add_(wide[:, start : start + WIDTH], source)
        # The other column blocks stay untouched, and every element has torch's bits.
        assert torch.equal(wide, expected), name
        assert returned.data_ptr() == wide[:, start:].data_ptr()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_selects_the_triton_kernel_and_both_solutions_agree(dtype):
    rows, start = 300, 5 * WIDTH
    signature = dense_format_signature(("target", "source"), (dtype, dtype))
    kernel = select_kernel(
        "residual",
        "column_block_add",
        signature,
        traits={"num_tokens": rows, "hidden_size": WIDTH},
    )
    assert kernel.name == "triton_column_block_add"
    source = _sources(rows, dtype, start)["column block"]
    by_triton, by_torch = _wide(rows, dtype, 1), _wide(rows, dtype, 1)
    column_block_add_(by_triton[:, start : start + WIDTH], source, solution="triton")
    column_block_add_(by_torch[:, start : start + WIDTH], source, solution="torch")
    assert torch.equal(by_triton, by_torch)


def test_no_triton_recompile_across_row_counts_and_blocks():
    """Row counts vary per batch and must not recompile; neither do the 16-aligned blocks and strides of serving."""
    max_rows = 4099
    wide = _wide(max_rows, torch.bfloat16, 1)
    sources = _sources(max_rows, torch.bfloat16, 2 * WIDTH)
    # Warm the one specialization serving uses: 16-aligned pointers and row strides.
    for source in sources.values():
        column_block_add_(wide[:17, WIDTH : 2 * WIDTH], source[:17])
    torch.cuda.synchronize()
    with assert_no_triton_compile(_column_block_add_kernel):
        for rows in (1, 2, 15, 16, 31, 256, 257, 1000, 4096, max_rows):
            for start in (0, WIDTH, 7 * WIDTH):
                for source in sources.values():
                    column_block_add_(wide[:rows, start : start + WIDTH], source[:rows])
        torch.cuda.synchronize()


def test_int64_row_offsets_exceeding_int32():
    """A row offset past 2**31 elements must not wrap; only the far row is touched."""
    stride = (2**31 // 128 + 2) * 128
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < (stride + WIDTH) * 2 + (512 << 20):
        pytest.skip("insufficient GPU memory for a >2**31-element backing buffer")
    buf = torch.zeros(stride + WIDTH, dtype=torch.bfloat16, device="cuda")
    target = buf.as_strided((2, WIDTH), (stride, 1))
    g = torch.Generator(device="cuda").manual_seed(5)
    target.copy_(torch.randn((2, WIDTH), device="cuda", generator=g).to(torch.bfloat16))
    source = torch.randn((2, WIDTH), device="cuda", generator=g).to(torch.bfloat16)
    assert (target.shape[0] - 1) * target.stride(0) > 2**31
    expected = target.clone() + source
    column_block_add_(target, source)
    assert torch.equal(target, expected)


def test_rejects_mismatched_inputs():
    wide = _wide(8, torch.bfloat16, 1)
    block = wide[:, :WIDTH]
    with pytest.raises(ValueError, match="shape"):
        column_block_add_(block, torch.zeros_like(block)[:4])
    with pytest.raises(ValueError, match="unit column stride"):
        column_block_add_(block, wide[:, : 2 * WIDTH : 2])
    with pytest.raises(ValueError, match="dtype and device"):
        column_block_add_(block, torch.zeros(block.shape, device="cuda"))
