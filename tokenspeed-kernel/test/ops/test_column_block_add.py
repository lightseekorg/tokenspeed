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

import dataclasses

import pytest
import torch
from tokenspeed_kernel.ops.residual import column_block_add_
from tokenspeed_kernel.ops.residual._triton.column_block_add import (
    _column_block_add_kernel,
)
from tokenspeed_kernel.platform import PlatformInfo, current_platform
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_format_signature
from utils import assert_no_triton_compile, recorded_triton_launches

platform = current_platform()

pytestmark = pytest.mark.skipif(
    not (platform.is_nvidia or platform.is_amd),
    reason="the column block add's Triton kernel requires an NVIDIA or AMD GPU",
)

HIDDEN = 7168
WIDTH = 896
KERNEL = "_column_block_add_kernel"


def _wide(
    rows: int, dtype: torch.dtype, seed: int, width: int = HIDDEN
) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, width), device="cuda", generator=g).to(dtype)


def _sources(rows: int, dtype: torch.dtype, start: int) -> dict[str, torch.Tensor]:
    """A contiguous source, like a junction's columns, and a column block of a wider tensor, like the residual's."""
    contiguous = _wide(rows, dtype, 2)[:, :WIDTH].contiguous()
    block = _wide(rows, dtype, 3)[:, start : start + WIDTH]
    return {"contiguous": contiguous, "column block": block}


def _launched(launches: list[str]) -> bool:
    return any(KERNEL in name for name in launches)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rows", [1, 17, 256, 8192])
@pytest.mark.parametrize("start", [0, 3 * WIDTH, HIDDEN - WIDTH])
def test_matches_torch_bit_for_bit(dtype, rows, start):
    for name, source in _sources(rows, dtype, start).items():
        # Rows past the target's stay untouched too, so a missing row mask shows.
        wide = _wide(rows + 5, dtype, 1)
        expected = wide.clone()
        expected[:rows, start : start + WIDTH] += source
        with recorded_triton_launches() as launches:
            returned = column_block_add_(wide[:rows, start : start + WIDTH], source)
        assert _launched(launches), name
        assert torch.equal(wide, expected), name
        assert returned.data_ptr() == wide[:, start:].data_ptr()


@pytest.mark.parametrize("width", [1, 100, 448, 1000])
@pytest.mark.parametrize("start", [0, 7, 901])
def test_partial_tiles_and_unaligned_blocks_match_torch(width, start):
    """Widths off the 128-column tile and unaligned blocks touch only the block's own elements."""
    rows = 37
    wide = _wide(rows + 3, torch.bfloat16, 4, width=start + width + 9)
    source = _wide(rows, torch.bfloat16, 5, width=width + 3)[:, 3:]
    expected = wide.clone()
    expected[:rows, start : start + width] += source
    with recorded_triton_launches() as launches:
        column_block_add_(wide[:rows, start : start + width], source)
    assert _launched(launches)
    assert torch.equal(wide, expected)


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


def test_npus_select_the_torch_solution(h100_platform: PlatformInfo):
    registry = KernelRegistry.get()
    ascend = dataclasses.replace(h100_platform, vendor="ascend", device_name="Ascend")

    def names(on: PlatformInfo) -> set[str]:
        return {
            spec.name
            for spec in registry.get_for_operator(
                "residual", "column_block_add", platform=on
            )
        }

    assert names(ascend) == {"torch_column_block_add"}
    assert "triton_column_block_add" in names(h100_platform)


def test_cpu_tensors_add_without_a_kernel_unless_one_is_requested():
    wide = torch.randn((9, HIDDEN)).to(torch.bfloat16)
    source = torch.randn((9, WIDTH)).to(torch.bfloat16)
    expected = wide.clone()
    expected[:, WIDTH : 2 * WIDTH] += source
    with recorded_triton_launches() as launches:
        column_block_add_(wide[:, WIDTH : 2 * WIDTH], source)
    assert not _launched(launches)
    assert torch.equal(wide, expected)
    # An explicit kernel request goes through selection rather than being dropped.
    with pytest.raises(NoKernelFoundError):
        column_block_add_(wide[:, :WIDTH], source, override="no_such_kernel")
    column_block_add_(wide[:, :WIDTH], source, solution="torch")
    expected[:, :WIDTH] += source
    assert torch.equal(wide, expected)


def test_no_triton_recompile_across_row_counts_and_blocks():
    """Row counts vary per batch and must not recompile; neither do the 16-aligned blocks and strides of serving."""
    _column_block_add_kernel.device_caches.clear()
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


def test_graph_replay_and_source_aliasing_target_match_torch():
    """The add serves inside CUDA graphs (with PDL where enabled), and source may be target itself."""
    rows, start = 256, 2 * WIDTH
    wide = _wide(rows, torch.bfloat16, 1)
    source = _sources(rows, torch.bfloat16, start)["contiguous"]
    block = wide[:, start : start + WIDTH]
    column_block_add_(block, source)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        column_block_add_(block, source)
    expected = wide.clone()
    expected[:, start : start + WIDTH] += source
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(wide, expected)
    expected[:, start : start + WIDTH] += expected[:, start : start + WIDTH].clone()
    column_block_add_(block, block)
    assert torch.equal(wide, expected)


def test_int64_row_offsets_exceeding_int32():
    """A row index times an int32 row stride past 2**31 elements must not wrap; only the far rows are touched."""
    stride = 2**30 + 16
    rows = 3
    # The stride fits int32 (the serving specialization), so only an int64 row index keeps row 2's offset right.
    assert stride < 2**31 and (rows - 1) * stride > 2**31
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < ((rows - 1) * stride + WIDTH) * 2 + (512 << 20):
        pytest.skip("insufficient GPU memory for a >2**31-element backing buffer")
    buf = torch.empty((rows - 1) * stride + WIDTH, dtype=torch.bfloat16, device="cuda")
    target = buf.as_strided((rows, WIDTH), (stride, 1))
    g = torch.Generator(device="cuda").manual_seed(5)
    target.copy_(
        torch.randn((rows, WIDTH), device="cuda", generator=g).to(torch.bfloat16)
    )
    source = torch.randn((rows, WIDTH), device="cuda", generator=g).to(torch.bfloat16)
    expected = target.clone() + source
    column_block_add_(target, source)
    assert torch.equal(target, expected)


def test_zero_width_and_zero_rows_launch_nothing():
    wide = _wide(8, torch.bfloat16, 1)
    expected = wide.clone()
    with recorded_triton_launches() as launches:
        empty_width = column_block_add_(wide[:, 5:5], wide[:, 9:9])
        no_rows = column_block_add_(wide[:0, :WIDTH], wide[:0, WIDTH : 2 * WIDTH])
    assert not _launched(launches)
    assert empty_width.shape == (8, 0) and no_rows.shape == (0, WIDTH)
    assert torch.equal(wide, expected)


def test_rejects_mismatched_inputs():
    wide = _wide(8, torch.bfloat16, 1)
    block = wide[:, :WIDTH]
    with pytest.raises(ValueError, match="shape"):
        column_block_add_(block, torch.zeros_like(block)[:4])
    with pytest.raises(ValueError, match="unit column stride"):
        column_block_add_(block, wide[:, : 2 * WIDTH : 2])
    with pytest.raises(ValueError, match="dtype and device"):
        column_block_add_(block, torch.zeros(block.shape, device="cuda"))
