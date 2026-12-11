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

"""Correctness coverage for fused ordinary softmax top-k routing."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.ops.moe._triton.softmax_topk import (
    _softmax_topk_kernel,
    triton_softmax_topk,
)
from tokenspeed_kernel.platform import Platform
from utils import assert_no_triton_compile


def _softmax_topk(
    router_logits: torch.Tensor,
    topk: int,
    topk_indices_dtype: torch.dtype,
    renormalize: bool,
    routed_scaling_factor: float,
    solution: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return moe_topk(
        router_logits,
        topk,
        score_function="softmax",
        selection_method="topk",
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        topk_indices_dtype=topk_indices_dtype,
        solution=solution,
    )


def test_torch_reference_runs_on_cpu() -> None:
    # FP64 is intentionally outside the fused signature and exercises the
    # portable fallback while preserving the previous runtime behavior.
    logits = torch.tensor([[0.0, 2.0, 1.0, -1.0]], dtype=torch.float64)
    weights, ids = _softmax_topk(
        logits,
        2,
        topk_indices_dtype=torch.int64,
        renormalize=True,
        routed_scaling_factor=2.0,
        solution=None,
    )
    assert torch.equal(ids, torch.tensor([[1, 2]], dtype=torch.int64))
    torch.testing.assert_close(
        weights,
        torch.softmax(torch.tensor([[2.0, 1.0]]), dim=-1) * 2.0,
    )


needs_fused_softmax_topk = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (
        Platform.get().is_nvidia
        or Platform.get().is_ppu
        or Platform.get().is_rdna4
        or Platform.get().is_cdna5
    ),
    reason="fused softmax-topk requires NVIDIA, PPU, gfx120x or gfx1250",
)


def _assert_valid_topk(
    logits: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    topk: int,
    renormalize: bool,
    scale: float,
) -> None:
    assert weights.dtype == torch.float32
    assert ids.dtype == torch.int64
    assert weights.shape == ids.shape == (logits.shape[0], topk)
    assert torch.all((ids >= 0) & (ids < logits.shape[1]))
    assert torch.all(torch.sort(ids, dim=-1).values.diff(dim=-1) != 0)

    logits_fp32 = logits.float()
    selected_logits = logits_fp32.gather(1, ids)
    reference_values = torch.topk(logits_fp32, topk, dim=-1).values
    torch.testing.assert_close(
        selected_logits.sort(dim=-1, descending=True).values,
        reference_values,
        atol=0.0,
        rtol=0.0,
    )
    if renormalize:
        expected_weights = torch.softmax(selected_logits, dim=-1)
    else:
        expected_weights = torch.softmax(logits_fp32, dim=-1).gather(1, ids)
    torch.testing.assert_close(
        weights,
        expected_weights * scale,
        atol=2e-6,
        rtol=2e-5,
    )


@needs_fused_softmax_topk
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize(
    "tokens,experts,topk,dtype",
    [
        (1, 256, 8, torch.bfloat16),  # Qwen3.5 decode
        (8, 256, 8, torch.bfloat16),
        (64, 256, 8, torch.float16),
        (7, 16, 3, torch.float32),  # non-power-of-two top-k
        (2, 896, 16, torch.float32),
        (1, 512, 10, torch.bfloat16),
        (257, 512, 10, torch.bfloat16),
    ],
)
def test_triton_matches_softmax_topk(
    tokens: int,
    experts: int,
    topk: int,
    dtype: torch.dtype,
    renormalize: bool,
) -> None:
    torch.manual_seed(tokens * 1000 + experts)
    logits = torch.randn(tokens, experts, device="cuda", dtype=dtype)
    scale = 2.5
    weights, ids = triton_softmax_topk(
        router_logits=logits,
        topk=topk,
        topk_indices_dtype=torch.int64,
        renormalize=renormalize,
        routed_scaling_factor=scale,
        enable_pdl=False,
    )
    _assert_valid_topk(logits, weights, ids, topk, renormalize, scale)


@needs_fused_softmax_topk
def test_lowest_id_tie_break_and_strided_rows() -> None:
    storage = torch.zeros((6, 272), dtype=torch.bfloat16, device="cuda")
    logits = storage[::2, :256]
    assert not logits.is_contiguous() and logits.stride(1) == 1
    weights, ids = _softmax_topk(
        router_logits=logits,
        topk=8,
        topk_indices_dtype=torch.int64,
        renormalize=True,
        routed_scaling_factor=1.0,
        solution=None,
    )
    expected_ids = torch.arange(8, dtype=torch.int64, device="cuda")
    assert torch.equal(ids, expected_ids.expand(3, 8))
    torch.testing.assert_close(weights, torch.full_like(weights, 1.0 / 8.0))


@needs_fused_softmax_topk
@pytest.mark.parametrize("tokens,experts,topk", [(1, 256, 8), (8, 512, 10)])
def test_public_entry_point_is_cuda_graph_capturable(tokens, experts, topk) -> None:
    logits = torch.randn(tokens, experts, dtype=torch.bfloat16, device="cuda")
    # Compile before capture; production warms the kernels before capturing a
    # decode graph as well.
    _softmax_topk(
        router_logits=logits,
        topk=topk,
        topk_indices_dtype=torch.int64,
        renormalize=True,
        routed_scaling_factor=1.0,
        solution=None,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = _softmax_topk(
            router_logits=logits,
            topk=topk,
            topk_indices_dtype=torch.int64,
            renormalize=True,
            routed_scaling_factor=1.0,
            solution=None,
        )
    for _ in range(2):
        logits.normal_()
        graph.replay()
        torch.cuda.synchronize()
        _assert_valid_topk(logits, weights, ids, topk, True, 1.0)


@needs_fused_softmax_topk
def test_changing_batch_size_reuses_compilation() -> None:
    storage = torch.randn(513, 512, dtype=torch.bfloat16, device="cuda")

    def route(rows):
        return _softmax_topk(
            storage[:rows],
            10,
            topk_indices_dtype=torch.int64,
            renormalize=True,
            routed_scaling_factor=1.0,
            solution="triton",
        )

    route(1)
    with assert_no_triton_compile(_softmax_topk_kernel):
        for rows in (3, 16, 33, 128, 257, 513):
            weights, ids = route(rows)
            _assert_valid_topk(storage[:rows], weights, ids, 10, True, 1.0)


@needs_fused_softmax_topk
def test_row_offsets_exceed_int32() -> None:
    stride = (1 << 30) + 16
    storage = torch.empty(2 * stride + 32, dtype=torch.bfloat16, device="cuda")
    logits = storage.as_strided((3, 32), (stride, 1))
    logits.copy_(torch.randn(3, 32, dtype=logits.dtype, device=logits.device))
    weights, ids = _softmax_topk(
        logits,
        3,
        topk_indices_dtype=torch.int64,
        renormalize=True,
        routed_scaling_factor=1.0,
        solution="triton",
    )
    _assert_valid_topk(logits, weights, ids, 3, True, 1.0)


@needs_fused_softmax_topk
def test_empty_batch() -> None:
    logits = torch.empty((0, 256), dtype=torch.bfloat16, device="cuda")
    weights, ids = _softmax_topk(
        router_logits=logits,
        topk=8,
        topk_indices_dtype=torch.int64,
        renormalize=True,
        routed_scaling_factor=1.0,
        solution=None,
    )
    assert weights.shape == ids.shape == (0, 8)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int64
