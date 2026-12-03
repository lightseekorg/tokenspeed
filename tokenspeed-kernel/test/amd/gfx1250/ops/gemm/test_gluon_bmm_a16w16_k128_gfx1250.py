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

"""gfx1250 K=128 BF16 BMM coverage on the absorbed MLA query projection."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import bmm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import bmm as bmm_mod  # noqa: E402

_NOPE, _ROPE, _LORA = 128, 64, 512
_SENTINEL = 7.0
# One BF16 rounding of O(1) outputs; the FP32 sums differ only in order.
_ATOL = 1e-2
_RTOL = 1e-2


def _absorption_operands(
    rows: int, k_contiguous: bool, heads: int = 12, nope_stride: int = _NOPE + _ROPE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``q_nope``, ``w_kc^T`` and the absorbed query, viewed as serving does.

    ``A`` and ``out`` are the head-major views of ``q`` and the absorbed query;
    ``w_kc`` is K-contiguous for ``absorbed_weights_k_major`` attention and
    N-contiguous otherwise. The absorbed query's RoPE columns hold a sentinel.
    """
    q = torch.randn(rows, heads, nope_stride, device="cuda", dtype=torch.bfloat16)
    if k_contiguous:
        b = torch.randn(heads, _LORA, _NOPE, device="cuda", dtype=torch.bfloat16)
    else:
        b = torch.randn(heads, _NOPE, _LORA, device="cuda", dtype=torch.bfloat16)
        b = b.transpose(1, 2)
    absorbed = torch.full(
        (rows, heads, _LORA + _ROPE), _SENTINEL, device="cuda", dtype=torch.bfloat16
    )
    return q[..., :_NOPE].transpose(0, 1), b / _NOPE**0.5, absorbed


def _latent(absorbed: torch.Tensor) -> torch.Tensor:
    return absorbed[..., :_LORA].transpose(0, 1)


def _check(a: torch.Tensor, b: torch.Tensor, absorbed: torch.Tensor) -> None:
    expected = torch.bmm(a.double(), b.double().transpose(1, 2))
    torch.testing.assert_close(
        _latent(absorbed).double(), expected, atol=_ATOL, rtol=_RTOL
    )
    assert bool((absorbed[..., _LORA:] == _SENTINEL).all())


# Rows cover every tile range of _bmm_k128_tiles, its edges and ragged tails.
@pytest.mark.parametrize(
    "rows", [1, 6, 48, 64, 65, 96, 129, 192, 288, 333, 769, 1000, 2048, 4500, 8192]
)
@pytest.mark.parametrize("k_contiguous", [True, False], ids=["k-contig", "n-contig"])
def test_bmm_k128_matches_reference(rows: int, k_contiguous: bool) -> None:
    torch.manual_seed(rows)
    a, b, absorbed = _absorption_operands(rows, k_contiguous)
    assert b.stride(2 if k_contiguous else 1) == 1
    bmm_mod.gluon_bmm_a16w16_k128_gfx1250(a, b, out=_latent(absorbed))
    _check(a, b, absorbed)


def test_bmm_k128_allocates_output_for_sixteen_heads() -> None:
    torch.manual_seed(0)
    a, b, _ = _absorption_operands(300, True, heads=16)
    out = bmm_mod.gluon_bmm_a16w16_k128_gfx1250(a, b)
    assert out.shape == (16, 300, _LORA) and out.is_contiguous()
    expected = torch.bmm(a.double(), b.double().transpose(1, 2))
    torch.testing.assert_close(out.double(), expected, atol=_ATOL, rtol=_RTOL)


@pytest.mark.parametrize("rows", [6, 192, 8192])
@pytest.mark.parametrize("k_contiguous", [True, False], ids=["k-contig", "n-contig"])
def test_bmm_dispatches_absorbed_query_to_gfx1250_kernel(
    rows: int, k_contiguous: bool
) -> None:
    torch.manual_seed(rows)
    a, b, absorbed = _absorption_operands(rows, k_contiguous)
    with patch.object(
        bmm_mod, "_launch_bmm_k128", wraps=bmm_mod._launch_bmm_k128
    ) as launch:
        bmm(a, b, out=_latent(absorbed))
    launch.assert_called_once()
    _check(a, b, absorbed)


def test_bmm_falls_back_to_torch_for_unaligned_rows() -> None:
    torch.manual_seed(0)
    a, b, absorbed = _absorption_operands(40, True, nope_stride=_NOPE + 3)
    assert a.stride(0) % 8
    with patch.object(bmm_mod, "_launch_bmm_k128") as launch:
        bmm(a, b, out=_latent(absorbed))
    launch.assert_not_called()
    _check(a, b, absorbed)


def test_bmm_k128_varying_rows_reuse_compiled_kernels() -> None:
    _, b, _ = _absorption_operands(1, True)

    def run(rows: int) -> None:
        a, _, absorbed = _absorption_operands(rows, True)
        bmm_mod.gluon_bmm_a16w16_k128_gfx1250(a, b, out=_latent(absorbed))

    for rows in (16, 100, 200, 500, 1000, 3000, 8192):
        run(rows)
    with assert_no_triton_compile(bmm_mod._bmm_k128_kernel):
        for rows in (1, 5, 33, 64, 97, 128, 129, 320, 321, 768, 769, 2047, 6143):
            run(rows)


def test_bmm_k128_cuda_graph_replay() -> None:
    torch.manual_seed(0)
    a, b, absorbed = _absorption_operands(96, True)
    out = _latent(absorbed)
    bmm(a, b, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bmm(a, b, out=out)
    a.copy_(torch.randn_like(a))
    absorbed.fill_(_SENTINEL)
    graph.replay()
    torch.cuda.synchronize()
    _check(a, b, absorbed)
