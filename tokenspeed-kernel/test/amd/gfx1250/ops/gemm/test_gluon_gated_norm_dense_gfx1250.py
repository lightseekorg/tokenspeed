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

"""K3's KDA o-projection gated by the input projection's gate sigmoids, on
gfx1250: the QKVFAB GEMV stores the sigmoids, the o-projection GEMV applies
the gated norm."""

import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation.triton import (  # noqa: E402
    rmsnorm_gated_sigmoid,
)
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _select_mv_rmsnorm_gated,
    kimi3_qkvfab_projection,
    kimi3_qkvfab_projection_gates_sigmoid,
    mm,
    mv_rmsnorm_gated,
)
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm as mm_mod  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (  # noqa: E402
    gluon_wmma_tdm_gated_norm_dense_gfx1250,
)

_HEAD_DIM = 128
_HEADS = 12
_GATE = 3 * _HEADS * _HEAD_DIM


def _operands(m: int, n: int, seed: int):
    """The TP8 QKVFAB input and weight, KDA output rows whose heads scale over
    decades, the norm weight and the o-projection weight."""
    k = _HEADS * _HEAD_DIM
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn((m, 7168), device="cuda", generator=generator)
    qkvfab = torch.randn((6288, 7168), device="cuda", generator=generator) / 16
    scale = 10 ** (
        torch.rand((m, _HEADS, 1), device="cuda", generator=generator) * 3 - 1
    )
    core = torch.randn((m, _HEADS, _HEAD_DIM), device="cuda", generator=generator)
    norm_weight = torch.randn(_HEAD_DIM, device="cuda", generator=generator) * 0.2 + 1
    weight = torch.randn((n, k), device="cuda", generator=generator) / 32
    return (
        hidden.to(torch.bfloat16),
        qkvfab.to(torch.bfloat16),
        (core * scale).to(torch.bfloat16).reshape(m, k),
        norm_weight.to(torch.bfloat16),
        weight.to(torch.bfloat16),
    )


def _project(hidden, qkvfab):
    """The projection, and the projection with the gate's sigmoids."""
    sigmoids = torch.full(
        (hidden.shape[0], _HEADS * _HEAD_DIM),
        float("nan"),
        device="cuda",
        dtype=torch.float32,
    )
    with_sigmoids = kimi3_qkvfab_projection(
        hidden, qkvfab, gate_sigmoid=(sigmoids, _GATE)
    )
    return kimi3_qkvfab_projection(hidden, qkvfab), with_sigmoids, sigmoids


def test_qkvfab_gate_reuses_the_tile_across_decode_rows():
    hidden, weight, *_ = _operands(16, 7168, 20261222)
    reference, projected, gates = _project(hidden, weight)
    assert torch.equal(projected, reference)
    _project(hidden[:8], weight)
    with assert_no_triton_compile(mm_mod._wmma_tdm_dense_kernel):
        for m in (2, 6, 7, 9, 12, 15):
            plain, gated, sigmoids = _project(hidden[:m], weight)
            assert torch.equal(plain, reference[:m])
            assert torch.equal(gated, reference[:m])
            assert torch.equal(sigmoids, gates[:m])


def test_gated_output_reuses_warmed_tiles_across_decode_rows():
    hidden, qkvfab, core, norm_weight, weight = _operands(8, 7168, 1729)
    _, _, sigmoids = _project(hidden, qkvfab)
    out = torch.empty((8, 7168), device="cuda", dtype=core.dtype)

    def project(rows):
        mv_rmsnorm_gated(
            core[:rows], sigmoids[:rows], norm_weight, weight, 1e-5, out[:rows]
        )

    project(8)
    expected = out.clone()
    project(4)
    with assert_no_triton_compile(mm_mod._wmma_tdm_gated_norm_dense_kernel):
        for rows in (5, 6, 3, 7, 2, 4, 8):
            out.fill_(float("nan"))
            project(rows)
            assert torch.equal(out[:rows], expected[:rows])
            assert torch.isnan(out[rows:]).all()


# The rows it serves at K3's TP8 width and a ragged column tile; 9-16 rows
# run the kernel directly, as selection leaves them to the KDA verify's norm.
@pytest.mark.parametrize(
    "m,n",
    [(2, 7168), (7, 7168), (8, 7168), (8, 7184), (9, 7168), (16, 7168)],
)
def test_gate_sigmoids_gate_the_o_projection_bit_for_bit(m, n):
    hidden, qkvfab, core, norm_weight, weight = _operands(m, n, 20261205 + m + n)
    assert kimi3_qkvfab_projection_gates_sigmoid(hidden, qkvfab)
    projected, with_sigmoids, sigmoids = _project(hidden, qkvfab)
    assert torch.equal(with_sigmoids, projected)
    gate = projected[:, _GATE : _GATE + _HEADS * _HEAD_DIM]
    selected = _select_mv_rmsnorm_gated(sigmoids, norm_weight, weight)
    if m > 8:
        assert selected is None
    else:
        assert selected.name == "gluon_wmma_dense_gated_norm_gemv_gfx1250"
    expected = mm(
        rmsnorm_gated_sigmoid(
            core, gate, norm_weight, 1e-5, _HEADS, _HEAD_DIM, enable_pdl=False
        ),
        weight,
    )
    storage = torch.full((m, n + 32), float("nan"), device="cuda", dtype=core.dtype)
    actual = storage[:, :n]
    if m > 8:
        gluon_wmma_tdm_gated_norm_dense_gfx1250(
            core, sigmoids, norm_weight, weight, actual, 1e-5
        )
    else:
        mv_rmsnorm_gated(core, sigmoids, norm_weight, weight, 1e-5, actual)
    assert torch.equal(actual, expected)
    assert torch.isnan(storage[:, n:]).all()


@triton.jit
def _sigmoid_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(out_ptr + offsets, tl.sigmoid(x), mask=mask)


def test_gate_sigmoids_match_tl_sigmoid_for_every_bf16_gate():
    """One-hot rows make the gate columns of the product the weight's own BF16
    values, so three projections store the sigmoid of every finite BF16."""
    m, gate_width = 16, _HEADS * _HEAD_DIM
    patterns = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda")
    values = patterns.to(torch.int16).view(torch.bfloat16)
    values = values[torch.isfinite(values.float())]
    hidden = torch.zeros((m, 7168), dtype=torch.bfloat16, device="cuda")
    hidden[torch.arange(m), torch.arange(m)] = 1
    for first in range(0, values.numel(), m * gate_width):
        chunk = values[first : first + m * gate_width]
        qkvfab = torch.zeros((6288, 7168), dtype=torch.bfloat16, device="cuda")
        gate_rows = torch.zeros(gate_width * m, dtype=torch.bfloat16, device="cuda")
        gate_rows[: chunk.numel()] = chunk
        qkvfab[_GATE : _GATE + gate_width, :m] = gate_rows.view(gate_width, m)
        _, projected, sigmoids = _project(hidden, qkvfab)
        gate = projected[:, _GATE : _GATE + gate_width].contiguous()
        expected = torch.empty_like(sigmoids)
        _sigmoid_kernel[(triton.cdiv(gate.numel(), 1024),)](
            gate, expected, gate.numel(), BLOCK=1024
        )
        assert torch.equal(sigmoids.view(torch.int32), expected.view(torch.int32))
