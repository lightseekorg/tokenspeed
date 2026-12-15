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

from __future__ import annotations

from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.attention.mla import mla_normalize_project_query
from tokenspeed_kernel.ops.gemm import (
    kimi3_latent_projection as kernel_kimi3_latent_projection,
)
from tokenspeed_kernel.ops.gemm import (
    kimi3_latent_projection_add3 as kernel_kimi3_latent_projection_add3,
)
from tokenspeed_kernel.ops.gemm import (
    kimi3_mla_qkv_gate_projection as kernel_kimi3_mla_qkv_gate_projection,
)
from tokenspeed_kernel.ops.gemm import (
    kimi3_qkvfab_projection as kernel_kimi3_qkvfab_projection,
)
from tokenspeed_kernel.ops.gemm import (
    kimi3_shared_down_projection as kernel_kimi3_shared_down_projection,
)
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for Kimi K3 gfx1250 projection tests",
        allow_module_level=True,
    )


# 2 and 16 rows: a partial 16-row tile and the M=16 kernel; 32 and 64 rows: a
# partial and a whole 64-row tile; 96 and 288 rows: the mid-M tiles.
@pytest.mark.parametrize("rows", [2, 16, 32, 64, 96, 288])
def test_kimi3_add3_auto_fuses_matches_composed_and_captures(rows: int) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm as dense_module

    torch.manual_seed(1250 + rows)
    hidden_states = torch.randn(rows, 3584, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(7168, 3584, device="cuda", dtype=torch.bfloat16)
    prefix = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16)
    lane = torch.randn(rows, 10752, device="cuda", dtype=torch.bfloat16)
    shared_output = lane[:, 3584:]

    composed = kernel_kimi3_latent_projection_add3(
        hidden_states,
        weight,
        prefix,
        shared_output,
        solution="composed",
    )
    # The Triton add3 control only takes 16 rows.
    forced_solutions = ["gluon_wmma_add3"]
    if rows == 16:
        forced_solutions.append("triton_wmma_add3")
    for solution in forced_solutions:
        forced = kernel_kimi3_latent_projection_add3(
            hidden_states,
            weight,
            prefix,
            shared_output,
            solution=solution,
        )
        torch.testing.assert_close(forced, composed, rtol=2e-2, atol=2e-2)

    with (
        mock.patch.object(
            dense_module,
            "gluon_wmma_tdm_add3_gfx1250",
            wraps=dense_module.gluon_wmma_tdm_add3_gfx1250,
        ) as fused,
        mock.patch.object(
            dense_module,
            "gluon_wmma_tdm_add3_m16_gfx1250",
            wraps=dense_module.gluon_wmma_tdm_add3_m16_gfx1250,
        ) as fused_m16,
    ):
        automatic = kernel_kimi3_latent_projection_add3(
            hidden_states,
            weight,
            prefix,
            shared_output,
        )
    assert fused.call_count + fused_m16.call_count == 1
    torch.cuda.synchronize()
    torch.testing.assert_close(automatic, composed, rtol=2e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel_kimi3_latent_projection_add3(
            hidden_states,
            weight,
            prefix,
            shared_output,
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, composed, rtol=2e-2, atol=2e-2)

    hidden_states.copy_(torch.randn_like(hidden_states))
    prefix.copy_(torch.randn_like(prefix))
    shared_output.copy_(torch.randn_like(shared_output))
    mutated_expected = kernel_kimi3_latent_projection_add3(
        hidden_states,
        weight,
        prefix,
        shared_output,
        solution="composed",
    )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, mutated_expected, rtol=2e-2, atol=2e-2)


def test_kimi3_m16_add3_rejects_non_target_projection() -> None:
    hidden_states = torch.empty(16, 7168, device="cuda", dtype=torch.bfloat16)
    weight = torch.empty(3584, 7168, device="cuda", dtype=torch.bfloat16)
    addend = torch.empty(16, 3584, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="3584->7168"):
        kernel_kimi3_latent_projection_add3(
            hidden_states,
            weight,
            addend,
            addend,
            solution="gluon_wmma_add3",
        )


# Partial and whole 16-row and 64-row tiles.
@pytest.mark.parametrize("num_tokens", [2, 16, 32, 64])
def test_kimi3_mla_qkv_gate_tdm_auto_matches_and_captures(
    num_tokens: int,
) -> None:
    torch.manual_seed(3648 + num_tokens)
    hidden_states = torch.randn(
        num_tokens,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
    )
    weight = torch.randn(3648, 7168, device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(hidden_states, weight)

    forced = kernel_kimi3_mla_qkv_gate_projection(
        hidden_states,
        weight,
        2112,
        solution="gluon_wmma_gfx1250",
    )
    automatic = kernel_kimi3_mla_qkv_gate_projection(
        hidden_states,
        weight,
        2112,
    )
    torch.cuda.synchronize()
    assert forced.packed is not None
    assert automatic.packed is not None
    torch.testing.assert_close(forced.packed, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(automatic.packed, expected, rtol=2e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel_kimi3_mla_qkv_gate_projection(
            hidden_states,
            weight,
            2112,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert captured.packed is not None
    torch.testing.assert_close(captured.packed, expected, rtol=2e-2, atol=2e-2)

    hidden_states.copy_(torch.randn_like(hidden_states))
    mutated_expected = torch.nn.functional.linear(hidden_states, weight)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured.packed,
        mutated_expected,
        rtol=2e-2,
        atol=2e-2,
    )


# Whole and ragged 128-row tiles, then whole and ragged clusters of the warp
# pipeline kernel, which takes over at 4096 rows.
@pytest.mark.parametrize("num_tokens", [512, 4095, 4096, 4097])
def test_kimi3_gfx1250_large_m_latent_projection_matches_and_captures(
    num_tokens: int,
) -> None:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1250 + num_tokens)
    hidden_states = torch.randn(
        num_tokens,
        3584,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        7168,
        3584,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    expected = torch.nn.functional.linear(hidden_states, weight)
    output = torch.empty_like(expected)

    actual = kernel_kimi3_latent_projection(
        hidden_states,
        weight,
        out=output,
    )
    torch.cuda.synchronize()
    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel_kimi3_latent_projection(
            hidden_states,
            weight,
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("num_tokens", [512, 4095, 4097, 8192])
def test_kimi3_gfx1250_large_m_shared_down_matches(
    num_tokens: int,
) -> None:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(2500 + num_tokens)
    hidden_states = torch.randn(
        num_tokens,
        768,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        7168,
        768,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    expected = torch.nn.functional.linear(hidden_states, weight)
    output = torch.empty_like(expected)

    actual = kernel_kimi3_shared_down_projection(
        hidden_states,
        weight,
        out=output,
    )
    torch.cuda.synchronize()
    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("num_tokens", [513, 4095, 8192])
def test_kimi3_gfx1250_large_m_mla_qkv_gate_matches(
    num_tokens: int,
) -> None:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(3250 + num_tokens)
    hidden_states = torch.randn(
        num_tokens,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        3648,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    expected = torch.nn.functional.linear(hidden_states, weight)

    projection = kernel_kimi3_mla_qkv_gate_projection(
        hidden_states,
        weight,
        2112,
    )
    torch.cuda.synchronize()
    assert projection.packed is None
    torch.testing.assert_close(
        projection.qkv,
        expected[:, :2112],
        rtol=2e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(
        projection.gate,
        expected[:, 2112:],
        rtol=2e-2,
        atol=2e-2,
    )


# Auto runs one GEMM over the packed weight, returned as views of it, at
# 512-3072, 4096-4352 and 5889-7168 rows, with the two GEMMs' bits at
# 641-1024 (the dense kernel's 128 x 128 tiles) and 2689-3072 (the large-M
# kernel's tiles) and elsewhere their accuracy against fp32 (only the order
# of the K sums differs); the rows between the ranges keep the two GEMMs.
@pytest.mark.parametrize(
    "num_tokens,form",
    [
        (512, "sum_order"),
        (1024, "bitwise"),
        (3072, "bitwise"),
        (4096, "sum_order"),
        (7168, "sum_order"),
    ],
)
def test_kimi3_gfx1250_mla_qkv_gate_packed_rows(num_tokens: int, form: str) -> None:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(3648 + num_tokens)
    hidden_states = torch.randn(
        num_tokens,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        3648,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )

    automatic = kernel_kimi3_mla_qkv_gate_projection(hidden_states, weight, 2112)
    assert automatic.packed is None
    assert (automatic.qkv.stride(0) == 3648) == (form != "two")
    if form == "two":
        return
    split = kernel_kimi3_mla_qkv_gate_projection(
        hidden_states,
        weight,
        2112,
        solution="gluon_largem_gfx1250" if num_tokens < 4096 else "split",
    )
    got = torch.cat((automatic.qkv, automatic.gate), dim=1)
    want = torch.cat((split.qkv, split.gate), dim=1)
    if form == "bitwise":
        assert torch.equal(got, want)
        return
    reference = hidden_states.float() @ weight.float().T
    error = (got.float() - reference).abs().max()
    assert error <= 1.25 * (want.float() - reference).abs().max()
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)


def test_kimi3_gfx1250_large_m_mla_query_matches() -> None:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(3400)
    query = torch.randn(
        513,
        1536,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    kv = torch.randn(
        513,
        512,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    query_norm_weight = torch.randn(
        1536,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    kv_norm_weight = torch.randn(
        512,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    projection_weight = torch.randn(
        2304,
        1536,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    eps = 1e-6
    query_fp32 = query.float()
    expected_query_norm = (
        query_fp32
        * torch.rsqrt(query_fp32.square().mean(dim=-1, keepdim=True) + eps)
        * query_norm_weight.float()
    ).to(query.dtype)
    kv_fp32 = kv.float()
    expected_kv = (
        kv_fp32
        * torch.rsqrt(kv_fp32.square().mean(dim=-1, keepdim=True) + eps)
        * kv_norm_weight.float()
    ).to(kv.dtype)
    expected_query = torch.nn.functional.linear(
        expected_query_norm,
        projection_weight,
    )

    actual_query, absorbed_query = mla_normalize_project_query(
        query,
        kv,
        query_norm_weight,
        kv_norm_weight,
        projection_weight,
        eps=eps,
    )
    torch.cuda.synchronize()
    assert absorbed_query is None
    torch.testing.assert_close(
        actual_query,
        expected_query,
        rtol=2e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(kv, expected_kv, rtol=2e-2, atol=2e-2)


# Partial and whole 16-row and 64-row tiles.
@pytest.mark.parametrize("num_tokens", [2, 16, 32, 64])
def test_kimi3_kda_qkvfab_tdm_auto_matches_and_captures(
    num_tokens: int,
) -> None:
    torch.manual_seed(6288 + num_tokens)
    hidden_states = torch.randn(
        num_tokens,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
    )
    weight = torch.randn(6288, 7168, device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(hidden_states, weight)
    output = torch.empty_like(expected)

    forced = kernel_kimi3_qkvfab_projection(
        hidden_states,
        weight,
        solution="gluon_wmma_gfx1250",
    )
    automatic = kernel_kimi3_qkvfab_projection(
        hidden_states,
        weight,
        out=output,
    )
    torch.cuda.synchronize()
    assert automatic.data_ptr() == output.data_ptr()
    torch.testing.assert_close(forced, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(automatic, expected, rtol=2e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel_kimi3_qkvfab_projection(
            hidden_states,
            weight,
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, rtol=2e-2, atol=2e-2)

    hidden_states.copy_(torch.randn_like(hidden_states))
    mutated_expected = torch.nn.functional.linear(hidden_states, weight)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured,
        mutated_expected,
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize("num_tokens", [513, 4095, 8192])
def test_kimi3_gfx1250_large_m_qkvfab_matches(
    num_tokens: int,
) -> None:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(3500 + num_tokens)
    hidden_states = torch.randn(
        num_tokens,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        6288,
        7168,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    expected = torch.nn.functional.linear(hidden_states, weight)

    actual = kernel_kimi3_qkvfab_projection(
        hidden_states,
        weight,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_kimi3_gfx1250_large_m_linear_o_proj_shape_matches() -> None:
    from tokenspeed_kernel.ops.gemm import _try_gluon_largem_gfx1250

    generator = torch.Generator(device="cuda")
    generator.manual_seed(3600)
    hidden_states = torch.randn(
        512,
        1536,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        7168,
        1536,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    expected = torch.nn.functional.linear(hidden_states, weight)

    actual = _try_gluon_largem_gfx1250(hidden_states, weight)
    torch.cuda.synchronize()
    assert actual is not None
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


# One wave of 128 x 64 tiles, 128 x 128 dense tiles, then the large-M tiles.
@pytest.mark.parametrize("num_tokens", [512, 1024, 4096])
def test_kimi31_gfx1250_packed_dsa_input_projection_matches(num_tokens: int) -> None:
    from tokenspeed_kernel.ops.gemm import mm

    generator = torch.Generator(device="cuda")
    generator.manual_seed(3700 + num_tokens)
    hidden_states = torch.randn(
        num_tokens, 7168, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    weight = torch.randn(
        3808, 7168, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    expected = torch.nn.functional.linear(hidden_states, weight)

    actual = mm(hidden_states, weight)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


# Auto runs the Gluon kernel only for BF16, on both its 16- and 64-row tiles;
# FP16 auto and a forced torch solution keep torch.mm.
@pytest.mark.parametrize(
    "rows,width,solution,dtype",
    [
        pytest.param(2, 64, "auto", torch.bfloat16, id="2-64-auto-bf16"),
        pytest.param(17, 16, "auto", torch.bfloat16, id="17-16-auto-bf16"),
        pytest.param(17, 16, "auto", torch.float16, id="17-16-auto-fp16"),
        pytest.param(2, 64, "torch", torch.bfloat16, id="2-64-torch-bf16"),
    ],
)
def test_kimi3_shared_down_strided_output_contract(
    dtype, solution, rows, width
) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm as dense_module

    torch.manual_seed(1796)
    hidden_states = torch.randn(rows, 768, device="cuda", dtype=dtype)
    weight = torch.randn(width, 768, device="cuda", dtype=dtype)
    lane = torch.full((rows, width + 32), -7, device="cuda", dtype=dtype)
    out = lane[:, 32:]
    expected = torch.mm(hidden_states, weight.T)
    with mock.patch.object(
        dense_module,
        "gluon_wmma_tdm_dense_gfx1250",
        wraps=dense_module.gluon_wmma_tdm_dense_gfx1250,
    ) as wmma:
        actual = kernel_kimi3_shared_down_projection(
            hidden_states, weight, out=out, solution=solution
        )
        assert wmma.called == (dtype == torch.bfloat16 and solution == "auto")
    assert actual is out
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    assert torch.all(lane[:, :32] == -7)


@pytest.mark.parametrize("noncontiguous", ["input", "weight"])
def test_kimi3_shared_down_strided_inputs_use_torch(noncontiguous) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16 import mm as dense_module

    torch.manual_seed(1796)
    hidden_states = torch.randn(2, 768, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(64, 768, device="cuda", dtype=torch.bfloat16)
    if noncontiguous == "input":
        hidden_states = hidden_states.T.contiguous().T
    else:
        weight = weight.T.contiguous().T
    lane = torch.empty(2, 96, device="cuda", dtype=torch.bfloat16)
    out = lane[:, 32:]
    expected = torch.empty_strided(
        out.shape, out.stride(), device=out.device, dtype=out.dtype
    )
    torch.mm(hidden_states, weight.T, out=expected)
    with mock.patch.object(dense_module, "gluon_wmma_tdm_dense_gfx1250") as wmma:
        actual = kernel_kimi3_shared_down_projection(
            hidden_states, weight, out=out, solution="auto"
        )
        wmma.assert_not_called()
    assert actual is out
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
