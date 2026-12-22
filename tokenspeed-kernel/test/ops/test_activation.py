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

import sys
from typing import Any

import pytest
import tokenspeed_kernel.ops.activation.triton as activation_triton
import torch
from tokenspeed_kernel.numerics.torch.activation import (
    torch_fused_gate_sigmoid_mul_add,
    torch_fused_swiglu_fp8_ue8m0,
    torch_relu2,
    torch_sigmoid_mul,
    torch_silu_and_mul,
    torch_situ_and_mul,
    torch_swiglu_oai,
)
from tokenspeed_kernel.numerics.torch.quantization import (
    ue8m0_to_float,
    unpack_ue8m0_words,
)
from tokenspeed_kernel.ops.activation import silu_and_mul as dispatched_silu_and_mul
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.ops.activation.triton import (
    _moe_finalize_gate_add_kernel,
    _relu2_kernel,
    fused_gate_sigmoid_mul_add,
    moe_finalize_add_shared,
    moe_finalize_deferred,
    moe_finalize_gate_add,
    relu2,
    sigmoid_mul,
    silu_and_mul,
    situ_and_mul,
    swiglu_oai,
)
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from utils import assert_no_triton_compile, assert_warmup_covers

platform = current_platform()
torch.manual_seed(42)

pytestmark = pytest.mark.skipif(
    not (platform.is_nvidia or platform.is_amd),
    reason="Triton activation tests require an NVIDIA or AMD GPU.",
)


@pytest.fixture(autouse=True)
def disable_pdl():
    previous = pdl_enabled()
    pdl_enabled(overwrite=False)
    yield
    pdl_enabled(overwrite=previous)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    # Qwen3.5 attn_output_gate decode shapes (num_tokens, num_heads * head_dim).
    [(1, 4096), (17, 6144), (128, 4096), (256, 8192)],
)
def test_sigmoid_mul_matches_eager(
    dtype: torch.dtype, shape: tuple[int, int], device: str
) -> None:
    x = torch.randn(shape, device=device, dtype=dtype)
    gate = torch.randn(shape, device=device, dtype=dtype)
    ref = torch_sigmoid_mul(x, gate, None)

    out = sigmoid_mul(x.clone(), gate)

    tol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_sigmoid_mul_is_inplace(device: str) -> None:
    x = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    same = sigmoid_mul(x, gate)
    assert same.data_ptr() == x.data_ptr()


def test_sigmoid_mul_empty(device: str) -> None:
    x = torch.empty(0, 256, device=device, dtype=torch.bfloat16)
    gate = torch.empty_like(x)
    out = sigmoid_mul(x, gate)
    assert out.shape == x.shape


def test_sigmoid_mul_rejects_shape_mismatch(device: str) -> None:
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    gate = torch.randn(4, 16, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shape mismatch"):
        sigmoid_mul(x, gate)


def test_sigmoid_mul_rejects_dtype_mismatch(device: str) -> None:
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    gate = torch.randn(4, 32, device=device, dtype=torch.float16)
    with pytest.raises(ValueError, match="dtype mismatch"):
        sigmoid_mul(x, gate)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,head_dim",
    # qwen3.5 attn_output_gate variants: q=16/kv=2/d=256 (base default) plus
    # head_dim=128 fall-backs.
    [(16, 2, 256), (32, 8, 128), (40, 8, 128), (48, 8, 128)],
)
def test_sigmoid_mul_strided_gate_from_qkv_split(
    dtype: torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    device: str,
) -> None:
    """Runtime path: gate is the [T, H, D] strided view obtained via
    ``qkv.split`` → ``.view(T, H, 2*D)`` → ``torch.chunk(q_gate, 2, dim=-1)``.
    ``gate.stride(0)`` is the full qkv row width (q_size*2 + 2*kv_size),
    not just H*2*D. The kernel must read this strided view directly without
    a contiguous copy."""
    num_tokens = 19
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    qkv = torch.randn(num_tokens, 2 * q_size + 2 * kv_size, device=device, dtype=dtype)
    q_gate, _k, _v = qkv.split([2 * q_size, kv_size, kv_size], dim=-1)
    q_gate = q_gate.view(num_tokens, num_heads, 2 * head_dim)
    _q, gate = torch.chunk(q_gate, 2, dim=-1)
    # Lock in the production-shape stride: row stride is the full qkv width.
    assert not gate.is_contiguous()
    assert gate.stride(0) == 2 * q_size + 2 * kv_size
    assert gate.stride(-1) == 1

    x = torch.randn(num_tokens, q_size, device=device, dtype=dtype)
    ref = x.to(torch.float32) * gate.reshape(num_tokens, -1).to(torch.float32).sigmoid()
    ref = ref.to(dtype)

    out = sigmoid_mul(x.clone(), gate)

    tol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_sigmoid_mul_rejects_4d_gate(device: str) -> None:
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    gate = torch.randn(4, 2, 4, 4, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="gate must be 2D or 3D"):
        sigmoid_mul(x, gate)


def _headed_gate(
    layout: str, tokens: int, heads: int, head_dim: int, dtype: torch.dtype, device
) -> torch.Tensor:
    """A gate for ``[tokens, heads * head_dim]``: 2D, 3D, or the strided 3D gate
    half of a packed ``[tokens, heads, 2 * head_dim]`` tensor."""
    packed = (4 * torch.randn(tokens, heads, 2 * head_dim, device=device)).to(dtype)
    gate = packed[..., head_dim:]
    if layout == "strided":
        return gate
    gate = gate.contiguous()
    return gate.reshape(tokens, -1) if layout == "2d" else gate


@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("layout", ["2d", "3d", "strided"])
# Decode rows on one narrow tile; prefill rows on two wide tiles, the second partly masked.
@pytest.mark.parametrize("tokens,heads", [(19, 8), (600, 24)])
def test_sigmoid_mul_head_bias_matches_eager(
    tokens: int,
    heads: int,
    layout: str,
    dtype: torch.dtype,
    bias_dtype: torch.dtype,
    device: str,
) -> None:
    head_dim = 128
    x = torch.randn(tokens, heads * head_dim, device=device, dtype=dtype)
    gate = _headed_gate(layout, tokens, heads, head_dim, dtype, device)
    bias = torch.randn(heads, device=device)
    # Saturate two heads to cover exp overflow and underflow.
    bias[:2] = torch.tensor([100.0, -100.0])
    bias = bias.to(bias_dtype)
    ref = torch_sigmoid_mul(x, gate, bias)

    out = sigmoid_mul(x.clone(), gate, head_bias=bias)

    # On NVIDIA the kernel rounds each FP32 operation as the eager expression does.
    tol = 0 if platform.is_nvidia else (1e-2 if dtype == torch.bfloat16 else 5e-3)
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_sigmoid_mul_compiles_once_per_tile_width(device: str) -> None:
    """One compile per tile width, none per token count."""
    x = torch.randn(1100, 12 * 128, device=device, dtype=torch.bfloat16)
    gate = _headed_gate("strided", 1100, 12, 128, torch.bfloat16, device)
    bias = torch.randn(12, device=device, dtype=torch.bfloat16)

    def run(tokens: int) -> None:
        sigmoid_mul(x[:tokens], gate[:tokens], head_bias=bias)

    run(1)
    run(601)
    with assert_no_triton_compile(activation_triton._sigmoid_mul_kernel):
        for tokens in (2, 16, 37, 511, 512, 1024, 1100):
            run(tokens)


def test_sigmoid_mul_warmup_and_gate_strides_reuse_binaries(device: str) -> None:
    """Warmup covers both tiles and varying gate pitches reuse binaries."""
    heads, head_dim = 12, 128
    hidden_dim = heads * head_dim
    x = torch.randn(600, hidden_dim, device=device, dtype=torch.bfloat16)

    def run(tokens: int, extra_cols: int, head_pad: int) -> None:
        packed = torch.randn(
            tokens,
            heads * (head_dim + head_pad) + extra_cols,
            device=device,
            dtype=torch.bfloat16,
        )
        if head_pad == 0:
            gate = packed[:, :hidden_dim]
        else:
            gate = packed[:, : heads * (head_dim + head_pad)].view(
                tokens, heads, head_dim + head_pad
            )[:, :, :head_dim]
        ref = torch_sigmoid_mul(x[:tokens], gate, None)
        out = sigmoid_mul(x[:tokens].clone(), gate)
        tol = 1e-2
        torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    def warm() -> None:
        # Warm both 2D (head_dim=hidden_dim) and 3D (head_dim=128) gate layouts.
        with kernel_warmup(enabled=True):
            run(1, 0, 0)
            run(1, 0, 8)

    assert_warmup_covers(
        (activation_triton._sigmoid_mul_kernel,),
        warm,
        lambda case: run(*case),
        (
            (1, 0, 0),
            (16, 2112, 0),
            (37, 13, 0),
            (511, 0, 128),
            (512, 0, 0),
            (600, 2112, 0),
            (600, 7, 3),
        ),
    )


@pytest.mark.parametrize("head_bias", [False, True])
@pytest.mark.parametrize("layout", ["2d", "3d", "strided"])
def test_sigmoid_mul_launch_arguments(
    layout: str, head_bias: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host side only, with the launch recorded: without ``head_bias`` the launch
    is the one existing callers had; with it the bias and the per-head split of a
    2D gate reach the kernel."""
    launches = []

    class _Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((args, kwargs))

    monkeypatch.setattr(activation_triton, "_sigmoid_mul_kernel", _Kernel())
    tokens, heads, head_dim = 3, 4, 64
    gate = _headed_gate(layout, tokens, heads, head_dim, torch.bfloat16, "cpu")
    x = torch.randn(tokens, heads * head_dim, dtype=torch.bfloat16)
    bias = torch.randn(heads) if head_bias else None

    assert sigmoid_mul(x, gate, bias) is x

    ((args, kwargs),) = launches
    assert args[0] is x and args[1] is gate and args[2] is bias
    width = heads * head_dim
    split_2d = head_dim if head_bias else width
    assert kwargs == {
        "hidden_dim": width,
        "head_dim": split_2d if layout == "2d" else head_dim,
        "gate_row_stride": gate.stride(0),
        "gate_head_stride": split_2d if layout == "2d" else gate.stride(1),
        "BLOCK_SIZE": width,
        "ENABLE_PDL": False,
    }


@pytest.mark.parametrize(
    "gate_shape,bias,match",
    [
        ((4, 4, 8), torch.ones(2), "num_heads mismatch"),
        ((4, 32), torch.ones(5), "hidden_dim mismatch"),
        ((4, 32), torch.ones(0), "hidden_dim mismatch"),
        ((4, 4, 8), torch.ones(4, 2)[:, 0], "contiguous 1D"),
        ((4, 4, 8), torch.ones(1, 4), "contiguous 1D"),
        ((4, 4, 8), torch.ones(4, dtype=torch.int32), "bf16, fp16 or fp32"),
    ],
    ids=["3d_heads", "2d_split", "empty", "strided", "2d_bias", "int32"],
)
def test_sigmoid_mul_rejects_bad_head_bias(
    gate_shape: tuple[int, ...], bias: torch.Tensor, match: str
) -> None:
    # Host-side checks run before any launch, so CPU tensors suffice.
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    gate = torch.randn(gate_shape, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=match):
        sigmoid_mul(x, gate, head_bias=bias)


# --- silu_and_mul tests ---


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 7168 * 2), (17, 1024), (128, 9216 * 2)])
def test_silu_and_mul_matches_eager(
    dtype: torch.dtype, shape: tuple[int, int], device: str
) -> None:
    x = torch.randn(shape, device=device, dtype=dtype)
    ref = torch_silu_and_mul(x, None)

    out = silu_and_mul(x)

    tol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_silu_and_mul_writes_provided_output(device: str) -> None:
    x = torch.randn(8, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty(8, 256, device=device, dtype=torch.bfloat16)
    same = silu_and_mul(x, out)
    assert same.data_ptr() == out.data_ptr()


def test_silu_and_mul_applies_glm_clamp(device: str) -> None:
    x = torch.randn(17, 512, device=device, dtype=torch.bfloat16) * 20
    ref = torch_silu_and_mul(x, 10.0)

    out = silu_and_mul(x, limit=10.0)

    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_silu_and_mul_empty(device: str) -> None:
    x = torch.empty(0, 512, device=device, dtype=torch.bfloat16)
    out = silu_and_mul(x)
    assert out.shape == (0, 256)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_dispatched_silu_and_mul_empty(dtype: torch.dtype, device: str) -> None:
    """The platform entry point handles no rows whichever leaf it picks.

    Rows legitimately reach zero on a rank with nothing to compute -- an idle
    attention-DP rank, or a block drafter's idle forward, which still runs its
    layers so its collectives stay aligned with its peers. A zero-row launch
    is a zero grid dimension, which CUDA rejects outright, so the leaf must
    never be reached: the Triton leaf returns early, but the vendor leaf this
    dispatch prefers on NVIDIA does not.
    """
    x = torch.empty(0, 512, device=device, dtype=dtype)

    out = dispatched_silu_and_mul(x)

    assert out.shape == (0, 256)
    assert out.dtype == dtype
    assert out.device.type == x.device.type


def test_dispatched_silu_and_mul_empty_keeps_the_provided_output(
    device: str,
) -> None:
    """A caller that preallocated the output gets that tensor back, as it does
    for a non-empty input, instead of a fresh one it then ignores."""
    x = torch.empty(0, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty(0, 256, device=device, dtype=torch.bfloat16)

    assert dispatched_silu_and_mul(x, out).data_ptr() == out.data_ptr()


def test_dispatched_silu_and_mul_empty_keeps_the_leading_dimensions(
    device: str,
) -> None:
    """Only the last axis halves; an empty batch keeps its own shape rather
    than collapsing to two dimensions."""
    x = torch.empty(4, 0, 512, device=device, dtype=torch.bfloat16)

    assert dispatched_silu_and_mul(x).shape == (4, 0, 256)


def test_dispatched_silu_and_mul_empty_with_a_clamp(device: str) -> None:
    """The clamped route (GLM's ``limit``) takes the same empty guard."""
    x = torch.empty(0, 512, device=device, dtype=torch.bfloat16)

    assert dispatched_silu_and_mul(x, limit=10.0).shape == (0, 256)


def test_silu_and_mul_rejects_bad_output_shape(device: str) -> None:
    x = torch.randn(4, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty(4, 128, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out shape"):
        silu_and_mul(x, out)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_swiglu_oai_matches_reference(dtype: torch.dtype, device: str) -> None:
    x = torch.randn(17, 256, device=device, dtype=dtype)
    ref = torch_swiglu_oai(x, 1.702, 7.0)

    out = swiglu_oai(x, alpha=1.702, limit=7.0)

    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


# --- situ_and_mul tests ---


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 17, 128])
@pytest.mark.parametrize("linear_beta", [None, 25.0])
def test_situ_and_mul_matches_eager_latent_moe_shape(
    dtype: torch.dtype,
    num_tokens: int,
    linear_beta: float | None,
    device: str,
) -> None:
    x = torch.randn(num_tokens, 2 * 3072, device=device, dtype=dtype)
    ref = torch_situ_and_mul(x, 4.0, linear_beta)

    out = situ_and_mul(x, beta=4.0, linear_beta=linear_beta)

    tol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_situ_and_mul_writes_provided_output(device: str) -> None:
    x = torch.randn(8, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty(8, 256, device=device, dtype=torch.bfloat16)
    same = situ_and_mul(x, out, beta=4.0, linear_beta=25.0)
    assert same.data_ptr() == out.data_ptr()


def test_situ_and_mul_writes_noncontiguous_output(device: str) -> None:
    x = torch.randn(2, 3, 64, device=device, dtype=torch.bfloat16)
    expected = torch_situ_and_mul(x, 4.0, 25.0)

    backing = torch.empty(3, 2, 32, device=device, dtype=x.dtype)
    out = backing.permute(1, 0, 2)
    assert not out.is_contiguous()
    assert out.stride(-1) == 1

    same = situ_and_mul(x, out, beta=4.0, linear_beta=25.0)

    assert same.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


def test_situ_and_mul_rejects_invalid_beta(device: str) -> None:
    x = torch.randn(1, 64, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="beta must be positive"):
        situ_and_mul(x, beta=0.0)


# --- fused_gate_sigmoid_mul_add tests ---


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "num_tokens,hidden_dim",
    [(1, 3584), (1, 5120), (17, 3584), (128, 5120), (256, 3584)],
)
def test_fused_gate_sigmoid_mul_add_matches_eager(
    dtype: torch.dtype, num_tokens: int, hidden_dim: int, device: str
) -> None:
    hidden_states = torch.randn(num_tokens, hidden_dim, device=device, dtype=dtype)
    gate_weight = torch.randn(hidden_dim, device=device, dtype=dtype)
    shared_output = torch.randn(num_tokens, hidden_dim, device=device, dtype=dtype)
    final = torch.randn(num_tokens, hidden_dim, device=device, dtype=dtype)

    ref = torch_fused_gate_sigmoid_mul_add(
        hidden_states, gate_weight, shared_output, final
    )

    out = fused_gate_sigmoid_mul_add(
        hidden_states,
        gate_weight,
        shared_output.clone(),
        final.clone(),
    )

    tol = 1e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


def test_fused_gate_sigmoid_mul_add_is_inplace(device: str) -> None:
    hidden_states = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    gate_weight = torch.randn(256, device=device, dtype=torch.bfloat16)
    shared_output = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    final = torch.randn(8, 256, device=device, dtype=torch.bfloat16)

    result = fused_gate_sigmoid_mul_add(
        hidden_states, gate_weight, shared_output, final
    )
    assert result.data_ptr() == final.data_ptr()


def test_fused_gate_sigmoid_mul_add_empty(device: str) -> None:
    hidden_states = torch.empty(0, 256, device=device, dtype=torch.bfloat16)
    gate_weight = torch.randn(256, device=device, dtype=torch.bfloat16)
    shared_output = torch.empty(0, 256, device=device, dtype=torch.bfloat16)
    final = torch.empty(0, 256, device=device, dtype=torch.bfloat16)

    out = fused_gate_sigmoid_mul_add(hidden_states, gate_weight, shared_output, final)
    assert out.shape == (0, 256)


# --- moe_finalize_gate_add tests ---


def _moe_finalize_inputs(
    num_tokens: int,
    hidden_dim: int,
    top_k: int,
    pad: int,
    weight_dtype: torch.dtype,
    device: str,
):
    rows = num_tokens * top_k + 13
    gemm2_out = torch.randn(rows, hidden_dim + pad, device=device, dtype=torch.bfloat16)
    permuted = torch.randperm(rows, device=device)[: num_tokens * top_k]
    permuted = permuted.to(torch.int32)
    permuted[::7] = -1  # routes whose expert lives on another rank
    expert_weights = torch.rand(num_tokens, top_k, device=device).to(weight_dtype)
    hidden_states = torch.randn(
        num_tokens, hidden_dim, device=device, dtype=torch.bfloat16
    )
    gate_weight = torch.randn(hidden_dim, device=device, dtype=torch.bfloat16) * 0.02
    shared_output = torch.randn(
        num_tokens, hidden_dim, device=device, dtype=torch.bfloat16
    )
    return (
        gemm2_out,
        permuted,
        expert_weights,
        hidden_states,
        gate_weight,
        shared_output,
    )


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "num_tokens,hidden_dim,top_k,pad",
    [(1, 2560, 10, 0), (17, 2560, 10, 0), (160, 2560, 10, 0), (5, 3072, 8, 256)],
)
def test_moe_finalize_gate_add_matches_finalize_then_gate(
    num_tokens: int,
    hidden_dim: int,
    top_k: int,
    pad: int,
    weight_dtype: torch.dtype,
    device: str,
) -> None:
    gemm2_out, permuted, weights, hidden, gate_weight, shared = _moe_finalize_inputs(
        num_tokens, hidden_dim, top_k, pad, weight_dtype, device
    )
    # Finalize: fp32 sum over k in order, one bf16 rounding; then the gate add.
    rows = gemm2_out[permuted.clamp_min(0).long(), :hidden_dim].float()
    rows = rows.view(num_tokens, top_k, hidden_dim)
    valid = (permuted >= 0).view(num_tokens, top_k, 1)
    routed = torch.zeros(num_tokens, hidden_dim, device=device)
    for k in range(top_k):
        routed = torch.where(
            valid[:, k], routed + weights[:, k : k + 1].float() * rows[:, k], routed
        )
    ref = fused_gate_sigmoid_mul_add(
        hidden, gate_weight, shared, routed.to(torch.bfloat16)
    )

    out = moe_finalize_gate_add(
        gemm2_out, permuted, weights, hidden, gate_weight, shared
    )

    assert out.shape == (num_tokens, hidden_dim) and out.dtype == torch.bfloat16
    # The kernel issues each weighted add as an FMA; the reference rounds the
    # product first, so a bf16 result may move by one ulp.
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [1, 17, 600])
def test_moe_finalize_gate_add_token_order_matches_identity_map(
    num_tokens: int, device: str
) -> None:
    gemm2_out, _, weights, hidden, gate_weight, shared = _moe_finalize_inputs(
        num_tokens, 2560, 10, 0, torch.float32, device
    )
    identity = torch.arange(num_tokens * 10, device=device, dtype=torch.int32)
    mapped = moe_finalize_gate_add(
        gemm2_out, identity, weights, hidden, gate_weight, shared
    )
    # None: row token * top_k + k holds route k of the token.
    token_order = moe_finalize_gate_add(
        gemm2_out, None, weights, hidden, gate_weight, shared
    )
    torch.testing.assert_close(token_order, mapped, atol=0, rtol=0)


@pytest.mark.parametrize("token_order", [False, True])
def test_moe_finalize_deferred_matches_the_gate_add(
    token_order: bool, device: str
) -> None:
    gemm2_out, permuted, weights, hidden, gate_weight, shared = _moe_finalize_inputs(
        17, 2560, 10, 0, torch.float32, device
    )
    route_rows = None if token_order else permuted
    expected = moe_finalize_gate_add(
        gemm2_out, route_rows, weights, hidden, gate_weight, shared
    )
    actual = moe_finalize_deferred(
        DeferredMoEOutput(
            route_outputs=gemm2_out,
            route_rows=route_rows,
            route_weights=weights,
            moe_input=hidden,
            shared_gate_weight=gate_weight,
            shared_output=shared,
        )
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("token_order", [False, True])
@pytest.mark.parametrize(
    "num_tokens,hidden_dim,top_k,pad",
    [(1, 2560, 10, 0), (17, 6144, 8, 0), (5, 3072, 8, 256)],
)
def test_moe_finalize_add_shared_is_the_gate_add_with_a_unit_gate(
    num_tokens: int,
    hidden_dim: int,
    top_k: int,
    pad: int,
    token_order: bool,
    with_shared: bool,
    device: str,
) -> None:
    gemm2_out, permuted, weights, _, _, shared = _moe_finalize_inputs(
        num_tokens, hidden_dim, top_k, pad, torch.float32, device
    )
    if token_order:
        permuted = None
    # sigmoid(hidden . gate) of a 2560+ sum rounds to 1.0 in FP32, so the gate
    # add adds the shared output itself (a zero one leaves the routed sum).
    ones = torch.ones(num_tokens, hidden_dim, device=device, dtype=torch.bfloat16)
    gate = torch.ones(hidden_dim, device=device, dtype=torch.bfloat16)
    added = shared if with_shared else torch.zeros_like(shared)
    expected = moe_finalize_gate_add(gemm2_out, permuted, weights, ones, gate, added)
    actual = moe_finalize_add_shared(
        gemm2_out, permuted, weights, shared if with_shared else None, hidden_dim
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_moe_finalize_gate_add_empty(device: str) -> None:
    out = moe_finalize_gate_add(
        torch.empty(0, 256, device=device, dtype=torch.bfloat16),
        torch.empty(0, device=device, dtype=torch.int32),
        torch.empty(0, 4, device=device, dtype=torch.bfloat16),
        torch.empty(0, 256, device=device, dtype=torch.bfloat16),
        torch.randn(256, device=device, dtype=torch.bfloat16),
        torch.empty(0, 256, device=device, dtype=torch.bfloat16),
    )
    assert out.shape == (0, 256)


def test_moe_finalize_gate_add_rejects_bad_shapes(device: str) -> None:
    gemm2_out, permuted, weights, hidden, gate_weight, shared = _moe_finalize_inputs(
        3, 256, 2, 0, torch.bfloat16, device
    )
    with pytest.raises(ValueError, match="shared_output"):
        moe_finalize_gate_add(
            gemm2_out, permuted, weights, hidden, gate_weight, shared[:2]
        )
    with pytest.raises(ValueError, match="gemm2_out"):
        moe_finalize_gate_add(
            gemm2_out[:, :128], permuted, weights, hidden, gate_weight, shared
        )
    with pytest.raises(ValueError, match="expanded_idx_to_permuted_idx"):
        moe_finalize_gate_add(
            gemm2_out, permuted[:-1], weights, hidden, gate_weight, shared
        )


def test_moe_finalize_gate_add_compiles_once_across_batch_sizes(device: str) -> None:
    def run(num_tokens: int, spare_rows: int) -> None:
        gemm2_out, *args = _moe_finalize_inputs(
            num_tokens, 2560, 10, 0, torch.bfloat16, device
        )
        # The expert layout pads gemm2_out with rows that no route reads.
        spare = gemm2_out.new_zeros(spare_rows, gemm2_out.shape[1])
        moe_finalize_gate_add(torch.cat([gemm2_out, spare]), *args)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            run(3, 0)

    # Decode sizes keep column programs; prefill sizes take one program per row.
    assert_warmup_covers(
        (_moe_finalize_gate_add_kernel,),
        warm,
        lambda case: run(*case),
        ((1, 0), (1, 100), (16, 7), (37, 0), (300, 64), (600, 0), (4096, 13)),
    )


class _GridRecorder:
    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel
        self.grids: list[tuple[int, ...]] = []

    def __getitem__(self, grid: tuple[int, ...]) -> Any:
        self.grids.append(tuple(grid))
        return self.kernel[grid]


def _force_finalize_layout(monkeypatch: pytest.MonkeyPatch, rows: bool) -> None:
    monkeypatch.setattr(
        activation_triton, "_FINALIZE_ROW_PROGRAM_MIN_COLUMNS", 0 if rows else 2**31
    )
    monkeypatch.setattr(
        activation_triton, "_FINALIZE_ROW_PROGRAM_MIN_PROGRAMS_PER_SM", 0
    )


@pytest.mark.parametrize("num_tokens", [3, 600])
@pytest.mark.parametrize(
    "hidden_dim,top_k,pad",
    [(2048, 10, 0), (2560, 10, 0), (3072, 8, 256), (4096, 8, 0), (7168, 8, 0)],
)
def test_moe_finalize_gate_add_row_programs_match_column_programs(
    num_tokens: int,
    hidden_dim: int,
    top_k: int,
    pad: int,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One program per row writes the same bits as 1024-column programs."""
    inputs = _moe_finalize_inputs(
        num_tokens, hidden_dim, top_k, pad, torch.bfloat16, device
    )
    recorder = _GridRecorder(_moe_finalize_gate_add_kernel)
    monkeypatch.setattr(activation_triton, "_moe_finalize_gate_add_kernel", recorder)
    _force_finalize_layout(monkeypatch, rows=True)
    rows = moe_finalize_gate_add(*inputs)
    _force_finalize_layout(monkeypatch, rows=False)
    columns = moe_finalize_gate_add(*inputs)

    assert recorder.grids == [
        (num_tokens, 1),
        (num_tokens, (hidden_dim + 1023) // 1024),
    ]
    assert torch.count_nonzero(rows) > 0
    assert torch.equal(rows, columns)


@pytest.mark.parametrize("hidden_dim", [1024, 2048, 2560, 4096, 7168])
def test_moe_finalize_gate_add_rows_take_one_program_once_columns_fill_the_gpu(
    hidden_dim: int, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _GridRecorder(_moe_finalize_gate_add_kernel)
    monkeypatch.setattr(activation_triton, "_moe_finalize_gate_add_kernel", recorder)
    columns = (hidden_dim + 1023) // 1024
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    floor = activation_triton._FINALIZE_ROW_PROGRAM_MIN_PROGRAMS_PER_SM * sms
    # The last token count whose column grid stays below the floor, and the next one.
    below = (floor - 1) // columns
    for num_tokens in (1, below, below + 1):
        moe_finalize_gate_add(
            *_moe_finalize_inputs(num_tokens, hidden_dim, 8, 0, torch.bfloat16, device)
        )
    row_programs = columns >= activation_triton._FINALIZE_ROW_PROGRAM_MIN_COLUMNS
    expected = [(1, columns), (below, columns)]
    expected.append((below + 1, 1 if row_programs else columns))
    assert recorder.grids == expected


@pytest.mark.parametrize("rows", [False, True])
def test_moe_finalize_gate_add_reads_gemm2_rows_past_int32_offsets(
    rows: bool,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Routes to gemm2_out rows past 2^31 elements finalize like the same rows
    in a small pool."""
    _force_finalize_layout(monkeypatch, rows)
    num_tokens, hidden_dim, top_k = 2, 2560, 10
    near, permuted, weights, hidden, gate_weight, shared = _moe_finalize_inputs(
        num_tokens, hidden_dim, top_k, 0, torch.bfloat16, device
    )
    first_far_row = 2**31 // hidden_dim + 1
    assert first_far_row * hidden_dim > 2**31
    # A 4 GiB pool; only the routed rows at its far end are written.
    far = torch.empty(
        first_far_row + near.shape[0], hidden_dim, device=device, dtype=near.dtype
    )
    far[first_far_row:] = near
    far_permuted = torch.where(permuted >= 0, permuted + first_far_row, permuted)
    # An int32 route map is what makes the in-kernel int64 cast matter.
    assert far_permuted.dtype == torch.int32

    expected = moe_finalize_gate_add(
        near, permuted, weights, hidden, gate_weight, shared
    )
    out = moe_finalize_gate_add(far, far_permuted, weights, hidden, gate_weight, shared)

    assert torch.equal(out, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("linear_beta", [25.0, None])
@pytest.mark.parametrize("shape", [(1, 1536), (32, 1536), (7, 64)])
def test_situ_and_mul_matches_reference(
    shape, linear_beta, dtype: torch.dtype, device: str
) -> None:
    torch.manual_seed(1234)
    x = torch.randn(*shape, device=device, dtype=dtype) * 8
    got = situ_and_mul(x, beta=4.0, linear_beta=linear_beta)
    want = torch_situ_and_mul(x, 4.0, linear_beta)
    # fp32 math either path; outputs may differ by one output-dtype ULP where
    # the fp32 results straddle a rounding boundary.
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)
    eps = torch.finfo(dtype).eps
    ulp = eps * want.float().abs().clamp_min(eps)
    assert bool(((got.float() - want.float()).abs() <= ulp).all())


def test_situ_and_mul_noncontiguous_input(device: str) -> None:
    base = torch.randn(8, 3072, device=device, dtype=torch.bfloat16)
    x = base[:, ::2].reshape(8, 1536)  # forces the contiguous() path
    torch.testing.assert_close(
        situ_and_mul(x, beta=4.0, linear_beta=25.0),
        torch_situ_and_mul(x.contiguous(), 4.0, 25.0),
        rtol=1e-2,
        atol=1e-2,
    )


def test_situ_and_mul_preallocated_out(device: str) -> None:
    x = torch.randn(4, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty(4, 256, device=device, dtype=torch.bfloat16)
    result = situ_and_mul(x, out, beta=4.0, linear_beta=25.0)
    assert result.data_ptr() == out.data_ptr()
    with pytest.raises(ValueError, match="out shape"):
        situ_and_mul(
            x,
            torch.empty(4, 128, device=device),
            beta=4.0,
            linear_beta=25.0,
        )


# --- fused_swiglu_fp8_ue8m0 tests ---


@pytest.mark.skipif(not platform.is_nvidia, reason="requires float8_e4m3fn CUDA")
@pytest.mark.parametrize("shape", [(1, 1024), (7, 1024), (128, 3584), (333, 1280)])
@pytest.mark.parametrize("limit,alpha,beta", [(0.0, 1.0, 0.0), (7.0, 1.702, 1.0)])
def test_fused_swiglu_fp8_ue8m0_matches_reference(
    shape: tuple[int, int], limit: float, alpha: float, beta: float, device: str
) -> None:
    from tokenspeed_kernel.ops.activation.triton import fused_swiglu_fp8_ue8m0

    gate_up = torch.randn(shape, device=device, dtype=torch.bfloat16) * 3
    out, packed_scale = fused_swiglu_fp8_ue8m0(
        gate_up,
        swiglu_limit=limit,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        enable_pdl=False,
    )

    ref_q, ref_scale = torch_fused_swiglu_fp8_ue8m0(gate_up, limit, alpha, beta)
    num_groups = out.shape[1] // 128
    got_scale = ue8m0_to_float(unpack_ue8m0_words(packed_scale, num_groups))

    torch.testing.assert_close(got_scale, ref_scale, rtol=0, atol=0)
    dequant = out.float().view(out.shape[0], num_groups, 128) * got_scale[..., None]
    ref_dequant = ref_q.float().view_as(dequant) * ref_scale[..., None]
    torch.testing.assert_close(dequant, ref_dequant, rtol=0, atol=0)


@pytest.mark.skipif(not platform.is_nvidia, reason="requires float8_e4m3fn CUDA")
def test_fused_swiglu_fp8_ue8m0_partial_pack_keeps_padding_zero(device: str) -> None:
    """N=640 gives 5 groups: byte 3 of the second packed int32 must stay 0."""
    from tokenspeed_kernel.ops.activation.triton import fused_swiglu_fp8_ue8m0

    gate_up = torch.randn(16, 1280, device=device, dtype=torch.bfloat16)
    _, packed_scale = fused_swiglu_fp8_ue8m0(gate_up, enable_pdl=False)
    tail = packed_scale[:, 1]
    assert bool(((tail >> 8) == 0).all()), "padding scale bytes must remain zero"


@pytest.mark.parametrize("shape", [(1, 5376), (33, 1024), (7, 100)])
@pytest.mark.parametrize("pdl", [False, True])
def test_relu2_matches_eager(shape: tuple[int, int], pdl: bool, device: str) -> None:
    if pdl and not platform.is_hopper_plus:
        pytest.skip("PDL requires NVIDIA SM90+")
    pdl_enabled(overwrite=pdl)
    x = torch.randn(shape, device=device, dtype=torch.bfloat16)
    out = relu2(x, torch.empty_like(x), fp8_scale=None)
    torch.cuda.synchronize()
    assert torch.equal(out, torch_relu2(x))


@pytest.mark.skipif(not platform.is_nvidia, reason="requires float8_e4m3fn CUDA")
@pytest.mark.parametrize("pdl", [False, True])
def test_relu2_fp8_quantizes_the_bf16_square(pdl: bool, device: str) -> None:
    """Bit-identical to the BF16 activation followed by the linear's static quantization."""
    if pdl and not platform.is_hopper_plus:
        pytest.skip("PDL requires NVIDIA SM90+")
    pdl_enabled(overwrite=pdl)
    x = torch.randn(9, 5376, device=device, dtype=torch.bfloat16) * 3
    # 1.03125**2 rounds to BF16 1.0625 and then FP8 1.0, but straight to FP8 1.125.
    x[0, :4] = 1.03125
    scale = torch.tensor([16.0 / 448.0], device=device)
    for fp8_scale in (scale, torch.ones(1, device=device)):
        out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        relu2(x, out, fp8_scale=fp8_scale)
        expected, _ = quantize_fp8(torch.relu(x).square(), scale=fp8_scale)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


def test_relu2_in_place_from_strided_rows(device: str) -> None:
    wide = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)
    x = wide[:, :1500]
    expected = torch_relu2(x)
    untouched = wide[:, 1500:].clone()
    relu2(x, x, fp8_scale=None)
    assert torch.equal(x, expected)
    assert torch.equal(wide[:, 1500:], untouched)


def test_relu2_compiles_once_across_batch_sizes(device: str) -> None:
    x = torch.randn(300, 1536, device=device, dtype=torch.bfloat16)
    relu2(x[:3], torch.empty_like(x[:3]), fp8_scale=None)
    with assert_no_triton_compile(_relu2_kernel):
        for rows in (1, 16, 37, 300):
            relu2(x[:rows], torch.empty_like(x[:rows]), fp8_scale=None)


def test_relu2_contract(device: str) -> None:
    x = torch.randn(3, 64, device=device, dtype=torch.bfloat16)
    assert relu2(x[:0], x[:0], fp8_scale=None).shape == (0, 64)
    with pytest.raises(ValueError, match="FP8 exactly"):
        relu2(x, torch.empty_like(x), fp8_scale=torch.ones(1, device=device))
    with pytest.raises(ValueError, match="dense columns"):
        relu2(x.t(), x.t(), fp8_scale=None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
