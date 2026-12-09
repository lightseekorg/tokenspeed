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

"""The Qwen3.5 Gated DeltaNet layer monokernel against the regular decode path."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_rdna4

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation.triton import silu_and_mul  # noqa: E402
from tokenspeed_kernel.ops.attention.gdn import gdn_decode_step  # noqa: E402
from tokenspeed_kernel.ops.conv import causal_conv1d_update  # noqa: E402
from tokenspeed_kernel.ops.layernorm import gated_rmsnorm, gemma_rmsnorm  # noqa: E402
from tokenspeed_kernel.ops.model.qwen3_5.monokernel import (  # noqa: E402
    prepare_qwen3_5_delta_layer,
)
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm import (  # noqa: E402
    launch_gluon_mm_mxfp4_decode_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.monokernel.qwen3_5 import layer  # noqa: E402

H, I, P, HV, EPS = 5120, 17408, 16480, 48, 1e-6


def _mxfp4(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda"),
        torch.randint(118, 124, (n, k // 32), dtype=torch.uint8, device="cuda"),
    )


def _empty_mxfp4(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A zero ``[n, k]`` MXFP4 weight in checkpoint order."""
    return (
        torch.zeros((n, k // 2), dtype=torch.uint8),
        torch.zeros((n, k // 32), dtype=torch.uint8),
    )


def _linear(x: torch.Tensor, w: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    a, s = mxfp4_quantize(x)
    return launch_gluon_mm_mxfp4_decode_gfx120x(x, w[0], w[1])


def _check_delta_layer(rows: int, page_base: int = 0) -> None:
    """One launch against the regular path's ops. The rows read state pages
    ``page_base ..``; the launch writes the next ``rows`` pages and the
    regular ops the ``rows`` after them."""
    torch.manual_seed(rows)
    w_in, w_post = (
        (torch.randn(H, device="cuda") * 0.1).to(torch.bfloat16) for _ in range(2)
    )
    proj, out_proj, gate_up, down = (
        _mxfp4(P, H),
        _mxfp4(H, 6144),
        _mxfp4(2 * I, H),
        _mxfp4(H, I),
    )
    conv_w = (torch.randn(10240, 4, device="cuda") * 0.5).to(torch.bfloat16)
    a_log, dt_bias = (torch.randn(HV, device="cuda") * 0.5 for _ in range(2))
    norm_w = (1 + torch.randn(128, device="cuda") * 0.1).to(torch.bfloat16)
    pages = page_base + 3 * rows
    conv = torch.empty((pages, 10240, 3), dtype=torch.bfloat16, device="cuda")
    ssm = torch.empty((pages, HV, 128, 128), device="cuda")
    conv[page_base:] = torch.randn((3 * rows, 10240, 3), device="cuda")
    ssm[page_base:] = torch.randn((3 * rows, HV, 128, 128), device="cuda") * 0.1
    x = (torch.randn((rows, H), device="cuda") * 2).to(torch.bfloat16)
    residual = (torch.randn((rows, H), device="cuda") * 4).to(torch.bfloat16)
    i_in = page_base + torch.arange(rows, dtype=torch.int32, device="cuda")
    i_out, i_ref = i_in + rows, i_in + 2 * rows

    out, residual_out = torch.empty_like(x), torch.empty_like(x)
    layer.launch_gluon_qwen3_5_delta_layer_gfx120x(
        {
            "gemvs": tuple(
                (w[0].view(torch.int32), w[1]) for w in (proj, out_proj, gate_up, down)
            ),
            "norms": (w_in, w_post),
            "conv_w": conv_w,
            "a_log": a_log,
            "dt_bias": dt_bias,
            "norm_w": norm_w,
        },
        x,
        residual,
        out,
        residual_out,
        scratch=torch.zeros(layer.scratch_pairs(), dtype=torch.int64, device="cuda"),
        step=torch.ones(2, dtype=torch.int32, device="cuda"),
        layer=0,
        buffer=torch.zeros(layer.WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"),
        next_proj=proj[0].view(torch.int32),
        conv_state=conv,
        ssm_state=ssm,
        state_in=i_in,
        state_out=i_out,
        eps=EPS,
    )

    h, res = gemma_rmsnorm(x.clone(), w_in, EPS, residual.clone())
    projected = _linear(h, proj)
    qkv = causal_conv1d_update(
        projected[:, :10240].contiguous(),
        conv,
        conv_w,
        None,
        "silu",
        conv_state_indices=i_in,
        output_state_indices=i_ref.view(-1, 1),
        parent_indices=None,
    )
    o = gdn_decode_step(
        qkv[:, :2048].view(rows, 1, 16, 128),
        qkv[:, 2048:4096].view(rows, 1, 16, 128),
        qkv[:, 4096:].view(rows, 1, HV, 128),
        A_log=a_log,
        a=projected[:, 16432:].view(rows, 1, HV),
        dt_bias=dt_bias,
        b=projected[:, 16384:16432].view(rows, 1, HV),
        initial_state=ssm,
        initial_state_indices=i_in,
        output_state_indices=i_ref,
    )
    y = gated_rmsnorm(
        o.reshape(rows, -1),
        norm_w,
        projected[:, 10240:16384],
        eps=EPS,
        group_size=128,
        norm_before_gate=True,
        sigmoid_gate=False,
        fp8_scale=None,
        weights_independent=True,
    )
    h, res = gemma_rmsnorm(_linear(y, out_proj), w_post, EPS, res)
    mlp = silu_and_mul(
        _linear(h, gate_up), torch.empty((rows, I), dtype=torch.bfloat16, device="cuda")
    )
    expected = _linear(mlp, down)

    torch.testing.assert_close(conv[i_out], conv[i_ref], rtol=0, atol=0)
    torch.testing.assert_close(ssm[i_out], ssm[i_ref], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(residual_out, res, rtol=0, atol=0)
    # The recurrence sums in another order: the output agrees to rounding.
    torch.testing.assert_close(
        out, expected, rtol=2e-2, atol=2e-2 * expected.abs().max().item()
    )


@pytest.mark.parametrize("rows", [1, 2])
def test_delta_layer_matches_regular_path(rows: int) -> None:
    _check_delta_layer(rows)


def test_delta_layer_reaches_state_pages_past_2_31_elements() -> None:
    """State pages at the far end of a large pool: every SSM page of the
    launch starts past 2^31 elements, so a page offset computed in int32
    reads and writes the wrong place. Only the far end is filled."""
    _check_delta_layer(2, page_base=(1 << 31) // (HV * 128 * 128) + 1)


def test_delta_layer_state_pages_do_not_recompile() -> None:
    _check_delta_layer(1)
    with assert_no_triton_compile(layer.gluon_qwen3_5_delta_layer_gfx120x):
        for page_base in (5, 16):
            _check_delta_layer(1, page_base)


@pytest.mark.parametrize("hidden", [H, 4096])
def test_prepare_serves_only_the_shapes_the_kernels_are_compiled_for(hidden) -> None:
    """A dense layer of another width has no monokernel: its launch would
    read the weights with the compiled sizes."""
    intermediate = I if hidden == H else 12288
    tensors = {
        "input_norm": torch.zeros(hidden, dtype=torch.bfloat16),
        "post_attention_norm": torch.zeros(hidden, dtype=torch.bfloat16),
        "in_proj_qkvzba": _empty_mxfp4(P, hidden),
        "out_proj": _empty_mxfp4(hidden, 6144),
        "gate_up_proj": _empty_mxfp4(2 * intermediate, hidden),
        "down_proj": _empty_mxfp4(hidden, intermediate),
        "conv_w": torch.zeros((10240, 4), dtype=torch.bfloat16),
        "a_log": torch.zeros(HV),
        "dt_bias": torch.zeros(HV),
        "norm_w": torch.zeros(128, dtype=torch.bfloat16),
    }
    fused = prepare_qwen3_5_delta_layer(max_rows=layer.MAX_ROWS, tensors=tensors)
    assert (fused is not None) == (hidden == H)
