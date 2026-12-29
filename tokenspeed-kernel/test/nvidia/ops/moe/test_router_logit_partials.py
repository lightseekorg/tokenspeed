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

"""Router logits as FP32 K-slice partials: the projection, and the top-k kernels that add them in slice order."""

import pytest
import torch
from tokenspeed_kernel.ops.gemm import (
    RouterLogitPartials,
    kimi3_router_logit_partials,
    router_logit_partials,
    router_logit_slices,
)
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.ops.moe._triton.kimi3_sigmoid_topk import (
    _kimi3_sigmoid_bias_topk_kernel,
)
from tokenspeed_kernel.ops.moe._triton.minimax_topk import (
    _minimax_biased_grouped_topk_kernel,
)
from tokenspeed_kernel.ops.moe.triton import (
    triton_kimi3_packed_sigmoid_bias_topk_nvidia,
    triton_minimax_sigmoid_bias_topk,
)
from tokenspeed_kernel.platform import Platform
from utils import assert_no_triton_compile

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
if not (Platform.get().is_nvidia and Platform.get().is_hopper_plus):
    pytest.skip(
        "the partials kernels are registered for Hopper-plus NVIDIA",
        allow_module_level=True,
    )

_EXPERTS, _HIDDEN, _TOPK = 896, 7168, 16


def _route(logits: torch.Tensor | RouterLogitPartials, bias: torch.Tensor, **kwargs):
    return moe_topk(
        logits,
        _TOPK,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=True,
        routed_scaling_factor=2.5,
        correction_bias=bias,
        topk_weights_dtype=torch.float32,
        bias_space="score",
        **kwargs,
    )


def _partials(slices: int, rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    parts = torch.randn(slices, rows, _EXPERTS, generator=gen, device="cuda")
    bias = torch.randn(_EXPERTS, generator=gen, device="cuda") * 0.1
    return parts, bias


def _slice_order_sum(parts: torch.Tensor) -> torch.Tensor:
    logits = parts[0]
    for part in parts[1:]:
        logits = logits + part
    return logits


@pytest.mark.parametrize("slices", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("rows", [1, 5, 128, 256, 300, 1024])
def test_partials_route_as_their_slice_order_sum(slices: int, rows: int) -> None:
    parts, bias = _partials(slices, rows, seed=slices * 4099 + rows)
    want_w, want_i = _route(_slice_order_sum(parts), bias)
    got_w, got_i = _route(RouterLogitPartials(parts), bias)
    assert torch.equal(got_i, want_i)
    assert torch.equal(got_w, want_w)


@pytest.mark.parametrize(
    "kernel",
    [triton_kimi3_packed_sigmoid_bias_topk_nvidia, triton_minimax_sigmoid_bias_topk],
)
@pytest.mark.parametrize("rows", [1, 37, 256, 300])
def test_each_topk_kernel_adds_partials_in_slice_order(kernel, rows: int) -> None:
    parts, bias = _partials(4, rows, seed=rows)
    kwargs = dict(
        correction_bias=bias,
        topk=_TOPK,
        routed_scaling_factor=2.5,
        normalize_topk_weights=True,
        weights_dtype=torch.float32,
    )
    if kernel is triton_minimax_sigmoid_bias_topk:
        kwargs["bias_space"] = "score"
    want_w, want_i = kernel(router_logits=_slice_order_sum(parts), **kwargs)
    got_w, got_i = kernel(router_logits=RouterLogitPartials(parts), **kwargs)
    assert torch.equal(got_i, want_i)
    assert torch.equal(got_w, want_w)


@pytest.mark.parametrize(
    "kernel",
    [triton_kimi3_packed_sigmoid_bias_topk_nvidia, triton_minimax_sigmoid_bias_topk],
)
def test_partial_offsets_past_int32_route_the_last_rows(kernel) -> None:
    # The last slice starts past 2**31 elements; only the last rows hold data.
    rows, live = (2**31) // (3 * _EXPERTS) + 1, 8
    parts = torch.zeros(4, rows, _EXPERTS, device="cuda")
    tail, bias = _partials(4, live, seed=11)
    parts[:, -live:] = tail
    kwargs = dict(
        correction_bias=bias,
        topk=_TOPK,
        routed_scaling_factor=2.5,
        normalize_topk_weights=True,
        weights_dtype=torch.float32,
    )
    if kernel is triton_minimax_sigmoid_bias_topk:
        kwargs["bias_space"] = "score"
    got_w, got_i = kernel(router_logits=RouterLogitPartials(parts), **kwargs)
    want_w, want_i = kernel(router_logits=_slice_order_sum(tail), **kwargs)
    assert torch.equal(got_i[-live:], want_i) and torch.equal(got_w[-live:], want_w)


@pytest.mark.parametrize("rows", [64, 300])
def test_partials_bound_rows_and_fill_output_buffers(rows: int) -> None:
    parts, bias = _partials(4, rows, seed=rows)
    live = torch.tensor([37], dtype=torch.int32, device="cuda")
    out = (
        torch.empty(rows, _TOPK, device="cuda"),
        torch.empty(rows, _TOPK, dtype=torch.int32, device="cuda"),
    )
    got_w, got_i = _route(
        RouterLogitPartials(parts), bias, num_token_non_padded=live, out=out
    )
    want_w, want_i = _route(_slice_order_sum(parts), bias)
    assert (
        got_w.data_ptr() == out[0].data_ptr() and got_i.data_ptr() == out[1].data_ptr()
    )
    assert torch.equal(got_i[:37], want_i[:37]) and torch.equal(got_w[:37], want_w[:37])
    assert bool((got_i[37:] == -1).all()) and bool((got_w[37:] == 0).all())


def test_partials_refuse_an_expert_map() -> None:
    parts, bias = _partials(2, 8, seed=3)
    with pytest.raises(ValueError, match="partials"):
        _route(
            RouterLogitPartials(parts),
            bias,
            logical_to_physical_map=torch.arange(
                _EXPERTS, dtype=torch.int32, device="cuda"
            ),
        )


@pytest.mark.parametrize("bounded", [False, True])
def test_partials_reuse_the_kernels_startup_compiled_for_whole_logits(
    bounded: bool,
) -> None:
    bias = _partials(1, 1, seed=0)[1]

    def route(logits, rows):
        live = torch.tensor([rows], dtype=torch.int32, device="cuda")
        return _route(logits, bias, num_token_non_padded=live if bounded else None)

    # Startup routes whole logits only: a large batch and a small graph-captured one.
    for rows in (2048, 128):
        route(_partials(1, rows, seed=rows)[0][0], rows)
    with assert_no_triton_compile(
        _kimi3_sigmoid_bias_topk_kernel, _minimax_biased_grouped_topk_kernel
    ):
        for rows in (33, 129, 256, 257, 384, 896, 897, 1500, 1920):
            parts = _partials(4, rows, seed=rows)[0]
            for slices in (2, 3, 4):
                route(RouterLogitPartials(parts[:slices]), rows)


def _router(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(rows)
    hidden = torch.randn(rows, _HIDDEN, generator=gen, device="cuda").bfloat16()
    weight = (
        torch.randn(_EXPERTS, _HIDDEN, generator=gen, device="cuda") * _HIDDEN**-0.5
    ).bfloat16()
    return hidden, weight


@pytest.mark.parametrize("rows", [1, 64, 256, 512, 896, 1024, 1920, 1921])
def test_projection_slices_follow_the_device_rule(rows: int) -> None:
    hidden, weight = _router(rows)
    sms = torch.cuda.get_device_properties(hidden.device).multi_processor_count
    slices = router_logit_slices(rows, _EXPERTS, _HIDDEN, sms)
    partials = router_logit_partials(hidden, weight)
    if slices == 1:
        assert partials is None
        return
    parts = partials.partials
    assert parts.shape == (slices, rows, _EXPERTS) and parts.dtype == torch.float32
    assert parts.is_contiguous()
    width = _HIDDEN // slices
    for index in range(slices):
        columns = slice(index * width, (index + 1) * width)
        want = hidden[:, columns].double() @ weight[:, columns].double().t()
        torch.testing.assert_close(parts[index].double(), want, rtol=0, atol=2e-4)


@pytest.mark.parametrize("hidden,experts", [(4096, 896), (_HIDDEN, 1024)])
def test_k3_router_partials_need_k3_router_shapes(hidden: int, experts: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(hidden + experts)
    states = torch.randn(256, hidden, generator=gen, device="cuda").bfloat16()
    weight = torch.randn(experts, hidden, generator=gen, device="cuda").bfloat16()
    assert kimi3_router_logit_partials(states, weight) is None


@pytest.mark.parametrize("rows", [1, 4, 128])
def test_k3_router_keeps_its_small_batch_kernels(rows: int) -> None:
    hidden, weight = _router(rows)
    partials = kimi3_router_logit_partials(hidden, weight)
    if rows <= 4:
        assert partials is None
    else:
        assert partials is not None
        torch.testing.assert_close(
            partials.partials.sum(0).double(),
            hidden.double() @ weight.double().t(),
            rtol=0,
            atol=4e-4,
        )
