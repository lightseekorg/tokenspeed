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

"""NVIDIA sigmoid_bias_topk: the fused minimax adapter must match the torch
reference (same expert set, same weights) and win selection on NVIDIA."""

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.ops.moe.native import torch_sigmoid_bias_topk
from tokenspeed_kernel.ops.moe.triton import triton_minimax_sigmoid_bias_topk
from tokenspeed_kernel.platform import Platform

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
if not Platform.get().is_nvidia:
    pytest.skip("NVIDIA-only registration under test", allow_module_level=True)


def _sigmoid_topk(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    routed_scaling_factor: float = 1.0,
    normalize_topk_weights: bool = True,
    logical_to_physical_map: torch.Tensor | None = None,
    weights_dtype: torch.dtype = torch.float32,
    num_token_non_padded: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return moe_topk(
        router_logits,
        topk,
        score_function="sigmoid",
        selection_method="topk",
        renormalize=normalize_topk_weights,
        routed_scaling_factor=routed_scaling_factor,
        correction_bias=correction_bias,
        logical_to_physical_map=logical_to_physical_map,
        topk_weights_dtype=weights_dtype,
        num_token_non_padded=num_token_non_padded,
        bias_space="score",
    )


@pytest.mark.parametrize("tokens", [1, 3, 8, 64])
@pytest.mark.parametrize("experts,topk", [(896, 16), (256, 8)])
@pytest.mark.parametrize("normalize", [True, False])
def test_minimax_adapter_matches_torch(tokens, experts, topk, normalize):
    torch.manual_seed(tokens * experts)
    logits = torch.randn(tokens, experts, dtype=torch.float32, device="cuda")
    bias = torch.randn(experts, dtype=torch.float32, device="cuda")
    kwargs = dict(
        router_logits=logits,
        correction_bias=bias,
        topk=topk,
        routed_scaling_factor=2.5,
        normalize_topk_weights=normalize,
        bias_space="score",
    )
    ref_w, ref_i = torch_sigmoid_bias_topk(**kwargs)
    got_w, got_i = triton_minimax_sigmoid_bias_topk(**kwargs)
    assert got_w.dtype == torch.float32 and got_i.dtype == torch.int32
    for row in range(tokens):
        ref_map = dict(zip(ref_i[row].tolist(), ref_w[row].tolist(), strict=True))
        got_map = dict(zip(got_i[row].tolist(), got_w[row].tolist(), strict=True))
        assert set(ref_map) == set(got_map)
        for expert_id, ref_weight in ref_map.items():
            assert got_map[expert_id] == pytest.approx(ref_weight, abs=1e-4)


def test_entry_point_selects_fused_kernel():
    """The public entry point must not fall back to the multi-launch torch
    reference on NVIDIA."""
    logits = torch.randn(2, 896, dtype=torch.float32, device="cuda")
    bias = torch.randn(896, dtype=torch.float32, device="cuda")
    ref_w, ref_i = triton_minimax_sigmoid_bias_topk(
        router_logits=logits,
        correction_bias=bias,
        topk=16,
        routed_scaling_factor=1.0,
        normalize_topk_weights=True,
        bias_space="score",
    )
    got_w, got_i = _sigmoid_topk(
        logits, bias, 16, routed_scaling_factor=1.0, normalize_topk_weights=True
    )
    torch.testing.assert_close(got_w, ref_w)
    assert torch.equal(got_i, ref_i)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_decode_shape_uses_lean_kernel_and_is_exact(normalize, scale):
    """The K3 decode shape (1, 896) topk=16 takes the packed-key single-CTA
    kernel on NVIDIA: exact expert set and weights vs torch, and CUDA-graph
    capturable (the decode path replays it inside the step graph)."""
    torch.manual_seed(7)
    logits = (torch.randn(1, 896, device="cuda") * 0.2).float()
    bias = (torch.randn(896, device="cuda") * 0.01).float()
    scores = logits.sigmoid()
    expected_ids = torch.topk(
        scores + bias.unsqueeze(0), 16, dim=-1, sorted=False
    ).indices
    expected_weights = scores.gather(1, expected_ids)
    if normalize:
        expected_weights /= expected_weights.sum(dim=-1, keepdim=True)
    expected_weights *= scale

    # Each scale/normalization pair is a distinct Triton specialization.
    # Keep its JIT and module initialization outside graph capture.
    _sigmoid_topk(
        logits,
        bias,
        16,
        routed_scaling_factor=scale,
        normalize_topk_weights=normalize,
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = _sigmoid_topk(
            logits,
            bias,
            16,
            routed_scaling_factor=scale,
            normalize_topk_weights=normalize,
        )
    graph.replay()
    torch.cuda.synchronize()

    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert set(ids[0].tolist()) == set(expected_ids[0].tolist())
    expected_by_id = dict(
        zip(expected_ids[0].tolist(), expected_weights[0].tolist(), strict=True)
    )
    for expert_id, weight in zip(ids[0].tolist(), weights[0].tolist(), strict=True):
        assert weight == pytest.approx(expected_by_id[expert_id], abs=1e-5)


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("map_dtype", [torch.int32, torch.int64])
def test_static_dispatch_map_and_weights_dtype(tokens, map_dtype):
    """The optional logical->physical map must translate the selected ids at
    both row counts, and bf16 weight output must match the fp32 path."""
    torch.manual_seed(11)
    logits = torch.randn(tokens, 896, dtype=torch.float32, device="cuda")
    bias = torch.randn(896, dtype=torch.float32, device="cuda")
    dispatch = torch.randperm(896, dtype=map_dtype, device="cuda")

    ref_w, ref_i = _sigmoid_topk(
        logits, bias, 16, routed_scaling_factor=1.0, normalize_topk_weights=True
    )
    got_w, got_i = _sigmoid_topk(
        logits,
        bias,
        16,
        routed_scaling_factor=1.0,
        normalize_topk_weights=True,
        logical_to_physical_map=dispatch,
        weights_dtype=torch.bfloat16,
    )
    assert got_w.dtype == torch.bfloat16 and got_i.dtype == torch.int32
    assert torch.equal(dispatch[ref_i.long()].to(torch.int32), got_i)
    torch.testing.assert_close(got_w.float(), ref_w, atol=8e-3, rtol=8e-3)


# (rows, live rows): the packed kernel's rows (<= 256) and the minimax kernel's.
PADDED = ((128, 96), (192, 168), (320, 280), (512, 504), (128, 0))


@pytest.mark.parametrize("tokens, live", PADDED)
@pytest.mark.parametrize("map_dtype", [None, torch.int32])
def test_rows_past_the_non_padded_count_take_no_expert(tokens, live, map_dtype):
    """Rows past ``num_token_non_padded`` (a padded decode graph's filler, NaN
    here) get ids -1 and weights 0; the live rows keep the unbounded call's ids,
    order and weights bit for bit, also in a CUDA graph that reads the count at
    replay."""
    torch.manual_seed(tokens + live)
    logits = torch.randn(tokens, 896, dtype=torch.float32, device="cuda")
    logits[live:] = float("nan")
    bias = torch.randn(896, dtype=torch.float32, device="cuda") * 0.01
    dispatch = None
    if map_dtype is not None:
        dispatch = torch.randperm(896, dtype=map_dtype, device="cuda")
    count = torch.tensor([live], dtype=torch.int32, device="cuda")
    kwargs = dict(routed_scaling_factor=2.5, logical_to_physical_map=dispatch)
    if map_dtype is not None and tokens > 256:
        with pytest.raises(ValueError, match="maps expert ids itself"):
            _sigmoid_topk(logits, bias, 16, **kwargs, num_token_non_padded=count)
        return
    ref_w, ref_i = _sigmoid_topk(logits, bias, 16, **kwargs)
    got_w, got_i = _sigmoid_topk(logits, bias, 16, **kwargs, num_token_non_padded=count)
    assert torch.equal(got_i[:live], ref_i[:live])
    assert torch.equal(got_w[:live], ref_w[:live])
    assert (got_i[live:] == -1).all() and (got_w[live:] == 0).all()
    count.fill_(tokens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = _sigmoid_topk(
            logits, bias, 16, **kwargs, num_token_non_padded=count
        )
    count.fill_(live)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(ids, got_i) and torch.equal(weights, got_w)


def test_bounded_rows_select_only_a_kernel_that_applies_the_bound():
    """Unbounded, K3.1's routing at 2,560 rows (scale 1, FP32 weights) may take
    a top-k kernel without the row bound; a bounded call takes the minimax
    kernel, which applies it."""
    torch.manual_seed(2560)
    logits = torch.randn(2560, 896, dtype=torch.float32, device="cuda")
    bias = torch.randn(896, dtype=torch.float32, device="cuda") * 0.01
    count = torch.tensor([2304], dtype=torch.int32, device="cuda")
    got_w, got_i = _sigmoid_topk(logits, bias, 16, num_token_non_padded=count)
    ref_w, ref_i = triton_minimax_sigmoid_bias_topk(
        router_logits=logits,
        correction_bias=bias,
        topk=16,
        routed_scaling_factor=1.0,
        normalize_topk_weights=True,
        bias_space="score",
    )
    assert torch.equal(got_i[:2304], ref_i[:2304])
    assert torch.equal(got_w[:2304], ref_w[:2304])
    assert (got_i[2304:] == -1).all() and (got_w[2304:] == 0).all()
