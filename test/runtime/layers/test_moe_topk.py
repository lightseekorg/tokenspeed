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

import pytest
import torch
from tokenspeed_kernel.ops.gemm import RouterLogitPartials

from tokenspeed.runtime.layers.moe import topk as topk_module
from tokenspeed.runtime.layers.moe.topk import (
    TopK,
    TopKConfig,
    TopKOutputFormat,
    select_experts,
)


def test_topk_call_can_override_configured_output_format() -> None:
    topk = TopK(
        top_k=2,
        output_format=TopKOutputFormat.STANDARD,
        router_bias_space="score",
    )
    hidden_states = torch.empty((3, 4))
    router_logits = torch.empty((3, 8))

    output = topk(
        hidden_states,
        router_logits,
        output_format=TopKOutputFormat.BYPASSED,
    )

    assert output.format.is_bypassed()
    assert output.hidden_states is hidden_states
    assert output.router_logits is router_logits


def test_plain_route_uses_kernel_package_topk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, torch.dtype, bool, float, str | None]] = []

    def fake_topk(
        router_logits: torch.Tensor,
        top_k: int,
        score_function: str,
        selection_method: str,
        renormalize: bool,
        routed_scaling_factor: float,
        topk_indices_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert score_function == "softmax"
        assert selection_method == "topk"
        calls.append(
            (
                top_k,
                topk_indices_dtype,
                renormalize,
                routed_scaling_factor,
                None,
            )
        )
        shape = (router_logits.shape[0], top_k)
        return torch.ones(shape), torch.zeros(shape, dtype=topk_indices_dtype)

    monkeypatch.setattr(topk_module, "moe_topk", fake_topk)
    output = select_experts(
        hidden_states=torch.empty((2, 4), dtype=torch.float32),
        router_logits=torch.empty((2, 8), dtype=torch.float32),
        topk_config=TopKConfig(
            top_k=2,
            router_topk="fused",
            router_bias_space="score",
            renormalize=True,
            routed_scaling_factor=2.5,
            topk_indices_dtype=torch.int32,
        ),
    )

    assert calls == [(2, torch.int32, True, 2.5, None)]
    assert output.topk_weights.shape == output.topk_ids.shape == (2, 2)
    assert output.topk_ids.dtype == torch.int32


@pytest.mark.parametrize("renormalize", [False, True])
def test_correction_bias_route_forwards_renormalize(
    monkeypatch: pytest.MonkeyPatch,
    renormalize: bool,
) -> None:
    calls: list[bool] = []

    def fake_cuda_routing_flash(
        _router_logits: torch.Tensor,
        _correction_bias: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        _num_real_experts: int,
        _routed_scaling_factor: float,
        renorm: bool,
    ) -> None:
        calls.append(renorm)
        topk_ids.fill_(0)
        topk_weights.fill_(1.0)

    monkeypatch.setattr(
        topk_module,
        "cuda_routing_flash",
        fake_cuda_routing_flash,
    )

    select_experts(
        hidden_states=torch.empty((1, 4), dtype=torch.float32),
        router_logits=torch.empty((1, 8), dtype=torch.float32),
        topk_config=TopKConfig(
            top_k=2,
            router_topk="fused",
            router_bias_space="score",
            renormalize=renormalize,
            correction_bias=torch.zeros((8,), dtype=torch.float32),
            routed_scaling_factor=1.0,
        ),
    )

    assert calls == [renormalize]


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"num_expert_group": 2},
        {"num_expert_group": 2, "topk_group": 2},
        {"routed_scaling_factor": None},
        {"num_fused_shared_experts": 1},
    ],
)
def test_sigmoid_bias_topk_is_routed_exactly_where_the_config_names_it(
    monkeypatch: pytest.MonkeyPatch, overrides: dict
) -> None:
    taken: list[str] = []

    def fake(name):
        def route(*args, topk=None, **kwargs):
            taken.append(name)
            rows, top_k = 3, 2 if topk is None else topk
            return torch.ones((rows, top_k)), torch.zeros(
                (rows, top_k), dtype=torch.int32
            )

        return route

    monkeypatch.setattr(topk_module, "moe_topk", fake("sigmoid_bias"))
    monkeypatch.setattr(topk_module, "minimax_biased_grouped_topk", fake("grouped"))
    config = TopKConfig(
        **{
            "top_k": 2,
            "router_topk": "fused",
            "router_bias_space": "score",
            "use_grouped_topk": True,
            "num_expert_group": 1,
            "topk_group": 1,
            "correction_bias": torch.zeros((8,), dtype=torch.float32),
            "routed_scaling_factor": 1.0,
            **overrides,
        }
    )
    select_experts(
        hidden_states=torch.empty((3, 4), dtype=torch.float32),
        router_logits=torch.empty((3, 8), dtype=torch.float32),
        topk_config=config,
    )

    assert taken == ["sigmoid_bias" if config.uses_sigmoid_bias_topk else "grouped"]
    assert config.uses_sigmoid_bias_topk is not bool(overrides)


def _sigmoid_bias_config(**overrides) -> TopKConfig:
    return TopKConfig(
        **{
            "top_k": 2,
            "router_topk": "fused",
            "router_bias_space": "score",
            "use_grouped_topk": True,
            "num_expert_group": 1,
            "topk_group": 1,
            "correction_bias": torch.zeros((8,), dtype=torch.float32),
            "routed_scaling_factor": 1.0,
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "overrides, kernel_writes, expected",
    [({}, True, True), ({}, False, False), ({"num_expert_group": 2}, True, False)],
)
def test_routes_write_output_buffers_only_where_their_kernel_does(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict,
    kernel_writes: bool,
    expected: bool,
) -> None:
    asked: list[dict] = []

    def writes(logits, bias, top_k, **kwargs):
        asked.append(kwargs)
        return kernel_writes

    monkeypatch.setattr(topk_module, "sigmoid_bias_topk_writes_output_buffers", writes)
    topk = TopK(top_k=2, router_bias_space="score")
    topk.topk_config = _sigmoid_bias_config(
        topk_weights_dtype=torch.bfloat16, **overrides
    )
    assert (
        topk.writes_output_buffers(
            torch.empty((3, 8)),
            num_token_non_padded=None,
            expert_location_dispatch_info=None,
        )
        is expected
    )
    # Only the sigmoid-bias route asks its kernel, for the request's precision.
    sigmoid = topk.topk_config.uses_sigmoid_bias_topk
    assert [kwargs["weights_dtype"] for kwargs in asked] == (
        [torch.bfloat16] if sigmoid else []
    )


def test_the_torch_sigmoid_bias_router_writes_no_output_buffers() -> None:
    topk = TopK(top_k=2, router_bias_space="score")
    topk.topk_config = _sigmoid_bias_config(topk_weights_dtype=torch.bfloat16)
    route = dict(num_token_non_padded=None, expert_location_dispatch_info=None)
    # CPU logits take the torch router, which declares no buffers; empty ones return them as they are.
    assert not topk.writes_output_buffers(torch.zeros((3, 8)), **route)
    assert topk.writes_output_buffers(torch.zeros((0, 8)), **route)


def test_sigmoid_bias_route_hands_logit_partials_to_the_kernel_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    partials = RouterLogitPartials(torch.zeros((4, 3, 8), dtype=torch.float32))
    seen: list[object] = []

    def fake_topk(router_logits, top_k, **kwargs):
        seen.append(router_logits)
        return torch.ones((3, top_k)), torch.zeros((3, top_k), dtype=torch.int32)

    monkeypatch.setattr(topk_module, "moe_topk", fake_topk)
    output = select_experts(
        hidden_states=torch.empty((3, 4), dtype=torch.float32),
        router_logits=partials,
        topk_config=_sigmoid_bias_config(),
    )

    assert seen == [partials]
    assert output.router_logits is None
    assert output.topk_ids.shape == (3, 2)


@pytest.mark.parametrize(
    "overrides", [{"num_expert_group": 2}, {"correction_bias": None}]
)
def test_logit_partials_refuse_routes_that_read_whole_logits(overrides: dict) -> None:
    partials = RouterLogitPartials(torch.zeros((4, 3, 8), dtype=torch.float32))
    with pytest.raises(ValueError, match="partials"):
        select_experts(
            hidden_states=torch.empty((3, 4), dtype=torch.float32),
            router_logits=partials,
            topk_config=_sigmoid_bias_config(**overrides),
        )


@pytest.mark.parametrize(
    "override,takes",
    [
        (None, True),
        ("triton_minimax_sigmoid_bias_topk", True),
        ("torch_sigmoid_bias_topk", False),
        # A solution name resolves as the selection resolves it.
        ("triton", True),
        ("torch", False),
    ],
)
def test_logit_partials_follow_the_effective_topk_kernel(
    monkeypatch: pytest.MonkeyPatch, override: str | None, takes: bool
) -> None:
    key = "TOKENSPEED_KERNEL_OVERRIDE_MOE_SIGMOID_BIAS_TOPK"
    if override is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, override)
    config = _sigmoid_bias_config()
    assert config.takes_logit_partials is takes
    if not takes:
        with pytest.raises(ValueError, match="partials"):
            select_experts(
                hidden_states=torch.empty((3, 4), dtype=torch.float32),
                router_logits=RouterLogitPartials(torch.zeros((4, 3, 8))),
                topk_config=config,
            )


def test_bypassed_routing_refuses_logit_partials() -> None:
    topk = TopK(
        top_k=2, output_format=TopKOutputFormat.BYPASSED, router_bias_space="score"
    )
    with pytest.raises(ValueError, match="whole router logits"):
        topk(
            torch.empty((3, 4)),
            RouterLogitPartials(torch.zeros((4, 3, 8), dtype=torch.float32)),
        )


def _reference_torch_router_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    num_real: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The trainer's eager formula, written out independently of the module."""
    probs = torch.softmax(logits.float(), dim=-1)
    ids = torch.topk(probs + bias, k=top_k, dim=-1, sorted=True).indices
    weights = torch.gather(probs, 1, ids) * scale
    return weights, torch.where(ids >= num_real, torch.full_like(ids, -1), ids)


def test_torch_router_topk_matches_the_reference_formula_with_ties() -> None:
    torch.manual_seed(0)
    num_real, num_zero, top_k, scale = 6, 2, 4, 2.5
    # Quantize so exact ties happen, then bias so a zero expert wins a slot.
    logits = (torch.randn(5, num_real + num_zero) * 2).round() / 2
    logits[0] = 0.0  # a fully tied row
    bias = torch.zeros(num_real + num_zero)
    bias[num_real] = 1.0  # a probability never exceeds 1: this slot wins
    logits = logits.to(torch.bfloat16)

    weights, ids = topk_module.torch_router_topk(
        logits, bias, top_k, num_real, scale, torch.int32
    )
    ref_weights, ref_ids = _reference_torch_router_topk(
        logits, bias, top_k, num_real, scale
    )
    assert ids.dtype == torch.int32
    assert weights.dtype == torch.float32
    assert torch.equal(ids, ref_ids.to(torch.int32))
    assert torch.equal(weights, ref_weights)
    # Zero experts: id -1, weight kept (the unbiased probability, scaled).
    probs = torch.softmax(logits.float(), dim=-1)
    assert (ids[:, 0] == -1).all()
    assert torch.equal(weights[:, 0], probs[:, num_real] * scale)
    # Selected weights are the unbiased probabilities, not the biased scores.
    real = ids[1, 1:].long()
    assert torch.equal(weights[1, 1:], probs[1, real] * scale)
    # Descending biased score within a row (sorted=True).
    biased = probs + bias
    row = torch.where(ids[2] == -1, torch.tensor(num_real), ids[2].long())
    assert (biased[2, row][:-1] >= biased[2, row][1:]).all()


def test_correction_bias_route_can_take_the_torch_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse_fused(*_args, **_kwargs):
        raise AssertionError("the fused kernel must not run under router_topk=torch")

    monkeypatch.setattr(topk_module, "cuda_routing_flash", refuse_fused)
    logits = torch.randn(3, 8)
    bias = torch.randn(8) * 0.1
    config = TopKConfig(
        top_k=2,
        router_topk="torch",
        router_bias_space="score",
        renormalize=False,
        correction_bias=bias,
        routed_scaling_factor=1.5,
        zero_expert_num=2,
        topk_indices_dtype=torch.int64,
    )
    output = select_experts(
        hidden_states=torch.empty((3, 4)), router_logits=logits, topk_config=config
    )
    ref_weights, ref_ids = _reference_torch_router_topk(logits, bias, 2, 6, 1.5)
    assert torch.equal(output.topk_ids, ref_ids)
    assert torch.equal(output.topk_weights, ref_weights)
    assert output.topk_ids.dtype == torch.int64


def test_topk_reads_the_router_topk_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "router_topk", "torch")
    assert TopK(top_k=2, router_bias_space="score").topk_config.router_topk == "torch"
    monkeypatch.setitem(global_server_args_dict, "router_topk", "fused")
    assert TopK(top_k=2, router_bias_space="score").topk_config.router_topk == "fused"


def test_torch_router_refuses_renormalization_at_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tokenspeed.runtime.utils.env import global_server_args_dict

    bias = torch.zeros(8)
    monkeypatch.setitem(global_server_args_dict, "router_topk", "torch")
    with pytest.raises(ValueError, match="--router-topk torch"):
        TopK(
            top_k=2,
            renormalize=True,
            correction_bias=bias,
            router_bias_space="score",
        )
    # Only the correction-bias route is the torch order's; other routes keep
    # their own renormalization, and the fused route always may.
    TopK(top_k=2, renormalize=False, correction_bias=bias, router_bias_space="score")
    TopK(top_k=2, renormalize=True, router_bias_space="score")
    TopK(
        top_k=2,
        renormalize=True,
        correction_bias=bias,
        use_grouped_topk=True,
        num_expert_group=2,
        topk_group=1,
        router_bias_space="score",
    )
    monkeypatch.setitem(global_server_args_dict, "router_topk", "fused")
    TopK(top_k=2, renormalize=True, correction_bias=bias, router_bias_space="score")


def test_simulated_routing_spreads_tokens_over_fixed_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOKENSPEED_MOE_ROUTING_SIMULATION", "uniform")
    monkeypatch.setattr(topk_module, "_simulated_logits", {})
    topk = TopK(
        top_k=16,
        output_format=TopKOutputFormat.BYPASSED,
        router_bias_space="score",
    )
    hidden_states = torch.empty((16, 4))
    router_logits = torch.zeros((16, 896))

    logits = topk(hidden_states, router_logits).router_logits
    # 16 tokens choosing 16 of 896 experts at random touch ~223 experts.
    assert torch.topk(logits, 16).indices.unique().numel() > 180

    again = topk(hidden_states[:4], router_logits[:4]).router_logits
    assert torch.equal(again, logits[:4])
