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

"""Regression tests for sampling backend registry defaults."""

import os
import sys

import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.sampling import registry  # noqa: E402


def _platform_default() -> str:
    from tokenspeed_kernel.platform import current_platform

    platform = current_platform()
    if platform.is_nvidia:
        return "flashinfer"
    if platform.is_amd:
        return "greedy"
    return "deepinfer"


def _nvidia_only(name: str):
    from tokenspeed_kernel.platform import current_platform

    return pytest.param(
        name,
        marks=pytest.mark.skipif(
            not current_platform().is_nvidia, reason=f"{name} is NVIDIA-only"
        ),
    )


@pytest.mark.parametrize("name", ["flashinfer_full", "triton_full", "ascend_full"])
def test_retired_backend_is_not_an_alias(name):
    with pytest.raises(ValueError, match="Unknown sampling backend"):
        registry.validate_sampling_backend_name(name)
    with pytest.raises(ValueError, match="Unknown sampling backend"):
        registry.resolve_sampling_backend_class(name)


def test_flashinfer_resolves_only_on_nvidia():
    from tokenspeed_kernel.platform import current_platform

    if current_platform().is_nvidia:
        from tokenspeed.runtime.sampling.backends.flashinfer import (
            FlashInferSamplingBackend,
        )

        assert (
            registry.resolve_sampling_backend_class("flashinfer")
            is FlashInferSamplingBackend
        )
    else:
        with pytest.raises(ValueError, match="Unknown sampling backend"):
            registry.resolve_sampling_backend_class("flashinfer")


@pytest.mark.parametrize(
    "name",
    [None, "deepinfer", "greedy", "triton", _nvidia_only("flashinfer"), "sonic"],
)
def test_resolve_sampling_defaults_and_explicit_choices(name):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    expected_default = _platform_default()
    args = ServerArgs(model="unused", sampling_backend=name)
    args.resolve_kernel_backends()
    assert args.sampling_backend == (name or expected_default)
    assert registry.resolve_sampling_backend_class(
        None
    ) is registry.resolve_sampling_backend_class(expected_default)


@pytest.mark.parametrize(
    ("vendor", "expected"),
    [("nvidia", "flashinfer"), ("ascend", "deepinfer"), ("amd", "greedy")],
)
def test_default_sampling_backend_follows_platform(monkeypatch, vendor, expected):
    from dataclasses import replace

    from tokenspeed_kernel.platform import current_platform

    monkeypatch.setattr(
        registry,
        "current_platform",
        lambda: replace(current_platform(), vendor=vendor),
    )
    assert registry.resolve_sampling_backend_name(None) == expected


@pytest.mark.parametrize("stream", ["batch", "per-request"])
@pytest.mark.parametrize(
    "backend", [None, "deepinfer", "greedy", "triton", _nvidia_only("flashinfer")]
)
def test_sampling_stream_flag_is_accepted_and_ignored(backend, stream):
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    argv = ["--model", "unused"]
    if backend is not None:
        argv += ["--sampling-backend", backend]
    without_flag = prepare_server_args(argv)
    with_flag = prepare_server_args(argv + ["--sampling-stream", stream])
    # The flag stays parseable for old launch scripts but selects nothing.
    assert with_flag.sampling_backend == without_flag.sampling_backend
    assert with_flag.sampling_backend == (backend or _platform_default())


def test_sampling_stream_flag_rejects_unknown_values():
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    with pytest.raises(SystemExit):
        prepare_server_args(["--model", "unused", "--sampling-stream", "philox"])


@pytest.mark.parametrize(
    ("name", "supports_dp"),
    [
        ("flashinfer", True),
        ("deepinfer", False),
        ("greedy", False),
        ("sonic", False),
        ("triton", False),
    ],
)
def test_builtin_dp_verify_capability(name, supports_dp):
    from tokenspeed_kernel.platform import current_platform

    if name == "flashinfer" and not current_platform().is_nvidia:
        pytest.skip("flashinfer is NVIDIA-only")
    assert registry.sampling_backend_supports_dp_verify(name) is supports_dp


@pytest.mark.parametrize("backend", ["deepinfer", "greedy", "sonic", "triton"])
def test_dp_sampling_rejects_builtin_backends_without_dp_verify(backend):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="--dp-sampling is not supported"):
        ServerArgs(
            model="unused",
            world_size=2,
            sampling_backend=backend,
            dp_sampling=True,
        )


@pytest.mark.parametrize("backend", [None, "flashinfer"])
def test_dp_sampling_accepted_on_flashinfer(backend):
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.utils.server_args import ServerArgs

    if not current_platform().is_nvidia:
        pytest.skip("flashinfer is NVIDIA-only")
    args = ServerArgs(
        model="unused",
        world_size=2,
        sampling_backend=backend,
        dp_sampling=True,
    )
    args.resolve_kernel_backends()
    assert args.dp_sampling
    assert args.sampling_backend == "flashinfer"


@pytest.mark.parametrize("name", ["test_dp_plugin", "triton", "deepinfer"])
@pytest.mark.parametrize("supports_dp", [False, True])
def test_dp_sampling_honors_plugin_backend_capability(monkeypatch, name, supports_dp):
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend
    from tokenspeed.runtime.utils.server_args import ServerArgs

    class _PluginBackend(SamplingBackend):
        _SUPPORTS_DP_VERIFY = supports_dp

    monkeypatch.setitem(registry._BACKEND_REGISTRY, name, _PluginBackend)
    if supports_dp:
        args = ServerArgs(
            model="unused",
            world_size=2,
            sampling_backend=name,
            dp_sampling=True,
        )
        assert args.dp_sampling
    else:
        with pytest.raises(ValueError, match="--dp-sampling is not supported"):
            ServerArgs(
                model="unused",
                world_size=2,
                sampling_backend=name,
                dp_sampling=True,
            )


def test_dspark_policy_follows_resolved_backend_class(monkeypatch):
    from unittest.mock import Mock

    import torch
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.models.deepseek_v41_dspark import (
        DeepseekV41DSparkModel,
        DeepseekV41ForCausalLMDSpark,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend
    from tokenspeed.runtime.sampling.backends.deepinfer import DeepInferSamplingBackend
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    class _DeepInferAlias(DeepInferSamplingBackend):
        pass

    class _CustomOverride(SamplingBackend):
        pass

    monkeypatch.setitem(registry._BACKEND_REGISTRY, "deepinfer_alias", _DeepInferAlias)
    monkeypatch.setitem(registry._BACKEND_REGISTRY, "deepinfer", _CustomOverride)
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
    monkeypatch.setitem(global_server_args_dict, "dsv41_dspark_min_batch_size", 4)
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mapping = Mapping(
        rank=0,
        world_size=1,
        attn_tp_size=1,
        attn_dp_size=1,
        dense_tp_size=1,
        lm_head_tp_size=1,
        moe_ep_size=1,
    )

    def _build_drafter(backend_name: str) -> DeepseekV41DSpark:
        monkeypatch.setitem(global_server_args_dict, "sampling_backend", backend_name)
        dspark_model = object.__new__(DeepseekV41DSparkModel)
        torch.nn.Module.__init__(dspark_model)
        dspark_model.block_size = 5
        dspark_model.target_layer_ids = (37, 38, 39)
        dspark_model.hidden_size = 8
        dspark_model.aux_stream = None
        dspark_model.embed_tokens = torch.nn.Embedding(
            32, 8, dtype=torch.bfloat16, device=device
        )
        causal_lm = object.__new__(DeepseekV41ForCausalLMDSpark)
        torch.nn.Module.__init__(causal_lm)
        causal_lm.model = dspark_model
        causal_lm.mapping = mapping
        runner = Mock(spec=ModelRunner)
        runner.device = device
        runner.model = causal_lm
        states = RuntimeStates(4, 32, 32, 6, device=device)
        buffers = InputBuffers(4, 24, 4, device=device)
        buffers.req_pool_indices_buf[:4].copy_(torch.arange(4, device=device))
        drafter = DeepseekV41DSpark(
            spec_num_tokens=6,
            spec_num_steps=5,
            draft_model_runner=runner,
            attn_backend=None,
            token_to_kv_pool=None,
            runtime_states=states,
            input_buffers=buffers,
            vocab_size=32,
        )
        drafter.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=False, device="cpu"
        )
        drafter.tp_group = mapping.attn.tp_group
        drafter._verify_cache_initialized = True
        drafter.verify_graph_token_step = 4
        return drafter

    alias_drafter = _build_drafter("deepinfer_alias")
    override_drafter = _build_drafter("deepinfer")
    assert alias_drafter.adaptive_verify.policy.min_gain == 0.0
    assert override_drafter.adaptive_verify.policy.min_gain == 0.02

    if torch.cuda.is_available():
        if not current_platform().is_cdna5:
            hidden = torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16, device="cuda")
            head = torch.tensor(
                [[0.5, 0.25], [-1.0, 2.0]], dtype=torch.bfloat16, device="cuda"
            )
            model = object.__new__(DeepseekV41DSparkModel)
            monkeypatch.setitem(
                global_server_args_dict, "sampling_backend", "deepinfer_alias"
            )
            assert model.local_base_logits(hidden, head).dtype == torch.float32
            monkeypatch.setitem(
                global_server_args_dict, "sampling_backend", "deepinfer"
            )
            assert model.local_base_logits(hidden, head).dtype == torch.bfloat16

        # Distinct confidence_scores (favoring row 0) vs scores (favoring row 1)
        # verify whether capture_round_graphs binds latest_scores.
        scores = torch.full((4, 5), -8.0, dtype=torch.float32, device="cuda")
        scores[1].fill_(8.0)
        for backend_name, drafter, expected_counts in (
            ("deepinfer_alias", alias_drafter, [5, 1, 1, 1]),
            ("deepinfer", override_drafter, [1, 5, 1, 1]),
        ):
            monkeypatch.setitem(
                global_server_args_dict, "sampling_backend", backend_name
            )
            drafter.confidence_scores.fill_(-8.0)
            drafter.confidence_scores[0].fill_(8.0)
            stream = torch.cuda.Stream()
            pool = torch.cuda.graph_pool_handle()
            drafter.capture_round_graphs(4, stream=stream, pool=pool)
            drafter.prepare_verify_budget_layout(scores, batch_size=4, query_capacity=8)
            assert (
                drafter._verify_budget_buffers[4].counts.cpu().tolist()
                == expected_counts
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
