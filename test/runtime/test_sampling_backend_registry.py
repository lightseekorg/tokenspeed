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


@pytest.mark.parametrize(
    "name", ["flashinfer", "flashinfer_full", "triton_full", "ascend_full"]
)
def test_retired_backend_is_not_an_alias(name):
    with pytest.raises(ValueError, match="Unknown sampling backend"):
        registry.validate_sampling_backend_name(name)
    with pytest.raises(ValueError, match="Unknown sampling backend"):
        registry.resolve_sampling_backend_class(name)


@pytest.mark.parametrize("name", [None, "deepinfer", "greedy", "sonic", "triton"])
def test_resolve_sampling_defaults_and_explicit_choices(name):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(model="unused", sampling_backend=name)
    args.resolve_kernel_backends()
    assert args.sampling_backend == (name or "deepinfer")
    assert args.sampling_stream == "per-request"
    assert registry.resolve_sampling_backend_class(
        None
    ) is registry.resolve_sampling_backend_class("deepinfer")


@pytest.mark.parametrize("backend", [None, "deepinfer", "greedy", "sonic", "triton"])
def test_retired_batch_stream_is_rejected(backend):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(
        ValueError, match="--sampling-stream batch was removed.*per-request"
    ):
        ServerArgs(model="unused", sampling_backend=backend, sampling_stream="batch")


@pytest.mark.parametrize("backend", [None, "deepinfer", "greedy", "sonic", "triton"])
def test_dp_sampling_rejects_builtin_backends(backend):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="--dp-sampling is not supported"):
        ServerArgs(
            model="unused",
            world_size=2,
            sampling_backend=backend,
            dp_sampling=True,
        )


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
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend
    from tokenspeed.runtime.sampling.backends.deepinfer import DeepInferSamplingBackend

    class _DeepInferAlias(DeepInferSamplingBackend):
        pass

    class _CustomOverride(SamplingBackend):
        pass

    monkeypatch.setitem(registry._BACKEND_REGISTRY, "deepinfer_alias", _DeepInferAlias)
    monkeypatch.setitem(registry._BACKEND_REGISTRY, "deepinfer", _CustomOverride)

    alias_cls = registry.resolve_sampling_backend_class("deepinfer_alias")
    assert alias_cls.dspark_adaptive_min_gain == 0.0
    assert alias_cls.dspark_uses_latest_confidence is True
    assert alias_cls.dspark_requires_fp32_base_logits is True

    override_cls = registry.resolve_sampling_backend_class("deepinfer")
    assert override_cls.dspark_adaptive_min_gain == 0.02
    assert override_cls.dspark_uses_latest_confidence is False
    assert override_cls.dspark_requires_fp32_base_logits is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
