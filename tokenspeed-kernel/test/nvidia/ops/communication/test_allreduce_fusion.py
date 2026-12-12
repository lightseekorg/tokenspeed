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

"""Public fused-all-reduce input contracts."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

api = importlib.import_module("tokenspeed_kernel.ops.communication.allreduce_fusion")


def inputs():
    backend = SimpleNamespace(device=torch.device("cpu"))
    kernel = SimpleNamespace(
        impl=Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16))
    )
    workspace = api.AllReduceFusionWorkspace(backend, kernel, 8, 2, 2048)
    x = torch.ones(4, 8, dtype=torch.bfloat16)
    gamma = torch.ones(8, dtype=torch.bfloat16)
    weights = torch.ones(4, dtype=torch.bfloat16)
    indices = torch.arange(4, dtype=torch.int32)
    return workspace, x, gamma, weights, indices


@pytest.mark.parametrize("finalize", [False, True])
def test_input_patterns_preserve_route_metadata(finalize):
    workspace, x, gamma, weights, indices = inputs()
    if not finalize:
        x, weights, indices = x[:2], None, None
    pattern = (
        api.AllReduceFusionPattern.MOE_FINALIZE_ALLREDUCE_RMSNORM
        if finalize
        else api.AllReduceFusionPattern.ALLREDUCE_RMSNORM
    )
    api.allreduce_fusion(
        x,
        workspace,
        pattern=pattern,
        rms_gamma=gamma,
        num_tokens=2,
        expert_weights=weights,
        expanded_idx_to_permuted_idx=indices,
    )
    args = workspace.kernel.impl.call_args.args
    assert args[2] is pattern
    if finalize:
        torch.testing.assert_close(args[5], weights.view(2, 2), rtol=0, atol=0)
        torch.testing.assert_close(args[6], indices.view(2, 2), rtol=0, atol=0)
    else:
        assert args[5:] == (None, None)


@pytest.mark.parametrize("finalize", [False, True])
def test_route_metadata_must_match_the_input_pattern(finalize):
    workspace, x, gamma, weights, indices = inputs()
    if finalize:
        weights, indices = None, None
    else:
        x = x[:2]
    with pytest.raises(ValueError):
        api.allreduce_fusion(
            x,
            workspace,
            pattern=(
                api.AllReduceFusionPattern.MOE_FINALIZE_ALLREDUCE_RMSNORM
                if finalize
                else api.AllReduceFusionPattern.ALLREDUCE_RMSNORM
            ),
            rms_gamma=gamma,
            num_tokens=2,
            expert_weights=weights,
            expanded_idx_to_permuted_idx=indices,
        )
    workspace.kernel.impl.assert_not_called()


@pytest.mark.parametrize("tp_size", [4, 8, 16])
@pytest.mark.parametrize(
    ("capability", "large_m_protocol", "bt_finalize"),
    [
        ((10, 0), "HT", (2, 256, 1)),
        ((10, 3), "HT", (2, 256, 1)),
        ((10, 7), "BT", (4, 128, 16)),
    ],
)
def test_routes_follow_the_architecture(
    tp_size, capability, large_m_protocol, bt_finalize
):
    config = pytest.importorskip("flashinfer.comm.mnnvl_cutedsl.config")
    from tokenspeed_kernel.thirdparty.flashinfer.allreduce_fusion import (
        allreduce_fusion_config,
    )

    capacity = 8192
    profile = allreduce_fusion_config(tp_size, 3584, 16).resolve(
        tp_size=tp_size,
        hidden_size=3584,
        top_k=16,
        dtype=torch.bfloat16,
        capacity_m=capacity,
        compute_capability=capability,
    )
    rows = (1, 32, 33, 1024, 1025, capacity)
    expected = ["LL", "LL", "BT", "BT", large_m_protocol, large_m_protocol]
    for routes in (profile.finalize_routes, profile.all_reduce_routes):
        assert [routes.select(m).protocol.name for m in rows] == expected
    for m, protocol in zip(rows, expected, strict=True):
        if protocol == "BT":
            tuning = profile.finalize_routes.select(m).preset
            collective = tuning.collective
            elements, threads = tuning.elements_per_thread, tuning.threads
            assert (elements, threads, tuning.prefetch_group) == bt_finalize
            assert (collective.reduction_threads, collective.rms_threads) == (224, 448)
    workspaces = {
        protocol.name: profile.protocol_capacity(protocol, capacity_m=capacity)
        for protocol in config.ProtocolKind
    }
    if large_m_protocol == "HT":
        assert workspaces == {"LL": 32, "BT": 1024, "HT": capacity}
    else:
        assert workspaces == {"LL": 32, "BT": capacity, "HT": None}
