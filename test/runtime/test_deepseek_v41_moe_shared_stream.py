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

"""Stream placement of the DeepSeek V4 MoE shared expert, on one GPU.

Under Gluon Petit the shared expert is issued on the auxiliary stream before
Petit in every forward, eager and captured (HIP graphs included), and main
joins it before the routed + shared sum. Other backends fork only under
capture, after the routed experts, and a HIP capture keeps that branch on the
capturing stream.

The MoE layer, its ``StreamFork``, the streams, events and graphs are real. The
router, routed experts and shared expert stand in for kernels and weights;
each logs the stream it runs on. The shared expert sleeps on the device before
it writes, so a sum that does not wait for it reads unwritten rows.
"""

import os
import sys
from dataclasses import dataclass, field

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
from tokenspeed.runtime.layers.moe.utils import MoeBackend
from tokenspeed.runtime.models import deepseek_v41_moe
from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE
from tokenspeed.runtime.utils.env import global_server_args_dict

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_EXPERTS = 8
_SHARED_SLEEP_CYCLES = 1 << 24


@dataclass
class _Trace:
    """The stand-ins' calls in issue order: (name, stream it ran on)."""

    calls: list[tuple[str, torch.cuda.Stream]] = field(default_factory=list)

    def log(self, name: str) -> None:
        self.calls.append((name, torch.cuda.current_stream()))

    def stream_of(self, name: str) -> torch.cuda.Stream:
        (stream,) = [stream for call, stream in self.calls if call == name]
        return stream

    def order(self) -> list[str]:
        return [call for call, _ in self.calls]


def _moe(
    monkeypatch, backend: MoeBackend, trace: _Trace, aux: torch.cuda.Stream
) -> DeepseekV4MoE:
    """A DeepSeek V4 MoE layer (EP4, rank 1) whose auxiliary stream is aux."""

    class Gate(nn.Module):
        def __init__(self, config, layer_index, hash_indices_dtype):
            super().__init__()
            self.tid2eid = None
            self.e_score_correction_bias = None

        def forward(self, hidden_states):
            return hidden_states.new_zeros(hidden_states.shape[0], _EXPERTS)

    class TopK:
        def __init__(self, **kwargs):
            pass

        def __call__(self, hidden_states, router_logits, **kwargs):
            rows = hidden_states.shape[0]
            return StandardTopKOutput(
                topk_weights=hidden_states.new_ones(rows, 2, dtype=torch.float32),
                topk_ids=hidden_states.new_zeros(rows, 2, dtype=torch.int32),
                router_logits=router_logits,
            )

    class RoutedExperts:
        topk_weights_dtype = torch.float32
        supports_deferred_cuda_finalize = False
        overlaps_shared_experts = backend is MoeBackend.GLUON_PETIT

        def __init__(self, **kwargs):
            pass

        def __call__(self, *, hidden_states, **kwargs):
            trace.log("routed")
            return hidden_states + 1

    class SharedExpert(nn.Module):
        def forward(self, hidden_states):
            trace.log("shared")
            torch.cuda._sleep(_SHARED_SLEEP_CYCLES)
            return hidden_states + 3

    monkeypatch.setattr(deepseek_v41_moe, "get_moe_backend", lambda: backend)
    monkeypatch.setattr(deepseek_v41_moe, "DeepseekV4MoEGate", Gate)
    monkeypatch.setattr(deepseek_v41_moe, "DeepseekV4TopK", TopK)
    monkeypatch.setattr(deepseek_v41_moe, "MoELayer", RoutedExperts)
    monkeypatch.setattr(
        deepseek_v41_moe,
        "_deepseek_v4_routed_expert_quant_config",
        lambda config, quant_config: (None, False),
    )
    monkeypatch.setitem(global_server_args_dict, "moe_mxfp4_fp8_activation", False)
    mapping = Mapping(
        rank=1,
        world_size=4,
        attn_tp_size=1,
        attn_dp_size=4,
        dense_tp_size=1,
        dense_dp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
        moe_dp_size=1,
    )
    config = PretrainedConfig(
        n_shared_experts=None,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=2,
        hidden_size=256,
        moe_intermediate_size=128,
        hidden_act="silu",
        norm_topk_prob=True,
    )
    moe = DeepseekV4MoE(config, mapping, None, 0, "model.layers.0.ffn", aux)
    moe.shared_experts = SharedExpert()
    return moe


def _run(moe: DeepseekV4MoE, monkeypatch, captured: bool, rows: int = 4096):
    """Run the layer eagerly or replay one captured graph of it.

    Returns the main stream of the forward, its input and its output.
    """
    monkeypatch.setattr(deepseek_v41_moe, "get_is_capture_mode", lambda: captured)
    hidden_states = torch.randn(rows, 64, device="cuda")
    input_ids = torch.arange(rows, device="cuda")
    if not captured:
        main = torch.cuda.current_stream()
        out = moe.forward(hidden_states, input_ids, 4 * rows, rows)
        torch.cuda.synchronize()
        return main, hidden_states, out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        main = torch.cuda.current_stream()
        out = moe.forward(hidden_states, input_ids, 4 * rows, rows)
    hidden_states.copy_(torch.randn_like(hidden_states))
    graph.replay()
    torch.cuda.synchronize()
    return main, hidden_states, out


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "graph"])
def test_petit_issues_the_shared_expert_on_aux_before_petit(monkeypatch, captured):
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(monkeypatch, MoeBackend.GLUON_PETIT, trace, aux)
    main, hidden_states, out = _run(moe, monkeypatch, captured)
    assert trace.order() == ["shared", "routed"]
    assert trace.stream_of("shared") == aux
    assert trace.stream_of("routed") == main
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


@pytest.mark.parametrize("captured", [False, True], ids=["eager", "graph"])
def test_other_backends_fork_after_the_routed_experts_under_cuda_capture(
    monkeypatch, captured
):
    trace, aux = _Trace(), torch.cuda.Stream()
    moe = _moe(monkeypatch, MoeBackend.TRITON, trace, aux)
    main, hidden_states, out = _run(moe, monkeypatch, captured)
    forked = captured and torch.version.hip is None
    assert trace.order() == ["routed", "shared"]
    assert trace.stream_of("shared") == (aux if forked else main)
    assert trace.stream_of("routed") == main
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
