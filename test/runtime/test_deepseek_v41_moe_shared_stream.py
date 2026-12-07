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

"""Stream order of the DeepSeek V4 MoE shared expert, without a GPU.

Under Gluon Petit the shared expert is issued on the auxiliary stream before
Petit in every forward, eager and captured (HIP graphs included), and main
joins it once, after Petit and before the routed + shared sum. Other backends
fork only under capture, after the routed experts, and a HIP capture keeps
that branch on the capturing stream.

The MoE layer and its ``StreamFork`` are the real ones. A recorder stands in
for CUDA streams and events and logs every event record and wait, every
stream switch, and the stream each step runs on; the router, routed experts
and shared expert stand in for kernels and weights.
"""

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.layers.moe.utils import MoeBackend
from tokenspeed.runtime.models import deepseek_v41_moe
from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE
from tokenspeed.runtime.utils import cuda_stream
from tokenspeed.runtime.utils.env import global_server_args_dict

_EXPERTS = 8
_EVENTS = ("fork", "join", "checkpoint")  # StreamFork's creation order


@pytest.fixture
def recorder(monkeypatch):
    """Fake streams and events; ``calls`` logs what each stream would run."""
    calls = []
    current = ["main"]
    events = []

    class Event:
        def __init__(self):
            self.name = _EVENTS[len(events) % len(_EVENTS)]
            events.append(self)

        def record(self, stream):
            calls.append(("record", self.name, stream))

        def wait(self, stream):
            calls.append(("wait", self.name, stream))

    @contextmanager
    def stream(s):
        current.append(s)
        calls.append(("enter", s))
        try:
            yield
        finally:
            current.pop()
            calls.append(("exit", s))

    def capture(hip, capturing):
        monkeypatch.setattr(cuda_stream.torch.version, "hip", hip)
        monkeypatch.setattr(
            cuda_stream.torch.cuda, "is_current_stream_capturing", lambda: capturing
        )
        monkeypatch.setattr(deepseek_v41_moe, "get_is_capture_mode", lambda: capturing)

    monkeypatch.setattr(cuda_stream.torch.cuda, "Event", Event)
    monkeypatch.setattr(cuda_stream.torch.cuda, "current_stream", lambda: current[-1])
    monkeypatch.setattr(cuda_stream.torch.cuda, "stream", stream)
    real_add = torch.add

    def add(*args, **kwargs):
        calls.append(("sum", current[-1]))
        return real_add(*args, **kwargs)

    monkeypatch.setattr(deepseek_v41_moe.torch, "add", add)
    capture(None, False)
    return SimpleNamespace(calls=calls, current=current, capture=capture)


def _moe(rec, monkeypatch, backend: MoeBackend) -> DeepseekV4MoE:
    """A DeepSeek V4 MoE layer (EP4, rank 1) on the auxiliary stream "aux"."""
    log = rec.calls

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
            log.append(("topk", rec.current[-1]))
            return SimpleNamespace(topk_ids=None)

    class RoutedExperts:
        topk_weights_dtype = torch.float32
        supports_deferred_cuda_finalize = False

        def __init__(self, **kwargs):
            pass

        def __call__(self, *, hidden_states, **kwargs):
            log.append(("routed", rec.current[-1]))
            return hidden_states + 1

    class SharedExpert(nn.Module):
        def forward(self, hidden_states):
            log.append(("shared", rec.current[-1]))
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
    moe = DeepseekV4MoE(config, mapping, None, 0, "model.layers.0.ffn", "aux")
    moe.shared_experts = SharedExpert()
    return moe


def _forward(moe: DeepseekV4MoE, rows: int = 2):
    hidden_states = torch.ones(rows, 3)
    out = moe.forward(hidden_states, torch.arange(rows), 4 * rows, rows)
    return hidden_states, out


_CASES = [(None, False), ("7.0", False), (None, True), ("7.0", True)]
_IDS = ["eager", "eager-hip", "cuda-graph", "hip-graph"]

# One stream, routed experts first: what a fork that is not enabled runs.
_SERIAL = [("topk", "main"), ("routed", "main"), ("shared", "main"), ("sum", "main")]


@pytest.mark.parametrize("hip, capturing", _CASES, ids=_IDS)
def test_petit_forks_the_shared_expert_before_petit(
    recorder, monkeypatch, hip, capturing
):
    recorder.capture(hip, capturing)
    moe = _moe(recorder, monkeypatch, MoeBackend.GLUON_PETIT)
    hidden_states, out = _forward(moe)
    # The fork is recorded on main before Petit, the shared expert runs on
    # aux, Petit on main, and main waits for the branch once: after Petit and
    # before the sum.
    assert recorder.calls == [
        ("topk", "main"),
        ("record", "fork", "main"),
        ("enter", "aux"),
        ("wait", "fork", "aux"),
        ("shared", "aux"),
        ("record", "join", "aux"),
        ("exit", "aux"),
        ("routed", "main"),
        ("wait", "join", "main"),
        ("sum", "main"),
    ]
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


@pytest.mark.parametrize("hip, capturing", _CASES, ids=_IDS)
def test_other_backends_fork_after_the_routed_experts_under_capture(
    recorder, monkeypatch, hip, capturing
):
    recorder.capture(hip, capturing)
    moe = _moe(recorder, monkeypatch, MoeBackend.TRITON)
    hidden_states, out = _forward(moe)
    if capturing and hip is None:
        assert recorder.calls == [
            ("topk", "main"),
            ("record", "fork", "main"),
            ("routed", "main"),
            ("enter", "aux"),
            ("wait", "fork", "aux"),
            ("shared", "aux"),
            ("record", "join", "aux"),
            ("exit", "aux"),
            ("wait", "join", "main"),
            ("sum", "main"),
        ]
    else:
        # Eager forwards do not fork; a HIP capture keeps the branch on main.
        assert recorder.calls == _SERIAL
    torch.testing.assert_close(out, (hidden_states + 1) + (hidden_states + 3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
