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

"""Eagle must condition each proposal on the actual sample from its predecessor."""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.drafter_prefill_graph_test_utils import (
    MAX_BS,
    STEPS,
    VOCAB,
    WIDTH,
    ToyDraftModel,
    make_eagle,
    prepare_extend,
)

import pytest
import torch
from transformers import PretrainedConfig

from tokenspeed.runtime.engine.result_buffers import (
    completed_result,
    unpack_draft_probs,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.types import ModelExecutionResult
from tokenspeed.runtime.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.flashinfer import FlashInferSamplingBackend
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=15, suite="runtime-1gpu")


class _ConditionalDraft(ToyDraftModel):
    def __init__(self):
        super().__init__("cuda")
        self.logits_processor = LogitsProcessor(
            PretrainedConfig(vocab_size=VOCAB),
            do_argmax=True,
            attn_tp_size=1,
            dp_lm_head_tp=False,
        )
        self.steps = []

    def forward(self, ctx, input_ids, positions, captured_hidden_states=None):
        out = super().forward(ctx, input_ids, positions, captured_hidden_states)
        # Spread mass over the vocabulary so the fixed seed exercises a non-max draw.
        out.next_token_logits.mul_(0.025)
        self.steps.append(
            (input_ids.clone(), positions.clone(), captured_hidden_states.clone(), out)
        )
        return out


@torch.inference_mode()
def test_mtp_first_chain_uses_sampled_inputs_and_lands_full_q(monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires CUDA FlashInfer")
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    args = ServerArgs(
        model="x",
        speculative_algorithm="MTP",
        speculative_draft_model_path="x",
        device="cuda",
        disaggregation_mode="prefill",
        sampling_backend="flashinfer",
        sampling_stream="per-request",
        speculative_num_steps=STEPS,
        speculative_num_draft_tokens=STEPS + 1,
    )
    args.mapping.rank = 0
    model = _ConditionalDraft()
    drafter, attention = make_eagle(device="cuda", model=model)
    states, buffers = drafter.runtime_states, drafter.input_buffers
    config = SamplingBackendConfig.from_server_args(
        args,
        hf_config=PretrainedConfig(),
        max_bs=MAX_BS,
        device="cuda",
        max_draft_tokens_per_req=STEPS + 1,
        max_req_pool_size=MAX_BS + 1,
        vocab_size=VOCAB,
    )
    assert config.max_draft_tokens_per_req == 1
    backend = FlashInferSamplingBackend(config)
    states.init_draft_probs(spec_num_tokens=STEPS + 1, reject_threshold=2.0)
    drafter.bind_sampling_backend(backend)
    params = SamplingParams(temperature=1.0, top_k=-1, seed=42)
    params.normalize(None)
    backend.prepare_step([1], [1], [params], num_tokens_per_req=1)
    prepare_extend(drafter, attention, [4], [3], final=True, ids=torch.arange(4))
    buffers.req_pool_indices_buf[0] = buffers.state_write_req_pool_indices_buf[0] = 1
    ctx = ForwardContext(
        attn_backend=attention,
        token_to_kv_pool=drafter.token_to_kv_pool,
        bs=1,
        num_extends=1,
        input_num_tokens=4,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
    )
    window = drafter.run(
        ctx,
        LogitsProcessorOutput(None, hidden_states=torch.zeros(4, WIDTH, device="cuda")),
        torch.tensor([11], dtype=torch.int32, device="cuda"),
        torch.ones(1, dtype=torch.int32, device="cuda"),
    ).cpu()
    assert window[0, 0] == 11
    assert window[0, 1] != model.steps[0][-1].next_token_logits.argmax().item()
    assert len(model.steps) == STEPS
    q = states.draft_probs[1, :-1].cpu()
    for j, (ids, pos, hidden, out) in enumerate(model.steps):
        assert ids[-1].item() == window[0, j].item()
        assert pos[-1].item() == 6 + j
        if j:
            assert torch.equal(hidden, model.steps[j - 1][-1].hidden_states)
        torch.testing.assert_close(
            q[j], out.next_token_logits[0].softmax(-1).cpu(), atol=1e-7, rtol=1e-6
        )
    result = ModelExecutionResult(
        output_tokens=window[:, 0],
        output_lengths=torch.ones(1, dtype=torch.int32),
        next_input_ids=window,
        bootstrap_draft_probs=([0], q[None]),
    )
    payload = completed_result(
        result, serving_compiles=None, grammar_terminated_at=None
    )
    states.write_remote_spec_candidate_ids(
        2, payload[4][0], unpack_draft_probs(payload[10][0])
    )
    assert states.spec_candidates_ready[2]
    assert torch.equal(states.future_input_map[2].cpu(), window[0])
    assert torch.equal(
        states.draft_probs[2, :-1].cpu().view(torch.int32), q.view(torch.int32)
    )
