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

"""Check stochastic Ascend sampling at the point where a chunk emits a token."""

import pytest
import torch

pytest.importorskip("torch_npu", reason="requires Ascend runtime")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend NPU"
)


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("prefix", [0, 32])
@torch.inference_mode()
def test_chunked_prefill_commits_the_same_sample_and_history_as_one_chunk(
    width, prefix
):
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    config = SamplingBackendConfig(
        max_bs=3,
        max_req_pool_size=3,
        max_draft_tokens_per_req=width,
        vocab_size=128,
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="per-request",
        logprob_order="torch",
        device="npu",
        enable_tp_sync=False,
        enable_packed_verify=False,
    )
    whole = AscendFullSamplingBackend(config)
    split = AscendFullSamplingBackend(config)
    params = [
        SamplingParams(seed=73 + i, temperature=0.8, frequency_penalty=1.0)
        for i in range(3)
    ]
    slots = [2, 1, 3]
    logits = torch.linspace(0.0, 0.25, config.vocab_size, device="npu").repeat(3, 1)
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor(slots, dtype=torch.int64, device="npu")
    )

    def prepare(backend, rows, chunks):
        if chunks:
            backend.set_prefill_chunks(*zip(*chunks, strict=True))
        backend.prepare_step(
            [10 + i for i in rows],
            [slots[i] for i in rows],
            [params[i] for i in rows],
            width,
        )
        return (
            backend._coins_buf[: len(rows), :width].clone(),
            backend._final_coins_buf[: len(rows)].clone(),
        )

    def sample(backend, rows, info):
        result = LogitsProcessorOutput(next_token_logits=logits[rows])
        return backend.sample(result, info)[0].clone()

    # Row 0 spans three chunks. Row 1 finishes immediately and row 2 is a
    # decode suffix. Both of their RNG streams advance on every real step.
    for consumed in (0, 8):
        split_coins = prepare(
            split,
            [0, 1, 2],
            [(prefix + consumed, 8, prefix + 24), (prefix, 24, prefix + 24)],
        )
        whole_coins = prepare(whole, [1, 2], [(prefix, 24, prefix + 24)])
        for a, b in zip(split_coins, whole_coins, strict=True):
            assert torch.equal(a[1:], b)
        a = sample(split, slice(0, 2), info[:2])
        single = SamplingBatchInfo(req_pool_indices=info.req_pool_indices[1:2])
        assert torch.equal(a[1:], sample(whole, slice(1, 2), single))
        assert split._counts[slots[0]].sum().item() == 0
        assert torch.equal(split._counts[slots[1]], whole._counts[slots[1]])

    for chunks in ([(prefix + 16, 8, prefix + 24)], []):
        a = prepare(split, [0, 1, 2], chunks)
        b = prepare(whole, [0, 1, 2], [(prefix, 24, prefix + 24)] if chunks else [])
        for left, right in zip(a, b, strict=True):
            assert torch.equal(left, right)
        assert torch.equal(
            sample(split, slice(None), info), sample(whole, slice(None), info)
        )
        assert torch.equal(split._counts, whole._counts)
        assert torch.equal(
            split._cpu_generator_per_slot[slots[0]].get_state(),
            whole._cpu_generator_per_slot[slots[0]].get_state(),
        )
