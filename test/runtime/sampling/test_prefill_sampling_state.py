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

from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

from tokenspeed.runtime.sampling.prefill import PrefillSamplingState

register_cuda_ci(est_time=10, suite="runtime-1gpu")


@pytest.mark.parametrize("width", [1, 8])
def test_provisional_draws_preserve_the_next_emitted_draw(width):
    weights = torch.ones(3, dtype=torch.int32)
    state = PrefillSamplingState(weights)
    generators = [torch.Generator().manual_seed(i) for i in range(3)]
    reference = [gen.clone_state() for gen in generators]
    for prefix in (32, 40, 48):
        state.set_chunks([0, prefix], [4, 8], [4, 56])
        state.prepare(capture=False)
        assert weights.tolist() == [1, int(prefix == 48), 1]
        for i, gen in enumerate(generators):
            draw = torch.rand(width, generator=state.generator_for_row(i, gen))
            if i != 1 or prefix == 48:
                assert torch.equal(draw, torch.rand(width, generator=reference[i]))
        assert torch.equal(generators[1].get_state(), reference[1].get_state())

    state.set_chunks([0], [1], [2])
    state.prepare(capture=False)
    assert weights.tolist() == [0, 1, 1]
    state.prepare(capture=False)
    assert weights.tolist() == [1, 1, 1]
    state.set_chunks([0], [1], [2])
    state.prepare(capture=True)
    assert weights.tolist() == [1, 1, 1]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize(
    "name", ["flashinfer", "flashinfer_full", "triton_full", "sonic"]
)
def test_cuda_chunk_preserves_request_state(name, monkeypatch):
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer_full import (
        FlashInferFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
    from tokenspeed.runtime.sampling.backends.triton_full import (
        TritonFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    backend_type = {
        "sonic": SonicSamplingBackend,
        "flashinfer": FlashInferSamplingBackend,
        "flashinfer_full": FlashInferFullSamplingBackend,
        "triton_full": TritonFullSamplingBackend,
    }[name]
    monkeypatch.setitem(global_server_args_dict, "numerics", "default")
    config = SamplingBackendConfig(
        max_bs=2,
        max_req_pool_size=3,
        max_draft_tokens_per_req=4,
        vocab_size=512,
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="batch",
        logprob_order="torch",
        device="cuda",
        enable_packed_verify=False,
    )
    split, whole = backend_type(config), backend_type(config)
    params = [SamplingParams(seed=i, top_k=4, frequency_penalty=0.75) for i in (73, 74)]
    slots = [3, 1]
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor(slots, device="cuda"),
        valid_cache_lengths=torch.zeros(4, device="cuda", dtype=torch.int32),
        extend_lengths=torch.tensor([8, 8], device="cuda", dtype=torch.int32),
    )
    logits = torch.linspace(0, 0.25, 512, device="cuda").repeat(2, 1)

    def draw(backend, batch, scores):
        return backend.sample(
            LogitsProcessorOutput(next_token_logits=scores.clone()), batch
        )[0].clone()

    # Only slot 3 finishes on this step. Slot 1's temporary sample is discarded.
    split.set_prefill_chunks([0, 0], [8, 8], [8, 16])
    split.prepare_step([10, 11], slots, params, 4)
    whole.prepare_step([10], slots[:1], params[:1], 4)
    assert torch.equal(draw(split, info, logits)[:1], draw(whole, info[:1], logits[:1]))
    if name != "flashinfer":
        split_counts, whole_counts = (
            (split.state.decode_counts, whole.state.decode_counts)
            if name == "sonic"
            else (split._counts, whole._counts)
        )
        assert split_counts[1].sum().item() == 0
        assert split_counts[3].sum().item() == 1

    # Both runs sample at the same final position for slot 1.
    def finish(backend, prefix):
        length = 16 - prefix
        backend.set_prefill_chunks([prefix], [length], [16])
        backend.prepare_step([11], [1], params[1:], 4)
        info.valid_cache_lengths[1] = prefix
        batch = SamplingBatchInfo(
            req_pool_indices=info.req_pool_indices[1:],
            valid_cache_lengths=info.valid_cache_lengths,
            extend_lengths=torch.tensor([length], device="cuda", dtype=torch.int32),
        )
        return draw(backend, batch, logits[1:])

    assert torch.equal(finish(split, 8), finish(whole, 0))
    if name.startswith("flashinfer"):
        for slot in slots:
            assert torch.equal(
                split._cpu_generator_per_slot[slot].get_state(),
                whole._cpu_generator_per_slot[slot].get_state(),
            )
    if name != "flashinfer":
        # Slot zero is scratch for warmup, not a live request.
        assert torch.equal(split_counts[slots], whole_counts[slots])
