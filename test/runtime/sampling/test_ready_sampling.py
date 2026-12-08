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

"""First-decode Ready rebuilds sampling pools from parameters and KV frontier."""

import copy
import zlib

import msgspec
import pytest
import torch

from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.slot_state import read_prepared_marker
from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.pd.host_peer import validate_ready_slot_state
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.flashinfer import FlashInferSamplingBackend
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams

VOCAB = 256
POOL = 8


def _backend(kind, stream, device):
    return kind(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            enable_packed_verify=False,
            sampling_stream=stream,
            logprob_order="torch",
            max_bs=4,
            max_draft_tokens_per_req=1,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device=device,
        )
    )


def _states(device):
    return RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=1,
        device=device,
    )


@pytest.mark.parametrize(
    ("kind", "device"),
    [
        (FlashInferSamplingBackend, "cpu"),
        pytest.param(
            TritonSamplingBackend,
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="Triton sizes scratch from CUDA SMs",
            ),
        ),
    ],
)
def test_ready_accepts_reconstructible_sampling_pools(kind, device):
    states = _states(device)
    backend = _backend(kind, "per-request", device)
    assert backend.slot_state_bytes() > 0
    validate_ready_slot_state(
        (states, backend), runtime_states=states, sampling_backend=backend
    )


def test_ready_keeps_legacy_batch_stream_out():
    states = _states("cpu")
    backend = _backend(FlashInferSamplingBackend, "batch", "cpu")
    with pytest.raises(ValueError, match="per-request"):
        validate_ready_slot_state(
            (states, backend), runtime_states=states, sampling_backend=backend
        )


def test_ready_does_not_drop_other_owners_private_state():
    states = _states("cpu")
    backend = _backend(GreedySamplingBackend, "batch", "cpu")
    # A second real owner has private rows not reconstructible by this import.
    other_owner = _states("cpu")
    with pytest.raises(ValueError, match="private slot payload"):
        validate_ready_slot_state(
            (states, other_owner, backend),
            runtime_states=states,
            sampling_backend=backend,
        )


def _params(seed):
    params = SamplingParams(temperature=0.8, top_k=31, top_p=0.93, seed=seed)
    params.resolve_seed("original-request")
    params.normalize(None)
    return params


@pytest.mark.parametrize("seed", [None, 0, 918273])
def test_ready_unprepared_slot_rebuilds_original_seed_after_wire_round_trip(seed):
    params = _params(seed)
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(params), type=SamplingParams
    )
    decoded.resolve_seed("different-internal-admission")
    assert decoded.seed == (zlib.crc32(b"original-request") if seed is None else seed)
    landing = _backend(FlashInferSamplingBackend, "per-request", "cpu")
    target = _backend(FlashInferSamplingBackend, "per-request", "cpu")
    stale = _params(999)
    landing.prepare_step([11], [2], [stale])
    target.prepare_step([22], [6], [stale])
    image = torch.full((landing.slot_state_bytes(),), 255, dtype=torch.uint8)
    # This landing only received P's token; it never forwarded admission 33.
    landing.export_slot_state(2, image, None, admission_id=33)
    assert not read_prepared_marker(image)
    target.import_slot_state(6, image, None, admission_id=44)
    target.prepare_step([44], [6], [decoded])
    expected = _backend(FlashInferSamplingBackend, "per-request", "cpu")
    expected.prepare_step([33], [2], [params])
    assert all(
        torch.equal(actual, original)
        for actual, original in zip(
            target.slot_state_rows(6), expected.slot_state_rows(2)
        )
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("prompt_length", [19, 398, 836])
@pytest.mark.parametrize("seed", [None, 918273])
def test_ready_first_decode_continues_position_stream_across_slot_and_batch(
    seed, captured, prompt_length
):
    device = "cuda"
    params = _params(seed)
    baseline = _backend(FlashInferSamplingBackend, "per-request", device)
    target = _backend(FlashInferSamplingBackend, "per-request", device)
    baseline.prepare_step([10], [2], [params])
    target.prepare_step(
        [21, 22, 23], [1, 6, 4], [_params(4), copy.copy(params), _params(8)]
    )
    frontier_a = torch.zeros(POOL + 1, dtype=torch.int32, device=device)
    frontier_b = torch.zeros_like(frontier_a)
    # P predicts the first output at prompt_length; D predicts the next at +1.
    info_a = SamplingBatchInfo(
        req_pool_indices=torch.tensor([2], dtype=torch.int64, device=device),
        valid_cache_lengths=frontier_a,
        vocab_size=VOCAB,
        device=device,
    )
    info_b = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1, 6, 4], dtype=torch.int64, device=device),
        valid_cache_lengths=frontier_b,
        vocab_size=VOCAB,
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(173)
    all_logits = torch.randn(9, VOCAB, generator=generator, device=device)
    logits_a = all_logits[0:1].clone()
    logits_b = torch.zeros(3, VOCAB, device=device)
    out_a = LogitsProcessorOutput(next_token_logits=logits_a)
    out_b = LogitsProcessorOutput(next_token_logits=logits_b)
    # P's first draw uses the normal prefill offset rule.
    prefill = SamplingBatchInfo(
        req_pool_indices=info_a.req_pool_indices,
        valid_cache_lengths=frontier_a,
        extend_lengths=torch.tensor([prompt_length], dtype=torch.int32, device=device),
        vocab_size=VOCAB,
        device=device,
    )
    baseline.sample(out_a, prefill)
    assert baseline._sampling_offsets_pool[2].item() == prompt_length
    graph = None
    if captured:
        # Compile before capture; replay reads the same persistent pools.
        target.sample(out_b, info_b)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            target_tokens, _ = target.sample(out_b, info_b)
    for step, logits in enumerate(all_logits[1:]):
        frontier_a[2] = prompt_length + step
        frontier_b[6] = prompt_length + step
        logits_a.copy_(logits.unsqueeze(0))
        logits_b[1].copy_(logits)
        # Other rows and request slots differ from the uninterrupted baseline.
        logits_b[0].copy_(logits.roll(step + 1))
        logits_b[2].copy_(logits.roll(step + 2))
        expected, _ = baseline.sample(out_a, info_a)
        if graph is None:
            target_tokens, _ = target.sample(out_b, info_b)
        else:
            graph.replay()
        assert target_tokens[1].item() == expected[0].item()
        assert target._sampling_offsets_pool[6].item() == prompt_length + step + 1
