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

"""Sampling across prefill, single-token decode and dense DFlash PD handoff."""

import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.registry import resolve_sampling_backend_class
from tokenspeed.runtime.sampling.sampling_batch_info import (
    DRAFT_REJECT_THRESHOLD,
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "tokenspeed-kernel" / "test")
)
from ci_system.ci_register import register_cuda_ci
from deepinfer_reference import _expected

register_cuda_ci(est_time=70, suite="runtime-1gpu")

_VOCAB = 163840
_POOL = 6


@pytest.fixture(scope="module")
def device():
    platform = current_platform()
    if not (
        platform.is_npu
        or platform.is_amd
        or platform.is_hopper
        or platform.is_blackwell
    ):
        pytest.skip("Requires CUDA, ROCm or Ascend")
    return "npu" if platform.is_npu else "cuda"


def _backend(device, role, width, *, logprobs, order="torch"):
    cls = resolve_sampling_backend_class("deepinfer")
    return cls(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order=order,
            enable_packed_verify=False,
            max_bs=4,
            max_req_pool_size=_POOL,
            vocab_size=_VOCAB,
            eos_token_id=2,
            device=device,
            disaggregation_mode=role,
            max_draft_tokens_per_req=width,
            enable_output_logprobs=logprobs,
        )
    )


def _info(device, slots, positions, *, extend=None):
    lengths = torch.zeros(_POOL + 1, device=device, dtype=torch.int32)
    indices = torch.tensor(slots, device=device)
    lengths[indices] = torch.tensor(positions, device=device, dtype=torch.int32)
    return SamplingBatchInfo(
        req_pool_indices=indices,
        valid_cache_lengths=lengths,
        extend_lengths=None if extend is None else torch.tensor(extend, device=device),
        vocab_size=_VOCAB,
        device=device,
    )


def _scores(device, rows, values):
    result = torch.full((rows, _VOCAB), -torch.inf, device=device)
    result[:, : len(values)] = torch.tensor(values, device=device)
    return result


def test_empty_row_uses_configured_eos(device):
    backend = _backend(device, "null", 1, logprobs=True)
    backend.prepare_step([1], [1], [SamplingParams(seed=15)])
    output = LogitsProcessorOutput(_scores(device, 1, [-torch.inf]))
    tokens, _ = backend.sample(output, _info(device, [1], [7]))
    assert tokens.item() == 2
    assert output.next_token_logprobs.item() == -torch.inf


@pytest.mark.parametrize("temperature", [float("nan"), float("inf")])
def test_nonfinite_temperature_is_rejected(device, temperature):
    backend = _backend(device, "null", 1, logprobs=False)
    with pytest.raises(ValueError, match="finite temperature"):
        backend.prepare_step(
            [1], [1], [SamplingParams(temperature=temperature, seed=19)]
        )


def test_penalty_overflow_is_local_to_request(device):
    backend = _backend(device, "null", 1, logprobs=False)
    info = _info(device, [1, 2], [3, 7])
    params = [
        SamplingParams(temperature=0, repetition_penalty=2e-38),
        SamplingParams(temperature=0),
    ]
    backend.prepare_step([1, 2], [1, 2], params)
    scores = _scores(device, 2, [10.0, 0.0])
    backend.sample(LogitsProcessorOutput(scores), info)
    scores[:, 1] = 20
    ids, lengths = backend.sample(LogitsProcessorOutput(scores), info)
    assert ids.tolist() == [0, 1]
    assert lengths.tolist() == [1, 1]


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("full_vocab_top_k", [0, 8])
def test_blockwise_scores_match_single_rows_and_graph(device, width, full_vocab_top_k):
    from tokenspeed_kernel.ops.sampling.full_vocab import FullVocabTopK
    from tokenspeed_kernel.ops.sampling.logprob import blockwise_logprobs

    export = (
        FullVocabTopK(
            k=full_vocab_top_k, vocab_block=32768, form="direct", solution=None
        )
        if full_vocab_top_k
        else None
    )
    backend = _backend(device, "null", width, logprobs=True, order="blockwise-direct")
    backend.prepare_step(
        [19, 21], [1, 2], [SamplingParams(seed=142), SamplingParams(seed=71)], width
    )
    info = _info(device, [1, 2], [19, 44])
    candidates = torch.ones(2, width, dtype=torch.int32, device=device)
    if width > 1:
        info.draft_probs = _state(device, width).draft_probs
        info.draft_probs[1:3, :-1].zero_()
        info.draft_probs[1:3, :-1, 1] = 1.0
    scores = torch.randn(
        (2 * width, _VOCAB), generator=torch.Generator().manual_seed(7)
    ).to(device)

    def run():
        output = LogitsProcessorOutput(scores)
        if export is not None:
            output.logprob_scores = export.begin(scores, defer_head=width > 1)
        if width == 1:
            tokens, lengths = backend.sample(output, info)
        else:
            tokens, lengths = backend.verify(output, info, candidates, tree=None)
        return tokens, lengths, output.next_token_logprobs

    mod = torch.get_device_module(device)
    stream = mod.Stream()
    stream.wait_stream(mod.current_stream())
    with mod.stream(stream):
        run()
    mod.current_stream().wait_stream(stream)
    graph = mod.CUDAGraph() if device == "cuda" else mod.NPUGraph()
    with mod.graph(graph, stream=stream):
        captured = run()
    for winner in [1, 3]:
        scores[:, winner] += 30.0
        eager = tuple(t.clone() for t in run())
        graph.replay()
        mod.synchronize()
        for a, b in zip(captured, eager, strict=True):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        ids, _, logprobs = eager
        reference = torch.cat(
            [
                blockwise_logprobs(
                    logit[None], token[None], vocab_block=32768, form="direct"
                )
                for logit, token in zip(scores, ids, strict=True)
            ]
        )
        assert torch.equal(logprobs.view(torch.int32), reference.view(torch.int32))


def test_prefill_decode_position_and_slot_reuse(device):
    backend = _backend(device, "null", 1, logprobs=True)
    params = [
        SamplingParams(seed=(1 << 64) - 83, top_p=0.8),
        SamplingParams(temperature=0),
    ]
    logits = _scores(device, 2, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    backend.prepare_step([51, 52], [4, 1], params)
    prefill = _info(device, [4, 1], [8, 7], extend=[4, 3])
    a = LogitsProcessorOutput(logits)
    first, lengths = backend.sample(a, prefill)
    first = first.clone()
    assert lengths.tolist() == [1, 1] and first[1].item() == 0
    assert first[0].item() < 5
    backend.prepare_step([52, 51], [1, 4], params[::-1])
    decode = _info(device, [1, 4], [9, 11])
    b = LogitsProcessorOutput(logits)
    plain, _ = backend.verify(
        b, decode, torch.zeros(2, 1, dtype=torch.int32, device=device), tree=None
    )
    assert torch.equal(first, plain.flip(0))
    torch.testing.assert_close(
        a.next_token_logprobs, b.next_token_logprobs.flip(0), rtol=0, atol=0
    )
    assert torch.equal(a.next_token_logprobs, logits.log_softmax(-1)[:, 0])
    backend.prepare_step(
        [53], [4], [SamplingParams(temperature=0, logit_bias={"3": 10})]
    )
    assert (
        backend.sample(LogitsProcessorOutput(logits[:1]), _info(device, [4], [8]))[
            0
        ].item()
        == 3
    )


def test_top_p_before_top_k_ties_and_zero_weight(device):
    backend = _backend(device, "null", 1, logprobs=True)
    params = [
        SamplingParams(seed=1, top_p=0.3, top_k=3),
        SamplingParams(seed=2, top_k=2, top_p=0.6),
        SamplingParams(seed=3, min_p=0.5),
        SamplingParams(seed=4),
    ]
    backend.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], params)
    logits = _scores(device, 4, [0.0, 0.0, 0.0, 0.0])
    logits[2, :4] = torch.tensor([0.0, -1.0, -2.0, -3.0], device=device)
    logits[3].fill_(-torch.inf)
    logits[3, -1] = 0
    info = _info(device, [1, 2, 3, 4], [0, 0, 0, 0])
    _, probs, _ = backend._draw(
        logits,
        info.req_pool_indices,
        torch.arange(4, device=device),
        draft=False,
        draft_probs=None,
        draft_ids=None,
        verify=None,
    )
    assert (probs > 0).sum(-1).tolist() == [2, 2, 1, 1]
    assert probs[:2, :2].tolist() == [[0.5, 0.5], [0.5, 0.5]]
    assert probs[2, 0] == 1 and probs[3, -1] == 1
    logits[3].fill_(-torch.inf)
    out = LogitsProcessorOutput(logits)
    assert backend.sample(out, info)[0][3].item() == 2
    assert out.next_token_logprobs[3].item() == -torch.inf


@pytest.mark.parametrize("draft", [False, True])
def test_min_p_depends_only_on_logit_gaps(device, draft):
    backend = _backend(device, "null", 1, logprobs=False)
    backend.prepare_step(
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [SamplingParams(seed=17, min_p=0.5) for _ in range(4)],
    )
    # The outer pair brackets log(2) and has identical FP32 gaps after
    # translation. The inner pair is its two adjacent FP32 values.
    gaps = [
        0.6931476593017578,
        0.6931467056274414,
        0.6931471824645996,
        0.6931471228599548,
    ]
    logits = _scores(device, 4, [0.0, 0.0])
    logits[:, 1] = -torch.tensor(gaps, device=device)
    slots = torch.arange(1, 5, device=device)
    positions = torch.full_like(slots, 27)

    def draw(x):
        return backend._draw(
            x,
            slots,
            positions,
            draft=draft,
            draft_probs=None,
            draft_ids=None,
            verify=None,
        )

    base, probs, _ = draw(logits)
    logits[:2] += 12.0
    shifted, other, _ = draw(logits)
    assert torch.equal(other, probs)
    assert torch.equal(shifted, base)
    assert (probs[:, 1] > 0).tolist() == [False, True, False, True]

    # A captured draw must read the new bounds after request slot reuse.
    mod = torch.get_device_module(device)
    stream = mod.Stream()
    stream.wait_stream(mod.current_stream())
    with mod.stream(stream):
        draw(logits)
    mod.current_stream().wait_stream(stream)
    graph = mod.CUDAGraph() if device == "cuda" else mod.NPUGraph()
    with mod.graph(graph, stream=stream):
        captured_ids, captured_probs, _ = draw(logits)

    backend.prepare_step(
        [5, 6, 7, 8],
        [1, 2, 3, 4],
        [
            SamplingParams(seed=17),
            SamplingParams(seed=17, min_p=1),
            SamplingParams(seed=17, min_p=0.5, temperature=2),
            SamplingParams(seed=17, min_p=0.5, temperature=0.5),
        ],
    )
    ids, updated, _ = draw(logits)
    assert (updated[:, 1] > 0).tolist() == [True, False, True, False]
    graph.replay()
    mod.synchronize()
    assert torch.equal(captured_ids, ids)
    assert torch.equal(captured_probs, updated)


@pytest.mark.parametrize("draft", [False, True])
def test_min_p_preserves_near_one_top_p_tie_group(device, draft):
    # The integer sum of 160000 uniform weights is below the Top-P budget.
    # A synthetic K boundary would instead apply a quota inside this group.
    backend = _backend(device, "null", 1, logprobs=False)
    backend.prepare_step(
        [1, 2],
        [1, 2],
        [SamplingParams(seed=91, top_p=0.999969482421875, min_p=p) for p in (0.0, 0.5)],
    )
    logits = torch.full((2, _VOCAB), -torch.inf, device=device)
    logits[:, :160000] = 0
    ids, probs, _ = backend._draw(
        logits,
        torch.tensor([1, 2], device=device),
        torch.tensor([83, 83], device=device),
        draft=draft,
        draft_probs=None,
        draft_ids=None,
        verify=None,
    )
    assert (probs > 0).sum(-1).tolist() == [160000, 160000]
    assert torch.equal(probs[0], probs[1])
    assert ids[0] == ids[1]


def test_large_finite_temperature_in_mixed_batch(device):
    backend = _backend(device, "null", 1, logprobs=False)
    params = [
        SamplingParams(seed=1, temperature=1e40, min_p=0.5),
        SamplingParams(seed=2, temperature=1, min_p=0.5),
    ]
    backend.prepare_step([1, 2], [1, 2], params)
    logits = _scores(device, 2, [0.0, -1.0])
    _, probs, _ = backend._draw(
        logits,
        torch.tensor([1, 2], device=device),
        torch.tensor([17, 17], device=device),
        draft=False,
        draft_probs=None,
        draft_ids=None,
        verify=None,
    )
    assert probs[0, :2].tolist() == [0.5, 0.5]
    # A raw singleton can overshoot one by one ULP before publication.
    assert 1 <= probs[1, 0] <= 1 + 2**-23
    assert probs[1, 1] == 0


def test_singleton_roundoff_preserves_valid_proposal(device):
    backend = _backend(device, "prefill", 1, logprobs=False)
    backend.prepare_step([5], [1], [SamplingParams(temperature=0)])
    # The original CUDA log-domain calculation produces 1.0000001192 here.
    x = _scores(
        device, 1, [0.0, -3.0625, -0.1875, -0.4375, -1.875, -3.75, -0.625, -2.9375]
    )
    ids, probs, _ = backend._draw(
        x,
        torch.tensor([1], device=device),
        torch.tensor([7], device=device),
        draft=True,
        draft_probs=None,
        draft_ids=None,
        verify=None,
    )
    assert ids.item() == 0 and probs[0, 0].item() == 1.0
    assert probs.count_nonzero().item() == 1


@pytest.mark.parametrize("width", [1, 8])
def test_bias_removes_the_only_grammar_token(device, width):
    backend = _backend(device, "null", width, logprobs=True)
    # Removing EOS from row one empties it. On row two a finite bias
    # changes the winner but must not change its original model score.
    params = [
        SamplingParams(seed=1, logit_bias={"2": -torch.inf}),
        SamplingParams(temperature=0, logit_bias={"2": 12.0}),
    ]
    backend.prepare_step([11, 12], [1, 2], params, width)
    info = _info(device, [1, 2], [5, 13])
    logits = _scores(device, 2 * width, [1.0, 3.0, -0.25])
    expected = logits.float().log_softmax(-1)[width:, 2]
    info.vocab_mask = torch.zeros_like(logits, dtype=torch.bool)
    info.vocab_mask[:width].fill_(True)
    info.vocab_mask[:width, 2] = False

    def apply_mask(*, logits, vocab_mask):
        logits.masked_fill_(vocab_mask, -torch.inf)

    info.apply_vocab_mask = apply_mask
    output = LogitsProcessorOutput(logits)
    if width == 1:
        ids, lengths = backend.sample(output, info)
    else:
        info.draft_probs = _state(device, width).draft_probs
        info.draft_probs[1:3, :-1].zero_()
        info.draft_probs[1:3, :-1, 2] = 1.0
        window = torch.full((2, width), 2, dtype=torch.int32, device=device)
        ids, lengths = backend.verify(output, info, window, tree=None)
    assert ids.view(2, width)[:, 0].tolist() == [2, 2]
    assert lengths.tolist() == [1, width]
    assert torch.isneginf(output.next_token_logprobs[:width]).all()
    assert torch.equal(output.next_token_logprobs[width:], expected)
    if width == 1:
        assert torch.isneginf(output.next_token_logits[0]).all()
        assert torch.equal(
            output.next_token_logits[1].view(torch.int32), logits[1].view(torch.int32)
        )


def test_mask_and_draft_prefix_penalties(device):
    backend = _backend(device, "null", 8, logprobs=False)
    backend.prepare_step(
        [11], [1], [SamplingParams(temperature=0, presence_penalty=1.0)], 8
    )
    info = _info(device, [1], [5])
    info.vocab_mask = torch.zeros((8, _VOCAB), device=device, dtype=torch.bool)
    info.vocab_mask[:, 0] = True

    def apply_mask(*, logits, vocab_mask):
        logits.masked_fill_(vocab_mask, -torch.inf)

    info.apply_vocab_mask = apply_mask
    info.draft_probs = _state(device, 8).draft_probs
    info.draft_probs[1, :7].zero_()
    info.draft_probs[1, :7, 1] = 1.0
    window = torch.ones((1, 8), device=device, dtype=torch.int32)
    logits = _scores(device, 8, [8.0, 2.0, 1.5])
    result, lengths = backend.verify(
        LogitsProcessorOutput(logits), info, window, tree=None
    )
    assert lengths.item() == 2
    assert result[:2].tolist() == [1, 2]
    assert backend._counts[1, :3].tolist() == [0, 1, 1]


def test_dspark_budget_rounds_each_confidence_product_in_fp32(device):
    from tokenspeed_kernel.ops.attention.dsv41 import verify_layout

    # The same three factors in reverse order differ by one FP32 ULP at
    # step three. A wider running product creates a tie and awards the last
    # query to request zero, unlike the sequential device calculation.
    scores = torch.tensor([[2.0, 1.0, -2.0], [-2.0, 1.0, 2.0]], device=device)
    rows = torch.empty(7, dtype=torch.int64, device=device)
    indptr = torch.empty(3, dtype=torch.int64, device=device)
    counts = torch.empty(2, dtype=torch.int64, device=device)
    valid = torch.empty((), dtype=torch.bool, device=device)
    verify_layout(
        scores,
        query_capacity=7,
        rows_out=rows,
        indptr_out=indptr,
        counts_out=counts,
        valid_out=valid,
        latest_scores=None,
        request_slots=None,
        active_count=None,
    )
    assert valid.item()
    assert counts.tolist() == [3, 4]
    assert indptr.tolist() == [0, 3, 7]
    assert rows.tolist() == [0, 1, 2, 4, 5, 6, 7]


@pytest.mark.parametrize("width", [1, 6])
def test_packed_verify_matches_individual_chains_on_replay(device, width):
    """CSR changes query lengths only. A shortened last row draws a bonus."""
    slots, positions = [3, 1, 4, 2], [21, 8, 71, 16]
    params = [
        SamplingParams(
            seed=137 + i,
            top_k=3,
            temperature=0.75,
            frequency_penalty=0.5,
            logit_bias={"1": 0.25},
            min_p=0.001,
        )
        for i in range(4)
    ]
    backend = _backend(device, "decode", width, logprobs=True)
    info = _info(device, slots, positions)
    table = _state(device, width).draft_probs
    table.zero_()
    table[:, :, 0] = 1.0
    info.draft_probs = table
    window = torch.zeros((4, width), dtype=torch.int32, device=device)
    window[:, 0] = 2
    capacity = 4 if width == 1 else 12
    logits = _scores(device, capacity, [0.0, 0.1, -0.25, -0.5])
    logits[::2, 0] = 12.0
    # Padding may carry arbitrary physical rows, including a missing law.
    indptr = torch.zeros(5, dtype=torch.int64, device=device)

    def run():
        output = LogitsProcessorOutput(logits)
        tokens, lengths = backend.verify(
            output, info, window, tree=None, query_start_loc=indptr
        )
        return tokens, lengths, output.next_token_logprobs

    backend.prepare_step(list(range(4)), slots, params, width)
    mod = torch.get_device_module(device)
    stream = mod.Stream()
    stream.wait_stream(mod.current_stream())
    with mod.stream(stream):
        run()
    mod.current_stream().wait_stream(stream)
    graph = mod.CUDAGraph() if device == "cuda" else mod.NPUGraph()
    with mod.graph(graph, stream=stream):
        tokens, lengths, scores = run()
    counts = (
        ([1, 0, 1, 1], [0, 1, 1, 0]) if width == 1 else ([1, 0, 6, 3], [4, 2, 0, 5])
    )
    for step, sizes in enumerate(counts, 1):
        backend.prepare_step(list(range(4 * step, 4 * step + 4)), slots, params, width)
        indptr[1:].copy_(torch.tensor(sizes, device=device).cumsum(0))
        graph.replay()
        start = 0
        for i, size in enumerate(sizes):
            slot = slots[i]
            if not size:
                assert lengths[i].item() == 0
                assert backend._counts[slot].sum().item() == 0
                assert backend._pending_remote_anchor[slot].item() == 1
                continue
            ref = _backend(device, "decode", size, logprobs=True)
            ref.prepare_step([1], [slot], [params[i]], size)
            one = _info(device, [slot], [positions[i]])
            one.draft_probs = table[:, :size].contiguous()
            out = LogitsProcessorOutput(logits[start : start + size])
            want, length = ref.verify(out, one, window[i : i + 1, :size], tree=None)
            n = length.item()
            assert lengths[i].item() == n
            assert torch.equal(tokens.view(4, width)[i, :n], want[:n])
            assert torch.equal(
                scores.view(4, width)[i, :n], out.next_token_logprobs[:n]
            )
            assert torch.equal(backend._counts[slot], ref._counts[slot])
            start += size


def test_provisional_chunk_and_restore_preserve_penalties(device):
    backend = _backend(device, "null", 1, logprobs=False)
    sp = SamplingParams(temperature=0, presence_penalty=1)
    info = _info(device, [1], [5], extend=[2])
    scores = _scores(device, 1, [1.0, 0.5])
    backend.set_prefill_chunks([5], [2], [9])
    backend.prepare_step([31], [1], [sp])
    assert backend.sample(LogitsProcessorOutput(scores), info)[0].item() == 0
    backend.set_prefill_chunks([7], [2], [9])
    backend.prepare_step([31], [1], [sp])
    info.valid_cache_lengths[1] = 7
    assert backend.sample(LogitsProcessorOutput(scores), info)[0].item() == 0
    image = torch.empty(backend.slot_state_bytes(), dtype=torch.uint8, pin_memory=True)
    mod = torch.get_device_module(device)
    backend.export_slot_state(1, image, mod.current_stream(), admission_id=31)
    mod.synchronize()
    backend.import_slot_state(3, image, mod.current_stream(), admission_id=31)
    backend.prepare_step([31], [3], [sp])
    assert (
        backend.sample(LogitsProcessorOutput(scores), _info(device, [3], [9]))[0].item()
        == 1
    )


@pytest.mark.parametrize("role", ["null", "decode"])
def test_all_request_slot_storage_is_accounted_for(device, role):
    backend = _backend(device, role, 8, logprobs=False)
    exported = {row.untyped_storage().data_ptr() for row in backend.slot_state_rows(0)}
    declared = set(backend.token_derived_slot_state) | set(backend.constant_slot_state)
    # Mirror the host slot-state check, independently of its export list.
    fields = vars(backend).copy()
    for name, value in vars(backend).items():
        if type(value).__module__.startswith(("tokenspeed.", "tokenspeed_kernel.")):
            try:
                component = vars(value)
            except TypeError:
                continue
            fields.update({f"{name}.{k}": v for k, v in component.items()})
    missing = [
        name
        for name, tensor in fields.items()
        if isinstance(tensor, torch.Tensor)
        and _POOL + 1 in tensor.shape
        and name not in declared
        and tensor.untyped_storage().data_ptr() not in exported
    ]
    assert not missing


@pytest.mark.parametrize("consumed", [False, True])
def test_decode_relocation_preserves_remote_anchor_and_sampling_state(device, consumed):
    backend = _backend(device, "decode", 1, logprobs=True)
    params = SamplingParams(
        temperature=0.8,
        top_k=3,
        top_p=0.92,
        min_p=0.95,
        seed=(1 << 64) - 1,
        frequency_penalty=0.5,
        presence_penalty=0.2,
        repetition_penalty=1.5,
        logit_bias={"1": 0.3},
    )

    def step(slot, position):
        info = _info(device, [slot], [position])
        output = LogitsProcessorOutput(_scores(device, 1, [1.0, 0.8, 0.6, 0.5]))
        tokens, _ = backend.verify(
            output,
            info,
            torch.zeros((1, 1), device=device, dtype=torch.int32),
            tree=None,
        )
        return tokens.clone(), output.next_token_logprobs.clone()

    backend.prepare_step([71], [1], [params])
    if consumed:
        step(1, 9)
        # Leave a different occupant with its remote anchor still pending.
        backend.prepare_step([72], [3], [SamplingParams(temperature=0)])
    rows = [row.clone() for row in backend.slot_state_rows(1)]
    image = torch.empty(backend.slot_state_bytes(), dtype=torch.uint8, pin_memory=True)
    mod = torch.get_device_module(device)
    backend.export_slot_state(1, image, mod.current_stream(), admission_id=71)
    mod.synchronize()
    backend.import_slot_state(3, image, mod.current_stream(), admission_id=71)
    backend.prepare_step([71], [3], [params])
    for actual, expected in zip(backend.slot_state_rows(3), rows, strict=True):
        assert torch.equal(actual, expected)
    # With the restored bound a logit gap of 0.125 exceeds -0.8 log(0.95).
    _, law, _ = backend._draw(
        _scores(device, 1, [0.0, -0.125]),
        torch.tensor([3], device=device),
        torch.tensor([10], device=device),
        draft=True,
        draft_probs=None,
        draft_ids=None,
        verify=None,
    )
    assert law[0, 1] == 0
    moved = step(3, 10)
    backend.prepare_step([71], [1], [params])
    original = step(1, 10)
    for a, b in zip(moved, original, strict=True):
        assert torch.equal(a, b)
    assert backend._counts[3].sum().item() == 2 + int(consumed)


def test_context_only_bootstrap_and_no_stale_history(device):
    backend = _backend(device, "decode", 8, logprobs=False)
    sp = SamplingParams(temperature=0, presence_penalty=1.0)
    info = _info(device, [1], [8])
    info.draft_probs = _state(device, 8).draft_probs
    candidates = torch.zeros((1, 8), device=device, dtype=torch.int32)
    logits = _scores(device, 8, [1.0, 0.5])
    backend.prepare_step([1], [1], [sp], 8)
    result, lengths = backend.verify(
        LogitsProcessorOutput(logits), info, candidates, tree=None
    )
    assert lengths.item() == 1 and result[0].item() == 1
    assert backend._counts[1, :2].tolist() == [1, 1]
    # Admission flips must reset both the previous history and the PD marker.
    backend.prepare_step([2], [1], [sp], 8)
    candidates[0, 0] = 1
    result, lengths = backend.verify(
        LogitsProcessorOutput(logits), info, candidates, tree=None
    )
    assert lengths.item() == 1 and result[0].item() == 0
    assert backend._counts[1, :2].tolist() == [1, 1]


def _state(device, width):
    states = RuntimeStates(_POOL, _VOCAB, _VOCAB, width, device)
    states.init_draft_probs(
        spec_num_tokens=width, reject_threshold=DRAFT_REJECT_THRESHOLD
    )
    return states


@pytest.mark.parametrize("vocab", [101, 128])
@pytest.mark.parametrize("block", [1, 5])
@torch.inference_mode()
def test_deepinfer_markov_laws_slots_padding_and_graph_replay(
    device, monkeypatch, vocab, block
):
    from tokenspeed_kernel.ops.sampling.packed_verify import DRAFT_POS_HASH_MUL

    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from tokenspeed.runtime.models.deepseek_v41_dspark import DeepseekV41DSparkModel
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        DSparkVanillaMarkov,
        sample_dspark_block_deepinfer,
    )
    from tokenspeed.runtime.sampling.backends.deepinfer import DeepInferSamplingBackend
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "sampling_backend", "deepinfer")
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    rows, pool_rows, rank = 5, 10, 32
    backend = DeepInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=rows,
            max_draft_tokens_per_req=block + 1,
            max_req_pool_size=pool_rows - 1,
            vocab_size=vocab,
            eos_token_id=0,
            device=device,
            enable_packed_verify=False,
        )
    )
    params = [
        SamplingParams(temperature=0, seed=11),
        SamplingParams(temperature=0.8, top_k=17, top_p=0.9, min_p=0.1, seed=23),
        SamplingParams(temperature=1.1, seed=37),
    ]
    for param in params:
        param.normalize(None)
    backend.prepare_step([1, 2, 3], [2, 5, 7], params, block + 1)
    slots = torch.tensor([2, 5, 7, 0, 0], device=device, dtype=torch.int64)
    write_slots = torch.tensor([1, 4, 6, 9, 9], device=device, dtype=torch.int64)
    embedding = VocabParallelEmbedding(vocab, rank, params_dtype=torch.bfloat16).to(
        device
    )
    projection = ParallelLMHead(vocab, rank, params_dtype=torch.bfloat16).to(device)
    embedding.weight.copy_(
        torch.randint(-3, 4, embedding.weight.shape, device=device) / 8
    )
    projection.weight.copy_(
        torch.randint(-3, 4, projection.weight.shape, device=device) / 8
    )
    markov = DSparkVanillaMarkov(embedding, projection)
    # This projection method needs no backbone or model weights beyond its
    # explicit inputs, and must retain FP32 even outside bitwise envelopes.
    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    hidden = torch.randn(rows, block, rank, device=device, dtype=torch.bfloat16)
    logits = model.local_base_logits(hidden, projection.weight)
    assert logits.dtype == torch.float32
    positions = torch.tensor([11, 77, 133, 0, 0], device=device, dtype=torch.int64)
    tokens = torch.full((rows + 2, block + 1), -313, device=device, dtype=torch.int32)
    tokens[1:-1, 0] = torch.arange(rows, device=device, dtype=torch.int32)
    laws = torch.full((pool_rows, block + 1, vocab), -2.0, device=device)

    def sample():
        return sample_dspark_block_deepinfer(
            logits,
            tokens[1:-1, 0],
            markov,
            slots,
            write_slots,
            positions,
            laws,
            backend,
            model.local_base_logits,
            tokens[1:-1, 1:],
        )

    sample()
    mod = torch.get_device_module(device)
    mod.synchronize()
    graph = mod.CUDAGraph() if device == "cuda" else mod.NPUGraph()
    with mod.graph(graph):
        captured = sample()
    try:
        for _ in range(3):
            logits.normal_()
            positions.add_(29)
            tokens[1:-1, 0].add_(7).remainder_(vocab)
            before_tokens = tokens.clone()
            laws.fill_(-2)
            expected_laws = laws.clone()
            previous = before_tokens[1:-1, 0]
            expected_tokens = before_tokens.clone()
            for step in range(block):
                bias = (
                    markov.embedding(previous.long()).float()
                    @ projection.weight[:vocab].float().T
                )
                ids, probs = backend.sample_draft(
                    logits[:, step, :vocab] + bias,
                    slots,
                    positions + 1 + (step + 1) * DRAFT_POS_HASH_MUL,
                )
                expected_tokens[1:-1, step + 1].copy_(ids)
                expected_laws[write_slots[:3], step] = probs[:3]
                previous = ids
            graph.replay()
            torch.testing.assert_close(tokens, expected_tokens, atol=0, rtol=0)
            torch.testing.assert_close(laws, expected_laws, atol=0, rtol=0)
            assert captured.data_ptr() == tokens[1:-1, 1:].data_ptr()
    finally:
        graph.reset()


def test_added_token_keeps_its_id_when_markov_table_is_shorter(device):
    backend = _backend(device, "null", 8, logprobs=False)
    backend.prepare_step([1], [1], [SamplingParams(temperature=0)], 8)
    states = _state(device, 8)
    buffers = InputBuffers(4, 32, _POOL, device=device)
    buffers.req_pool_indices_buf[0] = 1
    buffers.state_write_req_pool_indices_buf[0] = 1
    sampler = backend.create_draft_sampler(
        runtime_states=states, input_buffers=buffers, spec_num_tokens=8, vocab_map=None
    )
    sampler.prepare_round(
        torch.ones(1, device=device, dtype=torch.int32), num_extends=0
    )
    table = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    latent = torch.empty_like(table[:1])
    scores = _scores(device, 1, [0.0, 1.0, 2.0])
    ids = sampler.propose(scores, step=0, next_embedding=(table, latent))
    assert torch.equal(latent, table[-1:])
    assert ids.item() == states.draft_sample_ids[1, 0].item() == 2
    assert states.draft_probs[1, 0, 2].item() == 1.0


def test_hot_vocabulary_records_global_ids_and_returns_draft_columns(device):
    backend = _backend(device, "null", 8, logprobs=False)
    backend.prepare_step([11, 12], [1, 2], [SamplingParams(temperature=0)] * 2, 8)
    states = _state(device, 8)
    buffers = InputBuffers(4, 32, _POOL, device=device)
    slots = torch.tensor([1, 2], device=device)
    buffers.req_pool_indices_buf[:2].copy_(slots)
    buffers.state_write_req_pool_indices_buf[:2].copy_(slots)
    sampler = backend.create_draft_sampler(
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=8,
        vocab_map=torch.tensor([17, 3, 1000], device=device),
    )
    sampler.prepare_round(
        torch.ones(2, device=device, dtype=torch.int32), num_extends=0
    )
    ids = sampler.propose(
        torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device), step=0
    )
    assert ids.tolist() == [1, 2]
    assert states.draft_sample_ids[slots, 0].tolist() == [3, 1000]
    assert states.draft_probs[slots, 0].argmax(-1).tolist() == [3, 1000]


def test_dflash_prefill_handoff_reject_and_bonus(device):
    width = 8
    prefill = _backend(device, "prefill", 1, logprobs=False)
    decode = _backend(device, "decode", width, logprobs=True)
    params = [SamplingParams(seed=7701, top_p=0.95), SamplingParams(temperature=0)]
    prefill.prepare_step([11, 12], [1, 2], params)
    anchors, lengths = prefill.sample(
        LogitsProcessorOutput(_scores(device, 2, [0.0, 1.0])),
        _info(device, [1, 2], [17, 3], extend=[2, 11]),
    )
    states = _state(device, width)
    buffers = InputBuffers(4, 32, _POOL, device=device)
    buffers.req_pool_indices_buf[:2] = torch.tensor([1, 2], device=device)
    buffers.state_write_req_pool_indices_buf[:2].copy_(buffers.req_pool_indices_buf[:2])
    buffers.seq_lens_buf[:2] = torch.tensor([19, 14], device=device)
    sampler = prefill.create_draft_sampler(
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=width,
        vocab_map=None,
    )
    sampler.prepare_round(lengths, num_extends=2)
    window = torch.empty((2, width), device=device, dtype=torch.int32)
    window[:, 0].copy_(anchors)
    block = _scores(device, 14, [0.0, 1.0, 2.0, 1.0]).view(7, 2, -1)
    sampler.propose(block, step=0, out=window[:, 1:])
    sequential = torch.stack(
        [sampler.propose(row, step=i) for i, row in enumerate(block)], 1
    )
    assert torch.equal(window[:, 1:], sequential)
    slots = buffers.req_pool_indices_buf[:2].long()
    states.publish_draft_window(slots, window, proposed=True)
    assert not states.invalid_draft_rows(slots, window[:, 1:]).any()
    sent = states.bootstrap_draft_probs(slots)
    expected = torch.tensor([0.0, 1.0, 2.0, 1.0], device=device).softmax(-1)
    torch.testing.assert_close(
        sent[0, :, :4], expected.expand(7, 4), rtol=3e-6, atol=1e-7
    )
    assert torch.equal(sent[1, :, 2], torch.ones(7, device=device))
    # Only the first four tokens have mass, in this same prefix order.
    proposed, _ = _expected(
        sent[0, :, :4].cpu(),
        [7701 + 1000000007] * 7,
        [19 + step * 10000019 for step in range(1, 8)],
    )
    assert window[0, 1:].tolist() == proposed
    target = _state(device, width)
    decode.create_draft_sampler(
        runtime_states=target,
        input_buffers=buffers,
        spec_num_tokens=width,
        vocab_map=None,
    )
    for row, slot in enumerate([4, 3]):
        target.write_remote_spec_candidate_ids(
            slot, window[row].tolist(), sent[row].cpu().numpy().tobytes()
        )
    decode.prepare_step([11, 12], [4, 3], params, width)
    info = _info(device, [4, 3], [19, 14])
    info.draft_probs = target.draft_probs
    logits = _scores(device, 2 * width, [0.0, 1.0, 2.0, 1.0])
    logits[width + 2].fill_(-torch.inf)
    logits[width + 2, 11] = 0
    output = LogitsProcessorOutput(logits)
    result, accepted = decode.verify(
        output, info, target.future_input_map[info.req_pool_indices], tree=None
    )
    assert accepted.tolist() == [8, 3]
    assert torch.equal(result[:7], window[0, 1:])
    assert result[8:11].tolist() == [2, 2, 11]
    assert decode._counts[4].sum().item() == 9
    assert decode._counts[3].sum().item() == 4
    assert torch.allclose(
        output.next_token_logprobs,
        logits.log_softmax(-1).gather(1, result.long()[:, None]).flatten(),
        rtol=0,
        atol=0,
    )
    # Only the remote anchor on the first call is new to the history.
    decode.verify(output, info, window, tree=None)
    assert decode._counts[3].sum().item() == 7

    # A bad proposal is quarantined by the normal host invalid-row check.
    for value in (torch.nan, torch.inf, -torch.inf):
        if value == -torch.inf:
            block[0, 1].fill_(value)
        else:
            block[0, 1, 0] = value
        sampler.propose(block, step=0, out=window[:, 1:])
        states.publish_draft_window(slots, window, proposed=True)
        assert states.invalid_draft_rows(slots, window[:, 1:]).tolist() == [False, True]
        rows = states.bootstrap_draft_probs(slots)
        selected = rows[:, 0].gather(1, window[:, 1:2].long())
        assert (selected > 0).flatten().tolist() == [True, False]


@pytest.mark.parametrize(
    "bad_row",
    [
        [0.5] * 4,  # Quantized row mass would wrap a uint32 CDF to zero.
        [0.75, 0.75],  # Too large for signed products, even without a wrap.
        [2**-32, 1.0],
        [0.5, -0.25, 0.75],
        [0.5, torch.nan],
        [0.5, torch.inf],
    ],
)
def test_remote_dflash_rejects_corrupt_row_before_verify(device, bad_row):
    from tokenspeed.runtime.execution.drafter.dummy import DummyDrafter
    from tokenspeed.runtime.execution.model_executor import (
        ModelExecutor,
        ModelExecutorConfig,
    )
    from tokenspeed.runtime.execution.nan_guard import NanGuard

    backend = _backend(device, "decode", 8, logprobs=True)
    backend.prepare_step([1, 2], [1, 2], [SamplingParams(seed=7)] * 2, 8)
    states = RuntimeStates(_POOL, _VOCAB, _VOCAB, 8, device)
    buffers = InputBuffers(4, 32, _POOL, device=device)
    # Even a drafter with no local proposal sampler must validate a landing.
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.runtime_states = states
    executor.sampling_backend = backend
    executor.drafter = DummyDrafter.__new__(DummyDrafter)
    executor._samples_from_vocab_shard = False
    config = ModelExecutorConfig.__new__(ModelExecutorConfig)
    config.prefill_only = False
    config.spec_topk = 1
    config.eagle_harness = None
    executor._init_draft_probs(config, 8)
    slots = torch.tensor([1, 2], device=device)
    states.valid_cache_lengths.fill_(8)
    q = torch.zeros(7, _VOCAB, dtype=torch.float32, device="cpu")
    q[:, 0] = 1
    q[2, :2] = torch.tensor([2**-31, 1.0])
    states.write_remote_spec_candidate_ids(2, [0] * 8, q.numpy().tobytes())
    assert torch.equal(states.draft_probs[2, :-1].cpu(), q)
    q[2, : len(bad_row)] = torch.tensor(bad_row)
    states.write_remote_spec_candidate_ids(1, [0] * 8, q.numpy().tobytes())
    invalid, _ = buffers._prepare_decode_handoff(
        states, slots, [0, 0], num_extends=0, clear_dirty=False, isolation=None
    )
    assert invalid.tolist() == [True, False]
    guard = NanGuard.create(False, 4, device)
    guard.reset(2)
    buffers.isolate_invalid_drafts(invalid, 0)
    flags = guard.flags_with_invalid_drafts(invalid, 0)
    torch.get_device_module(device).synchronize()
    assert flags.tolist() == [2, 0]
    info = _info(device, [1, 2], [8, 8])
    info.req_pool_indices = buffers.verify_slots(slots)
    assert info.req_pool_indices.tolist() == [0, 2]
    info.draft_probs = states.draft_probs
    output = LogitsProcessorOutput(_scores(device, 16, [0.0]))
    tokens, lengths = backend.verify(
        output, info, states.future_input_map[slots], tree=None
    )
    assert lengths.tolist() == [1, 8]
    assert tokens[8:].tolist() == [0] * 8
    assert output.next_token_logprobs[8:].tolist() == [0.0] * 8


@pytest.mark.parametrize("nan_detection", [False, True])
def test_local_dflash_rejects_published_empty_law(device, nan_detection):
    from tokenspeed.runtime.execution.nan_guard import NanGuard

    class LocalDecode:
        # The native scheduler supplies this two-row batch descriptor.
        request_ids = ["invalid", "healthy"]
        request_pool_indices = [1, 2]
        execution_slots = [1, 2]
        execution_slot_fresh = [False, False]
        input_lengths = [8, 8]
        prefill_lengths = [8, 8]
        extend_prefix_lens = []
        decode_input_ids = [-1, -1]

        def num_extends(self):
            return 0

    op = LocalDecode()
    backend = _backend(device, "null", 8, logprobs=False)
    params = [SamplingParams(seed=7), SamplingParams(seed=31)]
    backend.prepare_step([1, 2], [1, 2], params, 8)
    states = _state(device, 8)
    buffers = InputBuffers(4, 32, _POOL, device=device)
    sampler = backend.create_draft_sampler(
        runtime_states=states, input_buffers=buffers, spec_num_tokens=8, vocab_map=None
    )
    assert not states.context_only_prefill
    states.validate_local_drafts = backend.validates_local_drafts
    guard = NanGuard.create(nan_detection, 4, device)
    slots = torch.tensor([1, 2], device=device)
    states.valid_cache_lengths.fill_(8)
    window = torch.zeros(2, 8, device=device, dtype=torch.int32)
    scores = _scores(device, 14, [1.0]).view(7, 2, -1)
    lengths = torch.ones(2, device=device, dtype=torch.int32)
    # Without context_only_prefill, an unwritten first window is caught invalid.
    states.future_input_map.zero_()
    overrides = buffers.fill_input_buffers(op, states, 16)
    fresh = buffers.load_round_inputs(op, states, 16, overrides, ngram_inputs=None)
    assert fresh.tolist() == [True, True]
    assert not buffers.force_single_token_verify_buf[:2].any()
    for bad in (False, True):
        # No remote override. Exercise a local publication and the following
        # decode prologue, including the executor's per-request error path.
        overrides = buffers.fill_input_buffers(op, states, 16)
        assert overrides is None
        if bad:
            scores[2, 0].fill_(-torch.inf)
        sampler.prepare_round(lengths, num_extends=0)
        sampler.propose(scores, step=0, out=window[:, 1:])
        states.publish_draft_window(slots, window, proposed=True)
        invalid = buffers.load_round_inputs(
            op, states, 16, overrides, ngram_inputs=None
        )
        guard.reset(2)
        assert invalid is not None and invalid.tolist() == [bad, False]
        buffers.isolate_invalid_drafts(invalid, 0)
        flags = guard.flags_with_invalid_drafts(invalid, 0)
        torch.get_device_module(device).synchronize()
        assert flags.tolist() == [2 if bad else 0, 0]
        checked = buffers.verify_slots(slots)
        assert checked.tolist() == [0 if bad else 1, 2]
        info = _info(device, [1, 2], [8, 8])
        info.req_pool_indices = checked
        info.draft_probs = states.draft_probs
        _, lengths = backend.verify(
            LogitsProcessorOutput(_scores(device, 16, [1.0])),
            info,
            buffers.input_ids_buf[:16].view(2, 8),
            tree=None,
        )
        assert lengths.tolist() == [1 if bad else 8, 8]


def test_graph_replay_refreshes_draft_and_target(device):
    width = 8
    backend = _backend(device, "null", width, logprobs=False)
    params = [SamplingParams(seed=43), SamplingParams(temperature=0)]
    backend.prepare_step([1, 2], [1, 2], params, width)
    states = _state(device, width)
    buffers = InputBuffers(4, 32, _POOL, device=device)
    info = _info(device, [1, 2, 0], [8, 16, 0])
    info.draft_probs = states.draft_probs
    buffers.req_pool_indices_buf[:3].copy_(info.req_pool_indices)
    buffers.state_write_req_pool_indices_buf[:3].copy_(
        torch.tensor([1, 2, _POOL], device=device)
    )
    sampler = backend.create_draft_sampler(
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=width,
        vocab_map=None,
    )
    window = torch.zeros(3, width, device=device, dtype=torch.int32)
    logits = _scores(device, 3 * width, [1.0, 1.0, 1.0, 0.0])
    draft = _scores(device, 21, [1.0, 1.0, 1.0, 0.0]).view(7, 3, -1)
    lengths = torch.ones(3, device=device, dtype=torch.int32)

    def run():
        sampler.prepare_round(lengths, num_extends=0)
        sampler.propose(draft, step=0, out=window[:, 1:])
        return backend.verify(LogitsProcessorOutput(logits), info, window, tree=None)

    mod = torch.get_device_module(device)
    stream = mod.Stream()
    stream.wait_stream(mod.current_stream())
    with mod.stream(stream):
        run()
    mod.current_stream().wait_stream(stream)
    graph = mod.CUDAGraph() if device == "cuda" else mod.NPUGraph()
    with mod.graph(graph, stream=stream):
        result, accepted = run()
    # Keep both distributions non-degenerate. A shared RNG mistake in the
    # blocked and sequential proposals would survive a comparison of the two.
    logits[:width, :4].zero_()
    draft[:, 0, :4].zero_()
    law = torch.full((8, 4), 0.25)
    states.valid_cache_lengths[1] = 8
    for consumed in (1, 3, 8):
        lengths[0] = consumed
        cursor = 8 + consumed
        info.valid_cache_lengths[1] = cursor
        graph.replay()
        mod.synchronize()
        proposals, _ = _expected(
            law[:7],
            [43 + 1000000007] * 7,
            [cursor + step * 10000019 for step in range(1, 8)],
        )
        bonus, _ = _expected(law[:1], [43], [cursor + width])
        assert window[0, 1:].tolist() == proposals
        assert result[:width].tolist() == proposals + bonus
        assert accepted[0].item() == width
    for winner in (2, 3):
        logits.fill_(0)
        draft.fill_(0)
        logits[:, winner] = 50
        draft[:, :, winner] = 50
        info.valid_cache_lengths.add_(1)
        states.valid_cache_lengths.add_(1)
        graph.replay()
        mod.synchronize()
        assert result.view(3, width)[1].tolist() == [winner] * width
        assert window[1, 1:].tolist() == [winner] * 7
        assert accepted.tolist() == [width, width, 1]
        assert (states.draft_sample_ids[-1] == -1).all()
        assert (states.draft_probs[-1, :-1] == states.draft_probs_sentinel).all()


def test_cuda_graph_penalties_bias_nan_and_dspark_5_1_6(device):
    """Capture and replay one DSpark 5/1/6 graph across no-op, penalties, bias, NaN/+inf, and invalid drafts."""
    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from tokenspeed.runtime.models.deepseek_v41_dspark import DeepseekV41DSparkModel
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        DSparkVanillaMarkov,
        sample_dspark_block_deepinfer,
    )

    if device != "cuda":
        pytest.skip("CUDA graph replay parity test requires CUDA")

    bs, steps, width, rank = 4, 5, 6, 32
    backend = _backend(device, "null", width, logprobs=False)
    states = _state(device, width)
    embedding = VocabParallelEmbedding(_VOCAB, rank, params_dtype=torch.bfloat16).to(
        device
    )
    projection = ParallelLMHead(_VOCAB, rank, params_dtype=torch.bfloat16).to(device)
    torch.manual_seed(2026)
    embedding.weight.normal_(0, 0.05)
    projection.weight.normal_(0, 0.05)
    markov = DSparkVanillaMarkov(embedding, projection)
    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)

    slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
    write_slots = torch.tensor([1, 2, 3, _POOL], dtype=torch.int64, device=device)
    start_pos = torch.tensor([12, 24, 36, 48], dtype=torch.int64, device=device)
    info = _info(device, [1, 2, 3, 4], [12, 24, 36, 48])
    info.draft_probs = states.draft_probs

    base_logits = torch.randn((bs, steps, _VOCAB), dtype=torch.float32, device=device)
    target_logits = torch.randn(
        (bs * width, _VOCAB), dtype=torch.bfloat16, device=device
    )
    candidates = torch.zeros((bs, width), dtype=torch.int32, device=device)
    draft_out = torch.empty((bs, steps), dtype=torch.int32, device=device)

    def run_round():
        sample_dspark_block_deepinfer(
            base_logits,
            candidates[:, 0],
            markov,
            slots,
            write_slots,
            start_pos,
            states.draft_probs,
            backend,
            model.local_base_logits,
            draft_out,
        )
        candidates[:, 1:].copy_(draft_out)
        return backend.verify(
            LogitsProcessorOutput(target_logits), info, candidates, tree=None
        )

    # Capture with default no-op penalties.
    params_noop = [
        SamplingParams(temperature=1.0, top_k=32, top_p=0.95, seed=10 + i)
        for i in range(bs)
    ]
    backend.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], params_noop, width)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run_round()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        cap_tokens, cap_lengths = run_round()

    try:
        # Scenario 1: no-op penalties, healthy logits + sink slot 4 untouched
        # Scenario 2: active rep/freq/pres penalties + logit_bias + NaN/+inf/-inf logits + invalid draft row
        scenarios = [
            (
                [11, 12, 13, 14],
                params_noop,
                False,
            ),
            (
                [21, 22, 23, 24],
                [
                    SamplingParams(temperature=0.0, repetition_penalty=1.5, seed=1),
                    SamplingParams(
                        temperature=0.0,
                        frequency_penalty=0.5,
                        presence_penalty=0.25,
                        seed=2,
                    ),
                    SamplingParams(temperature=0.0, logit_bias={"5": 40.0}, seed=3),
                    SamplingParams(temperature=1.0, top_k=32, top_p=0.95, seed=4),
                ],
                True,
            ),
        ]
        for adm_ids, params, inject_faults in scenarios:
            torch.manual_seed(adm_ids[0])
            base_logits.normal_()
            base_logits[:, :, 7] += 10.0
            target_logits.normal_()
            target_logits[:, 7] += 10.0
            if inject_faults:
                base_logits[0, 1, 0] = float("nan")
                base_logits[1, 2, 3] = float("inf")
                base_logits[2, 0].fill_(-float("inf"))
                target_logits[0, 0] = float("nan")
                target_logits[width, 1] = float("inf")
            candidates[:, 0] = torch.tensor(
                [7, 7, 7, 7], dtype=torch.int32, device=device
            )

            # Eager reference run on fresh admission
            states.draft_probs.fill_(DRAFT_REJECT_THRESHOLD + 1.0)
            backend.prepare_step(adm_ids, [1, 2, 3, 4], params, width)
            if inject_faults:
                backend._counts[1, 7] = 3
                backend._counts[2, 7] = 4
            ref_tok, ref_len = (t.clone() for t in run_round())
            ref_draft = draft_out.clone()
            ref_counts = backend._counts.clone()
            ref_table = states.draft_probs.clone()

            # Replay captured graph on identical starting state
            states.draft_probs.fill_(DRAFT_REJECT_THRESHOLD + 1.0)
            backend.prepare_step(
                [x + 100 for x in adm_ids], [1, 2, 3, 4], params, width
            )
            if inject_faults:
                backend._counts[1, 7] = 3
                backend._counts[2, 7] = 4
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(draft_out, ref_draft)
            assert torch.equal(cap_tokens, ref_tok)
            assert torch.equal(cap_lengths, ref_len)
            assert torch.equal(backend._counts, ref_counts)
            assert torch.equal(states.draft_probs, ref_table)
            # Sink slot must remain untouched at the sentinel value.
            assert (states.draft_probs[_POOL] == DRAFT_REJECT_THRESHOLD + 1.0).all()
            if inject_faults:
                # Request 2 had logit_bias={"5": 40.0} at T=0 -> must pick token 5!
                assert cap_tokens.view(bs, width)[2, 0].item() == 5
                # Invalid draft rows had zeroed probability rows in states.draft_probs
                assert (states.draft_probs[1, 1] == 0.0).all()
                assert (states.draft_probs[2, 2] == 0.0).all()
                assert (states.draft_probs[3, 0] == 0.0).all()
    finally:
        graph.reset()


def test_cuda_release_and_resume(device):
    """A fresh process owns every ordinary allocator segment in this check."""
    if device != "cuda" or torch.version.cuda is None:
        pytest.skip("Torch CUDA allocator contract")
    import subprocess
    import sys

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    with TorchMemorySaverAdapter.create(True, device="cuda").configure_subprocess():
        subprocess.run(
            [sys.executable, "-m", "test.runtime.sampling.test_deepinfer"],
            check=True,
            timeout=150,
        )


def _release_resume():
    import gc

    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        sample_dspark_block_deepinfer,
    )
    from tokenspeed.runtime.plugins import ensure_loaded
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    class _StaticEmbedding:
        def __init__(self, weight: torch.Tensor) -> None:
            self.weight = weight

        def __call__(self, indices: torch.Tensor) -> torch.Tensor:
            return self.weight[indices]

    class _StaticProjection:
        def __init__(self, weight: torch.Tensor) -> None:
            self.weight = weight

    class _StaticMarkov:
        def __init__(self, embed_w: torch.Tensor, proj_w: torch.Tensor) -> None:
            self.embedding = _StaticEmbedding(embed_w)
            self.projection = _StaticProjection(proj_w)

    ensure_loaded()
    saver = TorchMemorySaverAdapter.create(True, device="cuda")
    with saver.named_region("runtime_states"):
        backend = _backend("cuda", "null", 8, logprobs=False)
        assert backend.plan.spec.solution == "cute_dsl"
        states = _state("cuda", 8)
        buffers = InputBuffers(4, 32, _POOL, device="cuda")
        buffers.req_pool_indices_buf[0] = 1
        buffers.state_write_req_pool_indices_buf[0] = 1
        sampler = backend.create_draft_sampler(
            runtime_states=states,
            input_buffers=buffers,
            spec_num_tokens=8,
            vocab_map=None,
        )
        logits = _scores("cuda", 8, [1.0, 2.0, 3.0])
        info = _info("cuda", [1], [19])
        info.draft_probs = states.draft_probs
        window = torch.zeros((1, 8), device="cuda", dtype=torch.int32)
        lengths = torch.ones(1, device="cuda", dtype=torch.int32)
        indptr = torch.tensor([0, 5], device="cuda", dtype=torch.int64)
        markov = _StaticMarkov(
            torch.zeros((_VOCAB, 16), device="cuda", dtype=torch.bfloat16),
            torch.zeros((_VOCAB, 16), device="cuda", dtype=torch.bfloat16),
        )
        dspark_bias = torch.zeros((1, _VOCAB), device="cuda", dtype=torch.float32)
        dspark_logits = _scores("cuda", 5, [1.0, 2.0, 3.0]).view(1, 5, _VOCAB)
        dspark_slots = torch.tensor([1], device="cuda", dtype=torch.int64)
        dspark_pos = torch.tensor([19], device="cuda", dtype=torch.int64)
        dspark_out = torch.empty((1, 5), device="cuda", dtype=torch.int32)
    backend.prepare_step([19], [1], [SamplingParams(seed=815)], 8)
    backend.warmup_prefill_sampling(logits[:1])

    def run():
        sample_dspark_block_deepinfer(
            dspark_logits,
            window[:, 0],
            markov,
            dspark_slots,
            dspark_slots,
            dspark_pos,
            states.draft_probs,
            backend,
            lambda _hidden, _weight: dspark_bias,
            dspark_out,
        )
        sampler.prepare_round(lengths, num_extends=0)
        sampler.propose(logits[:7].view(7, 1, -1), step=0, out=window[:, 1:])
        native = backend.verify(LogitsProcessorOutput(logits), info, window, tree=None)
        tokens, counts = (x.clone() for x in native)
        packed = backend.verify(
            LogitsProcessorOutput(logits[:5]),
            info,
            window,
            tree=None,
            query_start_loc=indptr,
        )
        return tokens, counts, *packed, dspark_out.clone()

    expected = tuple(x.cpu() for x in run())
    assert expected[1].item() == 8
    assert expected[3].item() == 5

    def pointers():
        return [t.data_ptr() for t in backend.slot_state_rows(1)] + [
            states.draft_probs.data_ptr(),
            sampler._positions.data_ptr(),
        ]

    original = pointers()
    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(graph, pool=None, stream=torch.cuda.Stream(), tag="graph"):
        output = run()
    for _ in range(3):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        try:
            assert not any(
                s["segment_pool_id"] == (0, 0) for s in torch.cuda.memory_snapshot()
            )
        finally:
            saver.resume(tag="weights")
        assert pointers() == original
        graph.replay()
        for actual, reference in zip(output, expected, strict=True):
            assert torch.equal(actual.cpu(), reference)


def test_validate_remote_draft_edge_cases():
    import numpy as np

    from tokenspeed.runtime.sampling.backends.deepinfer import DeepInferSamplingBackend

    validate = DeepInferSamplingBackend.validate_remote_draft
    assert validate([3], np.empty((0, 8), dtype=np.float32)) is True
    assert validate([8], np.empty((0, 8), dtype=np.float32)) is False
    assert validate([0], np.empty((0, 0), dtype=np.float32)) is False
    assert validate([0, 1], np.empty((0, 8), dtype=np.float32)) is False
    assert validate([0], np.ones((1, 8), dtype=np.float32)) is False
    assert validate([0, 1], np.ones((8,), dtype=np.float32)) is False
    row = np.zeros((1, 8), dtype=np.float32)
    row[0, 2] = 1.0
    assert validate([0, 2], row) is True


def test_warmup_prefill_sampling_avoids_live_triton_compile(device):
    from contextlib import ExitStack
    from unittest.mock import patch

    from tokenspeed_kernel.ops.sampling.triton import deepinfer_ops
    from tokenspeed_kernel.platform import current_platform

    platform = current_platform()
    if not (platform.is_nvidia or platform.is_amd):
        pytest.skip("DeepInfer Triton helper kernels are registered only on NVIDIA/AMD")

    backend = _backend(device, "prefill", 4, logprobs=False)
    backend.prepare_step([11, 12], [1, 2], [SamplingParams(seed=7)] * 2, 1)
    backend._counts[1, 3] = 5
    before_counts = backend._counts.clone()

    kernels = (
        deepinfer_ops._deepinfer_prepare_verify_meta_kernel,
        deepinfer_ops._deepinfer_prepare_target_scores_kernel,
        deepinfer_ops._deepinfer_finalize_verify_kernel,
        deepinfer_ops._deepinfer_commit_counts_kernel,
    )
    torch.get_device_module(device).synchronize()
    # Earlier samples can otherwise hide a missing warmup specialization.
    for kernel in kernels:
        kernel.device_caches.clear()

    warm_logits = torch.zeros((2, _VOCAB), dtype=torch.bfloat16, device=device)
    backend.warmup_prefill_sampling(warm_logits)
    assert torch.bfloat16 in backend._prefill_warmed_dtypes
    assert torch.equal(backend._counts, before_counts)
    # Second call with the same dtype is a no-op.
    backend.warmup_prefill_sampling(warm_logits)
    assert torch.equal(backend._counts, before_counts)

    torch.get_device_module(device).synchronize()
    with ExitStack() as stack:
        mocks = [
            stack.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in kernels
        ]
        # First live prefill (int32 extend_lengths, matching runtime),
        # grammar-masked prefill (FP32-cast logits), and ordinary decode (None).
        prefill_info = _info(device, [1, 2], [10, 12])
        prefill_info.extend_lengths = torch.tensor(
            [4, 3], dtype=torch.int32, device=device
        )
        backend.sample(
            LogitsProcessorOutput(_scores(device, 2, [0.0, 2.0]).to(torch.bfloat16)),
            prefill_info,
        )
        masked_info = _info(device, [1, 2], [10, 12])
        masked_info.extend_lengths = torch.tensor(
            [4, 3], dtype=torch.int32, device=device
        )
        masked_info.vocab_mask = torch.zeros(
            (2, _VOCAB), dtype=torch.bool, device=device
        )
        masked_info.vocab_mask[:, 0] = True
        masked_info.apply_vocab_mask = (
            lambda *, logits, vocab_mask: logits.masked_fill_(vocab_mask, -torch.inf)
        )
        backend.sample(
            LogitsProcessorOutput(_scores(device, 2, [5.0, 2.0]).to(torch.bfloat16)),
            masked_info,
        )
        decode_info = _info(device, [1, 2], [14, 15])
        backend.sample(
            LogitsProcessorOutput(_scores(device, 2, [0.0, 2.0]).to(torch.bfloat16)),
            decode_info,
        )
        torch.get_device_module(device).synchronize()
    for kernel, mock in zip(kernels, mocks, strict=True):
        assert mock.call_count == 0, f"{kernel.fn.__name__} compiled during live sample"


def test_packed_verify_admission(device):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.sampling.packed_verify import packed_sampling_supported

    class Target:
        mapping = Mapping(rank=0, world_size=1)

    backend = _backend(device, "decode", 4, logprobs=False)
    drafter = DFlash.__new__(DFlash)
    drafter.device = torch.device(device)
    drafter.spec_num_tokens = 4
    drafter.input_buffers = InputBuffers(4, 16, _POOL, device=device)
    drafter.target_model = Target()
    drafter._adaptive_sampler = backend
    provider = backend.create_dflash_verify(drafter).provider
    participants = (provider.supports_packed_verify, backend.supports_packed_verify)
    kinds = backend.packed_verify_kinds()
    provider.validate(
        participants=participants, sampler_kinds=kinds, proposal_kind="dense"
    )
    with pytest.raises(ValueError, match="packed sparse"):
        provider.validate(
            participants=participants, sampler_kinds=kinds, proposal_kind="sparse"
        )

    def admitted(**kwargs):
        return packed_sampling_supported(
            SamplingParams(**kwargs),
            allow_filters=backend.supports_packed_verify_filters,
        )

    assert admitted(top_k=20, top_p=0.95)
    assert not admitted(min_p=0.1)
    assert not admitted(frequency_penalty=0.5)
    assert not admitted(logit_bias={"1": 1.0})


if __name__ == "__main__":
    _release_resume()
