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


"""Behavioral parity for the Ascend eager and captured greedy sampler."""

import os

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend runtime is not installed")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend NPU"
)

from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.ascend_full import AscendFullSamplingBackend
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams

_ENV = "TOKENSPEED_ASCEND_SAMPLING_GREEDY_GRAPH"
_BS = 4
_WIDTH = 8
_VOCAB = 8193
_SLOTS = [4, 2, 1, 3]


def _backend(*, logprobs=False, max_draft_tokens_per_req=_WIDTH, **kwargs):
    return AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            enable_output_logprobs=logprobs,
            max_bs=_BS,
            max_draft_tokens_per_req=max_draft_tokens_per_req,
            max_req_pool_size=_BS,
            vocab_size=_VOCAB,
            device="npu",
            enable_tp_sync=False,
            **kwargs,
        )
    )


def _mask_logits(logits, vocab_mask):
    logits.masked_fill_(~vocab_mask, float("-inf"))


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_greedy_matches_dense_sampling(monkeypatch, verify, masked):
    monkeypatch.delenv(_ENV, raising=False)
    greedy = _backend()
    dense = _backend(logprobs=True)
    n = _WIDTH if verify else 1
    winners = [13, 15 if masked else 4097, 10, 24]
    logits = torch.full((_BS, n, _VOCAB), -40, dtype=torch.bfloat16)
    logits[0, :, 13] = logits[0, :, 4098] = 6
    logits[0, :, 30] = float("nan")
    logits[1, :, 7] = 10
    logits[1, :, 15] = 4
    logits[1, :, 23] = 6
    logits[1, :, 4097] = 20
    logits[2, :, -1] = float("inf")
    logits[2, :, 10] = float("inf")
    # First token wins the +inf tie under either sanitation mode.
    logits[3, :, 2] = -1
    logits[3, :, 24] = -2
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[1, :, 4097] = False
    if masked:
        # A masked -inf must remain below even an unusually small legal score.
        mask[3].fill_(False)
        mask[3, :, 24] = True
        logits[3, :, 24] = -1e35
    logits = logits.flatten(0, 1).to("npu")
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor(_SLOTS, device="npu"),
        vocab_mask=mask.flatten(0, 1).to("npu") if masked else None,
        apply_vocab_mask=_mask_logits,
    )
    params = [
        SamplingParams(temperature=0, seed=73),
        SamplingParams(
            temperature=0,
            seed=73,
            repetition_penalty=2,
            frequency_penalty=1,
            presence_penalty=1,
            logit_bias={"15": 4, "4097": float("inf")} if masked else {"15": 4},
            min_p=0.9,
        ),
        SamplingParams(temperature=0.25, top_k=1, top_p=0.1, seed=73),
        SamplingParams(temperature=0, seed=73, repetition_penalty=3),
    ]
    candidates = torch.zeros((_BS, n), dtype=torch.int64)
    draft_lengths = [1, 3, 6, 8] if verify else [1] * _BS
    if verify:
        for row, (token, length) in enumerate(zip(winners, draft_lengths)):
            candidates[row, 1:length] = token
    candidates = candidates.to("npu")

    if verify:
        # Draft-prefix penalties apply to columns >= 1: rows 1 and 3 (unmasked)
        # reject at column 1 once the column-0 winner is penalized.
        expected_rows = [
            [13],
            [15, 23] if masked else [4097, 15],
            [10] * 6,
            [24] * 8 if masked else [24, 2],
        ]
    else:
        expected_rows = [[token] for token in winners]
    emitted = [len(row) for row in expected_rows]

    expected_counts = torch.zeros((_BS + 1, _VOCAB), dtype=torch.int32)
    expected_counts[_SLOTS[1], 7] = 2
    expected_counts[_SLOTS[3], 2] = 1
    for backend in (greedy, dense):
        backend.prepare_step([20, 30, 40, 50], _SLOTS, params, num_tokens_per_req=n)
        backend._counts.copy_(expected_counts)
        if verify:
            backend._accept_index_buf.fill_(4321)
            backend._predict_buf.fill_(99)

    def run(backend):
        output = LogitsProcessorOutput(next_token_logits=logits.clone())
        if verify:
            tokens, lengths = backend.verify(output, info, candidates, tree=None)
        else:
            tokens, lengths = backend.sample(output, info)
        assert (output.next_token_logprobs is not None) == (
            backend.config.enable_output_logprobs
        )
        return tokens.cpu().view(_BS, n), lengths.cpu()

    tokens, lengths = run(greedy)
    ref_tokens, ref_lengths = run(dense)
    torch.testing.assert_close(lengths, ref_lengths, rtol=0, atol=0)
    assert lengths.tolist() == emitted
    expected_predict = torch.full_like(tokens, 99)
    expected_index = torch.full((_BS, n), -1, dtype=torch.int32)
    for row, row_tokens in enumerate(expected_rows):
        length = len(row_tokens)
        torch.testing.assert_close(
            tokens[row, :length], ref_tokens[row, :length], rtol=0, atol=0
        )
        if verify and length < n:
            # enable_output_logprobs=True fills un-emitted tail entries with
            # target_probs.argmax(-1) instead of leaving sentinel 99.
            assert torch.all(ref_tokens[row, length:] != 99)
        expected_predict[row, :length] = torch.tensor(row_tokens, dtype=tokens.dtype)
        expected_index[row, :length] = torch.arange(row * n, row * n + length)
        for token in row_tokens:
            expected_counts[_SLOTS[row], token] += 1
    torch.testing.assert_close(tokens, expected_predict, rtol=0, atol=0)
    if verify:
        for backend in (greedy, dense):
            torch.testing.assert_close(
                backend.accepted_path(_BS, n).cpu(), expected_index, rtol=0, atol=0
            )
    for backend in (greedy, dense):
        torch.testing.assert_close(
            backend._counts.cpu(), expected_counts, rtol=0, atol=0
        )
        backend.prepare_step([1], [_SLOTS[1]], [SamplingParams(temperature=0)])
        assert backend._has_logit_bias_pool[_SLOTS[1]].item() == 0
        backend._reset_slot(0, params[1])
        backend.reset_capture_state()
        assert backend._has_logit_bias_pool[0].item() == 0


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_verify_graph_variant_replays_new_logits(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, flag)
    backend = _backend()
    variant = "ascend_greedy" if flag == "1" else "default"
    expected_variants = ("default", "ascend_greedy") if flag == "1" else ("default",)
    assert backend.cuda_graph_capture_variants(_WIDTH) == expected_variants
    params = [SamplingParams(temperature=0, seed=73)] * _BS
    backend.prepare_step([20, 30, 40, 50], _SLOTS, params, num_tokens_per_req=_WIDTH)
    assert backend.cuda_graph_replay_variant(_WIDTH) == variant

    logits = torch.zeros((_BS * _WIDTH, _VOCAB), device="npu", dtype=torch.bfloat16)
    info = SamplingBatchInfo(req_pool_indices=torch.tensor(_SLOTS, device="npu"))
    candidates = torch.full((_BS, _WIDTH), 3, dtype=torch.int32, device="npu")
    output = LogitsProcessorOutput(next_token_logits=logits)

    def run():
        return backend.verify(output, info, candidates, tree=None)

    backend.prepare_capture_variant(_BS, _WIDTH, variant)
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens, lengths = run()

    start_counts = backend._counts.clone()
    logits[:, 3].fill_(10)
    graph.replay()
    assert lengths.cpu().tolist() == [_WIDTH] * _BS
    assert tokens.cpu().tolist() == [3] * (_BS * _WIDTH)
    expected_full_index = torch.arange(_BS * _WIDTH).reshape(_BS, _WIDTH).tolist()
    assert backend.accepted_path(_BS, _WIDTH).cpu().tolist() == expected_full_index

    logits[:, -1].fill_(12)
    graph.replay()
    assert lengths.cpu().tolist() == [1] * _BS
    assert tokens.view(_BS, _WIDTH)[:, 0].cpu().tolist() == [_VOCAB - 1] * _BS
    assert backend.accepted_path(_BS, _WIDTH).cpu().tolist() == [
        [row * _WIDTH] + [-1] * (_WIDTH - 1) for row in range(_BS)
    ]
    expected_delta = torch.zeros((_BS + 1, _VOCAB), dtype=torch.int32)
    expected_delta[_SLOTS, 3] = _WIDTH
    expected_delta[_SLOTS, -1] = 1
    torch.testing.assert_close(
        (backend._counts - start_counts).cpu(), expected_delta, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "topology", [{"global_decode_graph_dp_size": 32}, {"tp_group": (0, 1)}]
)
def test_shared_graph_rejects_stochastic_steps(monkeypatch, topology):
    monkeypatch.setenv(_ENV, "1")
    backend = _backend(**topology)
    assert backend.cuda_graph_replay_variant(_WIDTH) == "ascend_greedy"
    backend.prepare_step([], [], [], num_tokens_per_req=_WIDTH)
    assert backend.cuda_graph_replay_variant(_WIDTH) == "ascend_greedy"
    with pytest.raises(ValueError, match="requires top_k=1"):
        backend.prepare_step([1], [1], [SamplingParams(temperature=1, seed=73)])
    assert backend.cuda_graph_replay_variant(_WIDTH) == "ascend_greedy"

    dense = _backend(logprobs=True, **topology)
    dense.prepare_step([1], [1], [SamplingParams(temperature=1, seed=73)])
    assert dense.cuda_graph_capture_variants(_WIDTH) == ("default",)
    assert dense.cuda_graph_replay_variant(_WIDTH) == "default"


def test_invalid_greedy_graph_toggle(monkeypatch):
    monkeypatch.setenv(_ENV, "invalid")
    with pytest.raises(ValueError, match=f"{_ENV} must be 0 or 1"):
        _backend()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_preprocessing_matches_in_place_logit_sanitization(dtype):
    from tokenspeed_kernel_npu.ops.sampling import nan_audit_decode_npu

    backend = _backend()
    logits = torch.zeros((1, _VOCAB), device="npu", dtype=dtype)
    logits[0, 0] = float("nan")
    logits[0, 4096] = float("inf")
    logits[0, -1] = float("-inf")
    slots = torch.tensor([1], dtype=torch.int32, device="npu")
    params = [SamplingParams(temperature=0.5, seed=73)]
    backend.prepare_step([31], [1], params, num_tokens_per_req=1)

    sanitized = logits.nan_to_num(nan=-1e30, posinf=1e30, neginf=-1e30)
    audited = logits.clone()
    flags = torch.zeros(1, dtype=torch.int32, device=logits.device)
    nan_audit_decode_npu(audited, flags, 1, 1, record_flags=False)
    torch.testing.assert_close(audited, sanitized, rtol=0, atol=0)

    expected = backend._prepare_scaled_logits(sanitized, slots, 1, "none")
    actual = backend._prepare_scaled_logits(logits, slots, 1, "nonfinite")

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_greedy_argmax_uses_64_bit_row_offsets():
    from tokenspeed_kernel.ops.sampling.ascend import (
        fused_nan_penalties_bias_argmax_npu,
    )

    if torch.npu.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("requires 6 GiB of free device memory")
    width = 65
    stride = (1 << 31) + 64
    data = torch.empty(stride + width, dtype=torch.bfloat16, device="npu")
    logits = data.as_strided((2, width), (stride, 1))
    logits[0].zero_()
    logits[1].zero_()
    logits[0, 4] = 5
    logits[1, -1] = 5
    slots = torch.tensor([1, 0], dtype=torch.int32, device="npu")
    counts = torch.zeros((2, width), device="npu", dtype=torch.int32)
    bias = torch.zeros_like(counts, dtype=torch.bfloat16)
    repetition = torch.ones(2, dtype=torch.bfloat16, device="npu")
    frequency = torch.zeros_like(repetition)
    presence = torch.zeros_like(repetition)
    biased = torch.zeros_like(repetition, dtype=torch.int8)

    tokens = fused_nan_penalties_bias_argmax_npu(
        logits,
        slots,
        counts,
        bias,
        repetition,
        frequency,
        presence,
        has_logit_bias_pool=biased,
    )
    assert tokens.cpu().tolist() == [4, width - 1]


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
def test_greedy_graph_replays_after_repeated_memory_release(monkeypatch):
    pytest.importorskip("torch_npu_memory_saver")
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    monkeypatch.setenv(_ENV, "1")
    saver = TorchMemorySaverAdapter.create(enable=True, device="npu")
    with saver.named_region("runtime_states"):
        backend = _backend()
        logits = torch.zeros((_BS, _VOCAB), dtype=torch.bfloat16, device="npu")
        slots = torch.tensor(_SLOTS, device="npu")
        candidates = torch.zeros((_BS, 1), dtype=torch.int32, device="npu")
    params = [SamplingParams(temperature=0, logit_bias={"17": 2})] * _BS
    backend.prepare_step([20, 30, 40, 50], _SLOTS, params)
    backend.prepare_capture_variant(_BS, 1, "ascend_greedy")
    bias_flags = backend._has_logit_bias_pool
    ptr = bias_flags.data_ptr()
    info = SamplingBatchInfo(req_pool_indices=slots)
    output = LogitsProcessorOutput(next_token_logits=logits)

    backend.verify(output, info, candidates, tree=None)
    torch.npu.synchronize()
    torch.npu.empty_cache()
    ordinary_bytes = torch.npu.memory_reserved()
    graph = torch.npu.NPUGraph()
    try:
        with saver.npu_graph(
            graph,
            pool=None,
            stream=torch.npu.Stream(),
            tag="acl_graph",
            policy="discard",
            pool_scope="decode",
            auto_dispatch_capture=True,
        ):
            tokens, lengths = backend.verify(output, info, candidates, tree=None)
        for _ in range(3):
            saver.pause("acl_graph")
            saver.pause("weights")
            torch.npu.empty_cache()
            assert torch.npu.memory_reserved() <= ordinary_bytes
            saver.resume("weights")
            saver.resume("acl_graph")
            assert bias_flags.data_ptr() == ptr
            assert bias_flags.cpu().tolist() == [0, 1, 1, 1, 1]
            graph.replay()
            assert tokens.cpu().tolist() == [17] * _BS
            assert lengths.cpu().tolist() == [1] * _BS
    finally:
        saver.resume()
        graph.reset()
        torch.npu.synchronize()


def test_chain_verify_applies_draft_prefix_penalties():
    from tokenspeed.runtime.sampling.backends.full_base import counts_for_sampling_rows

    width = 4
    backend = _backend(max_draft_tokens_per_req=width)
    params = [
        SamplingParams(
            temperature=0,
            seed=73,
            repetition_penalty=1.5,
            frequency_penalty=0.7,
            presence_penalty=0.4,
        ),
        SamplingParams(
            temperature=0.8,
            top_k=50,
            seed=73,
            repetition_penalty=1.4,
            frequency_penalty=0.5,
            presence_penalty=0.3,
        ),
    ]
    slots = [1, 2]
    backend.prepare_step([10, 11], slots, params, num_tokens_per_req=width)
    pool_indices = torch.tensor(slots, dtype=torch.int32, device="npu")
    # Seed committed counts on token 5 so both history and draft prefix contribute.
    backend._counts[1, 5] = 1
    backend._counts[2, 7] = 2

    logits = torch.full((2 * width, _VOCAB), -1.0, dtype=torch.float32, device="npu")
    logits[:, 5] = 4.0
    logits[:, 7] = 3.8
    logits[:, 9] = 3.2
    # Column 0 is anchor (excluded from penalties); columns 1..3 accumulate across rows.
    candidates = torch.tensor(
        [[99, 5, 5, 7], [88, 7, 9, 7]], dtype=torch.int32, device="npu"
    )

    ref = logits.clone()
    ref_counts = counts_for_sampling_rows(
        backend._counts,
        torch.repeat_interleave(pool_indices.long(), width),
        candidates,
    )
    active = ref_counts > 0
    rep = backend._rep_pen_pool[pool_indices.long()].repeat_interleave(width).float()
    freq = backend._freq_pen_pool[pool_indices.long()].repeat_interleave(width).float()
    pres = backend._pres_pen_pool[pool_indices.long()].repeat_interleave(width).float()
    rep_vals = torch.where(ref > 0, ref / rep[:, None], ref * rep[:, None])
    ref = torch.where(active, rep_vals, ref)
    ref = ref - freq[:, None] * ref_counts.float() - pres[:, None] * active.float()
    temps = backend._temperature_pool[pool_indices.long()].repeat_interleave(width)
    top_ks = backend._top_k_pool[pool_indices.long()].repeat_interleave(width)
    eff_temps = torch.where(top_ks == 1, torch.ones_like(temps), temps.clamp_min(1e-20))
    ref_scaled = ref / eff_temps[:, None]

    actual_scaled = backend._prepare_scaled_logits(
        logits, pool_indices, width, "nonfinite", candidates=candidates
    )
    torch.testing.assert_close(actual_scaled, ref_scaled, rtol=1e-5, atol=1e-5)

    actual_argmax = backend._greedy_argmax(
        logits, pool_indices, width, "nonfinite", candidates=candidates
    )
    expected_argmax = ref.argmax(dim=-1).to(torch.int32)
    assert torch.equal(actual_argmax.cpu(), expected_argmax.cpu())


def test_npu_mark_drafted_matches_index_fill_on_replay():
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    npu_device = torch.device("npu", torch.npu.current_device())
    pool_size = 128
    npu_states = RuntimeStates(pool_size, 32, 32, 4, npu_device)
    cpu_states = RuntimeStates(pool_size, 32, 32, 4, "cpu")
    # Includes repeated padding slots and crosses the kernel's vector tail.
    rows = torch.tensor([*range(63), pool_size, pool_size])
    device_rows = rows.to(npu_device)
    npu_states.mark_spec_candidates_drafted(device_rows)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        npu_states.mark_spec_candidates_drafted(device_rows)

    try:
        for current in (rows, (rows + 19) % (pool_size + 1)):
            cpu_states.spec_candidates_ready.zero_()
            cpu_states.mark_spec_candidates_drafted(current)
            npu_states.spec_candidates_ready.zero_()
            device_rows.copy_(current)
            graph.replay()
            assert torch.equal(
                npu_states.spec_candidates_ready.cpu(), cpu_states.spec_candidates_ready
            )
    finally:
        graph.reset()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_penalty_kernels_handle_non_contiguous_logit_columns(dtype):
    from tokenspeed_kernel.ops.sampling.ascend import (
        fused_nan_penalties_bias_argmax_npu,
        fused_nan_penalties_bias_temp,
    )

    bs, width, vocab = 2, 4, 4097
    rows = bs * width
    backing = torch.randn((rows, vocab * 2), dtype=dtype, device="npu")
    logits = backing[:, ::2]
    assert logits.stride(1) == 2
    logits[0, 17] = float("nan")
    logits[1, 2049] = float("inf")
    logits[bs * width - 1, vocab - 1] = 10.0
    contiguous_logits = logits.contiguous()

    pool_size = 3
    slots = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    counts = torch.zeros((pool_size, vocab), dtype=torch.int32, device="npu")
    counts[2, 5] = 3
    bias = torch.zeros((pool_size, vocab), dtype=torch.float32, device="npu")
    bias[2, 13] = 2.5
    has_bias = torch.tensor([0, 0, 1], dtype=torch.int8, device="npu")
    # Row 0 (slot 1) is neutral; row 1 (slot 2) applies penalties, bias, and candidates.
    rep = torch.tensor([1.0, 1.0, 1.5], dtype=torch.float32, device="npu")
    freq = torch.tensor([0.0, 0.0, 0.4], dtype=torch.float32, device="npu")
    pres = torch.tensor([0.0, 0.0, 0.2], dtype=torch.float32, device="npu")
    temp = torch.tensor([1.0, 0.5, 0.8], dtype=torch.float32, device="npu")
    top_k = torch.tensor([-1, -1, 64], dtype=torch.int32, device="npu")
    candidates = torch.tensor(
        [[1, 2, 3, 4], [9, 5, 13, 5]], dtype=torch.int32, device="npu"
    )

    strided_argmax = fused_nan_penalties_bias_argmax_npu(
        logits,
        slots,
        counts,
        bias,
        rep,
        freq,
        pres,
        has_logit_bias_pool=has_bias,
        candidates=candidates,
        num_tokens_per_req=width,
        sanitize_mode="nonfinite",
    )
    ref_argmax = fused_nan_penalties_bias_argmax_npu(
        contiguous_logits,
        slots,
        counts,
        bias,
        rep,
        freq,
        pres,
        has_logit_bias_pool=has_bias,
        candidates=candidates,
        num_tokens_per_req=width,
        sanitize_mode="nonfinite",
    )
    assert torch.equal(strided_argmax.cpu(), ref_argmax.cpu())

    strided_scaled = fused_nan_penalties_bias_temp(
        logits,
        slots,
        counts,
        bias,
        rep,
        freq,
        pres,
        temp,
        has_logit_bias_pool=has_bias,
        top_k_pool=top_k,
        candidates=candidates,
        num_tokens_per_req=width,
        sanitize_mode="nonfinite",
    )
    ref_scaled = fused_nan_penalties_bias_temp(
        contiguous_logits,
        slots,
        counts,
        bias,
        rep,
        freq,
        pres,
        temp,
        has_logit_bias_pool=has_bias,
        top_k_pool=top_k,
        candidates=candidates,
        num_tokens_per_req=width,
        sanitize_mode="nonfinite",
    )
    torch.testing.assert_close(strided_scaled.cpu(), ref_scaled.cpu(), rtol=0, atol=0)
