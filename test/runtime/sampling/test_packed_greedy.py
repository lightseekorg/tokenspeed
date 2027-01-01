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

"""Packed verification must retain the target bonus without overcommitting KV."""

from test.runtime.sampling.proposal_fixtures import point_proposals

import pytest
import torch

from tokenspeed.runtime.grammar.base_grammar_backend import get_apply_vocab_mask_func
from tokenspeed.runtime.sampling.backends.greedy import verify_packed_chain_greedy


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm")
    return request.param


def _allow_tokens(allowed: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Build an xgrammar bitmask with the given allowed IDs on each row."""
    mask = torch.zeros(
        (allowed.shape[0], (vocab_size + 31) // 32),
        dtype=torch.int32,
        device=allowed.device,
    )
    rows = torch.arange(allowed.shape[0], device=allowed.device)
    for choice in range(allowed.shape[1]):
        tokens = allowed[:, choice].long()
        bits = (torch.ones_like(tokens) << (tokens % 32)).to(torch.int32)
        mask[rows, tokens // 32] |= bits
    return mask


def _apply_vocab_mask_torch(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
    bits = torch.arange(32, device=logits.device)
    allowed = (vocab_mask.long().unsqueeze(-1) >> bits) & 1
    allowed = allowed.flatten(1).bool()[:, : logits.shape[1]]
    logits.masked_fill_(~allowed, float("-inf"))


def _vocab_mask_applier():
    return get_apply_vocab_mask_func("xgrammar")


def _masked_reference(logits: torch.Tensor, vocab_mask: torch.Tensor) -> torch.Tensor:
    reference = logits.clone()
    _apply_vocab_mask_torch(reference, vocab_mask)
    return reference


def _assert_packed_logprobs(
    actual: torch.Tensor,
    logits: torch.Tensor,
    vocab_mask: torch.Tensor,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Independently map flat request/column indices through the packed CSR."""
    width = accept_index.shape[1]
    starts = query_start_loc.tolist()
    rows = [
        starts[request] + index - request * width
        for request, indices in enumerate(accept_index.tolist())
        for index in indices
        if index >= 0
    ]
    emitted = (accept_index >= 0).flatten()
    row_indices = torch.tensor(rows, dtype=torch.int64, device=logits.device)
    reference = _masked_reference(logits, vocab_mask).index_select(0, row_indices)
    expected = torch.log_softmax(reference, dim=-1, dtype=torch.float32).gather(
        1, predict[emitted].long().unsqueeze(1)
    )
    torch.testing.assert_close(
        actual[emitted], expected.squeeze(1), atol=1e-6, rtol=1e-6
    )


def test_packed_accepted_path_rows_subtracts_flat_request_base(device):
    from tokenspeed.runtime.sampling.tree_verify import packed_accepted_path_rows

    accept_index = torch.tensor(
        [[0, 1, -1, -1], [4, -1, -1, -1], [8, 9, 10, -1]],
        dtype=torch.int32,
        device=device,
    )
    starts = torch.tensor([0, 2, 3, 6], dtype=torch.int64, device=device)
    rows = packed_accepted_path_rows(accept_index, starts)
    assert rows.tolist() == [0, 1, 0, 0, 2, 2, 2, 2, 3, 4, 5, 3]


def test_packed_greedy_caps_matches_and_preserves_bonus(device):
    candidates = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
        dtype=torch.int32,
        device=device,
    )
    # First request computed only its anchor: 11 is a bonus, not permission
    # to accept input 11 as well. Second rejects at its second prediction.
    target = torch.tensor([11, 21, 99, 23, 31, 32, 33, 34, -9], device=device)
    starts = torch.tensor([0, 1, 4, 8], device=device)
    output = torch.full((12,), 71, dtype=torch.int32, device=device)
    indices = torch.empty((3, 4), dtype=torch.int32, device=device)
    lengths = torch.empty(3, dtype=torch.int32, device=device)
    verify_packed_chain_greedy(output, indices, lengths, candidates, target, starts)
    assert lengths.tolist() == [1, 2, 4]
    expected = [[11], [21, 99], [31, 32, 33, 34]]
    for row, tokens in enumerate(expected):
        assert output.view(3, 4)[row, : len(tokens)].tolist() == tokens
        assert indices[row, : len(tokens)].tolist() == list(
            range(row * 4, row * 4 + len(tokens))
        )
        assert (indices[row, len(tokens) :] == -1).all()
        assert (output.view(3, 4)[row, len(tokens) :] == 0).all()


def test_packed_greedy_empty_requests_and_changed_graph_lengths(device):
    candidates = torch.tensor([[1, 2, 3], [5, 6, 7]], dtype=torch.int32, device=device)
    target = torch.tensor([2, 3, 4, 6, 7, 8], device=device)
    starts = torch.tensor([0, 3, 6], device=device)
    output = torch.empty(6, dtype=torch.int32, device=device)
    indices = torch.empty((2, 3), dtype=torch.int32, device=device)
    lengths = torch.empty(2, dtype=torch.int32, device=device)

    def run():
        verify_packed_chain_greedy(output, indices, lengths, candidates, target, starts)

    run()
    graph = None
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    starts.copy_(torch.tensor([0, 1, 1], device=device))
    run() if graph is None else graph.replay()
    assert lengths.tolist() == [1, 0]
    assert output[0].item() == 2
    assert indices.tolist() == [[0, -1, -1], [-1, -1, -1]]
    if graph is not None:
        graph.reset()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("through_executor", [False, True])
def test_backend_verification_and_nan_guard_keep_request_ownership(
    device, packed, through_executor
):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    backend = GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=3,
            max_draft_tokens_per_req=4,
            max_req_pool_size=4,
            vocab_size=128,
            device=device,
            enable_packed_verify=False,
        )
    )
    candidates = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
        dtype=torch.int32,
        device=device,
    )
    targets = torch.tensor(
        [11, 12, 13, 14, 21, 99, 23, 24, 31, 32, 33, 34], device=device
    )
    selected = torch.tensor([0, 4, 5, 6, 8, 9, 10, 11], device=device)
    if packed:
        targets = targets[selected]
    logits = torch.full((len(targets), 128), -1.0, device=device)
    logits.scatter_(1, targets[:, None], 1.0)
    output = LogitsProcessorOutput(next_token_logits=logits)
    starts = torch.tensor([0, 1, 4, 8], device=device) if packed else None
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=3,
        num_extends=0,
        input_num_tokens=len(targets),
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 3, 4),
        decode_query_indptr=starts,
    )
    guard = NanGuard.create(True, 3, device)
    guard.reset(3)
    slots = torch.arange(3, device=device)
    info = SamplingBatchInfo(
        vocab_size=128,
        device=device,
        req_pool_indices=slots,
        draft_probs=point_proposals(slots, candidates, 4, 128),
    )
    if through_executor:
        from tokenspeed.runtime.execution.model_executor import ModelExecutor

        # Only the model-loading environment is omitted. Exercise the real
        # executor's verification dispatch and acceptance finalization.
        executor = ModelExecutor.__new__(ModelExecutor)
        executor.sampling_backend = backend
        executor.tree_spec = None
        executor._simulated_accept_length = None
        from tokenspeed.runtime.execution.input_buffer import InputBuffers

        executor.input_buffers = InputBuffers(3, 12, 4, device=device)
        tokens, lengths = executor._sample_and_verify(output, info, ctx, candidates)
    else:
        tokens, lengths = backend.verify(
            output, info, candidates, tree=None, query_start_loc=starts
        )
    assert lengths.tolist() == ([1, 2, 4] if packed else [4, 2, 4])
    assert tokens.view(3, 4)[0, 0].item() == 11
    assert tokens.view(3, 4)[1, :2].tolist() == [21, 99]
    guard.merge_oov(tokens, ctx, 128)
    assert guard.flags.tolist() == [0, 0, 0]
    # A NaN belongs to the third request regardless of its packed row offset.
    logits[4 if packed else 8, 3] = float("nan")
    guard.audit_logits(output, ctx)
    assert guard.flags.tolist() == [0, 0, 1]
    assert torch.isfinite(logits).all()


def test_packed_greedy_logprobs_match_fullwidth_and_follow_grammar_csr(device):
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    vocab, width = 128, 4
    backend = GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_output_logprobs=True,
            max_bs=3,
            max_draft_tokens_per_req=width,
            max_req_pool_size=4,
            vocab_size=vocab,
            device=device,
            enable_packed_verify=False,
        )
    )
    targets = torch.tensor(
        [11, 12, 13, 14, 21, 99, 23, 24, 31, 32, 33, 34], device=device
    )
    decoys = (targets + 17) % vocab
    forbidden = (targets + 53) % vocab
    rows = torch.arange(targets.numel(), device=device)
    logits = torch.full((targets.numel(), vocab), -4.0, device=device)
    logits[rows, forbidden] = 20.0
    logits[rows, targets] = 2.0 + rows.float() / 8.0
    logits[rows, decoys] = -1.0 + rows.float() / 16.0
    assert not torch.equal(logits.argmax(dim=-1), targets)
    vocab_mask = _allow_tokens(torch.stack((targets, decoys), dim=1), vocab)
    candidates = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
        dtype=torch.int32,
        device=device,
    )

    def run(selected=None, starts=None):
        raw = logits if selected is None else logits.index_select(0, selected)
        mask = vocab_mask if selected is None else vocab_mask.index_select(0, selected)
        output = LogitsProcessorOutput(next_token_logits=raw.clone())
        slots = torch.arange(3, device=device)
        info = SamplingBatchInfo(
            req_pool_indices=slots,
            draft_probs=point_proposals(slots, candidates, 4, vocab),
            vocab_size=vocab,
            vocab_mask=mask,
            apply_vocab_mask=_vocab_mask_applier(),
            device=device,
        )
        predict, lengths = backend.verify(
            output, info, candidates, tree=None, query_start_loc=starts
        )
        indices = backend._accept_index_buf[: candidates.numel()].view_as(candidates)
        return (
            predict.clone(),
            lengths.clone(),
            indices.clone(),
            output.next_token_logprobs.clone(),
            raw,
            mask,
        )

    fullwidth = run()
    uniform_starts = torch.arange(4, dtype=torch.int64, device=device) * width
    uniform_packed = run(starts=uniform_starts)
    for got, reference in zip(uniform_packed[1:3], fullwidth[1:3], strict=True):
        torch.testing.assert_close(got, reference, atol=0, rtol=0)
    full_live = torch.arange(width, device=device)[None, :] < fullwidth[1][:, None]
    torch.testing.assert_close(
        uniform_packed[0].view(3, width)[full_live],
        fullwidth[0].view(3, width)[full_live],
    )
    assert (uniform_packed[0].view(3, width)[~full_live] == 0).all()
    torch.testing.assert_close(
        uniform_packed[3].view(3, width)[full_live],
        fullwidth[3].view(3, width)[full_live],
        atol=0,
        rtol=0,
    )

    selected = torch.tensor([0, 4, 5, 6, 8, 9, 10, 11], device=device)
    short_starts = torch.tensor([0, 1, 4, 8], dtype=torch.int64, device=device)
    shortened = run(selected, short_starts)
    predict, lengths, indices, logprobs, raw, mask = shortened
    assert lengths.tolist() == [1, 2, 4]
    live = torch.arange(width, device=device)[None, :] < lengths[:, None]
    assert predict.view(3, width)[live].tolist() == [11, 21, 99, 31, 32, 33, 34]
    # Request 1 and request 2 have different flat candidate and packed-logit
    # bases. Compare the scores that will be returned for both requests.
    _assert_packed_logprobs(logprobs, raw, mask, predict, indices, short_starts)

    # No graph-padding row exists at the final inactive request's CSR offset.
    for selected, starts, expected_lengths in (
        ([0], [0, 1, 1, 1], [1, 0, 0]),
        ([], [0, 0, 0, 0], [0, 0, 0]),
    ):
        selected = torch.tensor(selected, dtype=torch.long, device=device)
        starts = torch.tensor(starts, device=device)
        tokens, lengths, _, scores, _, _ = run(selected, starts)
        assert lengths.tolist() == expected_lengths
        assert scores.shape == tokens.shape
        live = torch.arange(width, device=device)[None, :] < lengths[:, None]
        assert (tokens.view(3, width)[~live] == 0).all()


@pytest.mark.parametrize("length", [2.5, 4.0])
def test_packed_verification_rejects_synthetic_acceptance(device, length):
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    backend = GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=length,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=1,
            max_draft_tokens_per_req=4,
            max_req_pool_size=2,
            vocab_size=128,
            device=device,
            enable_packed_verify=False,
        )
    )
    candidates = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32, device=device)
    logits = torch.zeros((4, 128), device=device)
    output = LogitsProcessorOutput(next_token_logits=logits)
    info = SamplingBatchInfo(vocab_size=128, device=device)
    starts = torch.tensor([0, 4], device=device)
    with pytest.raises(ValueError, match="plain chain sampling"):
        backend.verify(output, info, candidates, tree=None, query_start_loc=starts)
