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

"""The vocab-parallel top-k primitive: shard projection, packing, selection."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")

from tokenspeed.runtime.layers import sampled_vocab_shard as shard_module  # noqa: E402
from tokenspeed.runtime.layers.vocab_parallel_topk import (  # noqa: E402
    VocabParallelTopK,
)


def _selector(lm_head, tp_size: int, top_k: int, max_rows: int, vocab_size: int):
    """A planned selector, with the radix probe left out."""
    selector = VocabParallelTopK.__new__(VocabParallelTopK)
    selector.lm_head = lm_head
    selector.fp8_weight = None
    selector.tp_size = tp_size
    # Two ranks: no backend prepares a column gather for it, so the pairs
    # take the resident all_gather_single the tests stand in for.
    selector.tp_group = (0, 1)
    selector.vocab_size = vocab_size
    selector.top_k = top_k
    selector.max_rows = max_rows
    selector.logit_scale = None
    selector.softcapping = None
    selector._enabled = True
    selector._radix_topk = None
    selector._shard_seq_lens = None
    selector._gather_buffers = None
    return selector


#: The merge after the gather is a GPU kernel.
_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU merge")


def _gather_with_peers(peer_packed: torch.Tensor, calls: list | None = None):
    """An all_gather_single standing in for the group: this rank's packed
    pairs, then every peer's (``peer_packed`` repeated), rank-major."""

    def fake_all_gather_single(out, src, group):
        if calls is not None:
            calls.append(src.clone())
        rows = src.shape[0]
        out[:rows].copy_(src)
        out[rows:].copy_(peer_packed.repeat(out.shape[0] // rows - 1, 1))

    return fake_all_gather_single


#: The real quant method refuses to construct off Blackwell.
_needs_nvfp4 = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10),
    reason="NVFP4 W4A16 requires SM100/SM103 and compatible FlashInfer",
)


def _nvfp4_head(shard: int, hidden: int, logits: torch.Tensor):
    """A head the production predicate accepts as genuinely quantized.

    Same shape as the NextN fixture: a packed uint8 weight plus the runtime
    attributes ``should_apply_lm_head_quant_method`` requires. Only ``apply``
    is stood in for, so the dispatch is checked against the real quant method.
    """
    from torch import nn

    from tokenspeed.runtime.layers.dense.nvfp4 import Nvfp4W4A16LinearMethod

    head = nn.Module()
    head.register_parameter(
        "weight",
        nn.Parameter(
            torch.empty((shard, hidden // 2), dtype=torch.uint8), requires_grad=False
        ),
    )
    head.register_parameter(
        "weight_scale",
        nn.Parameter(torch.ones((1,), dtype=torch.float32), requires_grad=False),
    )
    head.alpha = torch.ones((1,), dtype=torch.float32)
    head.input_size_per_partition = hidden
    head.output_size_per_partition = shard
    head.quant_method = Nvfp4W4A16LinearMethod(SimpleNamespace(group_size=16))
    head.quant_method.apply = mock.Mock(return_value=logits)
    return head


def test_a_padded_or_offset_shard_declines_the_shard_local_topk() -> None:
    """A shard-local index is a global token id only without padding."""
    head = SimpleNamespace(weight=torch.zeros(8, 4))
    exact = SimpleNamespace(
        num_org_elements=8,
        num_org_elements_padded=8,
        num_added_elements=0,
        org_vocab_start_index=8,
    )
    head.shard_indices = exact
    assert VocabParallelTopK(
        head,
        tp_size=2,
        tp_rank=1,
        tp_group=None,
        vocab_size=16,
        top_k=2,
        max_rows=4,
        logit_scale=None,
        softcapping=None,
        skip_all_gather=False,
        dp_sampling_enabled=False,
        fp8_weight=None,
    ).enabled

    for broken in (
        SimpleNamespace(**{**vars(exact), "num_added_elements": 1}),
        SimpleNamespace(**{**vars(exact), "num_org_elements_padded": 12}),
        SimpleNamespace(**{**vars(exact), "org_vocab_start_index": 0}),
    ):
        head.shard_indices = broken
        assert not VocabParallelTopK(
            head,
            tp_size=2,
            tp_rank=1,
            tp_group=None,
            vocab_size=16,
            top_k=2,
            max_rows=4,
            logit_scale=None,
            softcapping=None,
            skip_all_gather=False,
            dp_sampling_enabled=False,
            fp8_weight=None,
        ).enabled


@_needs_nvfp4
def test_a_quantized_head_reaches_its_quant_method_not_a_matmul() -> None:
    """A packed weight must never be matmul'd, on the fast path either."""
    from tokenspeed.runtime.layers.logits_processor import (
        should_apply_lm_head_quant_method,
    )

    torch.manual_seed(11)
    rows, hidden, shard = 3, 6, 20
    hidden_states = torch.randn(rows, hidden)
    dense = torch.randn(rows, shard)

    head = _nvfp4_head(shard, hidden, dense)
    # The production predicate, not our own opinion, is what must say "quantized".
    assert should_apply_lm_head_quant_method(head, head.quant_method)

    logits = _selector(head, 2, 4, 4, 40)._shard_logits(hidden_states)

    head.quant_method.apply.assert_called_once()
    torch.testing.assert_close(logits, dense)


def test_shard_logits_matmuls_an_unquantized_head() -> None:
    """The dense head keeps the plain matmul."""
    torch.manual_seed(12)
    rows, hidden, shard = 3, 6, 20
    weight = torch.randn(shard, hidden)
    hidden_states = torch.randn(rows, hidden)

    head = SimpleNamespace(weight=weight, quant_method=None)
    torch.testing.assert_close(
        _selector(head, 2, 4, 4, 40)._shard_logits(hidden_states),
        hidden_states @ weight.T,
    )


@_needs_gpu
def test_an_fp8_head_copy_projects_through_its_dequantized_rows() -> None:
    """A draft's weight-only FP8 copy of the head replaces the head's GEMM."""
    from tokenspeed.runtime.layers.dense.fp8_weight_only import (
        quantize_fp8_weight_rows,
    )

    torch.manual_seed(14)
    rows, hidden, shard = 7, 256, 300
    weight = torch.randn(shard, hidden, device="cuda", dtype=torch.bfloat16)
    q, scale = quantize_fp8_weight_rows(weight)
    selector = _selector(
        SimpleNamespace(weight=weight, quant_method=None), 2, 4, 8, 2 * shard
    )
    selector.fp8_weight = (q, scale)
    hidden_states = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    dequantized = q.double() * scale.double()[:, None]
    torch.testing.assert_close(
        selector._shard_logits(hidden_states),
        (hidden_states.double() @ dequantized.T).bfloat16(),
        rtol=2**-7,
        atol=1e-3,
    )


def _bf16_head(vocab: int, hidden: int, seed: int):
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    head = ParallelLMHead(
        vocab, hidden, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1, tp_group=(0,)
    )
    torch.manual_seed(seed)
    with torch.no_grad():
        head.weight.copy_(torch.randn_like(head.weight) * 0.05)
    return head


def test_a_live_target_update_requantizes_the_drafts_fp8_head_in_place() -> None:
    """The base drafter's refresh re-copies the shared head into the FP8
    tensors captured graphs read."""
    from tokenspeed.runtime.execution.drafter.dummy import DummyDrafter
    from tokenspeed.runtime.layers.dense.fp8_weight_only import (
        Fp8WeightOnlyLMHead,
        quantize_fp8_weight_rows,
    )

    head = _bf16_head(320, 64, seed=15)
    draft = torch.nn.Module()
    draft.lm_head = Fp8WeightOnlyLMHead(head)
    weight, scale = draft.lm_head.weight, draft.lm_head.weight_scale
    addresses = (weight.data_ptr(), scale.data_ptr())

    class _DraftRunner:
        model = draft

    drafter = DummyDrafter.__new__(DummyDrafter)
    drafter.draft_model_runner = _DraftRunner()
    with torch.no_grad():
        head.weight.mul_(-2.0)  # a live update writes the target's head in place
    drafter.on_target_weights_updated()

    expected_q, expected_scale = quantize_fp8_weight_rows(head.weight.data)
    assert (weight.data_ptr(), scale.data_ptr()) == addresses
    assert torch.equal(weight.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(scale, expected_scale)


@_needs_nvfp4
def test_a_quantized_head_picks_candidates_through_the_padding_slice(
    monkeypatch,
) -> None:
    """The whole path on a quantized head: apply, slice, gather, select."""
    torch.manual_seed(13)
    rows, hidden, shard, pad, top_k, tp_size = 3, 6, 20, 4, 4, 2
    hidden_states = torch.randn(rows, hidden, device="cuda")
    # apply() answers over the padded partition; only the first `shard`
    # columns are real token ids, so the slice is what keeps ids meaningful.
    padded = torch.randn(rows, shard + pad, device="cuda")
    padded[:, shard:] = 1e4  # would win every slot if the slice were dropped

    head = _nvfp4_head(shard, hidden, padded)
    head.shard_indices = SimpleNamespace(
        num_org_elements=shard, org_vocab_start_index=0
    )
    selector = _selector(head, tp_size, top_k, 2 * rows, shard * tp_size)

    peer = torch.full((rows, shard), -1e4, device="cuda")
    peer_values, peer_ids = torch.topk(peer, top_k, dim=-1, sorted=False)
    peer_packed = torch.cat((peer_values, (peer_ids + shard).float()), dim=-1)

    monkeypatch.setattr(
        shard_module, "all_gather_single", _gather_with_peers(peer_packed)
    )
    candidate_ids, _ = selector(hidden_states)

    # Every winner is a real token of this shard, never one of the pad columns
    # and never the peer's deliberately-losing rows.
    assert candidate_ids.max().item() < shard
    want = torch.topk(padded[:, :shard], top_k, dim=-1).values
    got = torch.gather(padded[:, :shard], 1, candidate_ids)
    assert sorted(got.flatten().tolist()) == sorted(want.flatten().tolist())


@_needs_gpu
def test_shard_local_topk_picks_what_a_whole_vocabulary_topk_would(
    monkeypatch,
) -> None:
    """Two shard-local top-ks must agree with one top-k over the vocabulary."""
    torch.manual_seed(7)
    rows, hidden, vocab, top_k, tp_size = 3, 6, 40, 4, 2
    weight = torch.randn(vocab, hidden, device="cuda")
    hidden_states = torch.randn(rows, hidden, device="cuda")
    shard = vocab // tp_size

    head = SimpleNamespace(
        weight=weight[:shard],
        quant_method=None,
        shard_indices=SimpleNamespace(num_org_elements=shard, org_vocab_start_index=0),
    )
    selector = _selector(head, tp_size, top_k, 2 * rows, vocab)

    # Stand in for rank 1: its own shard-local top-k, packed as this rank
    # packs its own -- values then global ids, one fp32 row.
    peer = torch.matmul(hidden_states, weight[shard:].T)
    peer_values, peer_ids = torch.topk(peer, top_k, dim=-1, sorted=False)
    peer_packed = torch.cat((peer_values, (peer_ids + shard).float()), dim=-1)

    calls = []
    monkeypatch.setattr(
        shard_module, "all_gather_single", _gather_with_peers(peer_packed, calls)
    )
    candidate_ids, values = selector(hidden_states)

    expected = torch.topk(torch.matmul(hidden_states, weight.T), top_k, dim=-1)
    assert candidate_ids.dtype == torch.int64
    assert candidate_ids.tolist() == expected.indices.tolist()
    torch.testing.assert_close(values, expected.values.float())
    # One collective carrying both halves, not one per half.
    assert [tuple(call.shape) for call in calls] == [(rows, 2 * top_k)]


@_needs_gpu
def test_a_later_rank_packs_global_ids_beside_its_values(monkeypatch) -> None:
    """Rank 1 ships its shard-local winners as global token ids in fp32."""
    torch.manual_seed(5)
    rows, hidden, shard, top_k = 3, 6, 20, 4
    weight = torch.randn(shard, hidden, device="cuda")
    hidden_states = torch.randn(rows, hidden, device="cuda")
    head = SimpleNamespace(
        weight=weight,
        quant_method=None,
        shard_indices=SimpleNamespace(
            num_org_elements=shard, org_vocab_start_index=shard
        ),
    )
    selector = _selector(head, 2, top_k, rows, 2 * shard)
    sent = []
    monkeypatch.setattr(
        shard_module,
        "all_gather_single",
        _gather_with_peers(torch.zeros(rows, 2 * top_k, device=weight.device), sent),
    )
    selector(hidden_states)

    order = torch.sort(hidden_states @ weight.T, dim=-1, descending=True, stable=True)
    values, ids = order.values[:, :top_k], order.indices[:, :top_k]
    assert torch.equal(sent[0][:, :top_k], values)
    assert torch.equal(sent[0][:, top_k:], (ids + shard).float())


@_needs_gpu
@pytest.mark.parametrize("top_k", [16, 10])
@pytest.mark.parametrize("logit_scale, softcapping", [(None, None), (0.18, 20.0)])
def test_a_bf16_shard_ships_its_best_scaled_logits_lowest_column_first(
    monkeypatch, top_k, logit_scale, softcapping
) -> None:
    """On a TP8 shard of a 202048-token vocabulary, one launch scales the
    logits and keeps the shard's best (lowest column first among equal
    values); the merge returns the row's best of every rank, softcapped."""
    torch.manual_seed(9)
    rows, hidden, shard = 14, 64, 25256
    weight = torch.randn(shard, hidden, device="cuda", dtype=torch.bfloat16)
    hidden_states = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    head = SimpleNamespace(
        weight=weight,
        quant_method=None,
        shard_indices=SimpleNamespace(
            num_org_elements=shard, org_vocab_start_index=3 * shard
        ),
    )
    selector = _selector(head, 8, top_k, rows, 8 * shard)
    selector.logit_scale = logit_scale
    selector.softcapping = softcapping
    # Every peer's candidates lose to this rank's.
    peer = torch.cat(
        (
            torch.full((rows, top_k), -1e4, device="cuda"),
            torch.zeros(rows, top_k, device="cuda"),
        ),
        dim=-1,
    )
    sent = []
    monkeypatch.setattr(
        shard_module, "all_gather_single", _gather_with_peers(peer, sent)
    )

    candidate_ids, values = selector(hidden_states)

    logits = hidden_states @ weight.T
    if logit_scale is not None:
        logits = logits * logit_scale  # BF16, as the in-place scale rounds
    order = torch.sort(logits.float(), dim=-1, descending=True, stable=True)
    best, columns = order.values[:, :top_k], order.indices[:, :top_k]
    ((pairs,),) = (sent,)
    assert torch.equal(pairs[:, :top_k], best)
    assert torch.equal(pairs[:, top_k:], (columns + 3 * shard).float())
    assert torch.equal(candidate_ids, columns + 3 * shard)
    if softcapping is None:
        assert torch.equal(values, best)
    else:
        capped = (2 * torch.sigmoid(2 * (best / softcapping)) - 1) * softcapping
        torch.testing.assert_close(values, capped, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_radix_shard_topk_picks_the_same_candidates_as_torch() -> None:
    """The shard top-k on the vendored single-pass radix kernel.

    ``sorted=False`` either way, so only the candidate set has to match -- but
    it has to match exactly, since these are the tokens the caller proposes.
    """
    head = SimpleNamespace(weight=torch.zeros(1, device="cuda", dtype=torch.bfloat16))
    selector = _selector(head, 8, 16, 56, 20480 * 8)
    selector._radix_topk = selector._probe_radix_topk(20480)
    if selector._radix_topk is None:
        pytest.skip("vendored radix top-k is not built here")

    torch.manual_seed(0)
    for rows in (7, 56):
        logits = torch.randn(rows, 20480, device="cuda", dtype=torch.bfloat16)
        values, ids = selector._shard_topk(logits)
        want = torch.topk(logits.float(), 16, dim=-1).values
        got = torch.gather(logits.float(), 1, ids.long())
        assert sorted(got.flatten().tolist()) == sorted(want.flatten().tolist())
        torch.testing.assert_close(values.float(), got, atol=1e-2, rtol=0)


def _kernel_test_utils():
    helper = Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_no_row_count_compiles_the_radix_topk_after_the_probe() -> None:
    """The row count picks the radix kernel's chunking, so the probe compiles
    every chunking a call up to ``max_rows`` rows can take."""
    head = SimpleNamespace(weight=torch.zeros(1, device="cuda", dtype=torch.bfloat16))
    # Muse Spark's vocabulary shard at TP4; 96 rows reach every chunking.
    cols, max_rows = 202048 // 4, 96
    selector = _selector(head, 4, 16, max_rows, cols * 4)
    selector._radix_topk = selector._probe_radix_topk(cols)
    if selector._radix_topk is None:
        pytest.skip("vendored radix top-k is not built here")

    logits = torch.randn(max_rows, cols, device="cuda", dtype=torch.bfloat16)
    with _kernel_test_utils().assert_no_cute_compile():
        for rows in range(1, max_rows + 1):
            selector._shard_topk(logits[:rows])
        torch.cuda.synchronize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
