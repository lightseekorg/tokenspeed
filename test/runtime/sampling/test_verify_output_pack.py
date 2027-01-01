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

"""The verify-output triple lives in one buffer and syncs with one broadcast."""

from __future__ import annotations

from test.runtime.sampling.proposal_fixtures import point_proposals
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends import base
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

MAX_BS, MAX_N = 4, 6


def _backend(
    device: str, max_bs: int = MAX_BS, max_n: int = MAX_N
) -> GreedySamplingBackend:
    return GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=max_bs,
            max_draft_tokens_per_req=max_n,
            max_req_pool_size=8,
            vocab_size=64,
            device=torch.device(device),
            enable_packed_verify=False,
        )
    )


def _pack_regions(backend) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pack = backend._output_pack_buf
    predict_max = backend._predict_max
    return (
        pack[:predict_max],
        pack[predict_max : predict_max + MAX_BS],
        pack[predict_max + MAX_BS :],
    )


def test_verify_outputs_are_carved_from_one_packed_buffer() -> None:
    backend = _backend("cpu")
    assert backend._predict_max == MAX_BS * MAX_N
    assert backend._output_pack_buf.shape == (2 * MAX_BS * MAX_N + MAX_BS,)
    predict, lengths, index = _pack_regions(backend)
    for view, region in (
        (backend._predict_buf, predict),
        (backend._accept_length_buf, lengths),
        (backend._accept_index_buf, index),
    ):
        assert view.data_ptr() == region.data_ptr() and view.shape == region.shape
    # Re-carving for a padded batch keeps the layout and the aliases.
    backend._allocate_verify_outputs(2 * MAX_BS, MAX_N)
    assert backend._output_pack_buf.shape == (4 * MAX_BS * MAX_N + 2 * MAX_BS,)
    assert backend._accept_index_buf.shape == (2 * MAX_BS * MAX_N,)
    assert (
        backend._accept_length_buf.data_ptr()
        == backend._output_pack_buf[2 * MAX_BS * MAX_N :].data_ptr()
    )


@pytest.mark.parametrize(("max_bs", "max_n"), [(4, 6), (1, 8), (2, 1), (3, 8)])
def test_request_ends_follow_the_pack_on_16_bytes(max_bs, max_n) -> None:
    """Outside what the broadcast sends, and aligned as in the startup warmup."""
    backend = _backend("cpu", max_bs, max_n)
    pack = backend._output_pack_buf
    ends = backend.request_ends_buf
    assert pack.shape == (2 * max_bs * max_n + max_bs,)
    assert ends.shape == (max_bs,)
    assert ends.data_ptr() % 16 == 0
    gap = ends.data_ptr() - (pack.data_ptr() + pack.numel() * pack.itemsize)
    assert 0 <= gap < 16


def test_broadcast_verify_outputs_sends_the_whole_pack_once(monkeypatch) -> None:
    backend = _backend("cpu")
    calls = []
    monkeypatch.setattr(
        base.dist,
        "broadcast",
        lambda tensor, src, group: calls.append(
            (tensor.data_ptr(), tensor.numel(), src, group)
        ),
    )
    backend.broadcast_verify_outputs()
    assert calls == []
    backend._tp_pg = group = SimpleNamespace()
    backend._tp_src_global_rank = 3
    backend.broadcast_verify_outputs()
    pack = backend._output_pack_buf
    assert calls == [(pack.data_ptr(), pack.numel(), 3, group)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="verify kernels need CUDA")
def test_verify_lands_all_three_outputs_in_the_pack(monkeypatch) -> None:
    backend = _backend("cuda")
    sent = []
    monkeypatch.setattr(
        base.dist, "broadcast", lambda tensor, src, group: sent.append(tensor)
    )
    backend._tp_pg = SimpleNamespace()
    backend._tp_src_global_rank = 0
    bs, n = 2, 3
    logits = torch.full((bs * n, 64), -1.0, device="cuda")
    logits[torch.arange(bs * n), torch.arange(bs * n) + 10] = 5.0
    # Row 0's drafts match the target at every step; row 1's second draft does not.
    candidates = torch.tensor([[7, 10, 11], [8, 13, 9]], device="cuda")
    slots = torch.arange(bs, device="cuda")
    predict, lengths = backend.verify(
        LogitsProcessorOutput(next_token_logits=logits),
        SamplingBatchInfo(
            vocab_mask=None,
            req_pool_indices=slots,
            draft_probs=point_proposals(slots, candidates, 8, 64),
        ),
        candidates,
        tree=None,
    )
    _, _, index = _pack_regions(backend)
    assert predict.data_ptr() == backend._output_pack_buf.data_ptr()
    assert lengths.data_ptr() == backend._accept_length_buf.data_ptr()
    assert predict.tolist() == [10, 11, 12, 13, 14, 0]
    assert lengths.tolist() == [3, 2]
    # accept_index is an offset table into the flat predict rows.
    assert index[: bs * n].view(bs, n).tolist() == [[0, 1, 2], [3, 4, -1]]
    assert len(sent) == 1 and sent[0].data_ptr() == backend._output_pack_buf.data_ptr()
