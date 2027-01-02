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


def test_output_slab_packs_request_ends_and_nan_flags_outside_broadcast(
    monkeypatch,
) -> None:
    backend = _backend("cpu")
    verify_words = base.verify_outputs_words(MAX_BS, MAX_N)
    assert backend._output_slab_buf.shape == (verify_words + 2 * MAX_BS,)
    assert backend._output_pack_buf.data_ptr() == backend._output_slab_buf.data_ptr()
    assert backend._output_pack_buf.numel() == verify_words

    ends = backend.request_ends_view(MAX_BS)
    flags = backend.nan_flags_view(MAX_BS)
    assert ends.data_ptr() == backend._output_slab_buf[verify_words:].data_ptr()
    assert (
        flags.data_ptr() == backend._output_slab_buf[verify_words + MAX_BS :].data_ptr()
    )

    sent = []
    monkeypatch.setattr(
        base.dist,
        "broadcast",
        lambda tensor, src, group: sent.append((tensor.data_ptr(), tensor.numel())),
    )
    backend._tp_pg = SimpleNamespace()
    backend._tp_src_global_rank = 0
    backend.broadcast_verify_outputs()
    # Broadcast sends ONLY the verify triple (not request_ends / nan_flags).
    assert sent == [(backend._output_pack_buf.data_ptr(), verify_words)]

    with pytest.raises(ValueError, match="out of range"):
        backend.request_ends_view(MAX_BS + 1)
    with pytest.raises(ValueError, match="out of range"):
        backend.nan_flags_view(MAX_BS + 1)


@pytest.mark.parametrize("index", range(4))
def test_packed_step_rejects_strided_aliases(index):
    backend = _backend("cpu")
    fields = [
        backend._predict_buf,
        backend._accept_length_buf,
        backend.request_ends_view(MAX_BS),
        backend.nan_flags_view(MAX_BS),
    ]
    views = [field[:2] for field in fields]
    views[index] = fields[index][:4:2]
    assert backend.copy_packed_step_outputs_d2h(*views) is None


def test_copy_packed_step_outputs_d2h_ring_reuse_and_retention() -> None:
    backend = _backend("cpu")
    bs, n = 2, 3
    tokens_dev = backend._predict_buf[: bs * n]
    lengths_dev = backend._accept_length_buf[:bs]
    ends_dev = backend.request_ends_view(MAX_BS)[:bs]
    flags_dev = backend.nan_flags_view(MAX_BS)[:bs]

    # Single packed copy with nan_flags enabled and disabled.
    tokens_dev.copy_(torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int32))
    lengths_dev.copy_(torch.tensor([3, 1], dtype=torch.int32))
    ends_dev.copy_(torch.tensor([0, 1], dtype=torch.int32))
    flags_dev.copy_(torch.tensor([1, 2], dtype=torch.int32))

    res_with_nan = backend.copy_packed_step_outputs_d2h(
        tokens_dev, lengths_dev, ends_dev, flags_dev
    )
    assert res_with_nan is not None
    t_cpu, l_cpu, e_cpu, f_cpu = res_with_nan
    assert t_cpu.tolist() == [10, 11, 12, 20, 21, 22]
    assert l_cpu.tolist() == [3, 1]
    assert e_cpu.tolist() == [0, 1]
    assert f_cpu is not None and f_cpu.tolist() == [1, 2]

    res_no_nan = backend.copy_packed_step_outputs_d2h(
        tokens_dev, lengths_dev, ends_dev, None
    )
    assert res_no_nan is not None
    assert res_no_nan[0].tolist() == [10, 11, 12, 20, 21, 22]
    assert res_no_nan[1].tolist() == [3, 1]
    assert res_no_nan[2].tolist() == [0, 1]
    assert res_no_nan[3] is None

    # Release references so ring slots become free; cycling past ring size must
    # reuse existing ring slot storage instead of allocating fresh buffers.
    del res_with_nan, res_no_nan, t_cpu, l_cpu, e_cpu, f_cpu
    ring_ptrs = {slot.buf.data_ptr() for slot in backend._d2h_ring}
    seen_ptrs = set()
    for step in range(base._D2H_RING_SLOTS * 3):
        tokens_dev.fill_(step)
        packed = backend.copy_packed_step_outputs_d2h(
            tokens_dev, lengths_dev, ends_dev, flags_dev
        )
        assert packed is not None
        assert packed[0].data_ptr() in ring_ptrs
        seen_ptrs.add(packed[0].data_ptr())
        assert packed[0].tolist() == [step] * (bs * n)
        del packed
    assert seen_ptrs == ring_ptrs

    # Retaining more live results than ring slots must never overwrite live
    # buffers: overflow falls back to fresh host allocations.
    retained = []
    for step in range(base._D2H_RING_SLOTS + 4):
        tokens_dev.fill_(100 + step)
        lengths_dev.fill_(step % n + 1)
        ends_dev.fill_(step % 2)
        flags_dev.fill_(step % 4)
        packed = backend.copy_packed_step_outputs_d2h(
            tokens_dev, lengths_dev, ends_dev, flags_dev
        )
        assert packed is not None
        retained.append((step, packed))
    for step, (t_c, l_c, e_c, f_c) in retained:
        assert t_c.tolist() == [100 + step] * (bs * n)
        assert l_c.tolist() == [step % n + 1] * bs
        assert e_c.tolist() == [step % 2] * bs
        assert f_c is not None and f_c.tolist() == [step % 4] * bs

    # Non-aliasing tensors cleanly return None for fallback.
    assert (
        backend.copy_packed_step_outputs_d2h(
            tokens_dev.clone(), lengths_dev, ends_dev, flags_dev
        )
        is None
    )
    assert (
        backend.copy_packed_step_outputs_d2h(
            tokens_dev, lengths_dev, ends_dev.clone(), flags_dev
        )
        is None
    )
    assert (
        backend.copy_packed_step_outputs_d2h(
            tokens_dev, lengths_dev, ends_dev, flags_dev.clone()
        )
        is None
    )
    assert (
        backend.copy_packed_step_outputs_d2h(
            tokens_dev[:0], lengths_dev[:0], ends_dev[:0], None
        )
        is None
    )


def test_pinned_ring_lease_survives_numpy_views_and_slices() -> None:
    """Dropping the returned torch.Tensors while a result_buffer() NumPy view or
    sub-slice is still alive must keep the ring slot pinned until all views drop."""
    import gc

    backend = _backend("cpu")
    bs, n = 2, 3
    tokens_dev = backend._predict_buf[: bs * n]
    lengths_dev = backend._accept_length_buf[:bs]
    ends_dev = backend.request_ends_view(MAX_BS)[:bs]
    flags_dev = backend.nan_flags_view(MAX_BS)[:bs]

    tokens_dev.copy_(torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32))
    lengths_dev.copy_(torch.tensor([3, 2], dtype=torch.int32))
    ends_dev.copy_(torch.tensor([0, 1], dtype=torch.int32))
    flags_dev.copy_(torch.tensor([0, 1], dtype=torch.int32))

    packed = backend.copy_packed_step_outputs_d2h(
        tokens_dev, lengths_dev, ends_dev, flags_dev
    )
    assert packed is not None
    slot = backend._d2h_ring[0]
    assert not slot.is_free()

    tokens_cpu, lengths_cpu, ends_cpu, nan_cpu = packed
    arr = tokens_cpu.numpy()
    sub_slice = lengths_cpu[:1]
    del packed, tokens_cpu, lengths_cpu, ends_cpu, nan_cpu
    gc.collect()
    assert not slot.is_free(), "ring slot recycled while NumPy view & slice were alive"

    del sub_slice
    gc.collect()
    assert not slot.is_free(), "ring slot recycled while NumPy view was alive"
    assert arr.tolist() == [1, 2, 3, 4, 5, 6]

    # Subsequent calls must skip slot 0 while arr is alive so arr stays intact.
    for step in range(base._D2H_RING_SLOTS + 2):
        tokens_dev.fill_(50 + step)
        other = backend.copy_packed_step_outputs_d2h(
            tokens_dev, lengths_dev, ends_dev, flags_dev
        )
        assert other is not None
        assert other[0].data_ptr() != slot.buf.data_ptr()
        del other
    assert arr.tolist() == [1, 2, 3, 4, 5, 6]

    del arr
    gc.collect()
    assert slot.is_free(), "ring slot must become free once all views drop"
