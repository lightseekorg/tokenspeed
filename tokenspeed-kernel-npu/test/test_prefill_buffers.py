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

"""CPU transport contracts; only device kernels and collectives are replaced."""

import importlib
import sys
from types import ModuleType

from typing import NamedTuple

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.attention.ascend_qcp_prefill_workspace import (
    AscendQCPPrefillWorkspaceLayout,
)


class _KVGeometry(NamedTuple):
    dtype: torch.dtype
    kv_width: int
    kv_words: int
    lane_block: int
    run_block: int


def kv_geometry(plane):
    if plane.dtype == torch.bfloat16:
        return _KVGeometry(torch.bfloat16, 576, 576, 1024, 32768)
    if plane.dtype == torch.int8:
        return _KVGeometry(torch.int8, 672, 336, 512, 16384)
    raise ValueError(f"Prefill requires BF16 or C8 INT8 kv_cache, got {plane.dtype}")


def pack_current(kv, index, packet):
    geom = kv_geometry(kv)
    kv_words = kv.contiguous().view(torch.bfloat16).view(-1, geom.kv_words)
    if index is None:
        packet.copy_(kv.view(-1, geom.kv_width))
    else:
        index = index.view(-1, 128)
        packet.copy_(torch.cat((index, kv_words), dim=1))


def gather_history(kv, index, slots, send_kv, send_index):
    geom = kv_geometry(kv)
    send_kv.copy_(kv.view(-1, geom.kv_width)[slots])
    if index is not None:
        send_index.copy_(index.view(-1, 128)[slots])


@pytest.fixture
def transport_class(monkeypatch):
    npu = ModuleType("torch_npu")
    npu.distributed = ModuleType("torch_npu.distributed")
    device = ModuleType("torch.npu")
    device.is_available = lambda: False
    device.synchronize = lambda device: None
    monkeypatch.setattr(torch, "npu", device, raising=False)
    kernels = ModuleType("tokenspeed_kernel_npu.ops._qcp_prefill_transport")
    kernels.kv_geometry = kv_geometry
    kernels.pack_current = pack_current
    kernels.gather_history = gather_history
    # Device store/owner mapping is exercised by test_mla_cp_transport on NPUs.
    kernels.store_current = lambda *args, **kwargs: None
    for module in (npu, kernels):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delitem(
        sys.modules, "tokenspeed_kernel_npu.ops.qcp_prefill", raising=False
    )
    module = importlib.import_module("tokenspeed_kernel_npu.ops.qcp_prefill")
    yield module.AscendQCPPrefillTransport, npu.distributed
    monkeypatch.delitem(sys.modules, module.__name__, raising=False)


def payload(rows, width, seed, dtype=torch.bfloat16):
    if dtype == torch.int8:
        return torch.randint(
            -128,
            128,
            (rows, width),
            generator=torch.Generator().manual_seed(seed),
            dtype=torch.int8,
        )
    return torch.randint(
        -32768,
        32768,
        (rows, width),
        generator=torch.Generator().manual_seed(seed),
        dtype=torch.int16,
    ).view(torch.bfloat16)


def exact(actual, expected):
    view_dtype = torch.int8 if actual.dtype == torch.int8 else torch.int16
    torch.testing.assert_close(
        actual.contiguous().view(view_dtype),
        expected.contiguous().view(view_dtype),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("degree,rank", [(1, 0), (2, 1), (8, 0), (8, 7)])
@pytest.mark.parametrize("has_index", [False, True])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.int8])
def test_growing_history_reuses_one_allocation_without_stale_bytes(
    transport_class,
    monkeypatch,
    degree,
    rank,
    has_index,
    kv_dtype,
):
    cls, collectives = transport_class
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(
        dist, "get_process_group_ranks", lambda group: list(range(degree))
    )
    kv_width = 576 if kv_dtype == torch.bfloat16 else 672
    kv_words = 576 if kv_dtype == torch.bfloat16 else 336
    cache = [payload(512, kv_width, 100 + owner, kv_dtype) for owner in range(degree)]
    index = (
        [payload(512, 128, 200 + owner) for owner in range(degree)]
        if has_index
        else None
    )
    runtime = cls(
        cache[rank],
        index[rank] if has_index else None,
        ranks=tuple(range(degree)),
        history_group=object(),
        layout=AscendQCPPrefillWorkspaceLayout(
            current_capacity=129,
            history_capacity=256 * degree,
            null_rows=128,
            degree=degree,
            has_index=has_index,
            kv_row_bytes=kv_words * 2,
        ),
    )
    allocation = runtime._storage.data_ptr()
    allocated_bytes = runtime.workspace_bytes
    for history in (128, 256, 128):
        # Uneven pages: one owner can hold the entire batch's history.
        counts = tuple(history if owner == 0 else 0 for owner in range(degree))
        pieces = []
        for owner, count in enumerate(counts):
            kv = cache[owner][128 : 128 + count].view(torch.bfloat16)
            pieces.append(
                torch.cat((index[owner][128 : 128 + count], kv), 1) if has_index else kv
            )

        def gather(*, output, input, output_split_sizes, group):
            columns = (
                slice(-kv_words, None) if output.shape[1] == kv_words else slice(0, 128)
            )
            exact(input, pieces[rank][:, columns])
            output.copy_(torch.cat(pieces)[:, columns])

        monkeypatch.setattr(
            collectives, "all_gather_into_tensor_uneven", gather, raising=False
        )
        options = dict(
            total_rows=129,
            has_history=True,
            history_slots=torch.arange(128, 128 + counts[rank]),
            history_counts=counts,
        )
        kv, index_k = runtime.gather_history(
            cache[rank], index[rank] if has_index else None, **options
        )
        pointer = kv.data_ptr()
        kv, index_k = runtime.gather_history(
            cache[rank], index[rank] if has_index else None, **options
        )
        assert kv.data_ptr() == pointer
        assert kv.dtype == kv_dtype
        assert kv.shape[-1] == kv_width
        exact(
            kv[128 : 128 + history],
            pieces[0][:, -kv_words:].contiguous().view(kv_dtype),
        )
        if has_index:
            exact(index_k[128 : 128 + history], pieces[0][:, :128])
            assert torch.count_nonzero(index_k[:128]) == 0
        assert torch.count_nonzero(kv[:128]) == 0
        assert runtime.workspace_bytes == allocated_bytes
        assert runtime._storage.data_ptr() == allocation


def test_prefill_refuses_batch_over_capacity_before_writing(
    transport_class, monkeypatch
):
    cls, _ = transport_class
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    cache = payload(512, 576, 1)
    runtime = cls(
        cache,
        None,
        ranks=(0,),
        history_group=None,
        layout=AscendQCPPrefillWorkspaceLayout(
            current_capacity=128,
            history_capacity=128,
            null_rows=128,
            degree=1,
            has_index=False,
        ),
    )
    runtime._storage.fill_(7)
    before = runtime._storage.clone()
    with pytest.raises(ValueError, match="capacity"):
        runtime.gather_history(
            cache,
            None,
            total_rows=1,
            has_history=True,
            history_slots=torch.arange(256),
            history_counts=(256,),
        )
    exact(runtime._storage, before)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.int8])
def test_gather_current_without_index_bypasses_pack_current(
    transport_class, monkeypatch, kv_dtype
):
    cls, collectives = transport_class
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0, 1])
    kv_width = 576 if kv_dtype == torch.bfloat16 else 672
    kv_words = 576 if kv_dtype == torch.bfloat16 else 336
    dtype_label = "BF16" if kv_dtype == torch.bfloat16 else "C8 INT8"
    cache = payload(256, kv_width, 11, kv_dtype)
    runtime = cls(
        cache,
        None,
        ranks=(0, 1),
        history_group=object(),
        layout=AscendQCPPrefillWorkspaceLayout(
            current_capacity=64,
            history_capacity=128,
            null_rows=128,
            degree=2,
            has_index=False,
            kv_row_bytes=kv_words * 2,
        ),
    )
    qcp_mod = sys.modules[cls.__module__]

    def fail_pack(*_args, **_kwargs):
        raise AssertionError("pack_current must not run when index is None")

    monkeypatch.setattr(qcp_mod, "pack_current", fail_pack)
    cur = payload(16, kv_width, 12, kv_dtype)
    seen = {}

    def fake_gather(*, output, input, output_split_sizes, group):
        seen["ptr"] = input.data_ptr()
        seen["splits"] = list(output_split_sizes)
        start = output_split_sizes[0]
        output[:start].zero_()
        if output_split_sizes[1]:
            output[start : start + output_split_sizes[1]].copy_(input)

    monkeypatch.setattr(
        collectives, "all_gather_into_tensor_uneven", fake_gather, raising=False
    )
    out = runtime.gather_current(cur, None, row_counts=(16, 16))
    assert seen["ptr"] == cur.data_ptr()
    assert seen["splits"] == [16, 16]
    assert runtime.peak_buffer_bytes == 32 * kv_words * 2
    assert out.dtype == kv_dtype
    exact(out[16:], cur)

    # Zero-local-row rank sends an empty (0, kv_width) tensor directly without packing.
    empty_cur = torch.empty((0, kv_width), dtype=kv_dtype)
    seen.clear()
    out_empty = runtime.gather_current(empty_cur, None, row_counts=(16, 0))
    assert seen["ptr"] == empty_cur.data_ptr()
    assert seen["splits"] == [16, 0]
    assert out_empty.shape == (16, kv_width)
    assert out_empty.dtype == kv_dtype

    # Multi-rank stage_history_send -> exchange_history runs the collective from send_kv.
    seen.clear()
    staged2 = runtime.stage_history_send(
        cache,
        None,
        total_rows=16,
        has_history=True,
        history_slots=torch.arange(128, 144),
        history_counts=(16, 16),
    )
    assert isinstance(staged2, qcp_mod.StagedHistory)
    assert seen == {}
    kv_ex2, idx_ex2 = runtime.exchange_history(staged2)
    assert idx_ex2 is None
    assert seen["ptr"] == staged2.send_kv.data_ptr()
    assert seen["splits"] == [16, 16]
    exact(kv_ex2[128 + 16 : 128 + 32], cache[128:144])

    with pytest.raises(ValueError, match=f"contiguous {dtype_label}"):
        runtime.gather_current(cur.float(), None, row_counts=(16, 16))

    # degree == 1 bypasses workspace completely and returns a view aliasing cur.
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    rt1 = cls(
        cache,
        None,
        ranks=(0,),
        history_group=None,
        layout=AscendQCPPrefillWorkspaceLayout(
            current_capacity=64,
            history_capacity=128,
            null_rows=128,
            degree=1,
            has_index=False,
            kv_row_bytes=kv_words * 2,
        ),
    )
    out1 = rt1.gather_current(cur, None, row_counts=(16,))
    assert out1.data_ptr() == cur.data_ptr()
    assert rt1.peak_buffer_bytes == 0
    staged = rt1.stage_history_send(
        cache,
        None,
        total_rows=16,
        has_history=True,
        history_slots=torch.arange(128, 144),
        history_counts=(16,),
    )
    assert isinstance(staged, qcp_mod.StagedHistory)
    assert staged.history_counts == (16,)
    kv_ex, idx_ex = rt1.exchange_history(staged)
    assert idx_ex is None
    exact(kv_ex[128:144], cache[128:144])


def test_prefill_rejects_mismatched_kv_row_bytes(transport_class, monkeypatch):
    cls, _ = transport_class
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    c8_cache = payload(256, 672, 21, torch.int8)
    with pytest.raises(ValueError, match="match cache owners, dtype and planes"):
        cls(
            c8_cache,
            None,
            ranks=(0,),
            history_group=None,
            layout=AscendQCPPrefillWorkspaceLayout(
                current_capacity=64,
                history_capacity=128,
                null_rows=128,
                degree=1,
                has_index=False,
            ),
        )
    with pytest.raises(ValueError, match="1152 .* or 672"):
        AscendQCPPrefillWorkspaceLayout(
            current_capacity=64,
            history_capacity=128,
            null_rows=128,
            degree=1,
            has_index=False,
            kv_row_bytes=608,
        )
