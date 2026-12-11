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

"""An eager decode worker must have built smaller QSA variants before serving."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import qsa_sparse_attention
from tokenspeed_kernel.ops.attention.qsa.metadata import QSASparseMetadata, QSAWorkspace
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import is_available
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.op import _cached_build


@pytest.mark.skipif(
    not current_platform().is_ppu or not is_available(), reason="requires PPU TileLang"
)
@pytest.mark.parametrize("query_width", [1, 3, 4])
@pytest.mark.parametrize("override", [None, "ppu_tilelang_sparse_qsa"])
def test_max_decode_batch_warms_reachable_tilelang_variants(
    query_width, override, monkeypatch
):
    from tilelang import tvm
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang import op
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import (
        get_optimal_configs,
    )

    batches = 256
    rows = batches * query_width
    q = torch.zeros((rows, 16, 256), dtype=torch.bfloat16, device="cuda")
    k = q.new_zeros((64, 2, 256), dtype=torch.float8_e4m3fn)
    v = torch.ones_like(k)
    slots = q.new_full((rows, 2051), -1, dtype=torch.int32)
    slots[:, :4] = torch.arange(8, 12, device=q.device)
    positions = (
        torch.arange(query_width, device=q.device, dtype=torch.int32).repeat(batches)
        + 3
    )
    owners = torch.arange(
        batches, device=q.device, dtype=torch.int32
    ).repeat_interleave(query_width)
    table = slots.new_ones((batches, 1))
    selected_blocks = slots.new_full((rows, 512), -1)
    selected_blocks[:, 0] = 0
    tail = torch.arange(4, 7, device=q.device)
    slots[:, -3:] = torch.where(tail <= positions[:, None], tail + 8, -1)
    lengths = slots.new_full((batches,), query_width + 3)
    workspace = QSAWorkspace()

    def run(batch):
        n = batch * query_width
        metadata = QSASparseMetadata(
            selected_blocks=selected_blocks[:n],
            block_table=table[:batch],
            token_to_request=owners[:n],
            query_positions=positions[:n],
            query_start_loc=tuple(range(0, n + 1, query_width)),
            page_size=8,
            block_size=4,
            workspace=workspace,
            seq_lens=lengths[:batch],
        )
        return qsa_sparse_attention(
            q[:n],
            k,
            v,
            slots[:n],
            max_seqlen_q=query_width,
            scale=1 / 16,
            k_scale=1.0,
            v_scale=1.0,
            metadata_capacity_rows=rows,
            solution=None,
            override=override,
            sparse_metadata=metadata,
        )

    launched = []
    original_attention = op.attention

    def track_launch(q, k, v, slots, **kwargs):
        cfg = get_optimal_configs(
            q.shape[1],
            k.shape[1],
            q.shape[0],
            k.dtype,
            queries_per_req=kwargs["queries_per_req"],
            slot_width=slots.shape[1],
        )
        out = original_attention(q, k, v, slots, **kwargs)
        launched.append(cfg)
        return out

    monkeypatch.setattr(op, "attention", track_launch)
    _cached_build.cache_clear()
    op._launched.clear()
    with kernel_warmup(enabled=True, decode_bounds=(batches, k.shape[0])):
        run(batches)
    # At full batch, a tile should reuse one request's keys without
    # pulling a neighbor's selection into the union.
    assert launched[-1].block_q == query_width
    warmed = _cached_build.cache_info().misses
    assert warmed > 1
    startup_configs = set(launched)
    assert len(startup_configs) > 1

    # Another layer executes its own max-batch forward, but startup must
    # reuse the executables it has already linked on this device.
    warm_launches = len(launched)
    with kernel_warmup(enabled=True, decode_bounds=(batches, k.shape[0])):
        run(batches)
    assert len(launched) == warm_launches + 1

    def forbid_host_link(self, *args, **kwargs):
        pytest.fail("QSA linked a native module after decode startup")

    monkeypatch.setattr(tvm.runtime.Executable, "export_library", forbid_host_link)
    for batch in (1, 8, 16, 32, 64, 128, 255):
        calls = len(launched)
        out = run(batch)
        torch.testing.assert_close(out, torch.ones_like(out), atol=0.01, rtol=0)
        assert len(launched) == calls + 1
        if query_width == 4 and batch in (32, 64):
            assert launched[-1].block_q == (2 if batch == 32 else 4)
        assert launched[-1] in startup_configs
        assert _cached_build.cache_info().misses == warmed
