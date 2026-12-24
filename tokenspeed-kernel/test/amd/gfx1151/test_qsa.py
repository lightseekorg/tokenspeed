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

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_sparse_attention,
    select_qsa_sparse_attention_kernel,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_warmup_covers, recorded_triton_launches

_RDNA35 = current_platform().is_amd and current_platform().arch_version == ArchVersion(
    11, 5
)
_NAME = "gluon_qsa_sparse_attention_gfx1151"
_MERGE = "gluon_qsa_sparse_attention_merge_gfx1151"


def _inputs(rows, group, width, *, dim, cache_dtype):
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        (rows, 2 * group, dim), generator=generator, device="cuda"
    ).bfloat16()
    k, v = torch.randn((2, 256, 2, dim), generator=generator, device="cuda").to(
        cache_dtype
    )
    k[0] = v[0] = float("nan")
    slots = torch.randint(
        1, 256, (rows, width + 2), generator=generator, device="cuda", dtype=torch.int32
    )[:, :width]
    slots[:, 7] = 0
    slots[:, 32:96] = -1
    slots[-1] = -1
    return q, k, v, slots


def _apply(data, *, solution, override):
    return qsa_sparse_attention(
        *data,
        scale=0.0625,
        max_seqlen_q=None,
        metadata_capacity_rows=None,
        k_scale=0.75,
        v_scale=1.25,
        override=override,
        solution=solution,
        sparse_metadata=None,
    )


@pytest.mark.skipif(not current_platform().is_amd, reason="AMD QSA selection")
@pytest.mark.parametrize(
    ("group", "dim", "cache_dtype"),
    [
        (8, 256, torch.bfloat16),
        (17, 256, torch.bfloat16),
        (8, 128, torch.bfloat16),
        (8, 256, torch.float8_e4m3fn),
    ],
)
def test_qsa_dispatch(group, dim, cache_dtype):
    data = _inputs(2, group, 2051, dim=dim, cache_dtype=cache_dtype)

    def pick(solution, override):
        return select_qsa_sparse_attention_kernel(
            *data,
            max_seqlen_q=2,
            scale=0.0625,
            k_scale=None,
            v_scale=None,
            solution=solution,
            override=override,
            sparse_metadata=None,
        ).name

    eligible = _RDNA35 and group <= 16 and dim == 256 and cache_dtype == torch.bfloat16
    assert (pick(None, None) == _NAME) == eligible
    assert pick("triton", None) == "triton_qsa_sparse_attention"
    assert pick(None, "triton") == "triton_qsa_sparse_attention"
    if eligible:
        assert pick("gluon", None) == _NAME
        assert pick(None, _NAME) == _NAME
    else:
        with pytest.raises(ValueError, match="gfx1151 QSA"):
            _apply(data, solution=None, override=_NAME)


@pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")
def test_qsa_launcher_rejects_wrong_geometry():
    from tokenspeed_kernel_amd.ops.gfx1151.qsa import (
        launch_gluon_qsa_sparse_attention_gfx1151,
    )

    q, k, v, slots = _inputs(2, 17, 64, dim=256, cache_dtype=torch.bfloat16)
    partial = q.new_empty((2, 32, 2, 256), dtype=torch.float32)
    lse = partial.new_empty((2, 32, 2))

    def launch(q, slots, partial):
        launch_gluon_qsa_sparse_attention_gfx1151(
            q,
            k,
            v,
            slots,
            q.new_empty(q.shape),
            partial,
            lse,
            scale_log2=1.0,
            k_scale=1.0,
            v_scale=1.0,
            num_splits=2,
            max_splits=16,
            split_len=32,
        )

    with pytest.raises(ValueError, match="16 query heads"):
        launch(q, slots, partial)
    q = q[:, :32]
    with pytest.raises(ValueError, match="slot rows"):
        launch(q, slots[:, ::2], partial)
    with pytest.raises(ValueError, match="split outputs"):
        launch(q, slots, partial[:1])


@pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")
@pytest.mark.parametrize(
    ("rows", "group", "width"), [(2, 8, 2051), (128, 3, 129), (512, 16, 131)]
)
def test_qsa_replay_changes_selected_tiles(rows, group, width):
    data = _inputs(rows, group, width, dim=256, cache_dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with recorded_triton_launches() as launches:
            eager = _apply(data, solution=None, override=None)
        assert _NAME in launches
        assert (_MERGE in launches) == (rows < 256)
        assert "_triton_qsa_sparse_attention_merge_kernel" not in launches
        torch.testing.assert_close(
            eager, _apply(data, solution="triton", override=None), atol=0, rtol=0
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = _apply(data, solution=None, override=None)
        slots = data[-1]
        for start in (0, 32, width - 1, None):
            slots.fill_(-1)
            if start is not None:
                slots[:, start : start + 3] = 19
            graph.replay()
            torch.testing.assert_close(
                result, _apply(data, solution="triton", override=None), atol=0, rtol=0
            )
            if start is None:
                assert result.count_nonzero() == 0


@pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")
@pytest.mark.parametrize("width", [2051, 8195])
def test_qsa_reuses_specializations(width):
    from tokenspeed_kernel_amd.ops.gfx1151.qsa import (
        gluon_qsa_sparse_attention_gfx1151,
        gluon_qsa_sparse_attention_merge_gfx1151,
    )

    q, k, v, slots = _inputs(512, 8, width, dim=256, cache_dtype=torch.bfloat16)

    def run(rows):
        return _apply((q[:rows], k, v, slots[:rows]), solution=None, override=None)

    def warm():
        # Exercise both the split and single-pass paths. At width 8195,
        # one row uses 16 splits and 32 rows use eight.
        run(1)
        run(512)

    assert_warmup_covers(
        [gluon_qsa_sparse_attention_gfx1151, gluon_qsa_sparse_attention_merge_gfx1151],
        warm,
        run,
        (3, 8, 17, 32, 40, 100, 128, 255, 257, 511),
    )


@pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")
def test_qsa_large_cache_slot():
    # The final slot starts at element 2**31. Only that slot and the finite
    # masked-read row need initialization.
    last = 2**31 // 256
    cache = torch.empty((last + 1, 1, 256), device="cuda", dtype=torch.bfloat16)
    cache[1].zero_()
    cache[last].fill_(3)
    q = torch.zeros((1, 8, 256), device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([[last, -1]], device="cuda", dtype=torch.int32)
    actual = _apply((q, cache, cache, slots), solution=None, override=None)
    torch.testing.assert_close(actual, torch.full_like(q, 3.75), atol=0, rtol=0)


@pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")
def test_qsa_strided_views_and_empty_selection():
    q, k, v, slots = _inputs(3, 8, 2051, dim=256, cache_dtype=torch.bfloat16)
    q = torch.stack((q, q), dim=2)[:, :, 0]
    # The two views have different capacities and head strides.
    v = torch.cat((v, v), dim=0)
    k = torch.stack((k, k), dim=2)[:, :, 0]
    data = q, k, v, slots.long()
    torch.testing.assert_close(
        _apply(data, solution=None, override=None),
        _apply(data, solution="triton", override=None),
        atol=0,
        rtol=0,
    )
    empty = _apply((q, k, v, slots[:, :0]), solution=None, override=None)
    torch.testing.assert_close(empty, torch.zeros_like(q), atol=0, rtol=0)


def _release_resume():
    import gc

    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        q, k, v, slots = _inputs(256, 8, 257, dim=256, cache_dtype=torch.bfloat16)
    snapshots = [(t, t.data_ptr(), t.cpu()) for t in (q, k, v, slots)]
    # Two KV heads. Grow the split workspace, switch to one pass, then reuse it.
    for rows in (1, 16, 256, 1):
        data = q[:rows], k, v, slots[:rows]
        expected = _apply(data, solution="triton", override=None).cpu()
        with recorded_triton_launches() as launches:
            actual = _apply(data, solution=None, override=None).cpu()
        assert _NAME in launches
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert not any(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        saver.resume(tag="weights")
        for tensor, address, saved in snapshots:
            assert tensor.data_ptr() == address
            torch.testing.assert_close(
                tensor.cpu(), saved, rtol=0, atol=0, equal_nan=True
            )
        actual = _apply(data, solution=None, override=None).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")
def test_qsa_release_resume():
    import subprocess
    import sys
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    source = (
        "import runpy, sys; "
        f"sys.path.insert(0, {str(path.parents[2])!r}); "
        f"runpy.run_path({str(path)!r})['_release_resume']()"
    )
    with memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=300)


@pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")
def test_qsa_unsigned_partial_tile():
    # Keep slot 255 addressable so a wrapped padding value fails numerically.
    q = torch.zeros((1, 8, 256), device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros((256, 1, 256), device="cuda", dtype=torch.bfloat16)
    cache[2].fill_(3)
    slots = torch.tensor([[2]], device="cuda", dtype=torch.uint8)
    actual = _apply((q, cache, cache, slots), solution=None, override=None)
    torch.testing.assert_close(actual, torch.full_like(q, 3.75), rtol=0, atol=0)
