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

"""The CuTe DSL DeepSelect-style selector against torch.topk on Hopper."""

import gc

import pytest
import torch
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_platform().is_hopper,
    reason="requires an NVIDIA Hopper GPU",
)

deep_select = pytest.importorskip(
    "tokenspeed_kernel.ops.attention.dsa._cute_dsl.deep_select"
)


def _scores(rows, width, distribution, generator):
    device = torch.device("cuda")
    if distribution == "randn":
        values = torch.randn((rows, width), device=device, generator=generator)
    elif distribution == "ties":
        values = torch.randint(0, 8, (rows, width), device=device, generator=generator)
        values = values.float()
    elif distribution == "ascending":
        values = torch.arange(width, device=device).float().repeat(rows, 1)
    elif distribution == "descending":
        values = -torch.arange(width, device=device).float().repeat(rows, 1)
    elif distribution == "masked":
        values = torch.randn((rows, width), device=device, generator=generator)
        values[:, ::3] = -torch.inf
    else:
        raise ValueError(distribution)
    # Rows are padded to the load granularity with NaN, which must never leak.
    padded = -(-width // deep_select.SCORE_ALIGNMENT) * deep_select.SCORE_ALIGNMENT
    storage = torch.full((rows, padded), torch.nan, device=device)
    storage[:, :width] = values
    return storage[:, :width]


def _check_row(scores, end, topk, indices, values, *, sorted_index: bool):
    if end <= topk:
        assert indices.tolist() == list(range(end)) + [-1] * (topk - end)
        if values is not None:
            torch.testing.assert_close(values[:end], scores[:end], atol=0, rtol=0)
            assert (values[end:] == -torch.inf).all()
        return
    assert indices.min() >= 0 and indices.max() < end
    assert indices.unique().numel() == topk
    if sorted_index:
        assert (indices[1:] > indices[:-1]).all()
    gathered = scores[indices.long()]
    if values is not None:
        torch.testing.assert_close(values, gathered, atol=0, rtol=0)
    reference = torch.topk(scores[:end], topk).values
    chosen = gathered.sort(descending=True).values
    torch.testing.assert_close(chosen, reference, atol=0, rtol=0, equal_nan=True)


def _select(
    scores,
    ends,
    topk,
    cluster_size,
    *,
    sorted_index: bool = False,
    return_values: bool = True,
    **kwargs,
):
    return deep_select.deepselect_topk(
        scores,
        ends,
        topk,
        capacity=deep_select.capacity_for(topk),
        cluster_size=cluster_size,
        sorted_index=sorted_index,
        return_values=return_values,
        **kwargs,
    )


@pytest.mark.parametrize("cluster_size", [1, 8])
@pytest.mark.parametrize("topk", [512, 1024, 2048, 4096])
@pytest.mark.parametrize(
    "width", [1000, 4096, 8192, 8193, 12000, 40000, 65536, 131072 + 777]
)
@pytest.mark.parametrize(
    "distribution", ["randn", "ties", "ascending", "descending", "masked"]
)
def test_selects_the_top_values(width, topk, cluster_size, distribution):
    if cluster_size not in deep_select.cluster_sizes_for(
        deep_select.capacity_for(topk)
    ):
        pytest.skip("cluster does not fit the candidate buffer for this topk")
    generator = torch.Generator(device="cuda").manual_seed(width * 7 + topk)
    rows = 3
    scores = _scores(rows, width, distribution, generator)
    ends = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices, values = _select(scores, ends, topk, cluster_size)
    torch.cuda.synchronize()
    for row in range(rows):
        _check_row(
            scores[row], width, topk, indices[row], values[row], sorted_index=False
        )


@pytest.mark.parametrize("cluster_size", [1, 2])
@pytest.mark.parametrize("width", [4097, 8192, 16385, 32768, 65537])
@pytest.mark.parametrize("sorted_index", [False, True])
def test_capacity_4096_clusters_and_partial_tail(cluster_size, width, sorted_index):
    generator = torch.Generator(device="cuda").manual_seed(width + cluster_size)
    rows = 3
    scores = _scores(rows, width, "randn", generator)
    ends = torch.tensor([width, width - 1, 3000], dtype=torch.int32, device="cuda")
    indices, values = _select(
        scores,
        ends,
        4096,
        cluster_size,
        sorted_index=sorted_index,
        return_values=True,
    )
    torch.cuda.synchronize()
    for row in range(rows):
        _check_row(
            scores[row],
            int(ends[row]),
            4096,
            indices[row],
            values[row],
            sorted_index=sorted_index,
        )


@pytest.mark.parametrize(
    "topk,cluster_size", [(512, 1), (1000, 4), (2048, 2), (4096, 1), (4096, 2)]
)
@pytest.mark.parametrize("width", [3000, 8192, 16384, 32768, 65535, 65536, 70000])
@pytest.mark.parametrize("return_values", [True, False])
def test_sorted_index_orders_winners_ascending(
    topk, cluster_size, width, return_values
):
    generator = torch.Generator(device="cuda").manual_seed(width * 3 + topk)
    rows = 3
    scores = _scores(rows, width, "randn", generator)
    scores[1] = _scores(1, width, "ties", generator)[0]
    ends = torch.tensor(
        [width, width, min(width, topk // 2)], dtype=torch.int32, device="cuda"
    )
    indices, values = _select(
        scores,
        ends,
        topk,
        cluster_size,
        sorted_index=True,
        return_values=return_values,
    )
    torch.cuda.synchronize()
    if return_values:
        assert values is not None
    else:
        assert values is None
    for row in range(rows):
        _check_row(
            scores[row],
            int(ends[row]),
            topk,
            indices[row],
            None if values is None else values[row],
            sorted_index=True,
        )


@pytest.mark.parametrize("return_values", [True, False])
def test_sorted_index_radix_fallback_past_bitmap_capacity(return_values):
    # Width past incoming_slots * 64 (> 782,336 for capacity=1024) routes to
    # the host-dispatched 8-bit LSD radix sort kernel.
    width = deep_select.bitmap_max_width_for(1024) + 4096
    generator = torch.Generator(device="cuda").manual_seed(31)
    scores = _scores(2, width, "randn", generator)
    scores[1, : width - 500] = torch.nan
    ends = torch.full((2,), width, dtype=torch.int32, device="cuda")
    indices, values = _select(
        scores,
        ends,
        1000,
        1,
        sorted_index=True,
        return_values=return_values,
    )
    torch.cuda.synchronize()
    _check_row(
        scores[0],
        width,
        1000,
        indices[0],
        None if values is None else values[0],
        sorted_index=True,
    )
    # Row 1 has only 500 finite entries: sorted ascending then 500 trailing -1s.
    row1 = indices[1]
    assert (row1[:500] >= width - 500).all()
    assert (row1[1:500] > row1[:499]).all()
    assert (row1[500:] == -1).all()
    if return_values:
        assert values is not None
        torch.testing.assert_close(
            values[1, :500], scores[1, row1[:500].long()], atol=0, rtol=0
        )
        assert (values[1, 500:] == -torch.inf).all()
    else:
        assert values is None


@pytest.mark.parametrize("cluster_size", [1, 2, 4, 8])
def test_ragged_ends_and_shortcut_rows(cluster_size):
    generator = torch.Generator(device="cuda").manual_seed(11)
    width = 131072
    scores = _scores(6, width, "randn", generator)
    # Below topk, exactly topk, one above, one init window, tail-only splits,
    # and the full row.
    ends = torch.tensor(
        [100, 512, 513, 8192, 8193, width], dtype=torch.int32, device="cuda"
    )
    indices, values = _select(scores, ends, 512, cluster_size)
    torch.cuda.synchronize()
    for row in range(6):
        _check_row(
            scores[row],
            int(ends[row]),
            512,
            indices[row],
            values[row],
            sorted_index=False,
        )


@pytest.mark.parametrize("cluster_size", [1, 8])
@pytest.mark.parametrize("sorted_index", [False, True])
def test_nan_entries_are_never_selected(cluster_size, sorted_index):
    width = 65536
    scores = _scores(3, width, "randn", torch.Generator(device="cuda").manual_seed(3))
    # Row 0 spreads NaN over the scanned segments (5, 15000) and the init
    # window's tail, where a positive quiet NaN would sort above +inf if its
    # key were not sanitized.
    nan_positions = (5, 15000, width - 1, width - 4096)
    for position in nan_positions:
        scores[0, position] = torch.nan
    # Row 1 holds nothing but NaN, so every slot must be a placeholder.
    scores[1] = torch.nan
    # Row 2 leaves only 200 finite entries (< topk=512).
    scores[2, :-200] = torch.nan
    ends = torch.full((3,), width, dtype=torch.int32, device="cuda")
    indices, values = _select(
        scores, ends, 512, cluster_size, sorted_index=sorted_index
    )
    torch.cuda.synchronize()
    picked = indices[0]
    assert not any(position in picked.tolist() for position in nan_positions)
    valid = picked[picked >= 0]
    assert not torch.isnan(scores[0, valid.long()]).any()
    assert not torch.isnan(values[0]).any()
    assert (values[0][picked < 0] == -torch.inf).all()
    if sorted_index:
        assert (picked[1:] > picked[:-1]).all()
    assert (indices[1] == -1).all()
    assert (values[1] == -torch.inf).all()
    if sorted_index:
        assert (indices[2, :200] >= width - 200).all()
        assert (indices[2, 1:200] > indices[2, :199]).all()
        assert (indices[2, 200:] == -1).all()
        assert (values[2, 200:] == -torch.inf).all()


@pytest.mark.parametrize("return_values", [True, False])
def test_shortcut_rows_replace_nan_with_placeholders(return_values):
    scores = _scores(2, 4096, "randn", torch.Generator(device="cuda").manual_seed(7))
    scores[0, 7] = torch.nan
    scores[0, 42] = torch.nan
    scores[1, :100] = torch.nan
    ends = torch.tensor([100, 100], dtype=torch.int32, device="cuda")

    # Unsorted shortcut leaves NaN placeholders in place.
    idx_unsorted, val_unsorted = _select(
        scores, ends, 512, 1, sorted_index=False, return_values=return_values
    )
    # Sorted shortcut compacts finite entries ascending and pushes -1 to the tail.
    idx_sorted, val_sorted = _select(
        scores, ends, 512, 1, sorted_index=True, return_values=return_values
    )
    torch.cuda.synchronize()

    expected_unsorted = list(range(100))
    expected_unsorted[7] = -1
    expected_unsorted[42] = -1
    assert idx_unsorted[0].tolist() == expected_unsorted + [-1] * 412
    assert (idx_unsorted[1] == -1).all()

    kept = [i for i in range(100) if i not in (7, 42)]
    assert idx_sorted[0].tolist() == kept + [-1] * (512 - len(kept))
    assert (idx_sorted[1] == -1).all()

    if return_values:
        assert val_unsorted is not None and val_sorted is not None
        assert val_unsorted[0, 7] == -torch.inf
        assert val_unsorted[0, 42] == -torch.inf
        assert (val_unsorted[0, 100:] == -torch.inf).all()
        torch.testing.assert_close(
            val_unsorted[0, kept], scores[0, kept], atol=0, rtol=0
        )
        torch.testing.assert_close(
            val_sorted[0, : len(kept)], scores[0, kept], atol=0, rtol=0
        )
        assert (val_sorted[0, len(kept) :] == -torch.inf).all()
        assert (val_sorted[1] == -torch.inf).all()
    else:
        assert val_unsorted is None and val_sorted is None


def test_warmup_serves_an_index_less_device_without_recompile():
    deep_select.warmup(
        (512, 1024, 4096),
        torch.device("cuda"),
        enable_pdl=pdl_enabled(),
        sorted_index=True,
        return_values=False,
    )
    deep_select.warmup(
        (512,),
        torch.device("cuda"),
        enable_pdl=pdl_enabled(),
        sorted_index=False,
        return_values=True,
    )
    generator = torch.Generator(device="cuda").manual_seed(9)
    with assert_no_cute_compile():
        wide_radix = deep_select.bitmap_max_width_for(1024) + 4096
        for rows, width, topk in (
            (1, 8192, 512),
            (7, 16384, 1000),
            (13, 32768, 4096),
            (4, 40960, 1000),
            (1, wide_radix, 1000),
        ):
            scores = _scores(rows, width, "randn", generator)
            ends = torch.full((rows,), width, dtype=torch.int32, device="cuda")
            cap = deep_select.capacity_for(topk)
            cs = deep_select.choose_cluster_size(
                rows, width, cap, current_platform().sm_count
            )
            deep_select.deepselect_topk(
                scores,
                ends,
                topk,
                capacity=cap,
                cluster_size=cs,
                sorted_index=True,
                return_values=False,
            )
        scores = _scores(3, 12000, "randn", generator)
        ends = torch.full((3,), 12000, dtype=torch.int32, device="cuda")
        _select(scores, ends, 512, 1, sorted_index=False, return_values=True)


@pytest.mark.parametrize(
    "topk,cluster_size,sorted_index,return_values",
    [
        (512, 4, False, True),
        (1000, 4, True, True),
        (4096, 1, True, False),
    ],
)
def test_replays_inside_a_cuda_graph(topk, cluster_size, sorted_index, return_values):
    generator = torch.Generator(device="cuda").manual_seed(5)
    scores = _scores(4, 65536, "randn", generator)
    ends = torch.tensor([65536, 30000, 700, 65536], dtype=torch.int32, device="cuda")
    out = torch.empty((4, topk), dtype=torch.int32, device="cuda")
    values = (
        torch.empty((4, topk), dtype=torch.float32, device="cuda")
        if return_values
        else None
    )
    cap = deep_select.capacity_for(topk)
    deep_select.warmup(
        (cap,),
        scores.device,
        enable_pdl=pdl_enabled(),
        sorted_index=sorted_index,
        return_values=return_values,
    )
    stream = torch.cuda.Stream()
    with assert_no_cute_compile():
        with torch.cuda.stream(stream):
            _select(
                scores,
                ends,
                topk,
                cluster_size,
                sorted_index=sorted_index,
                return_values=return_values,
                indices=out,
                values=values,
            )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _select(
                scores,
                ends,
                topk,
                cluster_size,
                sorted_index=sorted_index,
                return_values=return_values,
                indices=out,
                values=values,
            )
    for _ in range(2):
        out.fill_(-7)
        scores.copy_(_scores(4, 65536, "randn", generator))
        graph.replay()
        torch.cuda.synchronize()
        for row in range(4):
            _check_row(
                scores[row],
                int(ends[row]),
                topk,
                out[row],
                None if values is None else values[row],
                sorted_index=sorted_index,
            )


@pytest.mark.parametrize("topk", [1000, 4096])
@pytest.mark.parametrize("sorted_index", [False, True])
def test_bitwise_determinism_and_batch_invariance(topk, sorted_index):
    """Verify run-to-run determinism and fixed-cluster batch invariance (rl-bitwise)."""
    generator = torch.Generator(device="cuda").manual_seed(123)
    width = 32768
    base_scores = _scores(16, width, "ties", generator)
    base_scores[0] = _scores(1, width, "randn", generator)[0]
    base_scores[1, ::17] = torch.nan
    ends = torch.full((16,), width, dtype=torch.int32, device="cuda")

    # 1. Repeated launches must be bitwise identical even under ties and NaNs.
    idx_a, val_a = _select(
        base_scores, ends, topk, 1, sorted_index=sorted_index, return_values=True
    )
    idx_b, val_b = _select(
        base_scores, ends, topk, 1, sorted_index=sorted_index, return_values=True
    )
    assert torch.equal(idx_a, idx_b)
    assert torch.equal(val_a.view(torch.int32), val_b.view(torch.int32))

    # 2. Fixed cluster_size=1 is batch-size invariant across rows=1 vs rows=16.
    for row in (0, 1, 7):
        idx_single, val_single = _select(
            base_scores[row : row + 1].contiguous(),
            ends[row : row + 1].contiguous(),
            topk,
            1,
            sorted_index=sorted_index,
            return_values=True,
        )
        assert torch.equal(idx_single[0], idx_a[row])
        assert torch.equal(
            val_single[0].view(torch.int32), val_a[row].view(torch.int32)
        )

    # 3. On tie-free rows with sorted_index=True, cluster_size does not alter output.
    if sorted_index:
        unique_row = torch.randperm(width, device="cuda", generator=generator).float()
        unique_scores = unique_row.unsqueeze(0)
        one_end = torch.tensor([width], dtype=torch.int32, device="cuda")
        ref_idx, ref_val = _select(
            unique_scores, one_end, topk, 1, sorted_index=True, return_values=True
        )
        for cs in deep_select.cluster_sizes_for(deep_select.capacity_for(topk)):
            if cs == 1:
                continue
            cs_idx, cs_val = _select(
                unique_scores, one_end, topk, cs, sorted_index=True, return_values=True
            )
            assert torch.equal(cs_idx, ref_idx)
            assert torch.equal(cs_val.view(torch.int32), ref_val.view(torch.int32))


def test_global_offsets_past_int32_elements():
    """Rows whose element offset exceeds 2^31 must not wrap int32."""
    free_bytes, _ = torch.cuda.mem_get_info()
    width = 65536
    rows = 33000  # 32999 * 65536 = 2,162,622,464 > 2^31
    needed = rows * width * 4
    if free_bytes < needed + (1 << 30):
        pytest.skip("not enough free VRAM to allocate >2^31-element float32 matrix")
    buf = torch.zeros((rows, width), dtype=torch.float32, device="cuda")
    try:
        last = rows - 1
        buf[last, 100:612] = torch.arange(1, 513, dtype=torch.float32, device="cuda")
        ends = torch.zeros((rows,), dtype=torch.int32, device="cuda")
        ends[last] = width
        for sorted_index in (False, True):
            idx, val = _select(
                buf, ends, 512, 1, sorted_index=sorted_index, return_values=True
            )
            torch.cuda.synchronize()
            got = idx[last].cpu().tolist()
            want = list(range(100, 612))
            if sorted_index:
                assert got == want
            else:
                assert sorted(got) == want
            torch.testing.assert_close(
                val[last], buf[last, idx[last].long()], atol=0, rtol=0
            )
    finally:
        del buf
        torch.cuda.empty_cache()


def test_zero_gpu_memory_retained_after_release():
    """Selector launches (including return_values=False) retain no GPU tensors."""
    generator = torch.Generator(device="cuda").manual_seed(17)
    for topk, sorted_index, return_values in (
        (512, False, True),
        (1000, True, False),
        (4096, True, False),
        (4096, True, True),
    ):
        scores = _scores(4, 16384, "randn", generator)
        ends = torch.full((4,), 16384, dtype=torch.int32, device="cuda")
        idx, val = _select(
            scores,
            ends,
            topk,
            1,
            sorted_index=sorted_index,
            return_values=return_values,
        )
        torch.cuda.synchronize()
        del scores, ends, idx, val
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() == 0
    ordinary_bytes = sum(
        seg["total_size"]
        for seg in torch.cuda.memory_snapshot()
        if seg.get("segment_pool_id") == (0, 0)
    )
    assert ordinary_bytes == 0


def test_cluster_choice_keeps_every_cluster_resident():
    choose = deep_select.choose_cluster_size
    assert choose(1, 8192, 512, 78) == 1
    assert choose(1, 131072, 512, 78) == 8
    assert choose(6, 131072, 512, 78) == 8
    assert choose(7, 131072, 512, 78) == 4
    assert choose(12, 131072, 512, 78) == 4
    assert choose(13, 131072, 512, 78) == 2
    assert choose(32, 131072, 512, 78) == 2
    assert choose(33, 131072, 512, 78) == 1
    # 2048 survivors leave room for three peers; 4096 survivors leave room for one.
    assert choose(1, 131072, 2048, 78) == 4
    assert choose(1, 131072, 4096, 78) == 2


def test_rejects_invalid_arguments():
    scores = torch.randn((2, 4098), device="cuda")[:, :4097]
    ends = torch.full((2,), 4097, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="stride"):
        _select(scores, ends, 512, 1)
    aligned = torch.randn((2, 4096), device="cuda")
    full = torch.full((2,), 4096, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="cluster_size"):
        _select(aligned, full, 2048, 8)
    with pytest.raises(ValueError, match="cluster_size"):
        _select(aligned, full, 4096, 4)
    with pytest.raises(ValueError, match="cluster_size"):
        _select(aligned, full, 4096, 8)
    with pytest.raises(ValueError, match="capacity"):
        deep_select.deepselect_topk(
            aligned,
            full,
            600,
            capacity=512,
            cluster_size=1,
            sorted_index=False,
            return_values=True,
        )
    with pytest.raises(ValueError, match="values must be None"):
        _select(
            aligned,
            full,
            512,
            1,
            sorted_index=True,
            return_values=False,
            values=torch.empty((2, 512), dtype=torch.float32, device="cuda"),
        )
