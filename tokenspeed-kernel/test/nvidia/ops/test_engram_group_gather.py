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

"""CUDA peer-mapped Engram lookups with local stand-ins for mapped shards."""

import pytest
import torch
from tokenspeed_kernel.ops.embedding import host_gather, triton_host_gather
from tokenspeed_kernel.ops.tuning import kernel_warmup
from utils import assert_warmup_covers, recorded_triton_launches

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("host", [False, True], ids=["hbm", "host-numa"])
@pytest.mark.parametrize("layout", ["canonical", "packed"])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_group_gather_across_dedup_threshold(dim, host, layout, index_dtype):
    """Check strided IDs, collisions, runs, and warmup in both directions."""
    threshold = (
        triton_host_gather._GROUP_HOST_DEDUP_MIN_ROWS
        if host
        else triton_host_gather._GROUP_HBM_DEDUP_MIN_ROWS
    )
    row_bytes = dim + dim // 32
    table = torch.randint(0, 256, (257, row_bytes), device="cuda", dtype=torch.uint8)
    columns = 24
    n = (threshold + columns - 1) // columns
    ids = torch.randint(
        0, len(table), (2 * n + 3, 2 * columns), device="cuda", dtype=index_dtype
    )[:, 1::2]
    # The first invalid key hashes to the same bucket as row zero. Truncating
    # the 64-bit key would turn another invalid ID into valid row one.
    ids[0, 0] = (1 << 21) + 32
    ids[0, 1] = (1 << 32) + 1 if index_dtype == torch.int64 else -1
    ids[1::2, 0] = 0
    ids[2::2, 0] = (1 << 21) + 32
    ids[1:, 1] = 1
    ids[n // 2 :, 2:] = 17
    ref, ref_scales = host_gather.canonical_mxfp8_row_gather(
        table, ids, None, None, scale_layout=layout
    )

    def gather(rows):
        return host_gather.group_mxfp8_row_gather(
            table, ids[:rows], host=host, scale_layout=layout
        )

    def warm():
        with kernel_warmup(enabled=True):
            gather(n if host else 1)

    def verify(rows):
        with recorded_triton_launches() as launches:
            codes, scales = gather(rows)
        used_heads = any("_group_row_heads_kernel" in name for name in launches)
        assert used_heads == (rows * columns >= threshold)
        assert torch.equal(codes.view(torch.uint8), ref[:rows].view(torch.uint8))
        assert torch.equal(scales, ref_scales[:rows])
        if layout == "packed":
            assert scales.stride() == (1, (rows + 3) // 4 * 4)
        else:
            assert scales.is_contiguous()

    assert_warmup_covers(
        [
            triton_host_gather._group_row_heads_kernel,
            triton_host_gather._host_mxfp8_row_gather_kernel,
            triton_host_gather._copy_group_rows_kernel,
        ],
        warm,
        verify,
        [1, n - 1, n, 2 * n + 3],
    )


@pytest.mark.parametrize("dim", [128, 256])
def test_group_gather_replay_changes_bucket_owners(dim):
    """Replay with different IDs and positions beyond a 2 GiB table offset."""
    row_bytes = dim + dim // 32
    rows = (1 << 31) // row_bytes + 4
    table = torch.empty((rows, row_bytes), device="cuda", dtype=torch.uint8)
    table[-4:].random_(0, 255)
    ids = torch.full((2048, 24), rows - 1, dtype=torch.int32, device="cuda")

    def gather():
        return host_gather.group_mxfp8_row_gather(
            table, ids, host=True, scale_layout="packed"
        )

    gather()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        codes, scales = gather()
    for i in range(3):
        ids.random_(rows - 4, rows)
        ids[i::4] = -1
        graph.replay()
        ref, ref_scales = host_gather.canonical_mxfp8_row_gather(
            table, ids, None, None, scale_layout="packed"
        )
        assert torch.equal(codes.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(scales, ref_scales)
