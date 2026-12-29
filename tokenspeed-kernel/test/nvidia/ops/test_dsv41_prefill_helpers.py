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

"""Host-side DSv4.1 prefill helpers of the DeepGEMM and FlashMLA solutions."""

from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsv41 import deep_gemm, flash_mla

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("history_rows", [(4,), (2, 5, 1), (1, 1, 3, 2)])
def test_pack_index_keys_matches_per_run_reference(monkeypatch, device, history_rows):
    """Packed index keys take each run's first page row and its key offset.

    Every query row of run r starts at r times the table span; the gather
    receives the first row of each run's pages, back to back.
    """
    gathered = []

    def gather(cache, pages, page_size):
        gathered.append(pages.clone())
        return "keys", "scales", torch.zeros((), dtype=torch.int32, device=device)

    monkeypatch.setattr(deep_gemm, "gather_index_pages_with_invalid_flag", gather)
    width = 3
    page_table = torch.empty(
        (sum(history_rows), width), dtype=torch.int32, device=device
    )
    expected_pages, expected_starts = [], []
    first = 0
    for run, count in enumerate(history_rows):
        row = torch.arange(1 + run * width, 1 + (run + 1) * width, dtype=torch.int32)
        page_table[first : first + count] = row.to(device)
        expected_pages.append(row)
        expected_starts += [run * width * 64] * count
        first += count

    keys, pages, starts, has_invalid = deep_gemm._pack_index_keys(
        torch.empty(1, dtype=torch.uint8, device=device), page_table, history_rows
    )
    assert keys == ("keys", "scales")
    assert has_invalid.ndim == 0 and has_invalid.dtype == torch.int32
    assert torch.equal(pages.cpu(), torch.cat(expected_pages))
    assert torch.equal(gathered[-1].cpu(), torch.cat(expected_pages))
    assert starts.dtype == torch.int32
    assert starts.tolist() == expected_starts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_index_keys_graph_replay_rebuilds_run_offsets(monkeypatch):
    """A captured key pack rebuilds pages and offsets on every replay."""
    monkeypatch.setattr(
        deep_gemm,
        "gather_index_pages_with_invalid_flag",
        lambda cache, pages, size: (
            "keys",
            None,
            torch.zeros((), dtype=torch.int32, device=cache.device),
        ),
    )
    history_rows = (2, 5, 1)
    page_table = torch.arange(1, 25, dtype=torch.int32, device="cuda").view(8, 3)
    cache = torch.empty(1, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        _, pages, starts, _ = deep_gemm._pack_index_keys(
            cache, page_table, history_rows
        )
    torch.cuda.current_stream().wait_stream(stream)
    pages.fill_(-1)
    starts.fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert pages.tolist() == [1, 2, 3, 7, 8, 9, 22, 23, 24]
    assert starts.tolist() == [0, 0] + [192] * 5 + [384]


def _fused_prefill(positions, *, positions_nonnegative):
    """Run the fused FP8 prefill wrapper on a 64-head workspace call."""
    return flash_mla.flashmla_selected_attention_fp8(
        torch.zeros((4, 64, 512), dtype=torch.bfloat16),
        None,
        None,
        None,
        None,
        None,
        None,
        torch.zeros(64, dtype=torch.float32),
        512**-0.5,
        positions,
        torch.zeros((16, 64), dtype=torch.float32),
        8,
        torch.zeros((8, 1, 512), dtype=torch.bfloat16),
        torch.zeros((4, 64), dtype=torch.int32),
        positions_nonnegative=positions_nonnegative,
    )


def test_flashmla_fused_prefill_positions_nonnegative(monkeypatch):
    """Nonnegative positions pass through; others are clamped to RoPE row 0.

    positions_nonnegative requires contiguous int32 positions and hands that
    exact tensor to the native kernel; without it, negative padding positions
    are clamped and cast first.
    """
    calls = []

    def prefill(**kwargs):
        calls.append(kwargs)
        tokens, groups = kwargs["q"].shape[0], kwargs["n_wv_group"]
        width = kwargs["q"].shape[1] * 512 // groups
        return (
            torch.zeros((tokens, groups, width), dtype=torch.float8_e4m3fn),
            torch.zeros((tokens, groups, width // 128), dtype=torch.int32),
            None,
            None,
        )

    monkeypatch.setattr(
        flash_mla, "_FUSED_FLASH_MLA_API", SimpleNamespace(prefill=prefill)
    )
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    _fused_prefill(positions, positions_nonnegative=True)
    assert calls[-1]["token_positions"] is positions

    for invalid in (positions.to(torch.int64), torch.arange(8, dtype=torch.int32)[::2]):
        with pytest.raises(ValueError, match="contiguous int32"):
            _fused_prefill(invalid, positions_nonnegative=True)

    _fused_prefill(
        torch.tensor([-5, 0, -1, 7], dtype=torch.int64), positions_nonnegative=False
    )
    clamped = calls[-1]["token_positions"]
    assert clamped.dtype == torch.int32 and clamped.tolist() == [0, 0, 0, 7]
