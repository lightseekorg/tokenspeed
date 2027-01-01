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


import sys
import time
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.execution.query_shard import scatter_count
from tokenspeed.runtime.layers.attention import prefill_head_exchange as exchange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")


@pytest.mark.parametrize("tokens", [1, 9, 1025])
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_request_rows_and_padded_sink(monkeypatch, tokens, rank):
    group = tuple(range(8))
    counts = scatter_count(tokens, 8)
    start = sum(counts[:rank])
    rows = slice(start, start + counts[rank])
    full_q = torch.arange(tokens * 64 * 2).reshape(tokens, 64, 2).float()
    q = full_q[:, rank * 8 : (rank + 1) * 8].contiguous()
    sink = torch.arange(64).float()
    local_sink = torch.full((64,), -torch.inf)
    local_sink[:8] = sink[rank * 8 : (rank + 1) * 8]
    indices = torch.arange(tokens * 4, dtype=torch.int32).reshape(tokens, 4)
    workspace = torch.randn(16, 1, 2)
    expected = full_q + sink[None, :, None]

    def transpose(value, actual_group, splits, backend):
        torch.testing.assert_close(value, q.flatten(1))
        assert actual_group == group and splits == counts
        return full_q[rows].flatten(1)

    def gather(value, actual_group, dim, backend):
        assert actual_group == group and dim == 0
        torch.testing.assert_close(value, sink[rank * 8 : (rank + 1) * 8])
        return sink

    def attention(query, *args, lse):
        assert lse is None
        torch.testing.assert_close(query, full_q[rows])
        torch.testing.assert_close(args[6], sink)
        assert args[-2] is workspace
        torch.testing.assert_close(args[-1], indices[rows])
        return query + args[6][None, :, None]

    def scatter(value, actual_group, splits, backend):
        assert actual_group == group and splits == counts
        torch.testing.assert_close(value, expected[rows])
        return expected[:, rank * 8 : (rank + 1) * 8].contiguous()

    monkeypatch.setattr(exchange, "all_to_all_transpose", transpose)
    monkeypatch.setattr(exchange, "all_gather", gather)
    monkeypatch.setattr(exchange, "all_to_all_head_scatter", scatter)
    monkeypatch.setattr(exchange.dsv41, "selected_attention", attention)
    actual = exchange.selected_prefill_with_head_exchange(
        q,
        workspace,
        indices,
        local_sink,
        softmax_scale=0.1,
        query_chunk_size=256,
        group=group,
        rank=rank,
    )
    torch.testing.assert_close(actual, expected[:, rank * 8 : (rank + 1) * 8])


@pytest.mark.parametrize(
    "tokens, heads, size, threshold, expected",
    [
        (8192, 64, 1, 1024, False),
        (8192, 32, 2, 1024, True),
        (8192, 16, 4, 1024, True),
        (8192, 8, 8, 1024, True),
        (1023, 8, 8, 1024, False),
        (1024, 8, 8, 1024, True),
        (2047, 8, 8, 2048, False),
        (2048, 8, 8, 2048, True),
        (256, 8, 8, 256, True),
        (7, 8, 8, 1, False),
        (8, 8, 8, 1, True),
        (8192, 16, 8, 1024, False),
    ],
)
def test_explicit_request_threshold(tokens, heads, size, threshold, expected):
    assert (
        exchange.should_exchange_prefill_heads(
            num_queries=tokens,
            local_heads=heads,
            group_size=size,
            min_queries=threshold,
            swa_min_queries=4096,
            has_global=True,
        )
        is expected
    )


@pytest.mark.parametrize(
    "tokens, minimum, swa_minimum, has_global, expected",
    [
        (1024, 1024, 4096, False, False),
        (2048, 1024, 4096, False, False),
        (4096, 1024, 4096, False, True),
        (1024, 1024, 4096, True, True),
        (1024, 1024, 1024, False, True),
        (4096, 8192, 4096, False, False),
        (4096, 8192, 4096, True, False),
    ],
)
def test_swa_and_global_thresholds(tokens, minimum, swa_minimum, has_global, expected):
    assert (
        exchange.should_exchange_prefill_heads(
            num_queries=tokens,
            local_heads=8,
            group_size=8,
            min_queries=minimum,
            swa_min_queries=swa_minimum,
            has_global=has_global,
        )
        is expected
    )


@pytest.mark.parametrize(
    "tokens,world,padded",
    [(2, 4, 16), (8, 4, 16), (13, 4, 16), (1031, 4, 16), (19, 8, 24)],
)
@pytest.mark.parametrize("dim", [64, 6])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_row_exchange_pads_every_rank_heads_and_hands_them_back(
    monkeypatch, tokens, world, padded, dim, dtype
):
    # Four ranks with padding or eight without padding. The query
    # exchange lands rank i's heads of my rows at heads 3i.., zeros after; the
    # inverse hands each rank its heads of every row back, bit for bit. Two
    # rows leave two ranks without rows, which still join both exchanges.
    heads = 3
    # Global ranks other than the group indices: the exchange takes the index.
    group = tuple(range(4, 4 + world))
    counts = scatter_count(tokens, world)
    starts = [sum(counts[:rank]) for rank in range(world)]
    full = torch.randn(tokens, world * heads, dim).to(dtype)
    blocks = [full[:, r * heads : (r + 1) * heads].contiguous() for r in range(world)]
    out = (
        torch.arange(tokens * world * heads * 5, dtype=torch.int16)
        .view(torch.bfloat16)
        .reshape(tokens, world * heads, 5)
        if world == 8
        else torch.randn(tokens, world * heads, 5).to(torch.bfloat16)
    )

    def own(tensor, rank):
        return tensor[starts[rank] : starts[rank] + counts[rank]]

    def bits(tensor):
        return tensor.contiguous().view(torch.uint8)

    for rank in range(world):

        def query_exchange(output, value, actual_group, **splits):
            assert actual_group == group
            assert splits == {
                "output_split_sizes": [counts[rank]] * world,
                "input_split_sizes": counts,
            }
            assert torch.equal(bits(value).flatten(), bits(blocks[rank]).flatten())
            output.copy_(
                torch.cat([bits(own(blocks[i], rank)).flatten(1) for i in range(world)])
            )

        monkeypatch.setattr(exchange, "all_to_all_single", query_exchange)
        query = exchange.exchange_query_rows_padded(
            blocks[rank], group, rank, counts, padded
        )
        assert query.shape == (counts[rank], padded, dim) and query.dtype == dtype
        assert torch.equal(bits(query[:, : world * heads]), bits(own(full, rank)))
        assert not bits(query[:, world * heads :]).any()

        def head_return(output, value, actual_group, **splits):
            assert actual_group == group
            assert splits == {
                "output_split_sizes": counts,
                "input_split_sizes": [counts[rank]] * world,
            }
            sent = value.view(world, counts[rank], heads, 5)
            for peer in range(world):
                assert torch.equal(
                    sent[peer], own(out, rank)[:, peer * heads : (peer + 1) * heads]
                )
            output.copy_(
                torch.cat(
                    [
                        own(out, peer)[:, rank * heads : (rank + 1) * heads].flatten(1)
                        for peer in range(world)
                    ]
                )
            )

        monkeypatch.setattr(exchange, "all_to_all_single", head_return)
        core_out = torch.full((counts[rank], padded, 5), 7.0, dtype=torch.bfloat16)
        core_out[:, : world * heads] = own(out, rank)
        back = exchange.return_head_rows(core_out, heads, group, counts)
        assert torch.equal(back, out[:, rank * heads : (rank + 1) * heads])


def test_nccl_returns_the_rows_outside_a_lent_workspace(monkeypatch):
    # The push serves only a lent group's outputs that fit its workspace.
    monkeypatch.setattr(exchange, "_HEAD_ROW_WORKSPACES", {})
    monkeypatch.setattr(exchange.dist, "get_rank", lambda: 5)
    group, heads, dim = (4, 5), 2, 5
    out = torch.zeros(3, 4, dim, dtype=torch.bfloat16)
    buffer = torch.zeros(6 * heads * dim, dtype=torch.bfloat16)

    def peers(base):
        return torch.tensor([16, base], dtype=torch.int64)

    assert exchange.head_row_workspace(out, heads, group, [3, 3]) is None
    exchange.lend_head_row_workspace(group, buffer, peers(buffer.data_ptr()), None)
    assert exchange.head_row_workspace(out, heads, group, [3, 3]) is not None
    assert exchange.head_row_workspace(out, heads, group, [3, 4]) is None
    assert exchange.head_row_workspace(out, heads, (4, 5, 6), [3, 3, 0]) is None
    with pytest.raises(ValueError, match="holds torch.bfloat16 rows"):
        exchange.head_row_workspace(out.float(), heads, group, [3, 3])

    # return_head_rows pushes wherever the workspace serves, else takes the all-to-all.
    taken = []
    monkeypatch.setattr(
        exchange, "_push_head_rows", lambda *args: taken.append("push") or out
    )
    monkeypatch.setattr(
        exchange, "all_to_all_single", lambda *args, **kwargs: taken.append("nccl")
    )
    exchange.return_head_rows(out, heads, group, [3, 3])
    exchange.return_head_rows(out, heads, group, [3, 4])
    assert taken == ["push", "nccl"]


def test_a_workspace_is_this_rank_base_of_a_buffer_over_the_group(monkeypatch):
    monkeypatch.setattr(exchange, "_HEAD_ROW_WORKSPACES", {})
    monkeypatch.setattr(exchange.dist, "get_rank", lambda: 5)
    buffer = torch.zeros(64, dtype=torch.bfloat16)
    base = buffer.data_ptr()
    for peers, lent in (
        (torch.tensor([16, base, 32], dtype=torch.int64), buffer),
        (torch.tensor([16, 32], dtype=torch.int32), buffer),
        (torch.tensor([16, base], dtype=torch.int64), buffer[8:]),
        (torch.tensor([base, 16], dtype=torch.int64), buffer),
        (torch.tensor([16, 0, base, 0], dtype=torch.int64)[::2], buffer),
    ):
        with pytest.raises(ValueError, match="this rank's base"):
            exchange.lend_head_row_workspace((4, 5), lent, peers, None)
    assert not exchange._HEAD_ROW_WORKSPACES


def test_a_forward_reload_keeps_the_lent_workspaces(monkeypatch, request):
    from tokenspeed_kernel.hot_reload import SourceTracker, reload_modules

    lent = object()
    monkeypatch.setitem(exchange._HEAD_ROW_WORKSPACES, (0, 1), lent)
    tracker = SourceTracker([exchange.__name__], loaded_at=time.time())
    tracker.remember_bindings([exchange.__name__])

    report = reload_modules(tracker.read([exchange.__name__]))
    request.addfinalizer(report.revert)

    assert exchange._HEAD_ROW_WORKSPACES[(0, 1)] is lent


def test_the_row_exchange_connects_with_a_byte_per_peer(monkeypatch):
    group = tuple(range(4, 12))
    calls = []

    def record(output, value, actual_group, **splits):
        calls.append((output.shape, value.dtype, actual_group, splits))

    monkeypatch.setattr(exchange, "all_to_all_single", record)
    exchange.connect_row_exchange(group, "cpu")
    assert calls == [
        (
            (8,),
            torch.uint8,
            group,
            {"output_split_sizes": [1] * 8, "input_split_sizes": [1] * 8},
        )
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
