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

"""Draft-tree attention on the MHA leaf (the ROCm default;
docs/design/tree-speculation.md), reached through the verify and lane
dispatch, against an fp32 reference: the one-pass ``tree_decode_attention``
where a kernel serves the cache (gfx950 Gluon, also over a unit-scale FP8 E4M3
cache), else the Triton causal prefix decode plus ``tree_window_attention``."""

import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402
from tokenspeed_kernel.ops.attention.tree import (  # noqa: E402
    tree_decode_query_dtype,
)

from tokenspeed.runtime.execution.drafter.eagle_harness.lanes import (  # noqa: E402
    Eagle4TreeLanes,
)
from tokenspeed.runtime.layers.attention.backends.paged.mha import (  # noqa: E402
    MHAAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (  # noqa: E402
    TreeDraftInputs,
    TreeVerifyInputs,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PAGE = 64
HQ, HKV = 16, 4
# The FP8 E4M3 cases run where a tree decode kernel reads that cache.
KV_DTYPES = [torch.bfloat16, torch.float8_e4m3fn]


def _fp8_tree_served(dim: int, sliding: bool) -> bool:
    return (
        tree_decode_query_dtype(
            kv_cache_dtype=torch.float8_e4m3fn,
            activation_dtype=torch.bfloat16,
            head_dim=dim,
            page_size=PAGE,
            sliding_window=sliding,
        )
        is not None
    )


def _require(kv_dtype: torch.dtype, dim: int, sliding: bool = False):
    if kv_dtype != torch.bfloat16 and not _fp8_tree_served(dim, sliding):
        pytest.skip(f"no tree decode kernel reads a {kv_dtype} cache here")


def _backend(
    num_draft_tokens: int,
    max_bs: int,
    is_draft: bool,
    dim: int,
    kv_dtype: torch.dtype = torch.bfloat16,
    mxfp8: bool = False,
):
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=HQ,
        num_kv_heads=HKV,
        head_dim=dim,
        attn_tp_size=1,
    )
    cfg = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_dtype,
        kv_cache_mxfp8=mxfp8,
        kernel_page_size=PAGE,
        context_len=2048,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        kv_cache_quant_method="none",
        speculative_num_steps=3,
        speculative_num_draft_tokens=num_draft_tokens,
        is_draft=is_draft,
        components=(spec,),
    )
    backend = MHAAttnBackend(cfg, spec, kernel_page_size=PAGE)
    backend.init_cuda_graph_state(max_bs)
    return backend


def _layer(dim: int, sliding_window_size: int = -1):
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=HQ,
        tp_k_head_num=HKV,
        tp_v_head_num=HKV,
        qk_head_dim=dim,
        v_head_dim=dim,
        scaling=dim**-0.5,
        logit_cap=0.0,
        sliding_window_size=sliding_window_size,
        sliding_window_sink=0,
        fp8_kv_scales=None,
    )


def _problem(
    seq_lens,
    rows,
    window,
    max_pages,
    gen,
    dim,
    poison=None,
    window_left=-1,
    kv_dtype=torch.bfloat16,
    tree=False,
    scale=None,
):
    """Paged K/V rows for every request's keys (stored in ``kv_dtype``),
    queries, window masks, and the fp32 reference over the stored K/V at
    ``scale`` (default ``dim**-0.5``): row r sees the prefix and window key j
    when bit j % 64 of its mask word j // 64 is set. With ``window_left`` the
    row decodes at the prefix end and sees only the last ``window_left + 1``
    prefix keys. A ``tree`` verify's node sees itself and some earlier nodes."""
    bs = len(seq_lens)
    pages = (max(seq_lens) + PAGE - 1) // PAGE
    table = torch.zeros(bs, max_pages, dtype=torch.int32)
    table[:, :pages] = (torch.randperm(bs * pages, generator=gen) + 1).view(bs, pages)
    rows_shape = ((bs * pages + 1) * PAGE, HKV, dim)
    k_rows = torch.randn(rows_shape, generator=gen).to(kv_dtype)
    v_rows = torch.randn(rows_shape, generator=gen).to(kv_dtype)
    q = torch.randn(bs * rows, HQ, dim, generator=gen).bfloat16()
    words = (window + 63) // 64
    if words == 1:
        bits = torch.randint(0, 1 << 62, (bs * rows,), generator=gen)
        # With a poison, rows only see step 1's slots (later lane steps unwritten yet).
        seen_width = window if poison is None else rows
        if seen_width < 62:
            bits &= (1 << seen_width) - 1
    else:
        assert poison is None
        # Full 64-bit words (the sign bit included), the last one cut to the window.
        bits = torch.randint(
            -(1 << 63), (1 << 63) - 1, (bs * rows, words), generator=gen
        )
        if window % 64:
            bits[:, -1] &= (1 << (window % 64)) - 1
        bits = bits.flatten()
    if tree:
        assert words == 1 and rows == window and poison is None
        node = torch.arange(bs * rows) % rows
        bits = (bits & ((2 << node) - 1)) | (1 << node)
    # Each row's mask as one Python int: window slot j is bit j.
    row_bits = [
        sum((w & ((1 << 64) - 1)) << (64 * i) for i, w in enumerate(row))
        for row in bits.view(bs * rows, words).tolist()
    ]
    ref = torch.empty(bs * rows, HQ, dim)
    for b, length in enumerate(seq_lens):
        pos = torch.arange(length)
        slots = (table[b, pos // PAGE].long() * PAGE + pos % PAGE).tolist()
        kk = k_rows[slots].float().repeat_interleave(HQ // HKV, 1)
        vv = v_rows[slots].float().repeat_interleave(HQ // HKV, 1)
        prefix = length - window
        first = 0 if window_left < 0 else prefix - 1 - window_left
        for i in range(rows):
            vis = torch.tensor(
                [
                    first <= j < prefix
                    or (
                        j >= prefix
                        and bool((row_bits[b * rows + i] >> (j - prefix)) & 1)
                    )
                    for j in range(length)
                ]
            )
            s = torch.einsum("hd,xhd->hx", q[b * rows + i].float(), kk)
            s = s * (dim**-0.5 if scale is None else scale)
            s = s.masked_fill(~vis[None], float("-inf"))
            ref[b * rows + i] = torch.einsum("hx,xhd->hd", torch.softmax(s, -1), vv)
    if poison is not None:
        # Window slots no row of the request sees get a non-finite V after the reference.
        for b, length in enumerate(seq_lens):
            seen = 0
            for i in range(rows):
                seen |= row_bits[b * rows + i]
            prefix = length - window
            for j in range(rows, window):
                if not (seen >> j) & 1:
                    pos = prefix + j
                    v_rows[int(table[b, pos // PAGE]) * PAGE + pos % PAGE] = poison
    k_rows, v_rows = k_rows.cuda(), v_rows.cuda()
    pool = SimpleNamespace(
        get_key_buffer=lambda _: k_rows, get_value_buffer=lambda _: v_rows
    )
    return table.cuda(), q.cuda(), bits.cuda(), pool, ref


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("nodes", [4, 16, 64])
def test_tree_verify_matches_reference(nodes, dim, kv_dtype):
    _require(kv_dtype, dim)
    gen = torch.Generator().manual_seed(nodes + dim)
    # Long and short committed prefixes, including ones shorter than the window.
    committed = [700, 1, nodes - 2, 130]
    seq_lens = [c + nodes for c in committed]
    backend = _backend(nodes, max_bs=8, is_draft=False, dim=dim, kv_dtype=kv_dtype)
    table, q, bits, pool, ref = _problem(
        seq_lens, nodes, nodes, backend.max_num_pages, gen, dim, kv_dtype=kv_dtype
    )
    mask = torch.zeros(8 * nodes, dtype=torch.int64, device="cuda")
    mask[: len(seq_lens) * nodes] = bits
    backend.bind_tree_verify(
        TreeVerifyInputs(mask, nodes, torch.zeros(8, nodes, dtype=torch.int32))
    )
    bs = len(seq_lens)
    backend.refresh_decode_metadata(
        bs, bs, torch.tensor(seq_lens, dtype=torch.int32, device="cuda"), table
    )
    out = backend.forward_decode(q, None, None, _layer(dim), None, pool, bs)
    torch.testing.assert_close(
        out.view(-1, HQ, dim).float().cpu(), ref, atol=2e-2, rtol=2e-2
    )


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize("poison", [None, float("nan")])
@pytest.mark.parametrize("topk,steps", [(2, 7), (4, 4), (8, 5)])
def test_tree_lanes_match_reference(topk, steps, poison, kv_dtype):
    dim = 128
    _require(kv_dtype, dim)
    gen = torch.Generator().manual_seed(topk * 10 + steps)
    window = (steps - 1) * topk
    frontier = [700, 1, 3, 130]
    seq_lens = [f + window for f in frontier]
    backend = _backend(window, max_bs=8, is_draft=True, dim=dim, kv_dtype=kv_dtype)
    table, q, bits, pool, ref = _problem(
        seq_lens,
        topk,
        window,
        backend.max_num_pages,
        gen,
        dim,
        poison,
        kv_dtype=kv_dtype,
    )
    lanes = TreeDraftInputs(topk, steps, 8, torch.device("cuda"))
    backend.bind_tree_draft(lanes)
    bs = len(frontier)
    lanes.set_frontier(bs, torch.tensor(frontier, dtype=torch.int32, device="cuda"))
    lanes.lane_mask[: bs * topk] = bits
    backend.refresh_decode_metadata(
        bs, bs, torch.tensor(frontier, dtype=torch.int32, device="cuda"), table
    )
    lanes.active = True
    out = backend.forward_decode(q, None, None, _layer(dim), None, pool, bs)
    lanes.active = False
    torch.testing.assert_close(
        out.view(-1, HQ, dim).float().cpu(), ref, atol=2e-2, rtol=2e-2
    )


# 80 slots: two mask words per row, the second partly used.
@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize("topk,steps", [(4, 5), (4, 12), (8, 11)])
@pytest.mark.parametrize("window_left", [-1, 40])
def test_eagle4_lanes_match_reference(window_left, topk, steps, kv_dtype):
    """EAGLE-4 lanes: a sliding-window draft layer decodes each lane row's
    prefix alone (per-row tables), then its window ancestors; windows past 64
    slots read the ancestors from the next mask word."""
    dim = 128
    _require(kv_dtype, dim, window_left >= 0)
    gen = torch.Generator().manual_seed(window_left + topk * steps)
    window = (steps - 1) * topk
    # Prefixes past, at, and inside the sliding window.
    frontier = [700, 41, 3, 130]
    seq_lens = [f + window for f in frontier]
    backend = _backend(window, max_bs=8, is_draft=True, dim=dim, kv_dtype=kv_dtype)
    table, q, bits, pool, ref = _problem(
        seq_lens,
        topk,
        window,
        backend.max_num_pages,
        gen,
        dim,
        None,
        window_left,
        kv_dtype=kv_dtype,
    )
    lanes = Eagle4TreeLanes(
        topk,
        steps,
        8,
        torch.device("cuda"),
        slides=window_left >= 0,
        allocation_region=nullcontext,
    )
    assert lanes.mask_words == (window + 63) // 64
    backend.bind_tree_draft(lanes)
    bs = len(frontier)
    lanes.set_frontier(bs, torch.tensor(frontier, dtype=torch.int32, device="cuda"))
    lanes.lane_mask[: bs * topk * lanes.mask_words] = bits
    backend.refresh_decode_metadata(
        bs, bs, torch.tensor(frontier, dtype=torch.int32, device="cuda"), table
    )
    lanes.active = True
    out = backend.forward_decode(
        q, None, None, _layer(dim, window_left), None, pool, bs
    )
    lanes.active = False
    torch.testing.assert_close(
        out.view(-1, HQ, dim).float().cpu(), ref, atol=2e-2, rtol=2e-2
    )


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize("lane_rows", [False, True], ids=["verify", "lanes"])
def test_tree_cascade_graph_replay_matches_eager(lane_rows, kv_dtype):
    """One graph captured at the capture seeding replays prefixes of zero,
    short and long length and padding requests: every replay refreshes the
    cascade metadata (the verify prefix lengths, the lane frontiers) in place,
    and its live rows equal an eager forward of the same inputs."""
    dim, graph_bs = 128, 4
    _require(kv_dtype, dim)
    if lane_rows:
        topk, steps = 4, 5
        rows, window = topk, (steps - 1) * topk
    else:
        rows = window = 16
    backend = _backend(window, max_bs=8, is_draft=lane_rows, dim=dim, kv_dtype=kv_dtype)
    pages = backend.max_num_pages
    lanes = None
    if lane_rows:
        lanes = Eagle4TreeLanes(
            topk,
            steps,
            8,
            torch.device("cuda"),
            slides=False,
            allocation_region=nullcontext,
        )
        backend.bind_tree_draft(lanes)
        mask = lanes.lane_mask
    else:
        mask = torch.zeros(8 * rows, dtype=torch.int64, device="cuda")
        backend.bind_tree_verify(
            TreeVerifyInputs(mask, rows, torch.zeros(8, rows, dtype=torch.int32))
        )
    # The graph reads these buffers; each replay copies a new problem in.
    rows_shape = ((graph_bs * pages + 1) * PAGE, HKV, dim)
    k_buf = torch.zeros(rows_shape, dtype=kv_dtype, device="cuda")
    v_buf = torch.zeros_like(k_buf)
    pool = SimpleNamespace(
        get_key_buffer=lambda _: k_buf, get_value_buffer=lambda _: v_buf
    )
    q_buf = torch.zeros(graph_bs * rows, HQ, dim, dtype=torch.bfloat16, device="cuda")
    layer = _layer(dim)

    def forward(bs):
        if lanes is not None:
            lanes.active = True
        out = backend.forward_decode(
            q_buf[: bs * rows], None, None, layer, None, pool, bs
        )
        if lanes is not None:
            lanes.active = False
        return out

    def set_frontier(frontier):
        if lanes is not None:
            lanes.set_frontier(
                len(frontier), torch.tensor(frontier, dtype=torch.int32, device="cuda")
            )

    # Capture seeding: every request is padding (seq_len 1, null pages).
    backend.init_forward_metadata_capture_cuda_graph(
        graph_bs,
        torch.ones(graph_bs, dtype=torch.int32, device="cuda"),
        torch.zeros(graph_bs, pages, dtype=torch.int32, device="cuda"),
    )
    set_frontier([0] * graph_bs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(graph_bs)  # compile outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = forward(graph_bs)

    # Committed prefixes of the live requests; the rest of the batch is padding.
    for case, committed in enumerate([[0, 0, 130, 700], [3, 64, 1], [0]]):
        gen = torch.Generator().manual_seed(case)
        live = len(committed)
        seq_lens = [c + window for c in committed]
        table, q, bits, case_pool, ref = _problem(
            seq_lens, rows, window, pages, gen, dim, kv_dtype=kv_dtype
        )
        case_k = case_pool.get_key_buffer(0)
        k_buf.zero_()
        v_buf.zero_()
        k_buf[: case_k.shape[0]].copy_(case_k)
        v_buf[: case_k.shape[0]].copy_(case_pool.get_value_buffer(0))
        q_buf.zero_()
        q_buf[: live * rows].copy_(q)
        mask.zero_()
        mask[: live * rows].copy_(bits)
        # Lanes decode at the frontier; verify presents its keys window included.
        live_lens = committed if lane_rows else seq_lens
        padded_lens = torch.tensor(
            live_lens + [1] * (graph_bs - live), dtype=torch.int32, device="cuda"
        )
        padded_table = torch.cat([table, table.new_zeros(graph_bs - live, pages)])

        backend.refresh_decode_metadata(
            graph_bs, live, padded_lens, padded_table, for_graph_replay=True
        )
        set_frontier(committed + [0] * (graph_bs - live))
        graph.replay()
        replayed = graph_out[: live * rows].float().cpu()

        backend.refresh_decode_metadata(live, live, padded_lens, table)
        set_frontier(committed)
        eager = forward(live).float().cpu()
        torch.testing.assert_close(replayed, eager, atol=0, rtol=0)
        torch.testing.assert_close(
            replayed.view(-1, HQ, dim), ref, atol=2e-2, rtol=2e-2
        )


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize("bs", [1, 3])
@pytest.mark.parametrize("rows", [1, 8, 16])
def test_a_narrower_tree_verify_matches_the_padded_window(rows, bs, kv_dtype):
    """Requests verifying the first ``rows`` nodes of their 32-node windows
    (the EAGLE-Harness verify width buckets, and a W=0 round's root alone)
    attend as those rows of the full-window verify do: each node sees only
    itself and earlier nodes, so the window keys past ``rows``, unwritten in a
    narrower round (here NaN, or large for one row), are masked out. Several
    requests read their leading mask words, gathered request-major to the
    front. One row decodes over the committed prefix and itself, on a
    model-dtype cache only: over an FP8 cache (model-dtype queries, as the
    tree decode reads it) the root alone is declined, and forward_decode
    refuses it rather than quantize the query."""
    dim = 128
    _require(kv_dtype, dim)
    gen = torch.Generator().manual_seed(rows + bs)
    nodes = 32
    seq_lens = [300 + 17 * i + nodes for i in range(bs)]
    backend = _backend(nodes, max_bs=8, is_draft=False, dim=dim, kv_dtype=kv_dtype)
    # The capabilities EAGLE-Harness online caps and W=0 rounds require.
    assert backend.packed_tree_verify_supported()
    root_alone = kv_dtype == torch.bfloat16
    assert backend.root_verify_decode_supported() == root_alone
    table, q, bits, pool, _ = _problem(
        seq_lens, nodes, nodes, backend.max_num_pages, gen, dim, kv_dtype=kv_dtype
    )
    # A tree's mask: node i sees itself and some of the nodes before it.
    causal = torch.tensor(
        [(1 << (i + 1)) - 1 for i in range(nodes)], dtype=torch.int64, device="cuda"
    )
    self_bits = torch.tensor(
        [1 << i for i in range(nodes)], dtype=torch.int64, device="cuda"
    )
    mask = torch.zeros(8 * nodes, dtype=torch.int64, device="cuda")
    mask[: bs * nodes] = (bits & causal.repeat(bs)) | self_bits.repeat(bs)
    inputs = TreeVerifyInputs(
        mask, nodes, torch.zeros(8, nodes, dtype=torch.int32, device="cuda")
    )
    backend.bind_tree_verify(inputs)
    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    backend.refresh_decode_metadata(bs, bs, lens, table)
    padded = backend.forward_decode(q, None, None, _layer(dim), None, pool, bs)
    padded = padded.view(bs, nodes, HQ, dim)[:, :rows].float().cpu()

    values = pool.get_value_buffer(0)
    # One row decodes as a plain decode does: past its length it masks the
    # keys but reads the values, which are stale there (finite), not NaN.
    unwritten = torch.tensor(float("nan") if rows > 1 else 1e4).to(values.dtype)
    for b, seq_len in enumerate(seq_lens):
        for pos in range(seq_len - nodes + rows, seq_len):
            values[int(table[b, pos // PAGE]) * PAGE + pos % PAGE] = unwritten
    backend.refresh_decode_metadata(bs, bs, lens, table)
    # As EAGLE-Harness's narrow verify gathers them.
    mask[: bs * rows] = mask[: bs * nodes].view(bs, nodes)[:, :rows].flatten()
    narrow_q = q.view(bs, nodes, HQ, dim)[:, :rows].reshape(bs * rows, HQ, dim)
    if rows == 1 and not root_alone:
        with pytest.raises(ValueError, match="one-row tree verify"):
            backend.forward_decode(narrow_q, None, None, _layer(dim), None, pool, bs)
        return
    narrow = backend.forward_decode(narrow_q, None, None, _layer(dim), None, pool, bs)
    # The Triton cascade tiles its prefix decode by the row count and rounds that
    # partial to bf16 before the window merge, so a narrower verify accumulates
    # in another order and an output may land two bf16 rounding steps (at most
    # 2**-6 of its value) from the padded one.
    torch.testing.assert_close(
        narrow.view(bs, rows, HQ, dim).float().cpu(), padded, atol=2e-3, rtol=2**-6
    )


def test_verify_graphs_of_each_width_replay_in_turn_on_one_backend():
    """One backend's verify graphs of each width (the EAGLE-Harness verify
    widths and a W=0 round's root alone), captured in turn and replayed
    16 -> 4 -> 1 -> 8 -> 16, give each live request the leading rows of its
    full-window verify at a layer's non-default softmax scale: the root alone
    decodes at the cascade's scale, and no width leaves the next one stale
    metadata."""
    dim, nodes, graph_bs = 128, 16, 4
    widths = (16, 4, 1, 8, 16)
    scale = 0.75 * dim**-0.5
    committed = [700, 0, 130]
    live = len(committed)
    seq_lens = [c + nodes for c in committed]
    backend = _backend(nodes, max_bs=8, is_draft=False, dim=dim)
    pages = backend.max_num_pages
    table, q, bits, pool, ref = _problem(
        seq_lens,
        nodes,
        nodes,
        pages,
        torch.Generator().manual_seed(5),
        dim,
        tree=True,
        scale=scale,
    )
    layer = _layer(dim)
    layer.scaling = scale
    mask = torch.zeros(8 * nodes, dtype=torch.int64, device="cuda")
    backend.bind_tree_verify(
        TreeVerifyInputs(
            mask, nodes, torch.zeros(8, nodes, dtype=torch.int32, device="cuda")
        )
    )
    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    mask[: live * nodes] = bits
    backend.refresh_decode_metadata(live, live, lens, table)
    padded = backend.forward_decode(q, None, None, layer, None, pool, live)
    # The cascade verifies at the layer's scale.
    torch.testing.assert_close(
        padded.view(-1, HQ, dim).float().cpu(), ref, atol=2e-2, rtol=2e-2
    )
    padded = padded.view(live, nodes, HQ, dim).float().cpu()

    # The graphs read these buffers; each replay copies its round's rows in.
    q_buf = torch.zeros(graph_bs * nodes, HQ, dim, dtype=torch.bfloat16, device="cuda")
    graphs = {}
    for width in sorted(set(widths), reverse=True):
        # Capture seeding: every request is padding (seq_len 1, null pages).
        backend.init_forward_metadata_capture_cuda_graph(
            graph_bs,
            torch.ones(graph_bs, dtype=torch.int32, device="cuda"),
            torch.zeros(graph_bs, pages, dtype=torch.int32, device="cuda"),
        )
        rows_q = q_buf[: graph_bs * width]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            backend.forward_decode(rows_q, None, None, layer, None, pool, graph_bs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = backend.forward_decode(
                rows_q, None, None, layer, None, pool, graph_bs
            )
        graphs[width] = graph, out

    values = pool.get_value_buffer(0)
    written = values.clone()
    padded_lens = torch.tensor(
        seq_lens + [1] * (graph_bs - live), dtype=torch.int32, device="cuda"
    )
    padded_table = torch.cat([table, table.new_zeros(graph_bs - live, pages)])
    for width in widths:
        # The window keys past this round's rows are unwritten: NaN, or stale
        # (finite) where one row decodes as a plain decode does.
        values.copy_(written)
        for b, seq_len in enumerate(seq_lens):
            for pos in range(seq_len - nodes + width, seq_len):
                slot = int(table[b, pos // PAGE]) * PAGE + pos % PAGE
                values[slot] = float("nan") if width > 1 else 1e4
        # As EAGLE-Harness's narrow verify gathers them.
        mask.zero_()
        mask[: live * width] = bits.view(live, nodes)[:, :width].flatten()
        q_buf.zero_()
        q_buf[: live * width] = q.view(live, nodes, HQ, dim)[:, :width].flatten(0, 1)
        backend.refresh_decode_metadata(
            graph_bs, live, padded_lens, padded_table, for_graph_replay=True
        )
        graph, out = graphs[width]
        graph.replay()
        got = out[: live * width].view(live, width, HQ, dim).float().cpu()
        # A narrower verify's cascade rounds its tiles in another order
        # (test_a_narrower_tree_verify_matches_the_padded_window).
        tol = dict(atol=0, rtol=0) if width == nodes else dict(atol=2e-3, rtol=2**-6)
        torch.testing.assert_close(got, padded[:, :width], **tol)


def test_tree_verify_refuses_a_sliding_window_layer():
    """Sliding windows are per layer, so the forward refuses them, not tree_support."""
    gen = torch.Generator().manual_seed(7)
    nodes, seq_lens, dim = 4, [40, 50], 128
    backend = _backend(nodes, max_bs=8, is_draft=False, dim=dim)
    table, q, _, pool, _ = _problem(
        seq_lens, nodes, nodes, backend.max_num_pages, gen, dim
    )
    backend.bind_tree_verify(
        TreeVerifyInputs(
            torch.zeros(8 * nodes, dtype=torch.int64, device="cuda"),
            nodes,
            torch.zeros(8, nodes, dtype=torch.int32),
        )
    )
    bs = len(seq_lens)
    backend.refresh_decode_metadata(
        bs, bs, torch.tensor(seq_lens, dtype=torch.int32, device="cuda"), table
    )
    with pytest.raises(NotImplementedError, match="sliding-window"):
        backend.forward_decode(q, None, None, _layer(dim, 16), None, pool, bs)


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_tree_support_follows_the_fp8_tree_kernel(kv_dtype, mxfp8):
    """A unit-scale FP8 E4M3 cache has a tree path where a tree decode kernel
    reads it for the full and sliding layers; E5M2 and MXFP8 never do."""
    if mxfp8 and kv_dtype != torch.float8_e4m3fn:
        pytest.skip("MXFP8 stores E4M3")
    support = _backend(4, 8, False, 128, kv_dtype=kv_dtype, mxfp8=mxfp8).tree_support()
    served = (
        kv_dtype == torch.float8_e4m3fn
        and not mxfp8
        and _fp8_tree_served(128, False)
        and _fp8_tree_served(128, True)
    )
    assert (support.verify_blocker is None) == served
    assert (support.draft_blocker is None) == served
    assert _backend(4, 8, False, 128).tree_support().verify_blocker is None
