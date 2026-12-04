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

"""Shared references and builders for the gfx950 QSA sparse-attention tests."""

from __future__ import annotations

import torch

PAGE = 64
BLOCK = 4
TOPK_BLOCKS = 512
WIDTH = TOPK_BLOCKS * BLOCK + BLOCK - 1
HEADS, KV_HEADS, DIM = 16, 2, 256
# Slots past this index need 64-bit byte offsets in the BF16 caches.
INT32_SLOTS = 2**31 // (KV_HEADS * DIM * 2)


def reference(q, k_cache, v_cache, selected_slots, scale):
    """fp32 softmax attention over each row's valid slots."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = q.shape[1] // k_cache.shape[1]
    for row in range(q.shape[0]):
        slots = selected_slots[row][selected_slots[row] > 0].long()
        if slots.numel() == 0:
            continue
        keys = k_cache[slots].float()
        values = v_cache[slots].float()
        for kv in range(k_cache.shape[1]):
            heads = q[row, kv * group : (kv + 1) * group].float()
            probs = torch.softmax((heads @ keys[:, kv].T) * scale, dim=-1)
            out[row, kv * group : (kv + 1) * group] = probs @ values[:, kv]
    return out


class Pool:
    """A paged KV pool and the page table of requests placed in it."""

    def __init__(self, num_pages, cache_dtype, seed, num_requests=1, max_tokens=4096):
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.max_tokens = max_tokens
        pages_per_request = max_tokens // PAGE
        # Page 0 holds the NaN slot; every request gets its own pages.
        num_pages = max(num_pages, num_requests * pages_per_request + 1)
        shape = (num_pages * PAGE, KV_HEADS, DIM)
        self.k_cache = torch.randn(shape, generator=self.generator, device="cuda").to(
            cache_dtype
        )
        self.v_cache = torch.randn(shape, generator=self.generator, device="cuda").to(
            cache_dtype
        )
        self.k_cache[0] = float("nan")
        self.v_cache[0] = float("nan")
        order = torch.randperm(num_pages - 1, generator=self.generator, device="cuda")
        self.page_table = (order[: num_requests * pages_per_request] + 1).view(
            num_requests, pages_per_request
        )

    def slot(self, request, token):
        # Tokens past the request's pages only feed masked-out lookups.
        token = token.clamp(max=self.max_tokens - 1)
        return self.page_table[request, token // PAGE] * PAGE + token % PAGE

    def beyond_2gib(self):
        """K/V caches over 2 GiB holding this pool at their far end.

        Returns ``(k_cache, v_cache, shift)``; add ``shift`` to a valid slot to
        address its copy. Slots 0 and 1 stay at the start.
        """
        small = self.k_cache.shape[0]
        total = INT32_SLOTS + 4 * small
        k_cache = torch.empty(
            (total, KV_HEADS, DIM), dtype=self.k_cache.dtype, device="cuda"
        )
        v_cache = torch.empty_like(k_cache)
        k_cache[:2], v_cache[:2] = self.k_cache[:2], self.v_cache[:2]
        k_cache[-small:], v_cache[-small:] = self.k_cache, self.v_cache
        return k_cache, v_cache, total - small


def slots_from_blocks(pool, requests, blocks, positions):
    """Physical slots of the selected blocks plus each row's in-progress tail.

    ``requests`` is one request id or one per row.
    """
    rows = blocks.shape[0]
    requests = torch.as_tensor(requests, device="cuda").expand(rows)[:, None]
    complete = (positions + 1) // BLOCK
    members = torch.arange(BLOCK, device="cuda")
    tokens = (blocks.clamp(min=0)[:, :, None] * BLOCK + members).reshape(rows, -1)
    slots = pool.slot(requests, tokens)
    valid = (blocks >= 0)[:, :, None].expand(-1, -1, BLOCK).reshape(rows, -1)
    slots = torch.where(valid, slots, -1)
    tail_tokens = complete[:, None] * BLOCK + torch.arange(BLOCK - 1, device="cuda")
    tail = torch.where(
        tail_tokens <= positions[:, None], pool.slot(requests, tail_tokens), -1
    )
    return torch.cat([slots, tail], dim=1).int().contiguous()


def queries(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(
        (rows, HEADS, DIM), generator=generator, device="cuda"
    ).bfloat16()


def capture(run):
    """Warm ``run`` on a side stream and capture it; returns ``(graph, out)``."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    return graph, out


def fp8_scales(cache_dtype):
    """``k_scale`` / ``v_scale`` kwargs the launchers want for a cache dtype."""
    scale = 1.0 if cache_dtype == torch.float8_e4m3fn else None
    return {"k_scale": scale, "v_scale": scale}


def per_row(q, k_cache, v_cache, slots, max_seqlen_q=None):
    """The per-row kernel on the same inputs (the BF16 rounding oracle)."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention import (
        launch_gluon_qsa_sparse_attention_gfx950,
    )

    return launch_gluon_qsa_sparse_attention_gfx950(
        q,
        k_cache,
        v_cache,
        slots,
        scale=DIM**-0.5,
        max_seqlen_q=max_seqlen_q,
        metadata_capacity_rows=None,
        **fp8_scales(k_cache.dtype),
    )


def attend(q, k_cache, v_cache, slots, metadata, max_seqlen_q=None):
    """The registered op, as the model calls it."""
    from tokenspeed_kernel.ops.attention.qsa import qsa_sparse_attention

    return qsa_sparse_attention(
        q,
        k_cache,
        v_cache,
        slots,
        scale=DIM**-0.5,
        max_seqlen_q=max_seqlen_q,
        metadata_capacity_rows=None,
        k_scale=None,
        v_scale=None,
        override=None,
        solution=None,
        sparse_metadata=metadata,
    )
