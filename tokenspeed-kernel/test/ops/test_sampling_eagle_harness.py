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

"""EAGLE-Harness draft-tree kernels against PyTorch references."""

import numpy as np
import pytest
import torch
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_draft_depth_update,
    eagle_harness_logit_rows_available,
    eagle_harness_publish_draft_q,
    eagle_harness_residual_sample,
    eagle_harness_sample_children,
    eagle_harness_sampled_trees_available,
    eagle_harness_stable_topk_desc,
    eagle_harness_tree_reject_sample,
    eagle_harness_work_deltas,
    eagle_harness_write_verify_tree,
)
from tokenspeed_kernel.ops.sampling.eagle_harness import triton as eh_triton
from tokenspeed_kernel.ops.sampling.eagle_harness._triton import sampled as eh_sampled
from tokenspeed_kernel.ops.sampling.eagle_harness._triton import tree as eh_tree
from tokenspeed_kernel.ops.sampling.triton import softmax as triton_softmax
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

# The CUDA build serves NVIDIA, the Triton build AMD (ops/sampling/eagle_harness).
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (current_platform().is_nvidia or current_platform().is_cdna4),
    reason="the eagle_harness kernels are built for NVIDIA and gfx950 only",
)

_DEVICE = "cuda"

# Both builds have the sampled-tree ops; the check guards a platform with neither.
_sampled_trees = pytest.mark.skipif(
    not torch.cuda.is_available() or not eagle_harness_sampled_trees_available(),
    reason="the platform has no sampled-tree kernels",
)

# Logit rows: the Triton build's verify ops only (the CUDA build reads dense rows).
_logit_rows = pytest.mark.skipif(
    not torch.cuda.is_available() or not eagle_harness_logit_rows_available(),
    reason="the platform's verify ops read dense rows only",
)


def _count(value: int) -> torch.Tensor:
    """A device int32 ``[1]`` count, as the drafter's round state holds them."""
    return torch.tensor([value], dtype=torch.int32, device=_DEVICE)


def _distinct_scores(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    """Scores in (0, 1) whose values and products almost surely never tie."""
    return (torch.rand((rows, cols), generator=generator) * 0.98 + 0.01).to(_DEVICE)


@pytest.mark.parametrize("n,k", [(5, 5), (1024, 64)])
def test_stable_topk_desc(n: int, k: int) -> None:
    generator = torch.Generator().manual_seed(n)
    # Ties keep the lower index first; a padded row and columns past n are never read or written.
    cols = min(n + 3, 1024)
    scores = (torch.randint(0, 8, (4, cols), generator=generator).float() / 8).to(
        _DEVICE
    )
    values = torch.full((4, k + 2), -1.0, device=_DEVICE)
    indices = torch.full((4, k + 2), -1, dtype=torch.int64, device=_DEVICE)
    eagle_harness_stable_topk_desc(
        scores, _count(3), _count(n), _count(k), values, indices
    )
    expected = torch.sort(scores[:3, :n], dim=-1, descending=True, stable=True)
    torch.testing.assert_close(values[:3, :k], expected.values[:, :k], rtol=0, atol=0)
    torch.testing.assert_close(indices[:3, :k], expected.indices[:, :k], rtol=0, atol=0)
    assert (values[3] == -1).all() and (values[:, k:] == -1).all()


@pytest.mark.parametrize("node_count,verify_num", [(1, 16), (14, 16)])
def test_work_deltas(node_count: int, verify_num: int) -> None:
    bs, topk = 3, 4
    generator = torch.Generator().manual_seed(node_count)
    # One padded row past the live ones, as in a captured graph.
    work = torch.ones((bs + 1, verify_num + topk), device=_DEVICE)
    work[:bs] = 0.0
    work[:bs, :node_count] = (
        _distinct_scores(bs, node_count, generator).sort(dim=-1, descending=True).values
    )
    work[:bs, node_count : node_count + topk] = (
        _distinct_scores(bs, topk, generator).sort(dim=-1, descending=True).values
    )
    deltas = torch.empty(topk + 1, device=_DEVICE)
    live_rows = torch.tensor([bs], dtype=torch.int32, device=_DEVICE)
    counts = _count(node_count), _count(verify_num)
    eagle_harness_work_deltas(work, deltas, live_rows, counts[0], counts[1])
    unpadded = torch.empty(topk + 1, device=_DEVICE)
    eagle_harness_work_deltas(work[:bs], unpadded, live_rows, counts[0], counts[1])
    # A zero node count queues no deltas.
    untouched = torch.full((topk + 1,), -1.0, device=_DEVICE)
    eagle_harness_work_deltas(work, untouched, live_rows, _count(0), counts[1])

    assert torch.equal(deltas, unpadded) and (untouched == -1).all()
    expected = []
    for j in range(topk + 1):
        merged = work[:bs, : node_count + j].sort(dim=-1, descending=True).values
        expected.append(merged[:, : min(node_count + j, verify_num)].sum(-1).mean())
    torch.testing.assert_close(deltas, torch.stack(expected), rtol=1e-6, atol=1e-6)


def _work_deltas_reference(
    work: np.ndarray, bs: int, node_count: int, verify_num: int, topk: int, rows: int
) -> np.ndarray:
    """The work deltas in the kernel's float32 order: each row's merge summed
    in turn, then a halving tree over 256 threads, or 512 above 256 rows,
    whose padded rows hold zeros."""
    threads = 256 if rows <= 256 else 512
    out = np.zeros(topk + 1, dtype=np.float32)
    for j in range(topk + 1):
        sums = np.zeros(threads, dtype=np.float32)
        for row in range(bs):
            head, tail = work[row, :node_count], work[row, node_count:]
            a = b = 0
            total = np.float32(0.0)
            for _ in range(min(node_count + j, verify_num)):
                va = head[a] if a < node_count else np.float32(0.0)
                vb = tail[b] if b < j else np.float32(0.0)
                if va >= vb:
                    total, a = np.float32(total + va), a + 1
                else:
                    total, b = np.float32(total + vb), b + 1
            sums[row] = total
        half = threads // 2
        while half:
            sums[:half] = sums[:half] + sums[half : 2 * half]
            half //= 2
        out[j] = np.float32(sums[0] / np.float32(bs))
    return out


@pytest.mark.parametrize(
    "bs,rows",
    [(3, 4), (200, 256), (256, 256), (250, 272), (257, 264), (300, 512), (512, 512)],
)
def test_work_deltas_sum_order_to_512_rows(bs: int, rows: int) -> None:
    """Bit for bit the kernel's summation order up to 512 rows (padded rows
    past the live ones, as in a captured graph); up to 256 live rows the
    256- and 512-thread halving trees give the same bits."""
    node_count, verify_num, topk = 7, 16, 4
    generator = torch.Generator().manual_seed(bs)
    work = torch.zeros((rows, verify_num + topk))
    work[:bs, :node_count] = _distinct_scores(bs, node_count, generator).cpu()
    work[:bs, :node_count] = work[:bs, :node_count].sort(-1, descending=True).values
    tail = _distinct_scores(bs, topk, generator).cpu().sort(-1, descending=True).values
    work[:bs, node_count : node_count + topk] = tail
    work[bs:] = 1.0
    deltas = torch.empty(topk + 1, device=_DEVICE)
    eagle_harness_work_deltas(
        work.to(_DEVICE), deltas, _count(bs), _count(node_count), _count(verify_num)
    )
    expected = _work_deltas_reference(
        work.numpy(), bs, node_count, verify_num, topk, rows
    )
    assert np.array_equal(deltas.cpu().numpy(), expected)
    if bs <= 256:
        other = _work_deltas_reference(
            work.numpy(), bs, node_count, verify_num, topk, 512 if rows <= 256 else 256
        )
        assert np.array_equal(other, expected)


def _bitonic_sort_64(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernels' descending sort of each row's ``n <= 64`` scores: a
    bitonic network over 64 positions that skips every pair reaching past
    ``n`` and never swaps ties, so its order (not always fully sorted when
    ``n`` is not a power of two) is a fixed function of the inputs. Returns
    the values and their original positions."""
    rows, n = scores.shape
    values = scores.clone()
    order = torch.arange(n, device=scores.device).repeat(rows, 1)
    size = 2
    while size <= 64:
        stride = size // 2
        while stride:
            lower = [p for p in range(64) if not p & stride and p + stride < n]
            if lower:
                i = torch.tensor(lower, device=scores.device)
                j = i + stride
                vi, vj, oi, oj = values[:, i], values[:, j], order[:, i], order[:, j]
                swap = torch.where((i & size) == 0, vi < vj, vi > vj)
                values[:, i] = torch.where(swap, vj, vi)
                values[:, j] = torch.where(swap, vi, vj)
                order[:, i] = torch.where(swap, oj, oi)
                order[:, j] = torch.where(swap, oi, oj)
            stride //= 2
        size *= 2
    return values, order


def _lane_mask_words(mask: torch.Tensor, lane_mask: torch.Tensor) -> None:
    """Bool ``[rows, K, window]`` lane masks as int64 words: window slot ``j``
    at bit ``j % 64`` of word ``j // 64``, later words zero."""
    window = mask.shape[-1]
    bits = 1 << (torch.arange(window, device=mask.device) % 64)
    for word in range(lane_mask.shape[-1]):
        lo, hi = 64 * word, min(64 * word + 64, window)
        if lo >= hi:
            lane_mask[..., word].zero_()
            continue
        torch.sum(mask[..., lo:hi] * bits[lo:hi], dim=-1, out=lane_mask[..., word])


def _unfused_depth(
    state: dict[str, torch.Tensor],
    masks: list[torch.Tensor],
    child_p: torch.Tensor,
    child_tokens: torch.Tensor,
    expanded: torch.Tensor,
    child_hidden: torch.Tensor,
    depth: int,
    cumu_count: int,
    verify_num: int,
    num_slots: int,
) -> None:
    """The sequence the fused update replaces (child scoring and sort, the
    next frontier, the pool append, the sort and work lists, the next depth's
    bool ancestor masks ``masks[depth + 1]`` and their lane-mask words, the
    lane increments) on ``state``'s first rows."""
    rows, width, k = child_p.shape
    n = width * k
    row = torch.arange(rows, device=_DEVICE)[:, None]
    path = (child_p * state["scores"][:rows, :width, None]).reshape(rows, n)
    tokens = child_tokens.reshape(rows, n)
    layer, order = _bitonic_sort_64(path)
    best = order[:, :k]
    parent = best // k
    state["frontier_index"][depth % 2][:rows] = cumu_count + best
    state["scores"][:rows] = layer[:, :k]
    state["tokens"][:rows] = tokens.gather(1, best)
    state["hidden"][:rows] = child_hidden[row, parent]
    # Device powf: CUDA pow with a tensor exponent.
    decay = torch.pow(
        torch.tensor(0.9999, device=_DEVICE), torch.tensor(depth + 1.0, device=_DEVICE)
    )
    new = slice(cumu_count, cumu_count + n)
    state["pool_tokens"][:rows, new] = tokens
    state["pool_scores"][:rows, new] = path * decay
    state["pool_prev"][:rows, new] = expanded[:, :width].repeat_interleave(k, dim=1)
    # Work list, then the sort list's stable rank merge with the children.
    head, kept = min(verify_num, cumu_count), min(verify_num, cumu_count + n)
    merged = torch.cat([state["sort"][:rows, :head], layer], dim=1)
    pos = torch.arange(merged.shape[1], device=_DEVICE)
    above = (merged[:, None, :] > merged[:, :, None]) | (
        (merged[:, None, :] == merged[:, :, None]) & (pos[None, :] < pos[:, None])
    )
    rank = above.sum(-1)
    state["work"][:rows, :head] = state["sort"][:rows, :head]
    state["work"][:rows, head : head + k] = layer[:, :k]
    keep = rank < kept
    state["sort"][row.expand_as(rank)[keep], rank[keep]] = merged[keep]
    # The next depth's ancestors: the parents' rows, then each lane's own slot.
    if (depth + 1) * k <= num_slots:
        window = depth * k
        masks[depth + 1][:rows, :, :window] = masks[depth][row, parent, :window]
        _lane_mask_words(masks[depth + 1][:rows], state["lane_mask"][:rows])
    state["positions"][:rows] += 1
    state["slot_starts"][:rows] += k


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, name: str):
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name


# A 64-step chain, 128 lane slots (two mask words), 64 children per row.
@pytest.mark.parametrize(
    "rows,max_rows,k,steps",
    [(3, 5, 1, 64), (3, 5, 4, 33), (3, 5, 8, 16), (8, 8, 2, 64)],
)
def test_draft_depth_update_matches_the_unfused_sequence(
    rows: int, max_rows: int, k: int, steps: int
) -> None:
    """A round of depths at random widths: from the same forward outputs the
    fused update leaves every buffer bit-identical to the unfused sequence,
    ties included (few distinct probabilities and path scores); rows past
    ``rows`` (graph padding of the buffers) stay untouched."""
    gen = torch.Generator(device=_DEVICE).manual_seed(1000 * rows + 10 * k + steps)
    hidden_size = 1032  # 129 16-byte vectors per row
    nodes, verify = max(1024, k * k * steps), max(64, k * (steps + 1) + 1)
    num_slots = (steps - 1) * k
    words = (num_slots + 63) // 64

    def ints(shape, high=1000):
        return torch.randint(-1, high, shape, generator=gen, device=_DEVICE)

    def ties(shape):
        return torch.randint(1, 5, shape, generator=gen, device=_DEVICE) / 4

    state = {
        "pool_tokens": ints((max_rows, nodes)),
        "pool_scores": torch.rand((max_rows, nodes), generator=gen, device=_DEVICE),
        "pool_prev": ints((max_rows, nodes)),
        "work": torch.rand((max_rows, verify + k), generator=gen, device=_DEVICE),
        "sort": ties((max_rows, verify)).sort(dim=-1, descending=True).values,
        "tokens": ints((max_rows, k)),
        "scores": ties((max_rows, k)),
        "hidden": torch.randn(
            (max_rows, k, hidden_size), generator=gen, device=_DEVICE
        ).to(torch.bfloat16),
        "frontier_index": ints((2, max_rows, k)),
        "positions": ints((max_rows, k)),
        "slot_starts": ints((max_rows,)),
        "lane_mask": ints((max_rows, k, words), 1 << 62),
    }
    # Depth 1's lane masks: lane r sees its own slot.
    state["lane_mask"][:rows] = 0
    state["lane_mask"][:rows, :, :1] = (1 << torch.arange(k, device=_DEVICE))[:, None]
    fused = {name: t.clone() for name, t in state.items()}
    # The unfused sequence's bool masks per depth: stale ancestors, own slots.
    masks = [torch.empty(0)]
    for s in range(1, steps):
        mask = torch.rand((max_rows, k, s * k), generator=gen, device=_DEVICE) < 0.5
        mask[:, :, (s - 1) * k :] = torch.eye(k, dtype=torch.bool, device=_DEVICE)
        masks.append(mask)
    root_children = torch.arange(1, k + 1, device=_DEVICE).repeat(rows, 1)

    def fused_update(
        child_p, child_tokens, expanded, child_hidden, width, depth, cumu_count
    ):
        eagle_harness_draft_depth_update(
            child_p, child_tokens, expanded, child_hidden, fused["tokens"][:rows],
            fused["scores"][:rows], fused["hidden"][:rows],
            fused["frontier_index"][depth % 2][:rows], fused["pool_tokens"][:rows],
            fused["pool_scores"][:rows], fused["pool_prev"][:rows], fused["work"][:rows],
            fused["sort"][:rows], fused["positions"][:rows],
            fused["slot_starts"][:rows], fused["lane_mask"][:rows], _count(width),
            depth, _count(cumu_count), _count(verify_num), num_slots,
        )  # fmt: skip

    cumu_count = 1 + k
    verify_num = int(torch.randint(1, 65, (1,), generator=gen, device=_DEVICE))
    for depth in range(1, steps):
        width = int(torch.randint(1, k + 1, (1,), generator=gen, device=_DEVICE))
        # The lane forward's outputs: K children per lane, the first width expanded.
        child_p = ties((rows * k, k)).view(rows, k, k)
        child_tokens = ints((rows * k, k)).view(rows, k, k)
        child_hidden = torch.randn(
            (rows * k, hidden_size), generator=gen, device=_DEVICE
        ).to(torch.bfloat16)
        expanded = [
            root_children if depth == 1 else s["frontier_index"][(depth + 1) % 2][:rows]
            for s in (state, fused)
        ]
        _unfused_depth(
            state, masks, child_p[:, :width], child_tokens[:, :width], expanded[0],
            child_hidden.view(rows, k, -1), depth, cumu_count, verify_num, num_slots,
        )  # fmt: skip
        fused_update(
            child_p, child_tokens, expanded[1], child_hidden.view(rows, k, -1), width,
            depth, cumu_count,
        )  # fmt: skip
        cumu_count += width * k
        for name, expected in state.items():
            _assert_bitwise_equal(fused[name], expected, f"{name} at depth {depth}")


@_sampled_trees
def test_sample_children_reads_strided_rows() -> None:
    """Each request's first R of K lane rows, read in place (and the head's
    row-strided candidate ids), draw exactly what packed copies draw."""
    reqs, k, expanded, nc, vocab = 3, 4, 2, 64, 300
    gen = torch.Generator().manual_seed(7)
    logits = (torch.randn((reqs * k, nc), generator=gen) * 2).to(_DEVICE)
    cand = torch.randint(0, vocab + 20, (reqs * k, nc + 3), generator=gen).to(_DEVICE)
    cand = cand[:, :nc]
    tokens = torch.randint(0, vocab, (reqs * k, k), generator=gen).to(_DEVICE)
    scores = torch.rand((reqs * k, k), generator=gen).to(_DEVICE)
    # A sampling request, a greedy one, and one at a lower temperature.
    temps = torch.tensor([1.0, 0.0, 0.7], device=_DEVICE)

    def lanes(rows: torch.Tensor) -> torch.Tensor:
        return rows.view(reqs, k, -1)[:, :expanded]

    def draw(*rows: torch.Tensor, width: torch.Tensor | None) -> list[torch.Tensor]:
        tables = [
            torch.zeros((reqs, 1 + k, nc), device=_DEVICE),
            torch.zeros((reqs, 1 + k, nc), dtype=torch.int32, device=_DEVICE),
            torch.full((reqs, 64), -1, dtype=torch.int32, device=_DEVICE),
            torch.zeros((reqs, 64), dtype=torch.int32, device=_DEVICE),
        ]
        eagle_harness_sample_children(
            *rows, temps, *tables, width, 1, _count(5), vocab, 11,
            torch.tensor([3], device=_DEVICE), 1,
        )  # fmt: skip
        return tables

    def full(rows: torch.Tensor) -> torch.Tensor:
        return rows.view(reqs, k, -1)

    # All K lanes with the expanded width on the device draw what the expanded lanes alone draw.
    packed = [lanes(rows).contiguous() for rows in (logits, cand, tokens, scores)]
    packed_tables = draw(*packed, width=None)
    in_place = tokens.clone(), scores.clone()
    tables = draw(
        full(logits), full(cand), *map(full, in_place), width=_count(expanded)
    )
    assert (packed_tables[2][0] >= 0).any() and (packed_tables[2][1] == -1).all()
    for actual, expected in zip(
        [*map(lanes, in_place), *tables], packed[2:] + packed_tables
    ):
        assert torch.equal(actual, expected)
    # The lanes past the expanded ones keep their children.
    for actual, before in zip(in_place, (tokens, scores)):
        assert torch.equal(
            actual.view(reqs, k, k)[:, expanded:], before.view(reqs, k, k)[:, expanded:]
        )


@pytest.mark.parametrize("verify_num", [1, 16])
def test_write_verify_tree(verify_num: int) -> None:
    """Ranked nodes' tokens and parent slots, the rest the root (pool node 0)
    with parent -1, in each request's row of the next round's maps."""
    bs, nodes, slots = 3, 64, 16
    generator = torch.Generator().manual_seed(verify_num)
    prev = torch.full((bs, nodes), -1, dtype=torch.int64)
    for node in range(1, nodes):
        prev[:, node] = torch.randint(0, node, (bs,), generator=generator)
    tokens = torch.randint(0, 1000, (bs, nodes), generator=generator)
    # Ancestor-first rankings (each parent ranked first); a padded row past the live ones is never written.
    ranked = torch.zeros((bs + 1, 16), dtype=torch.int64)
    for b in range(bs):
        chosen = [0]
        while len(chosen) < 16:
            node = int(torch.randint(1, nodes, (1,), generator=generator))
            if node not in chosen and int(prev[b, node]) in chosen:
                chosen.append(node)
        ranked[b] = torch.tensor(chosen)
    rows = torch.tensor([5, 2, 9, 11], dtype=torch.int64)
    prev, tokens = (torch.cat([t, t[:1]]) for t in (prev, tokens))
    input_map = torch.zeros((12, slots), dtype=torch.int32, device=_DEVICE)
    parent_map = torch.zeros((12, slots), dtype=torch.int32, device=_DEVICE)
    eagle_harness_write_verify_tree(
        ranked.to(_DEVICE), tokens.to(_DEVICE), prev.to(_DEVICE), rows.to(_DEVICE),
        input_map, parent_map, _count(bs), _count(verify_num),
    )  # fmt: skip
    assert (input_map[11] == 0).all() and (parent_map[11] == 0).all()

    for b in range(bs):
        want_tokens = [int(tokens[b, 0])] * slots
        want_parents = [-1] * slots
        for i in range(verify_num):
            node = int(ranked[b, i])
            want_tokens[i] = int(tokens[b, node])
            parent = int(prev[b, node])
            want_parents[i] = ranked[b, :i].tolist().index(parent) if i else -1
        assert input_map[rows[b]].tolist() == want_tokens
        assert parent_map[rows[b]].tolist() == want_parents


def _sampled_round(target_rows, draft_logits, cand, topk, generator, *, temperature):
    """One round per request at ``temperature``: sample the root's K children
    (and each child's K grandchildren) from the draft, accept by rejection,
    draw the bonus; returns each request's emitted tokens (-1 past them).

    target_rows: ``[1 + K + K * K, V]`` the target's distribution at every node
    (root, children, grandchildren in pool order); draft_logits / cand:
    ``[1 + K, NC]`` the draft's logits over candidate ids at the root and at
    each child."""
    # The children kernel keys at most 1024 rows per launch: 256 requests x 3 children.
    reqs, nc = 256, cand.shape[1]
    k, vocab = topk, target_rows.shape[1]
    max_nodes, slots = 64, 1 + k
    nodes = 1 + k + k * k
    dev = "cuda"
    temps = torch.full((reqs,), temperature, device=dev)
    q_store = torch.zeros((reqs, slots, nc), device=dev)
    qid_store = torch.zeros((reqs, slots, nc), dtype=torch.int32, device=dev)
    node_slot = torch.full((reqs, max_nodes), -1, dtype=torch.int32, device=dev)
    node_pos = torch.zeros((reqs, max_nodes), dtype=torch.int32, device=dev)
    counter = torch.randint(0, 1 << 30, (1,), generator=generator).to(dev)
    seed = int(torch.randint(0, 1 << 40, (1,), generator=generator))
    # Depth 1: the root's children; depth 2: each child's children.
    root_tokens = cand[0, :k].repeat(reqs, 1).contiguous()
    eagle_harness_sample_children(
        draft_logits[:1].repeat(reqs, 1)[:, None], cand[:1].repeat(reqs, 1)[:, None],
        root_tokens[:, None], torch.zeros((reqs, 1, k), device=dev), temps, q_store,
        qid_store, node_slot, node_pos, None, 0, _count(1), vocab, seed, counter, 0,
    )  # fmt: skip
    # A child's draft row is its own (indexed by the child's rank among the root's).
    child_logits = draft_logits[1:].repeat(reqs, 1).contiguous()
    child_cand = cand[1:].repeat(reqs, 1).contiguous()
    grand_tokens = child_cand[:, :k].contiguous()
    eagle_harness_sample_children(
        child_logits.view(reqs, k, -1), child_cand.view(reqs, k, -1),
        grand_tokens.view(reqs, k, k), torch.zeros((reqs, k, k), device=dev),
        temps, q_store, qid_store, node_slot, node_pos, None, 1, _count(1 + k),
        vocab, seed, counter, 1,
    )  # fmt: skip
    tokens = torch.cat(
        [torch.zeros((reqs, 1), dtype=torch.int64, device=dev), root_tokens,
         grand_tokens.view(reqs, k * k)], dim=1,
    ).to(torch.int32)  # fmt: skip
    parents = torch.tensor(
        [-1] + [0] * k + [1 + c for c in range(k) for _ in range(k)],
        dtype=torch.int32,
        device=dev,
    ).repeat(reqs, 1)
    rows = torch.arange(reqs, device=dev)
    probas = target_rows.repeat(reqs, 1).contiguous()
    argmax = probas.argmax(dim=-1)
    q_tab = torch.zeros_like(q_store)
    qid_tab = torch.zeros_like(qid_store)
    slot_tab = torch.zeros((reqs, nodes), dtype=torch.int32, device=dev)
    pos_tab = torch.zeros_like(slot_tab)
    ranked = torch.arange(nodes, device=dev).repeat(reqs, 1)
    eagle_harness_publish_draft_q(
        ranked, node_slot, node_pos, q_store, qid_store, rows, q_tab, qid_tab,
        slot_tab, pos_tab, _count(reqs), _count(nodes),
    )  # fmt: skip
    # Every drafted node publishes a q (slot, position) naming its own candidate.
    sampled = slot_tab >= 0
    assert sampled[:, 1:].all()
    req = torch.arange(reqs, device=dev)[:, None].expand(-1, nodes)
    named = qid_tab[req, slot_tab.clamp(min=0).long(), pos_tab.long()]
    assert torch.equal(named[sampled], tokens[sampled])
    coins = torch.rand((reqs, nodes), generator=generator).to(dev)
    final_coins = torch.rand(reqs, generator=generator).to(dev)
    path, predicts, accept_length, _ = _verify(
        probas, tokens, parents, rows, (slot_tab, pos_tab, q_tab, qid_tab), coins,
        final_coins, _no_top_k(reqs * nodes), argmax,
    )  # fmt: skip
    emitted = predicts[:, :3].cpu()
    length = accept_length.cpu()
    emitted[torch.arange(3)[None, :] >= length[:, None]] = -1
    return emitted, path.cpu()


# K = 1: a sampled chain.
@_sampled_trees
@pytest.mark.parametrize("topk", [3, 1])
def test_sampled_tree_emits_the_target_distribution(topk: int) -> None:
    """Children drawn from the draft, recursive rejection and the residual bonus
    together emit exactly the target: the first token's law is the root's
    target, the second's (after an accepted child) that child's."""
    vocab, nc = 48, 32
    generator = torch.Generator().manual_seed(0)
    target = torch.softmax(
        torch.randn((1 + topk + topk * topk, vocab), generator=generator) * 1.5, dim=-1
    ).cuda()
    cand = torch.stack(
        [torch.randperm(vocab, generator=generator)[:nc] for _ in range(1 + topk)]
    ).cuda()
    draft_logits = (torch.randn((1 + topk, nc), generator=generator) * 1.5).cuda()
    first = torch.zeros(vocab)
    second = torch.zeros((topk, vocab))
    accepted = 0
    trials = 240
    for _ in range(trials):
        emitted, path = _sampled_round(
            target, draft_logits, cand, topk, generator, temperature=1.0
        )
        first += torch.bincount(emitted[:, 0], minlength=vocab).float()
        # Rows whose first token is an accepted child (node path[1]) and that emitted a second.
        child = path[:, 1].long() - 1
        accepted += int((child >= 0).sum())
        has_second = (child >= 0) & (emitted[:, 1] >= 0)
        for c in range(topk):
            rows = has_second & (child == c)
            second[c] += torch.bincount(emitted[rows, 1], minlength=vocab).float()
    total = trials * 256
    torch.testing.assert_close(first / total, target[0].cpu(), rtol=0, atol=0.01)
    if topk == 1:
        # x ~ q accepted w.p. min(1, p(x) / q(x)): sum(min(p, q)), above sum(p * q) of accepting by p.
        q = torch.softmax(draft_logits[0], dim=-1)
        p = target[0, cand[0]]
        want = float(torch.minimum(p, q).sum())
        assert want > float((p * q).sum()) + 0.05
        assert abs(accepted / total - want) < 0.01
        assert second[0].sum() > 3000
    for c in range(topk):
        if second[c].sum() > 3000:
            torch.testing.assert_close(
                second[c] / second[c].sum(), target[1 + c].cpu(), rtol=0, atol=0.02
            )


@_sampled_trees
def test_deterministic_children_emit_the_target_distribution() -> None:
    """Children without a draft q are accepted by p'(child) over the mass their
    rejected siblings left: with the residual bonus the first token's law is
    the root's target."""
    vocab, bs, trials = 16, 8192, 24
    generator = torch.Generator().manual_seed(1)
    target = torch.softmax(torch.randn(vocab, generator=generator) * 1.5, dim=-1)
    second, best = torch.topk(target, 2).indices.tolist()[::-1]
    tokens = torch.tensor([0, second, best], dtype=torch.int32, device=_DEVICE)
    tokens = tokens.repeat(bs, 1)
    parents = torch.tensor([-1, 0, 0], dtype=torch.int32, device=_DEVICE).repeat(bs, 1)
    q_tables = (
        torch.full((1, 3), -1, dtype=torch.int32, device=_DEVICE),
        torch.zeros((1, 3), dtype=torch.int32, device=_DEVICE),
        torch.zeros((1, 1, 1), device=_DEVICE),
        torch.zeros((1, 1, 1), dtype=torch.int32, device=_DEVICE),
    )
    unread = torch.full((bs * 3,), -1, dtype=torch.int64, device=_DEVICE)
    probas = target.to(_DEVICE).repeat(bs * 3, 1)
    first = torch.zeros(vocab)
    for _ in range(trials):
        _, predicts, _, _ = _verify(
            probas.clone(), tokens, parents, None, q_tables,
            torch.rand((bs, 3), device=_DEVICE), torch.rand(bs, device=_DEVICE),
            _no_top_k(bs * 3), unread,
        )  # fmt: skip
        first += torch.bincount(predicts[:, 0].long().cpu(), minlength=vocab).float()
    torch.testing.assert_close(first / (bs * trials), target, rtol=0, atol=0.005)


def _no_top_k(rows: int) -> torch.Tensor:
    """Per-row top-k of sampled (never greedy) rows."""
    return torch.full((rows,), 1 << 30, dtype=torch.int32, device=_DEVICE)


def _verify(
    probas, tokens, parents, q_rows, q_tables, coins, final_coins, top_ks, argmax
):
    """Rejection-sample each request's tree, then draw its bonus: path,
    predicts (``[bs, N]``), accept length and last row."""
    bs, n = tokens.shape
    path = torch.empty((bs, n), dtype=torch.int32, device=_DEVICE)
    predicts = torch.full((bs * n,), -1, dtype=torch.int32, device=_DEVICE)
    accept_length = torch.empty(bs, dtype=torch.int32, device=_DEVICE)
    last_row = torch.empty(bs, dtype=torch.int64, device=_DEVICE)
    eagle_harness_tree_reject_sample(
        probas, tokens, parents, q_rows, *q_tables, coins, top_ks, argmax, path,
        predicts, accept_length, last_row,
    )  # fmt: skip
    eagle_harness_residual_sample(
        probas, last_row, final_coins, top_ks, argmax, accept_length, predicts, n
    )
    return path, predicts.view(bs, n), accept_length, last_row


def _verify_sampled(probas, tokens, parents, q_tables, coins, final_coins):
    """``_verify`` of sampled rows, q tables at the requests' own rows; the
    argmax is the kernels' own, read from probas."""
    bs, n = tokens.shape
    unread = torch.full((bs * n,), -1, dtype=torch.int64, device=_DEVICE)
    _, predicts, accept_length, _ = _verify(
        probas, tokens, parents, torch.arange(bs, device=_DEVICE), q_tables, coins,
        final_coins, _no_top_k(bs * n), unread,
    )  # fmt: skip
    return predicts, accept_length


def _sample_root_children(logits, cand, tokens, *, temperature, vocab, seed):
    """Redraw each request's ``[bs, K]`` root children in place from its
    ``[bs, NC]`` draft logits over ``cand`` at ``temperature``; returns the q
    tables (store, ids, node slots, node positions)."""
    bs, nc = logits.shape
    k = tokens.shape[1]
    tables = (
        torch.zeros((bs, 1, nc), device=_DEVICE),
        torch.zeros((bs, 1, nc), dtype=torch.int32, device=_DEVICE),
        torch.full((bs, 8), -1, dtype=torch.int32, device=_DEVICE),
        torch.zeros((bs, 8), dtype=torch.int32, device=_DEVICE),
    )
    eagle_harness_sample_children(
        logits[:, None], cand[:, None], tokens[:, None],
        torch.zeros((bs, 1, k), device=_DEVICE),
        torch.full((bs,), temperature, device=_DEVICE), *tables, None, 0, _count(1),
        vocab, seed, torch.zeros(1, dtype=torch.int64, device=_DEVICE), 0,
    )  # fmt: skip
    return tables


@_sampled_trees
def test_exhausted_residual_accepts_the_target_argmax() -> None:
    """q one-hot on the target's one-hot token (a logit gap past fp32 exp): the
    drawn child is accepted for every coin, even one just below 1."""
    bs, vocab, nc, k = 64, 300, 16, 3
    logits = torch.full((bs, nc), -200.0, device=_DEVICE)
    logits[:, 5] = 0.0
    cand = torch.arange(nc, device=_DEVICE).repeat(bs, 1).contiguous()
    tokens = cand[:, :k].contiguous()
    q_store, qid_store, node_slot, node_pos = _sample_root_children(
        logits, cand, tokens, temperature=1.0, vocab=vocab, seed=3
    )
    assert (tokens[:, 0] == 5).all()
    tree = (
        torch.stack([torch.full((bs,), 7, device=_DEVICE), tokens[:, 0]], 1).to(torch.int32),
        torch.tensor([-1, 0], dtype=torch.int32, device=_DEVICE).repeat(bs, 1),
        (
            torch.stack([torch.full((bs,), -1, device=_DEVICE), node_slot[:, 1]], 1).to(torch.int32),
            torch.stack([torch.zeros(bs, device=_DEVICE), node_pos[:, 1]], 1).to(torch.int32),
            q_store, qid_store,
        ),
    )  # fmt: skip
    probas = torch.zeros((bs * 2, vocab), device=_DEVICE)
    probas[:, 5] = 1.0
    coins = torch.full((bs, 2), 1.0 - 2**-24, device=_DEVICE)
    predicts, accept_length = _verify_sampled(
        probas, *tree, coins, torch.rand(bs, device=_DEVICE)
    )
    assert (accept_length == 2).all() and (predicts[:, 0] == 5).all()


@_sampled_trees
def test_sampled_children_follow_the_tempered_draft() -> None:
    """The first child's law is softmax(logits / T) over the candidates in
    the vocabulary, every candidate reachable: q is not cut to the request's
    top-k / top-p (a cut q narrower than K leaves children that can never be
    accepted while the target keeps mass at the candidates it drops)."""
    # 1024 rows: the most one launch keys (MAX_KEYED); 16 seeds give 16384 draws.
    bs, vocab, nc, k, temperature = 1024, 300, 16, 2, 0.6
    gen = torch.Generator().manual_seed(4)
    logits = torch.randn((1, nc), generator=gen) * 0.8
    cand = torch.randperm(vocab, generator=gen)[:nc]
    cand[3] = vocab + 5  # past the vocabulary: never drawn
    want = torch.zeros(vocab + 8)
    keep = cand < vocab
    want[cand[keep]] = torch.softmax(logits[0, keep] / temperature, -1)
    first = torch.zeros(vocab + 8)
    for seed in range(16):
        tokens = cand[:k].to(_DEVICE).repeat(bs, 1).contiguous()
        _sample_root_children(
            logits.to(_DEVICE).repeat(bs, 1).contiguous(),
            cand.to(_DEVICE).repeat(bs, 1).contiguous(),
            tokens, temperature=temperature, vocab=vocab, seed=seed,
        )  # fmt: skip
        assert (tokens[:, 0] != tokens[:, 1]).all()
        first += torch.bincount(tokens[:, 0].cpu(), minlength=vocab + 8).float()
    torch.testing.assert_close(first / (16 * bs), want, rtol=0, atol=0.01)


@_sampled_trees
def test_sampled_tree_emits_a_cut_target_from_an_uncut_draft() -> None:
    """A low-temperature draft against a target cut to a few tokens (a
    request's top-k / top-p), one of them in the draft's tail: the tree still
    emits exactly the target, and the root accepts a child more often than
    the target mass inside the draft's own top-p (the bound a cut q had)."""
    topk, vocab, nc, temperature = 3, 48, 32, 0.6
    generator = torch.Generator().manual_seed(2)
    cand = torch.stack(
        [torch.randperm(vocab, generator=generator)[:nc] for _ in range(1 + topk)]
    )
    draft_logits = torch.randn((1 + topk, nc), generator=generator) * 1.5
    draft_logits[0, :3] = torch.tensor([6.0, 4.5, 3.0])
    q = torch.softmax(draft_logits[0] / temperature, -1)
    # The draft's top-p 0.95 keeps candidates 0 and 1 only; the target puts 0.3 on candidate 2.
    assert q[0] + q[1] > 0.95 > q[0]
    target = torch.softmax(
        torch.randn((1 + topk + topk * topk, vocab), generator=generator) * 1.5, dim=-1
    )
    target[0] = 0.0
    target[0, cand[0, :3]] = torch.tensor([0.6, 0.1, 0.3])
    first = torch.zeros(vocab)
    accepted = 0
    trials = 120
    for _ in range(trials):
        emitted, path = _sampled_round(
            target.cuda(), draft_logits.cuda(), cand.cuda(), topk, generator,
            temperature=temperature,
        )  # fmt: skip
        first += torch.bincount(emitted[:, 0], minlength=vocab).float()
        accepted += int((path[:, 1] >= 0).sum())
    total = trials * 256
    torch.testing.assert_close(first / total, target[0], rtol=0, atol=0.01)
    # A q cut to its top-p accepts at most 0.6 + 0.1; uncut, recursive rejection gives about 0.8.
    assert accepted / total > 0.75


@_sampled_trees
def test_publish_marks_slots_past_the_verify_width_deterministic() -> None:
    bs, nodes, nc = 4, 8, 16
    ranked = torch.arange(nodes, device=_DEVICE).repeat(bs, 1)
    node_slot = torch.zeros((bs, 64), dtype=torch.int32, device=_DEVICE)
    node_pos = torch.ones_like(node_slot)
    q_store = torch.rand((bs, 3, nc), device=_DEVICE)
    qid_store = torch.randint(0, 100, (bs, 3, nc), dtype=torch.int32, device=_DEVICE)
    slot_tab = torch.full((bs + 1, nodes), 7, dtype=torch.int32, device=_DEVICE)
    pos_tab = torch.zeros_like(slot_tab)
    q_tab = torch.zeros((bs + 1, 3, nc), device=_DEVICE)
    qid_tab = torch.zeros((bs + 1, 3, nc), dtype=torch.int32, device=_DEVICE)
    rows = torch.arange(1, bs + 1, device=_DEVICE)
    eagle_harness_publish_draft_q(
        ranked, node_slot, node_pos, q_store, qid_store, rows, q_tab, qid_tab,
        slot_tab, pos_tab, _count(bs), _count(5),
    )  # fmt: skip
    assert (slot_tab[1:, 0] == -1).all()  # the root
    assert (slot_tab[1:, 1:5] == 0).all()
    assert (slot_tab[1:, 5:] == -1).all()  # past the verify width
    torch.testing.assert_close(q_tab[1:], q_store, rtol=0, atol=0)


@_sampled_trees
def test_vanished_residual_takes_the_rows_first_argmax() -> None:
    """A sampled row whose residual vanishes takes torch.argmax of its target
    row as the bonus, although the rejection already lowered that entry: the
    drawn child (p = 0) is rejected, and q equal to p on the other candidates
    leaves no residual. The target ties at tokens 50 and 20 (q position 0 and
    1): the lower token wins."""
    bs, vocab, nc = 64, 300, 16
    ids = torch.arange(nc, dtype=torch.int32, device=_DEVICE)
    ids[:4] = torch.tensor([50, 20, 80, 9], dtype=torch.int32)
    q = torch.zeros(nc, device=_DEVICE)
    q[:4] = torch.tensor([0.375, 0.375, 0.25 - 3.0e-8, 3.0e-8])

    def rows(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=_DEVICE).repeat(bs, 1)

    # A root (token 7) and one child (token 9) drawn from q (slot 0, position 3).
    tokens, parents = rows([7, 9]), rows([-1, 0])
    q_tables = (rows([-1, 0]), rows([0, 3]), q.repeat(bs, 1, 1), ids.repeat(bs, 1, 1))
    probas = torch.zeros((bs * 2, vocab), device=_DEVICE)
    probas[:, [50, 20, 80]] = torch.tensor([0.375, 0.375, 0.25], device=_DEVICE)
    coins = torch.rand((bs, 2), device=_DEVICE)
    # Final coins below 0.99: the bonus row's 3e-8 residual left on token 80 is never drawn.
    predicts, accept_length = _verify_sampled(
        probas, tokens, parents, q_tables, coins, torch.rand(bs, device=_DEVICE) * 0.99
    )
    assert (accept_length == 1).all() and (predicts[:, 0] == 20).all()
    # The root's row: its argmax set to 1 over the vanished residual.
    assert (probas[0::2, 20] == 1.0).all() and (probas[0::2, 50] < 1e-6).all()


@_sampled_trees
@pytest.mark.parametrize("vocab", [151936, 40001])
def test_residual_bonus_inverts_the_cdf_of_a_wide_row(vocab: int) -> None:
    """Wide rows stage each thread's segment in several runs: the bonus is the
    token whose CDF interval holds the coin (aimed at interval middles, clear
    of rounding), over an unnormalized row."""
    bs, n, positive = 16, 4, 64
    gen = torch.Generator().manual_seed(vocab)
    probas = torch.zeros((bs * n, vocab))
    idx = torch.stack(
        [torch.randperm(vocab, generator=gen)[:positive] for _ in range(bs * n)]
    )
    probas.scatter_(1, idx, torch.rand((bs * n, positive), generator=gen) + 0.5)
    last_row = torch.arange(bs) * n + torch.randint(0, n, (bs,), generator=gen)
    expected = idx[last_row, torch.randint(0, positive, (bs,), generator=gen)]
    rows = probas[last_row].double()
    mass = rows.gather(1, expected[:, None]).squeeze(1)
    below = rows.cumsum(-1).gather(1, expected[:, None]).squeeze(1) - mass
    coins = ((below + 0.5 * mass) / rows.sum(-1)).float()
    predicts = torch.full((bs * n,), -1, dtype=torch.int32, device=_DEVICE)
    eagle_harness_residual_sample(
        probas.to(_DEVICE), last_row.to(_DEVICE), coins.to(_DEVICE),
        _no_top_k(bs * n), torch.full((bs * n,), -1, dtype=torch.int64, device=_DEVICE),
        torch.full((bs,), n, dtype=torch.int32, device=_DEVICE), predicts, n,
    )  # fmt: skip
    assert torch.equal(predicts.view(bs, n)[:, -1].cpu().long(), expected)


def _triton_tree_round(rows: int, depth: int, k: int = 2) -> None:
    """One depth of the Triton build's tree kernels at ``rows`` live rows."""
    hidden_size, nodes, verify, num_slots = 64, 1024, 64, 64

    def zeros(*shape, dtype=torch.int64):
        return torch.zeros(shape, dtype=dtype, device=_DEVICE)

    def scores(*shape):
        return torch.rand(shape, device=_DEVICE)

    pool_tokens, pool_prev = zeros(rows, nodes), zeros(rows, nodes)
    pool_scores = scores(rows, nodes)
    work, sort = scores(rows, verify + k), scores(rows, verify)
    eh_triton.triton_eagle_harness_draft_depth_update(
        scores(rows, k, k), zeros(rows, k, k), zeros(rows, k),
        torch.randn((rows, k, hidden_size), device=_DEVICE).to(torch.bfloat16),
        zeros(rows, k), scores(rows, k),
        zeros(rows, k, hidden_size, dtype=torch.bfloat16), zeros(rows, k),
        pool_tokens, pool_scores, pool_prev, work, sort, zeros(rows, k), zeros(rows),
        zeros(rows, k, 1), _count(k), depth, _count(1 + k), _count(16), num_slots,
    )  # fmt: skip
    eh_triton.triton_eagle_harness_update_node_data(
        pool_scores, pool_tokens, work, sort, scores(rows, k),
        zeros(rows, k, dtype=torch.int32),
    )  # fmt: skip
    values, indices = scores(rows, k + 2), zeros(rows, k + 2)
    eh_triton.triton_eagle_harness_stable_topk_desc(
        work, _count(rows), _count(verify), _count(k), values, indices
    )
    # The verify tree takes the k ranked nodes: ``indices`` holds k + 2 columns.
    eh_triton.triton_eagle_harness_write_verify_tree(
        indices, pool_tokens, pool_prev, zeros(rows, verify),
        zeros(rows, 16, dtype=torch.int32), zeros(rows, 16, dtype=torch.int32),
        _count(rows), _count(k),
    )  # fmt: skip


def test_triton_tree_kernels_do_not_recompile_across_rounds() -> None:
    """Row counts and depths are runtime arguments of the Triton build: rounds
    at new batch sizes and depths reuse the compiled kernels."""
    _triton_tree_round(rows=5, depth=2)
    with assert_no_triton_compile(
        eh_tree._draft_depth_update_kernel,
        eh_tree._update_node_data_kernel,
        eh_tree._stable_topk_desc_kernel,
        eh_tree._write_verify_tree_kernel,
    ):
        for rows, depth in ((1, 1), (16, 16), (17, 31), (32, 3)):
            _triton_tree_round(rows=rows, depth=depth)


def _triton_sampled_round(
    bs: int, slot_base: int, launch: int, width: int, logit_rows: bool = False
) -> None:
    """One sampled round of the Triton build's sampled-tree kernels at ``bs``
    requests: children of ``width`` expanded rows, the q publish, the tree
    rejection and the bonus, of dense rows or of logit rows."""
    k, nc, vocab, nodes, slots = 2, 32, 300, 7, 4

    def int32(*shape, fill=0):
        return torch.full(shape, fill, dtype=torch.int32, device=_DEVICE)

    q_store = torch.zeros((bs, slots, nc), device=_DEVICE)
    qid_store = int32(bs, slots, nc)
    node_slot, node_pos = int32(bs, 64, fill=-1), int32(bs, 64)
    eh_triton.triton_eagle_harness_sample_children(
        torch.randn((bs, 2, nc), device=_DEVICE),
        torch.randint(0, vocab, (bs, 2, nc), device=_DEVICE),
        torch.zeros((bs, 2, k), dtype=torch.int64, device=_DEVICE),
        torch.zeros((bs, 2, k), device=_DEVICE),
        torch.ones(bs, device=_DEVICE), q_store, qid_store, node_slot, node_pos,
        _count(width), slot_base, _count(1 + slot_base), vocab, 11,
        torch.tensor([slot_base], dtype=torch.int64, device=_DEVICE), launch,
    )  # fmt: skip
    rows = torch.arange(bs, device=_DEVICE)
    slot_tab, pos_tab = int32(bs, nodes), int32(bs, nodes)
    eh_triton.triton_eagle_harness_publish_draft_q(
        torch.arange(nodes, device=_DEVICE).repeat(bs, 1), node_slot, node_pos,
        q_store, qid_store, rows, torch.zeros_like(q_store), torch.zeros_like(qid_store),
        slot_tab, pos_tab, _count(bs), _count(nodes),
    )  # fmt: skip
    probas = torch.softmax(torch.randn((bs * nodes, vocab), device=_DEVICE), -1)
    rows_kw = {}
    if logit_rows:
        logits = torch.randn((bs * nodes, vocab), device=_DEVICE)
        stats = triton_softmax.softmax_row_stats(
            logits, torch.ones(bs, device=_DEVICE), torch.empty((bs * nodes, 3), device=_DEVICE),
            index=rows.to(torch.int32), rows_per_index=nodes,
        )  # fmt: skip
        overrides = (
            int32(bs * nodes, nc + nodes + 1),
            torch.empty((bs * nodes, nc + nodes + 1), device=_DEVICE),
        )
        rows_kw = dict(logits=logits, row_stats=stats, overrides=overrides)
        probas = probas[:bs]
    tokens = int32(bs, nodes)
    parents = torch.tensor(
        [-1, 0, 0, 1, 1, 2, 2], dtype=torch.int32, device=_DEVICE
    ).repeat(bs, 1)
    top_ks = int32(bs * nodes, fill=1 << 30)
    argmax = torch.zeros(bs * nodes, dtype=torch.int64, device=_DEVICE)
    path, predicts, length = int32(bs, nodes), int32(bs * nodes), int32(bs)
    last_row = torch.zeros(bs, dtype=torch.int64, device=_DEVICE)
    eh_triton.triton_eagle_harness_tree_reject_sample(
        probas, tokens, parents, rows, slot_tab, pos_tab, q_store, qid_store,
        torch.rand((bs, nodes), device=_DEVICE), top_ks, argmax, path, predicts,
        length, last_row, **rows_kw,
    )  # fmt: skip
    eh_triton.triton_eagle_harness_residual_sample(
        probas, last_row, torch.rand(bs, device=_DEVICE), top_ks, argmax, length,
        predicts, nodes, **rows_kw,
    )  # fmt: skip


def test_triton_sampled_tree_kernels_do_not_recompile_across_rounds() -> None:
    """Request counts, widths, slot bases and launches are runtime arguments
    of the Triton build's sampled-tree kernels: new rounds reuse them, on
    dense rows and on logit rows."""
    for logit_rows in (False, True):
        _triton_sampled_round(5, 0, 0, 2, logit_rows)
    with assert_no_triton_compile(
        eh_sampled._sample_children_kernel,
        eh_sampled._publish_draft_q_kernel,
        eh_sampled._tree_reject_nodes_kernel,
        eh_sampled._tree_reject_path_kernel,
        eh_sampled._residual_sample_kernel,
        triton_softmax._softmax_row_stats_kernel,
    ):
        for bs, slot_base, launch, width in (
            (1, 1, 1, 1),
            (16, 2, 17, 2),
            (32, 1, 63, 1),
        ):
            for logit_rows in (False, True):
                _triton_sampled_round(bs, slot_base, launch, width, logit_rows)


@_sampled_trees
def test_tree_verify_reads_rows_past_int32_offsets() -> None:
    """Target rows whose element offsets pass 2**31 (a row stride past
    2**31 / rows) verify and draw exactly what packed rows do."""
    bs, n, nc, vocab = 2, 3, 8, 64
    rows = bs * n
    stride = (2**31 // (rows - 1) // 128 + 1) * 128
    storage = torch.empty((rows - 1) * stride + vocab, device=_DEVICE)
    wide = storage.as_strided((rows, vocab), (stride, 1))
    assert (rows - 1) * stride > 2**31
    gen = torch.Generator().manual_seed(9)
    packed = torch.softmax(torch.randn((rows, vocab), generator=gen), -1).to(_DEVICE)
    wide.copy_(packed)
    ids = torch.randperm(vocab, generator=gen)[:nc].to(torch.int32)
    q = torch.softmax(torch.randn(nc, generator=gen), -1)
    tokens = torch.cat(
        [torch.zeros((bs, 1), dtype=torch.int32), ids[[1, 4]].repeat(bs, 1)], 1
    )
    q_tables = (
        torch.tensor([[-1, 0, 0]] * bs, dtype=torch.int32),
        torch.tensor([[0, 1, 4]] * bs, dtype=torch.int32),
        q.repeat(bs, 1, 1),
        ids.repeat(bs, 1, 1),
    )
    parents = torch.tensor([[-1, 0, 0]] * bs, dtype=torch.int32)
    # Coins that reject both children: the bonus is drawn from the root's residual.
    coins = torch.full((bs, n), 1.0 - 2**-24)
    final = torch.rand(bs, generator=gen)
    args = [
        t.to(_DEVICE) for t in (tokens.contiguous(), parents, *q_tables, coins, final)
    ]
    outs = []
    for probas in (packed, wide):
        tokens_d, parents_d, *tables, coins_d, final_d = args
        out = _verify(
            probas, tokens_d, parents_d, torch.arange(bs, device=_DEVICE), tables,
            coins_d, final_d, _no_top_k(rows), torch.zeros(rows, dtype=torch.int64, device=_DEVICE),
        )  # fmt: skip
        outs.append((*out, probas.clone()))
    for actual, expected in zip(outs[1], outs[0]):
        assert torch.equal(actual, expected)


def _random_trees(gen, bs, n, nc, vocab, live):
    """Request ``b``'s first ``live[b]`` nodes form a random tree (each a
    child of an earlier node), the rest are dead (parent -1, token 0). An
    expanded node's children are drawn from its q slot (distinct positions,
    q > 0; the q table keeps some zeros) or, for a quarter of the nodes, are
    free tokens, siblings often repeating one. Returns tokens, parents and
    the q tables (slot, position, q, ids)."""
    tokens = torch.zeros((bs, n), dtype=torch.int32)
    parents = torch.full((bs, n), -1, dtype=torch.int32)
    q_slot = torch.full((bs, n), -1, dtype=torch.int32)
    q_pos = torch.zeros((bs, n), dtype=torch.int32)
    q_store = torch.zeros((bs, n, nc))
    qid_store = torch.zeros((bs, n, nc), dtype=torch.int32)
    for b in range(bs):
        for i in range(1, live[b]):
            parents[b, i] = int(torch.randint(0, i, (1,), generator=gen))
        for node in range(live[b]):
            kids = (parents[b] == node).nonzero().flatten().tolist()
            if not kids:
                continue
            if float(torch.rand((), generator=gen)) < 0.25:
                pool = torch.randint(0, vocab, (2,), generator=gen)
                for c in kids:
                    tokens[b, c] = pool[int(torch.randint(0, 2, (1,), generator=gen))]
                continue
            q = torch.softmax(torch.randn(nc, generator=gen) * 2, -1)
            q[len(kids) :][torch.rand(nc - len(kids), generator=gen) < 0.2] = 0.0
            perm = torch.randperm(nc, generator=gen)
            q_store[b, node] = q[perm]
            qid_store[b, node] = torch.randperm(vocab, generator=gen)[:nc].to(
                torch.int32
            )
            # Children at the positions the first len(kids) entries of q moved to (q > 0).
            pos = torch.argsort(perm)[: len(kids)]
            for c, p in zip(kids, pos.tolist()):
                q_slot[b, c], q_pos[b, c] = node, p
                tokens[b, c] = qid_store[b, node, p]
    return tokens, parents, (q_slot, q_pos, q_store, qid_store)


def _verify_logit_rows(logits, temperature, tree, q_rows, q_tables, coins, final_coins,top_ks):  # fmt: skip
    """``_verify`` of the target ``softmax(logits / T)`` (temperature per
    request) from the dense p' (``softmax_rows``) and from logit rows: the
    two outputs, the dense rows before and after, the logit rows' bonus
    scratch and overrides."""
    tokens, parents = tree
    bs, n = tokens.shape
    rows, vocab = logits.shape
    index = torch.arange(bs, dtype=torch.int32, device=_DEVICE)
    target = triton_softmax.softmax_rows(
        logits, temperature, torch.empty((rows, vocab), device=_DEVICE), index=index,
        rows_per_index=n,
    )  # fmt: skip
    argmax = logits.float().argmax(-1)
    probas = target.clone()
    dense = _verify(
        probas, tokens, parents, q_rows, q_tables, coins, final_coins, top_ks, argmax
    )
    stats = triton_softmax.softmax_row_stats(
        logits, temperature, torch.empty((rows, 3), device=_DEVICE), index=index,
        rows_per_index=n,
    )  # fmt: skip
    width = q_tables[2].size(2) + n + 1
    # Garbage in every column: the verify writes each id.
    overrides = (
        torch.full((rows, width), -7, dtype=torch.int32, device=_DEVICE),
        torch.full((rows, width), float("nan"), device=_DEVICE),
    )
    scratch = torch.full((bs, vocab), float("nan"), device=_DEVICE)
    path = torch.empty((bs, n), dtype=torch.int32, device=_DEVICE)
    predicts = torch.full((bs * n,), -1, dtype=torch.int32, device=_DEVICE)
    accept_length = torch.empty(bs, dtype=torch.int32, device=_DEVICE)
    last_row = torch.empty(bs, dtype=torch.int64, device=_DEVICE)
    logit_rows = dict(logits=logits, row_stats=stats, overrides=overrides)
    eagle_harness_tree_reject_sample(
        scratch, tokens, parents, q_rows, *q_tables, coins, top_ks, argmax, path,
        predicts, accept_length, last_row, **logit_rows,
    )  # fmt: skip
    eagle_harness_residual_sample(
        scratch, last_row, final_coins, top_ks, argmax, accept_length, predicts, n,
        **logit_rows,
    )  # fmt: skip
    logit = (path, predicts.view(bs, n), accept_length, last_row)
    return dense, logit, target, probas, scratch, overrides


def _with_overrides(target, overrides):
    """The rows of ``target`` with their override columns written, the
    last column (the pinned argmax) after the others."""
    ids, vals = (t.cpu() for t in overrides)
    assert (ids >= -1).all(), "an override id left unwritten"
    rows = target.cpu().clone()
    r, c = (ids[:, :-1] >= 0).nonzero(as_tuple=True)
    rows[r, ids[r, c].long()] = vals[r, c]
    pinned = (ids[:, -1] >= 0).nonzero().flatten()
    rows[pinned, ids[pinned, -1].long()] = vals[pinned, -1]
    return rows


def _assert_logit_rows_match(dense, logit, target, probas, scratch, overrides, greedy):
    """Logit rows decide and draw what the dense rows do, rewrite the rows
    the dense verify rewrote, and rebuild each sampled request's bonus row."""
    for name, want, got in zip(
        ("path", "predicts", "length", "last row"), dense, logit
    ):
        assert torch.equal(got, want), name
    rows = _with_overrides(target, overrides)
    assert torch.equal(rows.view(torch.int32), probas.cpu().view(torch.int32))
    sampled = ~greedy.cpu()
    last = dense[3].cpu()[sampled]
    want = probas.cpu()[last]
    assert torch.equal(scratch.cpu()[sampled].view(torch.int32), want.view(torch.int32))


@_logit_rows
@pytest.mark.parametrize(
    "vocab,dtype,widths,has_q",
    [
        (300, torch.float32, "random", True),
        (40001, torch.bfloat16, "random", True),
        (300, torch.bfloat16, "random", False),
        (300, torch.float32, "w0", True),
    ],
)
def test_logit_rows_verify_bit_for_bit_as_the_dense_rows(
    vocab: int, dtype: torch.dtype, widths: str, has_q: bool
) -> None:
    """Logit rows (the target recomputed from ``softmax_row_stats``) accept,
    emit and draw bit for bit what the dense p' does over random trees:
    children drawn from q and free ones, greedy (top-k 1) requests among
    sampled ones, dead nodes, W0 rounds (a lone root), temperatures down to
    0. The overrides rewrite the rows the dense verify rewrote, and the
    bonus scratch holds the dense last row."""
    bs, n, nc = 48, 16, 24
    gen = torch.Generator().manual_seed(vocab + 2 * has_q + (widths == "w0"))
    if widths == "w0":
        live = [1] * bs
    else:
        live = torch.randint(1, n + 1, (bs,), generator=gen).tolist()
        live[:3] = [n, 2, 1]
    tokens, parents, q_tables = _random_trees(gen, bs, n, nc, vocab, live)
    logits = torch.randn((bs * n, vocab), generator=gen) * 3
    # Children's tokens high in their parent's row: accepted and rejected both occur.
    for b in range(bs):
        for c in range(1, live[b]):
            row = b * n + int(parents[b, c])
            logits[row, int(tokens[b, c])] += float(torch.rand((), generator=gen)) * 12
    logits[torch.tensor([i >= w for w in live for i in range(n)])] = 0.0  # dead rows
    temperature = torch.tensor([0.0, 0.3, 0.7, 1.0, 1.5])[
        torch.randint(0, 5, (bs,), generator=gen)
    ]
    greedy = torch.rand(bs, generator=gen) < 0.25
    greedy[:3] = False
    top_ks = torch.where(greedy, 1, 1 << 30).to(torch.int32).repeat_interleave(n)
    if has_q:
        q_rows = torch.arange(bs, device=_DEVICE)
        q_tables = tuple(t.to(_DEVICE) for t in q_tables)
    else:
        q_rows = None
        q_tables = (
            torch.full((1, n), -1, dtype=torch.int32, device=_DEVICE),
            torch.zeros((1, n), dtype=torch.int32, device=_DEVICE),
            torch.zeros((1, 1, 1), device=_DEVICE),
            torch.zeros((1, 1, 1), dtype=torch.int32, device=_DEVICE),
        )
    tree = (tokens.to(_DEVICE), parents.to(_DEVICE))
    accepted = 0
    for _ in range(4):
        out = _verify_logit_rows(
            logits.to(dtype).to(_DEVICE), temperature.to(_DEVICE), tree, q_rows,
            q_tables, torch.rand((bs, n), generator=gen).to(_DEVICE),
            torch.rand(bs, generator=gen).to(_DEVICE), top_ks.to(_DEVICE),
        )  # fmt: skip
        _assert_logit_rows_match(*out, greedy)
        accepted += int(out[0][2].sum()) - bs
    if widths != "w0":
        assert 0 < accepted < 4 * (sum(live) - bs)


@_logit_rows
def test_logit_rows_pin_the_vanished_residuals_argmax() -> None:
    """A vanished residual (test_vanished_residual_takes_the_rows_first_argmax
    with q equal to p' at the target's three tokens) pins the row's first
    argmax through the override's last column, as the dense row is set."""
    bs, vocab, nc = 64, 300, 16
    logits = torch.full((2 * bs, vocab), float("-inf"), device=_DEVICE)
    logits[:, [50, 20, 80]] = torch.tensor([1.5, 1.5, 1.0], device=_DEVICE)
    temperature = torch.ones(bs, device=_DEVICE)
    index = torch.arange(bs, dtype=torch.int32, device=_DEVICE)
    p = triton_softmax.softmax_rows(
        logits, temperature, torch.empty_like(logits), index=index, rows_per_index=2
    )[0]
    ids = torch.arange(nc, dtype=torch.int32, device=_DEVICE)
    ids[:4] = torch.tensor([50, 20, 80, 9], dtype=torch.int32)
    q = torch.zeros(nc, device=_DEVICE)
    q[:4] = torch.stack(
        [p[50], p[20], p[80] - 3.0e-8, torch.tensor(3.0e-8, device=_DEVICE)]
    )

    def rows(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=_DEVICE).repeat(bs, 1)

    # A root (token 7) and one child (token 9, p' = 0) drawn from q (slot 0, position 3).
    tree = (rows([7, 9]), rows([-1, 0]))
    q_tables = (rows([-1, 0]), rows([0, 3]), q.repeat(bs, 1, 1), ids.repeat(bs, 1, 1))
    out = _verify_logit_rows(
        logits, temperature, tree, torch.arange(bs, device=_DEVICE), q_tables,
        torch.rand((bs, 2), device=_DEVICE), torch.rand(bs, device=_DEVICE) * 0.99,
        _no_top_k(2 * bs),
    )  # fmt: skip
    _assert_logit_rows_match(*out, torch.zeros(bs, dtype=torch.bool))
    dense, _, _, probas, _, overrides = out
    assert (dense[2] == 1).all() and (probas[0::2, 20] == 1.0).all()
    assert (overrides[0][0::2, -1] == 20).all()


@_logit_rows
def test_logit_rows_read_rows_past_int32_offsets() -> None:
    """Logit rows whose element offsets pass 2**31 (the last two rows, so
    the last node with a child too) verify, rewrite and draw exactly what
    packed logits do: one request rejects at its root, the last one accepts
    its whole chain and draws its bonus from the last row."""
    bs, n, nc, vocab = 2, 3, 8, 64
    rows = bs * n
    stride = (2**31 // (rows - 2) // 128 + 1) * 128
    assert (rows - 2) * stride > 2**31
    storage = torch.empty(
        (rows - 1) * stride + vocab, dtype=torch.bfloat16, device=_DEVICE
    )
    wide = storage.as_strided((rows, vocab), (stride, 1))
    gen = torch.Generator().manual_seed(9)
    packed = (torch.randn((rows, vocab), generator=gen) * 3).to(torch.bfloat16)
    packed = packed.to(_DEVICE)
    wide.copy_(packed)
    # Two chains. Request 0's children are deterministic (no q) and coins
    # just below 1 reject the root's. Request 1's are drawn from q, so each
    # of its rows' candidate values lands in the overrides (every row past
    # 2**31 reaches a compared output), and coins of 0 accept them all (p' > 0).
    ids = torch.stack([torch.randperm(vocab, generator=gen)[:nc] for _ in range(2)])
    ids = ids.to(torch.int32)
    q = torch.softmax(torch.randn((2, nc), generator=gen), -1)
    tokens = torch.randint(0, vocab, (bs, n), generator=gen, dtype=torch.int32)
    tokens[1, 1:] = ids[[0, 1], [2, 5]]
    tree = (tokens, torch.tensor([[-1, 0, 1]] * bs, dtype=torch.int32))
    tree = tuple(t.to(_DEVICE) for t in tree)
    q_tables = (
        torch.tensor([[-1, -1, -1], [-1, 0, 1]], dtype=torch.int32),
        torch.tensor([[0, 0, 0], [0, 2, 5]], dtype=torch.int32),
        q.repeat(bs, 1, 1),
        ids.repeat(bs, 1, 1),
    )
    q_tables = tuple(t.to(_DEVICE) for t in q_tables)
    q_rows = torch.arange(bs, device=_DEVICE)
    coins = torch.zeros((bs, n), device=_DEVICE)
    coins[0] = 1.0 - 2**-24
    temperature = torch.tensor([0.7, 1.3], device=_DEVICE)
    final = torch.rand(bs, generator=gen).to(_DEVICE)
    outs = [
        _verify_logit_rows(
            logits, temperature, tree, q_rows, q_tables, coins, final, _no_top_k(rows)
        )
        for logits in (packed, wide)
    ]
    for out in outs:
        _assert_logit_rows_match(*out, torch.zeros(bs, dtype=torch.bool))
    assert outs[1][1][3].tolist() == [0, rows - 1]
    # Rows 3 and 4 wrote their candidates (their values are compared below).
    assert torch.equal(outs[1][5][0][3:5, :nc].cpu(), ids)

    def flat(out):
        dense, logit, target, probas, scratch, overrides = out
        return (*dense, *logit, target, probas, scratch, *overrides)

    for i, (want, got) in enumerate(zip(flat(outs[0]), flat(outs[1]))):
        _assert_bitwise_equal(got, want, f"output {i}")


@_logit_rows
def test_logit_rows_need_logits_row_stats_and_overrides() -> None:
    """The verify ops reject a partial set of the logit-row arguments rather
    than verify the dense rows without them."""
    bs, n, vocab = 1, 2, 16
    rows, width = bs * n, 1 + n + 1

    def zeros(*shape, dtype=torch.float32):
        return torch.zeros(shape, dtype=dtype, device=_DEVICE)

    logits, stats = zeros(rows, vocab), zeros(rows, 3)
    overrides = (zeros(rows, width, dtype=torch.int32), zeros(rows, width))
    probas, top_ks = zeros(rows, vocab), _no_top_k(rows)
    argmax, last_row = zeros(rows, dtype=torch.int64), zeros(bs, dtype=torch.int64)
    predicts, length = zeros(rows, dtype=torch.int32), zeros(bs, dtype=torch.int32)
    q_tables = (
        torch.full((1, n), -1, dtype=torch.int32, device=_DEVICE),
        zeros(1, n, dtype=torch.int32), zeros(1, 1, 1), zeros(1, 1, 1, dtype=torch.int32),
    )  # fmt: skip
    for partial in (
        dict(row_stats=stats),
        dict(overrides=overrides),
        dict(logits=logits, row_stats=stats),
        dict(logits=logits, overrides=overrides),
    ):
        with pytest.raises(ValueError, match="logit rows need"):
            eagle_harness_tree_reject_sample(
                probas, zeros(bs, n, dtype=torch.int32),
                torch.tensor([[-1, 0]], dtype=torch.int32, device=_DEVICE), None,
                *q_tables, zeros(bs, n), top_ks, argmax, zeros(bs, n, dtype=torch.int32),
                predicts, length, last_row, **partial,
            )  # fmt: skip
        with pytest.raises(ValueError, match="logit rows need"):
            eagle_harness_residual_sample(
                probas, last_row, zeros(bs), top_ks, argmax, length, predicts, n,
                **partial,
            )  # fmt: skip
