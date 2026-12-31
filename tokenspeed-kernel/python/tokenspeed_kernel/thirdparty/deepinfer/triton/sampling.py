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

"""DeepInfer discrete sampling for Ascend and AMD.

PyTorch supplies stable logit sorting and short integer prefix scans.
Triton performs log-domain filtering without full-vocabulary gather/scatter,
fixed-order reductions, two-level integer draws and the grouped interval tree.
All scratch tensors belong to the current invocation.
"""

import torch
import torch.nn.functional as F
from tokenspeed_kernel.thirdparty.deepinfer.triton._draw import (
    draw_kernel,
    group_mass_kernel,
    grouped_draw_kernel,
    slot_kernel,
    tree_kernel,
)
from tokenspeed_kernel.thirdparty.deepinfer.triton._transform import (
    cutoff_kernel,
    filter_stats_kernel,
    lse_kernel,
    probabilities_kernel,
    quantile_parts_kernel,
)

# CANN rejects a launch whose total coreDim exceeds this hardware limit.
_MAX_CORE_DIM = 65535

# Keep every explicit FP32 operation in order on GPU; explicit tl.fma remains fused.
_LAUNCH_OPTIONS = {"enable_fp_fusion": False} if torch.version.hip else {}


def _layout(vocab):
    groups = 2048 if vocab >= 8192 else max(64, 1 << (vocab - 1).bit_length())
    slots = 1 << (((vocab + groups - 1) // groups) - 1).bit_length()
    return groups, slots


def _weights(probs):
    return torch.floor(probs * 2147483648.0).to(torch.int64).clamp_max_(2147483647)


def _group_cdf(probs, groups, slots):
    rows, vocab = probs.shape
    if slots == 1:
        # There is no remainder-group fold in this layout. Keep the short
        # prefix on device without a large Triton integer working tile.
        return F.pad(_weights(probs), (0, groups - vocab)).cumsum(-1)
    mass = torch.empty((rows, groups), dtype=torch.int64, device=probs.device)
    group_mass_kernel[(rows,)](probs, mass, vocab, groups, **_LAUNCH_OPTIONS)
    return mass.cumsum(-1)


def _local_heights(p, q, group, offsets, mass_p, mass_q, boundaries):
    # A group is a fixed remainder modulo the number of groups. Only
    # the candidate and the group containing its paired interval need
    # individual weights. Pad the last group to the same binary-tree depth.
    columns = offsets + group[:, None]
    padding = columns >= p.shape[1]
    columns = columns.masked_fill(padding, 0)
    wp = _weights(p.gather(1, columns))
    wq = _weights(q.gather(1, columns))
    delta = mass_q * wp - mass_p * wq
    start = boundaries.gather(1, group[:, None])
    return F.pad(delta.masked_fill(padding, 0).cumsum(-1), (1, 0)) + start


def _draw(masses, seeds, positions, *, wide):
    result = torch.empty_like(masses)
    if masses.numel():
        draw_kernel[(masses.numel(),)](
            masses, seeds, positions, result, wide, **_LAUNCH_OPTIONS
        )
    return result


def _probabilities(logits, temperatures, top_ps, top_ks, max_gaps, eos, table):
    rows, vocab = logits.shape
    bound = max(64, 1 << (vocab - 1).bit_length())
    # Eight adjacent columns per lane, including the last partial group.
    threads = min(256, bound // 8)
    stats = torch.empty((rows, 4), device=logits.device, dtype=torch.float32)
    if torch.version.hip and rows >= 3000:
        # rocPRIM synchronizes the host at 3000 segments, which breaks graph
        # capture. Each pass sorts whole vocabulary rows independently.
        sorted_logits = torch.empty_like(logits)
        order = torch.empty_like(logits, dtype=torch.int64)
        for start in range(0, rows, 256):
            chunk = slice(start, start + 256)
            torch.sort(
                logits[chunk],
                descending=True,
                stable=True,
                out=(sorted_logits[chunk], order[chunk]),
            )
    else:
        sorted_logits, order = torch.sort(logits, descending=True, stable=True)
    lse_kernel[(rows,)](
        table,
        logits,
        temperatures,
        stats,
        vocab,
        min(8192, bound),
        threads,
        threads.bit_length() - 1,
        **_LAUNCH_OPTIONS,
    )
    block = min(512, bound)
    blocks = (vocab + block - 1) // block
    parts = torch.empty((rows, blocks), device=logits.device, dtype=torch.int64)
    tasks = rows * blocks
    programs = min(tasks, _MAX_CORE_DIM)
    quantile_parts_kernel[(programs,)](
        table,
        sorted_logits,
        temperatures,
        top_ps,
        top_ks,
        stats,
        parts,
        tasks,
        programs,
        vocab,
        blocks,
        block,
        **_LAUNCH_OPTIONS,
    )
    cdf = parts.cumsum(-1)
    threshold = torch.empty(rows, device=logits.device, dtype=torch.float32)
    cut_id = torch.empty(rows, device=logits.device, dtype=torch.int32)
    cutoff_kernel[(rows,)](
        table,
        sorted_logits,
        order,
        temperatures,
        top_ps,
        top_ks,
        max_gaps,
        stats,
        cdf,
        threshold,
        cut_id,
        vocab,
        blocks,
        block,
        block.bit_length() - 1,
        vocab.bit_length(),
        1 << (blocks - 1).bit_length(),
        **_LAUNCH_OPTIONS,
    )
    filtered = torch.empty_like(stats)
    filter_stats_kernel[(rows,)](
        table,
        logits,
        temperatures,
        stats,
        threshold,
        cut_id,
        filtered,
        vocab,
        min(2048, bound),
        threads,
        threads.bit_length() - 1,
        **_LAUNCH_OPTIONS,
    )
    probs = torch.empty_like(logits)
    programs = min(blocks, max(1, _MAX_CORE_DIM // rows))
    probabilities_kernel[(rows, programs)](
        table,
        logits,
        temperatures,
        filtered,
        threshold,
        cut_id,
        probs,
        programs,
        eos,
        vocab,
        block,
        **_LAUNCH_OPTIONS,
    )
    return probs, stats[:, 3:4] != 0


def triton_deepinfer_sample(
    logits,
    temperatures,
    top_ps,
    top_ks,
    seeds,
    positions,
    *,
    draft_probs,
    draft_ids,
    verify,
    eos_token_id,
    table,
    max_gaps=None,
):
    """Return sampled IDs, filtered probabilities and optional acceptance.

    The plan owns the immutable FP32 exponential coefficients in ``table``.
    A CANN launch covers up to 65535 vocabulary rows. Optional FP32
    ``max_gaps`` bounds the logit gap per row for Min-P.
    All inputs are contiguous device tensors. ``logits`` and dense draft
    probabilities have shape [rows, vocab] and dtype FP32. Temperatures and
    TopP are FP32 vectors; TopK and draft IDs are int32 vectors; seeds and
    logical positions are int64 vectors. TopK <= 0 or >= vocab disables K.
    The three draft arguments must be all absent or all present; ``verify``
    is bool and false rows draw normally. Verified candidates must be valid
    vocabulary IDs with positive quantized draft weight. Each nonempty row's
    quantized target and draft masses must be <= 3,000,000,000.

    NaN and +inf logits are outside the input contract. An all -inf row emits
    ``eos_token_id``, its one-hot probabilities and false verification acceptance.
    Outputs are int32 [rows], FP32 [rows,vocab], and None or bool [rows].
    """
    if (draft_probs is None) != (draft_ids is None) or (draft_probs is None) != (
        verify is None
    ):
        raise ValueError("draft_probs, draft_ids and verify must be supplied together")
    rows, vocab = logits.shape
    if logits.dtype != torch.float32 or logits.device.type not in ("npu", "cuda"):
        raise ValueError("DeepInfer requires FP32 Ascend or AMD logits")
    if logits.device.type == "npu" and rows > _MAX_CORE_DIM:
        raise ValueError(
            f"Ascend DeepInfer supports at most {_MAX_CORE_DIM} rows per launch"
        )
    if not 0 <= eos_token_id < vocab:
        raise ValueError("EOS must be in the output vocabulary")
    if not rows:
        return (
            torch.empty(0, device=logits.device, dtype=torch.int32),
            torch.empty_like(logits),
            None if verify is None else torch.empty_like(verify),
        )
    groups, slots = _layout(vocab)
    if max_gaps is None:
        max_gaps = torch.full_like(temperatures, float("inf"))
    probs, empty = _probabilities(
        logits, temperatures, top_ps, top_ks, max_gaps, eos_token_id, table
    )
    cdf_p = _group_cdf(probs, groups, slots)
    ids = torch.empty(rows, device=logits.device, dtype=torch.int32)
    grouped_draw_kernel[(rows,)](
        probs,
        cdf_p,
        seeds,
        positions,
        ids,
        vocab,
        groups,
        slots,
        slots.bit_length() - 1,
        **_LAUNCH_OPTIONS,
    )
    accepted = None
    if draft_probs is not None:
        # Padded and bonus rows must never index their uninitialized draft.
        candidates = torch.where(verify, draft_ids, ids.clamp_min(0)).to(torch.int64)
        q = torch.where(verify[:, None], draft_probs, probs)
        cdf_q = _group_cdf(q, groups, slots)
        mass_p = cdf_p[:, -1:]
        mass_q = cdf_q[:, -1:]
        # H(i) = Zq * prefix_p(i) - Zp * prefix_q(i). The subtree
        # boundaries are exactly the group prefixes in DeepInfer's order.
        boundaries = F.pad(mass_q * cdf_p - mass_p * cdf_q, (1, 0))
        ps = (mass_q * _weights(probs.gather(1, candidates[:, None]))).flatten()
        qs = (mass_p * _weights(q.gather(1, candidates[:, None]))).flatten()
        rejection_draw = _draw(qs, seeds, positions, wide=True)
        offsets = torch.arange(slots, device=logits.device) * groups
        heights = _local_heights(
            probs, q, candidates % groups, offsets, mass_p, mass_q, boundaries
        )
        interval = torch.empty((3, rows), dtype=torch.int64, device=logits.device)
        accepted = torch.empty_like(verify)
        tree_kernel[(rows,)](
            boundaries,
            heights,
            candidates,
            ps,
            rejection_draw,
            verify,
            interval,
            accepted,
            rows,
            groups,
            slots,
            groups.bit_length() - 1,
            slots.bit_length() - 1,
            **_LAUNCH_OPTIONS,
        )
        selected = interval[0] // slots
        other = _local_heights(probs, q, selected, offsets, mass_p, mass_q, boundaries)
        slot_kernel[(rows,)](
            other,
            interval,
            verify,
            ids,
            rows,
            groups,
            slots,
            slots.bit_length() - 1,
            **_LAUNCH_OPTIONS,
        )
        accepted &= ~empty[:, 0]
    ids = torch.where(empty[:, 0], eos_token_id, ids).to(torch.int32)
    return ids, probs, accepted
