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

"""Ascend NPU draft sampling and publishing primitives + CPU references."""

from __future__ import annotations

import functools
import struct

import torch


@functools.cache
def _resolve_custom_op(name: str):
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        try:
            import flash_ops  # noqa: F401
        except ImportError:
            return None
        op = getattr(torch.ops.custom, name, None)
    return op


def has_draft_local_argmax_pack() -> bool:
    return (
        _resolve_custom_op("npu_draft_local_argmax_pack") is not None
        and _resolve_custom_op("npu_draft_local_argmax_pack_out") is not None
    )


def has_draft_reduce_and_publish() -> bool:
    return _resolve_custom_op("npu_draft_reduce_and_publish") is not None


def has_mega_draft_sample_q() -> bool:
    return _resolve_custom_op("npu_mega_draft_sample_q") is not None


def draft_local_argmax_pack_npu(
    base_logits: torch.Tensor,
    org_vocab_start: int,
    *,
    out: torch.Tensor | None = None,
    added_logits: torch.Tensor | None = None,
    added_vocab_start: int = 0,
    base_bias: torch.Tensor | None = None,
    added_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        added_logits is None
        and base_bias is None
        and added_bias is None
        and out is None
    ):
        op = _resolve_custom_op("npu_draft_local_argmax_pack")
        if op is None:
            raise RuntimeError(
                "Missing custom::npu_draft_local_argmax_pack; rebuild flash_ops"
            )
        return op(base_logits, int(org_vocab_start))
    op_out = _resolve_custom_op("npu_draft_local_argmax_pack_out")
    if op_out is None:
        raise RuntimeError(
            "Missing custom::npu_draft_local_argmax_pack_out; rebuild flash_ops"
        )
    if out is None:
        out = torch.empty(
            (base_logits.shape[0],), dtype=torch.int64, device=base_logits.device
        )
    if (
        added_logits is None
        and base_bias is None
        and added_bias is None
        and len(op_out.default._schema.arguments) == 3
    ):
        return op_out(base_logits, int(org_vocab_start), out)
    return op_out(
        base_logits,
        int(org_vocab_start),
        out,
        added_logits,
        int(added_vocab_start),
        base_bias,
        added_bias,
    )


def draft_reduce_and_publish_npu(
    gathered_packed: torch.Tensor,
    block_anchor_ids: torch.Tensor,
    next_tokens: torch.Tensor,
    *,
    indices: torch.Tensor | None = None,
    future_input_map: torch.Tensor | None = None,
    spec_candidates_ready: torch.Tensor | None = None,
) -> torch.Tensor:
    op = _resolve_custom_op("npu_draft_reduce_and_publish")
    if op is None:
        raise RuntimeError(
            "Missing custom::npu_draft_reduce_and_publish; rebuild flash_ops"
        )
    publish = (
        indices is not None
        and future_input_map is not None
        and spec_candidates_ready is not None
    )
    return op(
        gathered_packed,
        block_anchor_ids,
        next_tokens,
        future_input_map if publish else None,
        spec_candidates_ready if publish else None,
        indices if publish else None,
        publish,
    )


def mega_draft_sample_q_npu(
    logits: torch.Tensor,
    slots: torch.Tensor,
    write_slots: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    seed: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    q: torch.Tensor,
    next_tokens: torch.Tensor,
    *,
    round_offsets: torch.Tensor | None = None,
    block_anchor_ids: torch.Tensor | None = None,
    future_input_map: torch.Tensor | None = None,
    spec_candidates_ready: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    inverse_vocab_map: torch.Tensor | None = None,
    scratch: torch.Tensor | None = None,
    step: int = 0,
    offset_scale: int = 1,
    offset_salt: int = 1 << 40,
    sentinel: float = 2.0,
    write_state: bool = False,
) -> torch.Tensor:
    op = _resolve_custom_op("npu_mega_draft_sample_q")
    if op is None:
        raise RuntimeError(
            "Missing custom::npu_mega_draft_sample_q; rebuild flash_ops"
        )
    return op(
        logits,
        slots,
        write_slots,
        temperature,
        top_k,
        seed,
        valid_cache_lengths,
        round_offsets,
        q,
        next_tokens,
        block_anchor_ids,
        future_input_map,
        spec_candidates_ready,
        bias,
        inverse_vocab_map,
        scratch,
        int(step),
        int(offset_scale),
        int(offset_salt),
        float(sentinel),
        bool(write_state),
    )


def _pack_score_and_id(score: float, token_id: int) -> int:
    if torch.isnan(torch.tensor(score)):
        ordered = 0x7FFFFFFF
    else:
        norm_v = 0.0 if score == 0.0 else float(score)
        bits = struct.unpack("<i", struct.pack("<f", norm_v))[0]
        ordered = (bits ^ 0x7FFFFFFF) if bits < 0 else bits
    hi = (ordered & 0xFFFFFFFF) << 32
    lo = 0xFFFFFFFF - (int(token_id) & 0xFFFFFFFF)
    val = hi | lo
    return val - (1 << 64) if val >= (1 << 63) else val


def draft_local_argmax_pack_ref(
    base_logits: torch.Tensor,
    org_vocab_start: int,
    *,
    out: torch.Tensor | None = None,
    added_logits: torch.Tensor | None = None,
    added_vocab_start: int = 0,
    base_bias: torch.Tensor | None = None,
    added_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    rows = int(base_logits.shape[0])
    base_f = base_logits.float()
    if base_bias is not None:
        base_f = base_f + base_bias.float()
    segments: list[tuple[torch.Tensor, int]] = [(base_f, int(org_vocab_start))]
    if added_logits is not None and added_logits.shape[1] > 0:
        add_f = added_logits.float()
        if added_bias is not None:
            add_f = add_f + added_bias.float()
        segments.append((add_f, int(added_vocab_start)))

    packed: list[int] = []
    for r in range(rows):
        best_is_nan = False
        has_val = False
        best_v = float("-inf")
        best_id = 0
        for seg, v_start in segments:
            row_vals = seg[r]
            nan_mask = torch.isnan(row_vals)
            if bool(nan_mask.any().item()):
                nan_col = int(torch.nonzero(nan_mask, as_tuple=False)[0].item())
                best_is_nan = True
                best_id = v_start + nan_col
                break
            seg_max = float(row_vals.max().item())
            col = int(torch.nonzero(row_vals == seg_max, as_tuple=False)[0].item())
            gid = v_start + col
            if not has_val or seg_max > best_v or (seg_max == best_v and gid < best_id):
                best_v = seg_max
                best_id = gid
                has_val = True
        packed.append(
            _pack_score_and_id(float("nan") if best_is_nan else best_v, best_id)
        )

    res = torch.tensor(packed, dtype=torch.int64, device=base_logits.device)
    if out is not None:
        out.copy_(res)
        return out
    return res


def draft_reduce_and_publish_ref(
    gathered_packed: torch.Tensor,
    block_anchor_ids: torch.Tensor,
    next_tokens: torch.Tensor,
    *,
    indices: torch.Tensor | None = None,
    future_input_map: torch.Tensor | None = None,
    spec_candidates_ready: torch.Tensor | None = None,
) -> torch.Tensor:
    bs = int(block_anchor_ids.shape[0])
    num_steps = int(next_tokens.shape[1]) - 1
    best_packed = gathered_packed[:, : bs * num_steps].max(dim=0).values.view(bs, num_steps)
    winners = (0xFFFFFFFF - (best_packed & 0xFFFFFFFF)).to(torch.int32).clamp(min=0)
    next_tokens[:, 0] = block_anchor_ids[:, 0].to(torch.int32).clamp(min=0)
    next_tokens[:, 1:] = winners
    if (
        indices is not None
        and future_input_map is not None
        and spec_candidates_ready is not None
    ):
        pool_rows = int(future_input_map.shape[0])
        for b in range(bs):
            slot = int(indices[b].item())
            if 0 <= slot < pool_rows:
                future_input_map[slot, : next_tokens.shape[1]] = next_tokens[b].to(
                    future_input_map.dtype
                )
                spec_candidates_ready[slot] = True
    return next_tokens


def _philox4x32_10_u01(seed: int, offset: int) -> float:
    c0 = offset & 0xFFFFFFFF
    c1 = (offset >> 32) & 0xFFFFFFFF
    c2 = 0
    c3 = 0
    k0 = seed & 0xFFFFFFFF
    k1 = (seed >> 32) & 0xFFFFFFFF
    M0, M1 = 0xD2511F53, 0xCD9E8D57
    W0, W1 = 0x9E3779B9, 0xBB67AE85
    for _ in range(10):
        p0 = c0 * M0
        p1 = c2 * M1
        hi0, lo0 = (p0 >> 32) & 0xFFFFFFFF, p0 & 0xFFFFFFFF
        hi1, lo1 = (p1 >> 32) & 0xFFFFFFFF, p1 & 0xFFFFFFFF
        c0 = (hi1 ^ c1 ^ k0) & 0xFFFFFFFF
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & 0xFFFFFFFF
        c3 = lo0
        k0 = (k0 + W0) & 0xFFFFFFFF
        k1 = (k1 + W1) & 0xFFFFFFFF
    mant = (c0 >> 8) & 0x00FFFFFF
    return max(float(mant) / 16777216.0, 1.0e-7)


def mega_draft_sample_q_ref(
    logits: torch.Tensor,
    slots: torch.Tensor,
    write_slots: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    seed: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    q: torch.Tensor,
    next_tokens: torch.Tensor,
    *,
    round_offsets: torch.Tensor | None = None,
    block_anchor_ids: torch.Tensor | None = None,
    future_input_map: torch.Tensor | None = None,
    spec_candidates_ready: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    inverse_vocab_map: torch.Tensor | None = None,
    step: int = 0,
    offset_scale: int = 1,
    offset_salt: int = 1 << 40,
    sentinel: float = 2.0,
    write_state: bool = False,
) -> torch.Tensor:
    logits_3d = logits.unsqueeze(0) if logits.ndim == 2 else logits
    S, bs, V = int(logits_3d.shape[0]), int(logits_3d.shape[1]), int(logits_3d.shape[2])
    vals_3d = logits_3d.float()
    if bias is not None:
        bf = bias.float()
        if bf.ndim == 1:
            vals_3d = vals_3d + bf.view(1, 1, V)
        elif bf.ndim == 2:
            if bf.shape[0] == 1:
                vals_3d = vals_3d + bf.view(1, 1, V)
            elif S > 1 and bf.shape[0] == S * bs:
                vals_3d = vals_3d + bf.view(S, bs, V)
            else:
                vals_3d = vals_3d + bf.view(1, bs, V)
        else:
            vals_3d = vals_3d + bf

    q_pool_rows = int(q.shape[0])
    has_anchor = block_anchor_ids is not None
    for s in range(S):
        for req in range(bs):
            slot = int(slots[req].item())
            wslot = int(write_slots[req].item())
            t = max(float(temperature[slot].item()), 1.0e-20)
            greedy = int(top_k[slot].item()) == 1
            row_raw = vals_3d[s, req]
            scaled = row_raw / t
            bad = bool((torch.isnan(scaled) | (scaled == float("inf"))).any().item())
            row_max = float(scaled.max().item()) if not bad else float("nan")
            valid_dist = (not bad) and (row_max > float("-inf")) and (row_max < float("inf"))
            if valid_dist:
                probs = torch.exp(scaled - row_max)
                probs = probs / probs.sum()
            else:
                probs = None

            if greedy:
                clean = torch.where(torch.isnan(row_raw), torch.full_like(row_raw, float("-inf")), row_raw)
                gmax = float(clean.max().item())
                non_nan = torch.nonzero(~torch.isnan(row_raw), as_tuple=False)
                if len(non_nan) == 0:
                    chosen = 0
                else:
                    matches = torch.nonzero(clean == gmax, as_tuple=False)
                    chosen = int(matches[0].item()) if len(matches) > 0 else int(non_nan[0].item())
            elif valid_dist and probs is not None:
                req_seed = int(seed[slot].item())
                if round_offsets is not None:
                    off = 0 if slot == 0 else int(round_offsets[req].item()) + step + s
                else:
                    off = int(valid_cache_lengths[slot].item()) * offset_scale + offset_salt + step + s
                u = _philox4x32_10_u01(req_seed, off)
                cdf = torch.cumsum(probs, dim=0)
                ge = torch.nonzero(cdf >= u, as_tuple=False)
                chosen = int(ge[0].item()) if len(ge) > 0 else (V - 1)
            else:
                chosen = 0
            chosen = max(0, min(chosen, V - 1))

            if 0 <= wslot < q_pool_rows:
                if inverse_vocab_map is None:
                    if not valid_dist:
                        q[wslot, step + s].fill_(sentinel)
                    elif greedy:
                        q[wslot, step + s].zero_()
                        q[wslot, step + s, chosen] = 1.0
                    else:
                        q[wslot, step + s].copy_(probs)
                else:
                    inv = inverse_vocab_map.long()
                    mapped = inv >= 0
                    safe = inv.clamp(min=0, max=V - 1)
                    if not valid_dist:
                        src_q = torch.full((inv.numel(),), sentinel, dtype=torch.float32, device=q.device)
                    elif greedy:
                        src_q = (safe == chosen).to(torch.float32)
                    else:
                        src_q = probs[safe]
                    q[wslot, step + s].copy_(torch.where(mapped, src_q, torch.zeros_like(src_q)))

            out_col = (1 + s) if has_anchor else s
            if next_tokens.ndim == 1:
                next_tokens[req] = chosen
            else:
                next_tokens[req, out_col] = chosen
            if s == 0 and has_anchor and block_anchor_ids is not None:
                anc = max(int(block_anchor_ids[req, 0].item()), 0)
                next_tokens[req, 0] = anc
                if write_state and future_input_map is not None and 0 <= wslot < future_input_map.shape[0]:
                    future_input_map[wslot, 0] = anc
            if write_state and future_input_map is not None and spec_candidates_ready is not None:
                if 0 <= wslot < future_input_map.shape[0]:
                    if out_col < future_input_map.shape[1]:
                        future_input_map[wslot, out_col] = chosen
                    if s == 0:
                        spec_candidates_ready[wslot] = True
    return next_tokens


__all__ = [
    "draft_local_argmax_pack_npu",
    "draft_local_argmax_pack_ref",
    "draft_reduce_and_publish_npu",
    "draft_reduce_and_publish_ref",
    "has_draft_local_argmax_pack",
    "has_draft_reduce_and_publish",
    "has_mega_draft_sample_q",
    "mega_draft_sample_q_npu",
    "mega_draft_sample_q_ref",
]
