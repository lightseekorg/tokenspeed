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

"""DFlash2 draft whose block comes from a Domino transformer corrector.

The v2 DFlash2 drafts keep DFlash2's backbone and replace its low-rank
candidate selector with a small transformer that proposes a block's tokens one
slot at a time. Each slot runs two streams through it: the token stream,
whose input is the previous slot's pick, and the hidden stream, which adds
the backbone's hidden state for the slot. Both streams attend to the token
stream of the slots up to theirs and to a window of projected target
context. The hidden stream's final state corrects the target head's logits
for the slot over a candidate pool the block shares, and the slot takes the
best corrected candidate, or a sampling request's draw from them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.sampling.triton import (
    domino_context_attention,
    domino_correction,
    domino_project,
    domino_score,
    domino_slot_attention,
    domino_start_streams,
    domino_take_best,
)
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.models.dflash2 import DFlash2DraftModel, _dflash2_config_value

# The corrector's RoPE base; its positions are a slot's place in the block and
# a context row's offset before it, so they stay small.
_ROPE_BASE = 10000.0

# ``pick(slot, scores, candidate_ids)``: a slot's ``[bs]`` token ids from its
# ``[bs, pool]`` FP32 corrected scores over the ``[bs, pool]`` candidates.
DominoPick = Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor]


def _rope_tables(
    positions: torch.Tensor, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 ``(cos, sin)``, ``[len(positions), head_dim]``: dimension ``d``
    rotates with ``d + head_dim / 2``."""
    exponents = (
        torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32)
        / head_dim
    )
    angles = positions.to(torch.float32)[:, None] * torch.pow(_ROPE_BASE, -exponents)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def _rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``weight * x / rms(x)`` with FP32 statistics, rounded once to x's dtype."""
    wide = x.float()
    wide = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
    return (wide * weight.float()).to(x.dtype)


class DominoCorrectorBlock(nn.Module):
    """One corrector layer: attention to the block's slots, attention to the
    target context window, then a SiLU-gated MLP, each pre-normed."""

    def __init__(self, hidden_size: int, width: int, eps: float) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width, eps=eps)
        self.self_qkv = nn.Linear(width, 3 * width, bias=False)
        self.self_out = nn.Linear(width, width, bias=False)
        self.cross_norm = nn.RMSNorm(width, eps=eps)
        self.cross_q = nn.Linear(width, width, bias=False)
        self.cross_kv = nn.Linear(hidden_size, 2 * width, bias=False)
        self.cross_out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.RMSNorm(width, eps=eps)
        self.mlp_gate_up = nn.Linear(width, 8 * width, bias=False)
        self.mlp_down = nn.Linear(4 * width, width, bias=False)


@dataclass(frozen=True)
class DominoBlockPlan:
    """One corrector layer's weights as the rollout multiplies them, input-major.

    The leading ``[slots]`` axis of a query or key weight holds its RoPE
    rotation at that slot (slot ``i`` sits at position ``i + 1``), with the
    attention scale folded into the query.
    """

    self_norm: torch.Tensor  # [width]
    # [slots, width, 3 * width]: the query, then each head's key and value.
    qkv: torch.Tensor
    self_out: torch.Tensor  # [width, width]
    cross_norm: torch.Tensor  # [width]
    cross_query: torch.Tensor  # [slots, width, width]
    cross_out: torch.Tensor  # [width, width]
    mlp_norm: torch.Tensor  # [width]
    gate_up: torch.Tensor  # [width, 8 * width]: the gate, then the up half
    down: torch.Tensor  # [4 * width, width]


@dataclass(frozen=True)
class DominoRolloutPlan:
    """A corrector's weights laid out for a block of ``num_slots`` slots."""

    num_slots: int
    width: int
    heads: int
    eps: float
    blocks: tuple[DominoBlockPlan, ...]
    # FP32 ``[window, head_dim / 2]``: the rotation of each context row by its
    # offset before the block, oldest row first.
    context_cos: torch.Tensor
    context_sin: torch.Tensor
    output_norm: torch.Tensor  # [width]
    # The correction head's first layer split by input, FP32: ``[emb, hidden]``
    # for the backbone's hidden state and ``[width, emb]`` (input-major) for
    # the hidden stream's state.
    head_hidden: torch.Tensor
    head_state: torch.Tensor
    # ``[vocab, emb]``: the correction head's output rows.
    head_out: torch.Tensor
    # ``[layers * 2 * width, hidden]``: every layer's context key and value
    # projections, stacked so a context write is one GEMM.
    context_kv: torch.Tensor
    # BF16 ``[width + emb, hidden]`` on CDNA5: ``input_hidden``'s rows, then
    # the correction head's hidden rows, for ``hidden_terms``; None elsewhere.
    hidden_rows: torch.Tensor | None = None

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    def hidden_terms(
        self, block_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Each slot's hidden query and correction-head hidden term as one GEMM.

        Args:
            block_hidden: Contiguous BF16 ``[bs, slots + 1, hidden]`` backbone
                states of the whole block; slot 0 is the anchor's row.

        Returns:
            The BF16 ``[bs, slots, width]`` hidden query and the FP32
            ``[bs, slots, emb]`` hidden term, or None without ``hidden_rows``
            or for other states. Both sum their BF16 products, exact in FP32,
            in another order than ``F.linear``; the query rounds once to BF16.
        """
        rows = self.hidden_rows
        if (
            rows is None
            or block_hidden.dtype != torch.bfloat16
            or not block_hidden.is_contiguous()
            or block_hidden.shape[1] != self.num_slots + 1
        ):
            return None
        from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
            gluon_mm_a16w16_gfx1250,
        )

        bs, block, size = block_hidden.shape
        terms = gluon_mm_a16w16_gfx1250(
            block_hidden.view(bs * block, size), rows, torch.float32
        ).view(bs, block, -1)[:, 1:]
        return terms[..., : self.width].to(torch.bfloat16), terms[..., self.width :]

    def project_context(self, ctx_hidden: torch.Tensor) -> torch.Tensor:
        """Committed context rows' keys and values, ``[rows, layers, 2 * width]``
        (each layer's key, then its value)."""
        return F.linear(ctx_hidden, self.context_kv).view(
            ctx_hidden.shape[0], len(self.blocks), 2 * self.width
        )

    def tensors(self) -> list[torch.Tensor]:
        """Every tensor of the plan, in field order."""
        found = []
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                found.append(value)
            elif field.name == "blocks":
                for block in value:
                    found.extend(getattr(block, f.name) for f in fields(block))
        return found

    @torch.no_grad()
    def copy_(self, other: DominoRolloutPlan) -> None:
        """Copy ``other``'s weights into this plan's tensors in place, where
        captured graphs read them."""
        for mine, theirs in zip(self.tensors(), other.tensors(), strict=True):
            if mine.data_ptr() != theirs.data_ptr():
                mine.copy_(theirs)


class DominoCorrector(nn.Module):
    """The v2 drafts' two-stream corrector and its committed-context projection."""

    def __init__(self, hidden_size: int, config: dict[str, Any], eps: float) -> None:
        super().__init__()
        width, heads = int(config["d_model"]), int(config["heads"])
        head_dim = width // heads
        if head_dim * heads != width or head_dim % 2:
            raise ValueError(
                f"corrector d_model={width} must split into {heads} heads of an "
                "even width"
            )
        if not config.get("context_attention", True):
            raise ValueError("a corrector without context attention is not supported")
        self.width = width
        self.heads = heads
        self.eps = float(eps)
        self.context_window = int(config["context_window"])
        self.input_hidden = nn.Linear(hidden_size, width, bias=False)
        self.input_token = nn.Linear(hidden_size, width, bias=False)
        self.blocks = nn.ModuleList(
            DominoCorrectorBlock(hidden_size, width, eps)
            for _ in range(int(config["layers"]))
        )
        self.output_norm = nn.RMSNorm(width, eps=eps)

    @property
    def num_layers(self) -> int:
        return len(self.blocks)

    @torch.no_grad()
    def plan(self, num_slots: int, embed_proj: nn.Sequential) -> DominoRolloutPlan:
        """Lay the weights out for a block of ``num_slots`` slots.

        Rotations and scales are applied in FP32 and each weight rounds once
        to the corrector's dtype.
        """
        dtype = self.input_token.weight.dtype
        device = self.input_token.weight.device
        width, heads = self.width, self.heads
        head_dim = width // heads
        cos, sin = _rope_tables(torch.arange(1, num_slots + 1, device=device), head_dim)
        context_cos, context_sin = _rope_tables(
            torch.arange(-self.context_window, 0, device=device), head_dim
        )
        scale = head_dim**-0.5

        def rotated(weight: torch.Tensor) -> torch.Tensor:
            # [slots, width, in]: each head's output rows rotated per slot.
            rows = weight.float().unflatten(0, (heads, head_dim)).transpose(1, 2)
            rows = _rotate_half(rows[None], cos[:, None, None], sin[:, None, None])
            return rows.transpose(2, 3).flatten(1, 2)

        def input_major(weight: torch.Tensor) -> torch.Tensor:
            return weight.float().mT.to(dtype).contiguous()

        blocks = []
        for block in self.blocks:
            query, key, value = block.self_qkv.weight.chunk(3, dim=0)
            key_value = torch.stack(
                (
                    rotated(key).unflatten(1, (heads, head_dim)),
                    value.float()
                    .unflatten(0, (heads, head_dim))
                    .expand(num_slots, -1, -1, -1),
                ),
                dim=2,
            ).flatten(1, 3)
            blocks.append(
                DominoBlockPlan(
                    self_norm=block.self_norm.weight.detach(),
                    qkv=input_major(torch.cat((rotated(query) * scale, key_value), 1)),
                    self_out=input_major(block.self_out.weight),
                    cross_norm=block.cross_norm.weight.detach(),
                    cross_query=input_major(rotated(block.cross_q.weight) * scale),
                    cross_out=input_major(block.cross_out.weight),
                    mlp_norm=block.mlp_norm.weight.detach(),
                    gate_up=input_major(block.mlp_gate_up.weight),
                    down=input_major(block.mlp_down.weight),
                )
            )
        head_in = embed_proj[0].weight
        hidden_size = self.input_hidden.weight.shape[1]
        hidden_rows = None
        if (
            current_platform().is_cdna5
            and head_in.is_cuda
            and dtype == head_in.dtype == torch.bfloat16
            and hidden_size % 128 == 0
            and (width + head_in.shape[0]) % 16 == 0
        ):
            # Only for a BF16 head: its FP32 copy above is then exact, and so
            # is every BF16 product the GEMM sums in FP32.
            hidden_rows = torch.cat(
                (self.input_hidden.weight, head_in[:, :hidden_size])
            ).contiguous()
        return DominoRolloutPlan(
            num_slots=num_slots,
            width=width,
            heads=heads,
            eps=self.eps,
            blocks=tuple(blocks),
            context_cos=context_cos[:, : head_dim // 2].contiguous(),
            context_sin=context_sin[:, : head_dim // 2].contiguous(),
            output_norm=self.output_norm.weight.detach(),
            head_hidden=head_in[:, :hidden_size].float().contiguous(),
            head_state=head_in[:, hidden_size:].float().mT.contiguous(),
            head_out=embed_proj[2].weight.detach(),
            context_kv=torch.cat([block.cross_kv.weight for block in self.blocks]),
            hidden_rows=hidden_rows,
        )


def _slot_attention(
    qkv: torch.Tensor, history: torch.Tensor, slot: int, heads: int
) -> torch.Tensor:
    """Attend both streams to the token stream's slots up to ``slot``, after
    recording this slot's key and value; FP32 math, one rounding."""
    bs, width = qkv.shape[0], qkv.shape[-1] // 3
    head_dim = width // heads
    history[:, :, slot] = qkv[:, 0, width:].view(bs, heads, 2 * head_dim)
    seen = history[:, :, : slot + 1].float()
    query = qkv[..., :width].float().unflatten(-1, (heads, head_dim))
    probs = torch.einsum("bshd,bhjd->bshj", query, seen[..., :head_dim]).softmax(-1)
    attended = torch.einsum("bshj,bhjd->bshd", probs, seen[..., head_dim:])
    return attended.flatten(2).to(qkv.dtype)


def _context_attention(
    query: torch.Tensor,
    context: torch.Tensor,
    valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    """Attend both streams to one layer's context rows ``[bs, window, 2 * width]``.

    A row's key rotates by its offset before the block. A request with no
    valid row attends to nothing.
    """
    width = query.shape[-1]
    head_dim = width // heads
    key, value = context.float().unflatten(-1, (2 * heads, head_dim)).chunk(2, dim=2)
    key = _rotate_half(
        key,
        torch.cat((cos, cos), dim=-1)[:, None],
        torch.cat((sin, sin), dim=-1)[:, None],
    )
    scores = torch.einsum(
        "bshd,bwhd->bshw", query.float().unflatten(-1, (heads, head_dim)), key
    )
    mask = valid[:, None, None, :]
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    probs = scores.softmax(dim=-1) * mask.any(dim=-1, keepdim=True)
    attended = torch.einsum("bshw,bwhd->bshd", probs, value)
    return attended.flatten(2).to(query.dtype)


def _add_projection(
    streams: torch.Tensor, inputs: torch.Tensor, weight: torch.Tensor
) -> None:
    """``streams += inputs @ weight``, summed in FP32 and rounded once."""
    flat = streams.view(-1, streams.shape[-1])
    flat.addmm_(inputs.reshape(flat.shape[0], -1), weight)


@torch.no_grad()
def domino_propose(
    plan: DominoRolloutPlan,
    *,
    hidden: torch.Tensor,
    hidden_query: torch.Tensor,
    anchors: torch.Tensor,
    token_table: torch.Tensor,
    context: torch.Tensor,
    context_valid: torch.Tensor,
    base_scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    out: torch.Tensor | None = None,
    pick: DominoPick | None = None,
    head_hidden: torch.Tensor | None = None,
) -> torch.Tensor:
    """Propose ``[bs, slots]`` tokens; slot 0 follows the anchor.

    Each slot takes its best corrected candidate unless ``pick`` chooses it;
    either way the next slot follows the token taken. On a GPU, the rollout
    runs as kernels that fuse each projection with its neighboring steps;
    they round as the eager path does but sum in another order, so near-tied
    candidates may resolve differently.

    Args:
        plan: The corrector's weights for this many slots.
        hidden: ``[bs, slots, hidden]`` backbone states of the block's draft rows.
        hidden_query: ``[bs, slots, width]``, what each slot's hidden adds to
            its hidden stream (``input_hidden``).
        anchors: ``[bs]`` int64 token ids each block follows.
        token_table: ``[vocab, width]``, what each token id adds to a slot's
            streams (``input_token`` of its embedding).
        context: ``[bs, window, layers, 2 * width]`` projected context rows,
            oldest first.
        context_valid: ``[bs, window]`` bool, the rows each request holds.
        base_scores: ``[bs, slots, pool]`` FP32 target-head logits of each
            slot at the block's candidates.
        candidate_ids: ``[bs, pool]`` int64 candidate token ids.
        out: Optional ``[bs, slots]`` integer tensor to write the tokens to.
        pick: Optional ``pick(slot, scores, candidate_ids)`` returning the
            slot's ``[bs]`` token ids, one of each row's candidates, from its
            ``[bs, pool]`` FP32 corrected ``scores``.
        head_hidden: Optional ``[bs, slots, emb]`` FP32 correction-head
            hidden term (``hidden @ plan.head_hidden.T``), such as
            ``plan.hidden_terms`` returns; computed here if not given.

    Returns:
        ``[bs, slots]`` token ids: ``out`` if given, else int64.
    """
    bs, num_slots = hidden.shape[:2]
    if head_hidden is None:
        head_hidden = F.linear(hidden.float(), plan.head_hidden)
    inputs = dict(
        hidden_query=hidden_query,
        head_hidden=head_hidden,
        anchors=anchors,
        token_table=token_table,
        context=context,
        context_valid=context_valid,
        base_scores=base_scores,
        candidate_ids=candidate_ids,
        pick=pick,
    )
    if hidden.is_cuda and _fused_steps_fit(plan, candidate_ids.shape[1]):
        if out is None:
            out = hidden.new_empty((bs, num_slots), dtype=torch.int64)
        return _domino_propose_fused(plan, out=out, **inputs)
    picks = _domino_propose_eager(plan, **inputs)
    return picks if out is None else out.copy_(picks)


def _fused_steps_fit(plan: DominoRolloutPlan, pool: int) -> bool:
    def pow2(n: int) -> bool:
        return n > 0 and n & (n - 1) == 0

    inner = plan.blocks[0].down.shape[0]
    sizes = (plan.width, inner, plan.context_cos.shape[0], pool, plan.head_out.shape[1])
    # The normed projections load a row's whole width as one tile.
    return (
        all(pow2(n) for n in sizes)
        and pow2(plan.head_dim)
        and plan.head_dim >= 32
        and 64 <= plan.width <= 256
        and inner >= 64
    )


def _domino_propose_fused(
    plan: DominoRolloutPlan,
    *,
    out: torch.Tensor,
    hidden_query: torch.Tensor,
    head_hidden: torch.Tensor,
    anchors: torch.Tensor,
    token_table: torch.Tensor,
    context: torch.Tensor,
    context_valid: torch.Tensor,
    base_scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    pick: DominoPick | None,
) -> torch.Tensor:
    """:func:`domino_propose` with each projection fused with its neighbors."""
    bs, num_slots, width = hidden_query.shape
    eps = plan.eps
    streams = hidden_query.new_empty((2 * bs, width))
    attended = torch.empty_like(streams)
    qkv = hidden_query.new_empty((2 * bs, 3 * width))
    act = hidden_query.new_empty((2 * bs, plan.blocks[0].down.shape[0]))
    history = [
        hidden_query.new_empty((bs, plan.heads, num_slots, 2 * plan.head_dim))
        for _ in plan.blocks
    ]
    correction = head_hidden.new_empty((bs, plan.head_out.shape[1]))
    scores = base_scores.new_empty((bs, candidate_ids.shape[1]))
    valid = context_valid.contiguous()
    domino_start_streams(anchors, token_table, hidden_query[:, 0], streams)
    for i in range(num_slots):
        for j, block in enumerate(plan.blocks):
            domino_project(streams, block.qkv[i], qkv, norm=block.self_norm, eps=eps)
            domino_slot_attention(qkv, history[j], i, attended)
            domino_project(attended, block.self_out, streams, residual=True)
            domino_context_attention(
                streams,
                block.cross_norm,
                eps,
                block.cross_query[i],
                context[:, :, j],
                valid,
                plan.context_cos,
                plan.context_sin,
                attended,
            )
            domino_project(attended, block.cross_out, streams, residual=True)
            domino_project(
                streams, block.gate_up, act, norm=block.mlp_norm, eps=eps, gated=True
            )
            domino_project(act, block.down, streams, residual=True)
        domino_correction(
            streams,
            plan.output_norm,
            head_hidden[:, i],
            plan.head_state,
            eps,
            correction,
        )
        domino_score(
            correction, plan.head_out, candidate_ids, base_scores[:, i], scores
        )
        next_query = hidden_query[:, i + 1] if i + 1 < num_slots else None
        if pick is None:
            domino_take_best(
                scores, candidate_ids, out[:, i], token_table, next_query, streams
            )
            continue
        tokens = pick(i, scores, candidate_ids).contiguous()
        out[:, i].copy_(tokens)
        if next_query is not None:
            domino_start_streams(tokens, token_table, next_query, streams)
    return out


def _domino_propose_eager(
    plan: DominoRolloutPlan,
    *,
    hidden_query: torch.Tensor,
    head_hidden: torch.Tensor,
    anchors: torch.Tensor,
    token_table: torch.Tensor,
    context: torch.Tensor,
    context_valid: torch.Tensor,
    base_scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    pick: DominoPick | None,
) -> torch.Tensor:
    """:func:`domino_propose` one PyTorch op at a time; int64 tokens."""
    bs, num_slots = hidden_query.shape[:2]
    heads, head_dim, eps = plan.heads, plan.head_dim, plan.eps
    candidate_out = F.embedding(candidate_ids, plan.head_out).float()
    history = [
        hidden_query.new_empty((bs, heads, num_slots, 2 * head_dim))
        for _ in plan.blocks
    ]
    previous = anchors
    picks = []
    for i in range(num_slots):
        token = token_table[previous]
        streams = torch.stack((token, token + hidden_query[:, i]), dim=1)
        for j, block in enumerate(plan.blocks):
            inputs = _rms_norm(streams, block.self_norm, eps)
            attended = _slot_attention(
                torch.matmul(inputs, block.qkv[i]), history[j], i, heads
            )
            _add_projection(streams, attended, block.self_out)
            inputs = _rms_norm(streams, block.cross_norm, eps)
            attended = _context_attention(
                torch.matmul(inputs, block.cross_query[i]),
                context[:, :, j],
                context_valid,
                plan.context_cos,
                plan.context_sin,
                heads,
            )
            _add_projection(streams, attended, block.cross_out)
            inputs = _rms_norm(streams, block.mlp_norm, eps)
            gate, up = torch.matmul(inputs, block.gate_up).float().chunk(2, dim=-1)
            _add_projection(streams, (F.silu(gate) * up).to(inputs.dtype), block.down)
        state = _rms_norm(streams[:, 1].float(), plan.output_norm, eps)
        correction = F.silu(torch.addmm(head_hidden[:, i], state, plan.head_state))
        scores = torch.baddbmm(
            base_scores[:, i, :, None], candidate_out, correction[:, :, None]
        )[..., 0]
        if pick is None:
            best = scores.argmax(dim=-1, keepdim=True)
            previous = candidate_ids.gather(1, best)[:, 0]
        else:
            previous = pick(i, scores, candidate_ids).to(torch.int64)
        picks.append(previous)
    return torch.stack(picks, dim=1)


class DFlash2DominoDraftModel(DFlash2DraftModel):
    """A DFlash2 draft with the Domino transformer corrector (``conditional_head
    = transformer``): DFlash2's backbone, the corrector, and its correction head
    ``embed_proj``."""

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config=config,
            mapping=mapping,
            quant_config=quant_config,
            prefix=prefix,
        )
        projector = _dflash2_config_value(config, "projector_type")
        head = _dflash2_config_value(config, "conditional_head")
        if projector != "domino" or head != "transformer":
            raise ValueError(
                "DFlash2DominoDraftModel serves projector_type='domino' with "
                f"conditional_head='transformer'; got {projector!r}, {head!r}"
            )
        if int(_dflash2_config_value(config, "pure_draft_prefix_len", 0)):
            raise ValueError("a corrector draft with uncorrected leading slots")
        if _dflash2_config_value(config, "shift_label", False):
            raise ValueError("a corrector draft with shifted labels")
        dtype = self.fc.weight.dtype
        hidden_size = int(config.hidden_size)
        corrector_config = _dflash2_config_value(config, "corrector")
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.corrector = DominoCorrector(hidden_size, corrector_config, eps).to(dtype)
        emb_dim = int(_dflash2_config_value(config, "emb_dim"))
        self.embed_proj = nn.Sequential(
            nn.Linear(hidden_size + self.corrector.width, emb_dim, bias=False),
            nn.SiLU(),
            nn.Linear(emb_dim, int(config.vocab_size), bias=False),
        ).to(dtype)

    def _build_candidate_selector(self, dtype: torch.dtype, prefix: str) -> None:
        del dtype, prefix
        return None


EntryClass = [DFlash2DominoDraftModel]
