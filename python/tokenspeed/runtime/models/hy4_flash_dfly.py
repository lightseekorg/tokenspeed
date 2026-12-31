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

"""Hy4-flash DFly2 block-parallel speculative draft model."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention import attn_merge_state
from tokenspeed_kernel.ops.attention.dsa import dsa_decode
from tokenspeed_kernel.ops.attention.kpool.hy4_compress import (
    apply_interleaved_rope_last_dim,
    compute_hy4_mrope_cos_sin,
)
from tokenspeed_kernel.ops.attention.mla import mla_project_value
from tokenspeed_kernel.ops.attention.sink import apply_attention_sink
from torch import nn

from tokenspeed.runtime.configs.hy4_flash_config import (
    HYV4FlashConfig,
    HYV4FlashDFlyConfig,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_hy4_flash import (
    HybridHy4FlashTokenToKVPool,
)
from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.mlp import gated_activation
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.utils import block_dequant
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from tokenspeed.runtime.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.hy4_flash import build_hy4_lm_head
from tokenspeed.runtime.utils import add_prefix

logger = logging.getLogger(__name__)

_DFLY_CHECKPOINT_PREFIX = "model.dfly_layers."


def _normalize_block_positions_3d(
    positions: torch.Tensor, *, batch_size: int, block_size: int
) -> torch.Tensor:
    """Normalize block positions to ``[3, B, block_size]`` int64 M-RoPE coordinates."""
    if positions.ndim == 3 and positions.shape[0] == 3:
        return positions.to(torch.int64)
    if positions.ndim == 3 and positions.shape[1] == 3:
        return positions.transpose(0, 1).to(torch.int64)
    if positions.ndim == 2:
        return positions.to(torch.int64).unsqueeze(0).expand(3, -1, -1)
    if positions.ndim == 1:
        pos2d = positions.to(torch.int64).view(batch_size, block_size)
        return pos2d.unsqueeze(0).expand(3, -1, -1)
    raise ValueError(
        f"Unsupported DFly2 block positions shape {tuple(positions.shape)}"
    )


def _merge_attention_states(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge ``[B, S, H, D]`` context and draft attention states via shared kernel on CUDA."""
    bsz, seq_len, num_heads, dim = out_b.shape
    if out_a.is_cuda:
        merged_out, merged_lse = attn_merge_state(
            out_a.reshape(bsz * seq_len, num_heads, dim).to(out_b.dtype).contiguous(),
            lse_a.reshape(bsz * seq_len, num_heads).float().contiguous(),
            out_b.reshape(bsz * seq_len, num_heads, dim).contiguous(),
            lse_b.reshape(bsz * seq_len, num_heads).float().contiguous(),
        )
        return (
            merged_out.view(bsz, seq_len, num_heads, dim),
            merged_lse.view(bsz, seq_len, num_heads),
        )
    # CPU reference fallback for unit tests (attn_merge_state only registers GPU kernels).
    lse_a_f = lse_a.float()
    lse_b_f = lse_b.float()
    max_lse = torch.maximum(lse_a_f, lse_b_f)
    both_empty = torch.isneginf(max_lse)
    safe_max = torch.where(both_empty, torch.zeros_like(max_lse), max_lse)
    exp_a = torch.where(
        torch.isneginf(lse_a_f),
        torch.zeros_like(lse_a_f),
        torch.exp(lse_a_f - safe_max),
    )
    exp_b = torch.where(
        torch.isneginf(lse_b_f),
        torch.zeros_like(lse_b_f),
        torch.exp(lse_b_f - safe_max),
    )
    denom = exp_a + exp_b
    safe_denom = torch.where(both_empty, torch.ones_like(denom), denom)
    merged_out = (
        (exp_a / safe_denom).unsqueeze(-1) * out_a.float()
        + (exp_b / safe_denom).unsqueeze(-1) * out_b.float()
    ).to(out_b.dtype)
    merged_lse = torch.where(
        both_empty,
        torch.full_like(max_lse, float("-inf")),
        safe_max + torch.log(safe_denom),
    )
    return merged_out, merged_lse


# ===----------------------------------------------------------------------=== #
# DFly2 Ancillary Modules (MTPFusion, HiddenCorrection, ConfidenceHead)
# ===----------------------------------------------------------------------=== #


class HYV4FlashDFlyMTPFusion(nn.Module):
    """MTP input fusion matching ``model.dfly_layers.mtp_fusion.*``."""

    def __init__(
        self,
        hidden_size: int,
        mode: str,
        rms_norm_eps: float,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if mode not in ("slot0", "slot1", "broadcast"):
            raise ValueError(
                f"Unsupported DFly2 mtp_fusion mode={mode!r}; expected slot0/slot1/broadcast"
            )
        self.mode = mode
        self.gate_slot = 1 if mode == "slot1" else 0
        self.enorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.hnorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("eh_proj", prefix),
        )
        self.gate = nn.Parameter(torch.zeros(hidden_size))
        self.mask_gate: nn.Parameter | None = (
            nn.Parameter(torch.zeros(hidden_size)) if mode == "broadcast" else None
        )

    def fuse(
        self, anchor_embeds: torch.Tensor, prev_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Compute ``eh_proj(cat([enorm(E(x_a)), hnorm(h_{a-1})]))``."""
        norm_e = self.enorm(anchor_embeds)
        norm_h = self.hnorm(prev_hidden.to(anchor_embeds.dtype))
        return self.eh_proj(torch.cat((norm_e, norm_h), dim=-1))[0]

    def apply_to_block(
        self,
        block_embeds: torch.Tensor,
        prev_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Add gated MTP fusion signal onto ``block_embeds [B, block_size, D]``."""
        anchor_embeds = block_embeds[:, 0, :]
        fused = self.fuse(anchor_embeds, prev_hidden)
        out = block_embeds.clone()
        if self.mask_gate is not None:
            out[:, 0, :] = out[:, 0, :] + self.gate.to(fused.dtype) * fused
            out[:, 1:, :] = out[:, 1:, :] + self.mask_gate.to(fused.dtype).unsqueeze(
                0
            ).unsqueeze(0) * fused.unsqueeze(1)
            return out
        slot = self.gate_slot
        if slot < out.shape[1]:
            out[:, slot, :] = out[:, slot, :] + self.gate.to(fused.dtype) * fused
        return out


class HYV4FlashDFlyHiddenCorrection(nn.Module):
    """TreeFlash residual hidden correction matching ``model.dfly_layers.hidden_correction.*``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        rms_norm_eps: float,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.hidden_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.embed_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        in_features = 2 * self.hidden_size
        self.gate_proj = ReplicatedLinear(
            in_features,
            self.intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_proj", prefix),
        )
        self.up_proj = ReplicatedLinear(
            in_features,
            self.intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = ReplicatedLinear(
            self.intermediate_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_token_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``h + down(silu(gate(cat(hnorm(h), enorm(e)))) * up(...))``."""
        h_norm = self.hidden_norm(hidden_states)
        e_norm = self.embed_norm(prev_token_embeds.to(hidden_states.dtype))
        gate_in = torch.cat((h_norm, e_norm), dim=-1)
        gate_val = self.gate_proj(gate_in)[0]
        up_val = self.up_proj(gate_in)[0]
        delta = self.down_proj(F.silu(gate_val) * up_val)[0]
        return hidden_states + delta.to(hidden_states.dtype)


class HYV4FlashDFlyConfidenceHead(nn.Module):
    """Per-slot acceptance-probability logit head (``model.dfly_layers.confidence_head.*``)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(int(hidden_size), 1, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states.to(self.proj.weight.dtype)).squeeze(-1)


# ===----------------------------------------------------------------------=== #
# DFly2 Dual-Source Gated-MLA Attention + Dense SwiGLU MLP + Layer
# ===----------------------------------------------------------------------=== #


class HYV4FlashDFlyAttention(nn.Module):
    """Dual-source Gated MLA reading target KV cache + draft block KV."""

    def __init__(
        self,
        config: HYV4FlashDFlyConfig,
        layer_id: int,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id = int(layer_id)
        self.mapping = mapping
        self.target_kv_layer = int(config.target_kv_layers[layer_id])
        self.target_index_layer = int(config.target_index_layer[layer_id])
        self.attn_causal = bool(config.attn_causal)

        self.num_heads = int(config.num_attention_heads)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(config.v_head_dim)
        self.q_lora_rank = int(config.q_lora_rank)
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.scaling = self.qk_head_dim ** (-0.5)

        tp_rank = mapping.attn.tp_rank
        tp_size = mapping.attn.tp_size
        tp_group = mapping.attn.tp_group
        if self.num_heads % tp_size != 0:
            raise ValueError(
                f"DFly2 layer {layer_id}: num_heads={self.num_heads} not divisible by attn tp_size={tp_size}"
            )
        self.num_local_heads = self.num_heads // tp_size
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_a_proj", prefix),
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("q_b_proj", prefix),
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("kv_a_proj_with_mqa", prefix),
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("kv_b_proj", prefix),
        )
        self.linear_gate: ColumnParallelLinear | None = (
            ColumnParallelLinear(
                config.hidden_size,
                self.num_heads * self.v_head_dim,
                bias=False,
                quant_config=quant_config,
                tp_rank=tp_rank,
                tp_size=tp_size,
                tp_group=tp_group,
                prefix=add_prefix("linear_gate", prefix),
            )
            if config.gated_mla
            else None
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("o_proj", prefix),
        )
        self.post_proj_norm: RMSNorm | None = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.attn_post_proj_norm
            else None
        )
        self.learnable_sink_param: nn.Parameter | None = None
        if config.learnable_sink:
            self.learnable_sink_param = nn.Parameter(
                torch.full(
                    (self.num_local_heads,),
                    float(config.learnable_sink_init),
                    dtype=torch.get_default_dtype(),
                )
            )
            self.learnable_sink_param.weight_loader = sharded_weight_loader(0, tp_rank)

        rope_params = config.rope_parameters
        self.mrope_section = tuple(int(x) for x in rope_params["mrope_section"])
        rope_theta = float(rope_params["rope_theta"])
        inv_freq = 1.0 / (
            rope_theta
            ** (
                torch.arange(0, self.qk_rope_head_dim, 2, dtype=torch.float32)
                / self.qk_rope_head_dim
            )
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

        # Absorbed MLA weight slices populated by prepare_absorbed_mla_weights().
        self.w_kc: torch.Tensor | None = None
        self.w_vc: torch.Tensor | None = None

    def prepare_absorbed_mla_weights(self) -> None:
        """Materialize absorbed ``w_kc`` and ``w_vc`` from ``kv_b_proj``."""
        kv_b_proj = self.kv_b_proj
        weight = kv_b_proj.weight
        if weight.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            method = getattr(kv_b_proj, "quant_method", None)
            scale_inv = getattr(kv_b_proj, "weight_scale_inv", None)
            if not (
                isinstance(method, Fp8LinearMethod)
                and method.block_quant
                and isinstance(scale_inv, torch.Tensor)
                and scale_inv.is_floating_point()
            ):
                raise NotImplementedError(
                    "MLA weight absorption needs a block-FP8 kv_b_proj with float "
                    f"scales, got {type(method).__name__}"
                )
            target_dtype = getattr(kv_b_proj, "orig_dtype", torch.bfloat16)
            weight = block_dequant(
                weight, scale_inv, method.quant_config.weight_block_size
            ).to(target_dtype)
        from tokenspeed.runtime.model_loader.weight_utils import bind_or_copy

        w_full = weight.view(
            self.num_local_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )
        # Preserve captured tensor addresses across live draft weight refreshes.
        self.w_kc = bind_or_copy(
            self.w_kc, w_full[:, : self.qk_nope_head_dim, :].contiguous()
        )
        self.w_vc = bind_or_copy(
            self.w_vc, w_full[:, self.qk_nope_head_dim :, :].contiguous()
        )

    def _ensure_absorbed_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.w_kc is None or self.w_vc is None:
            self.prepare_absorbed_mla_weights()
        assert self.w_kc is not None and self.w_vc is not None
        return self.w_kc, self.w_vc

    def _project_draft_q_and_latent(
        self,
        draft_hidden: torch.Tensor,
        positions_3d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project draft hidden ``[B, S, D]`` to ``(q_nope, q_pe, latent_draft)``."""
        bsz, block_size, hidden_dim = draft_hidden.shape
        flat_hidden = draft_hidden.reshape(bsz * block_size, hidden_dim)
        flat_pos = positions_3d.reshape(3, bsz * block_size)

        cos, sin = compute_hy4_mrope_cos_sin(
            flat_pos, self.rope_inv_freq, self.mrope_section
        )
        cos_cast = cos.to(draft_hidden.dtype)
        sin_cast = sin.to(draft_hidden.dtype)

        q_resid = self.q_a_layernorm(self.q_a_proj(flat_hidden)[0])
        q_states = self.q_b_proj(q_resid)[0].view(
            bsz * block_size, self.num_local_heads, self.qk_head_dim
        )
        q_nope, q_pe = q_states.split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        q_pe = apply_interleaved_rope_last_dim(
            q_pe, cos_cast.unsqueeze(1), sin_cast.unsqueeze(1)
        )

        kv_raw = self.kv_a_proj_with_mqa(flat_hidden)[0]
        kv_pass, k_pe = kv_raw.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(kv_pass)
        k_pe = apply_interleaved_rope_last_dim(k_pe, cos_cast, sin_cast)
        latent_draft = torch.cat((k_pass, k_pe), dim=-1).view(
            bsz, block_size, self.kv_lora_rank + self.qk_rope_head_dim
        )
        return (
            q_nope.view(bsz, block_size, self.num_local_heads, self.qk_nope_head_dim),
            q_pe.view(bsz, block_size, self.num_local_heads, self.qk_rope_head_dim),
            latent_draft,
        )

    def _project_output_tail(
        self,
        latent_out: torch.Tensor,
        draft_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Up-project absorbed latent ``[B, S, H, kv_lora]`` -> gate -> o_proj -> norm."""
        bsz, block_size, num_heads, _ = latent_out.shape
        _, w_vc = self._ensure_absorbed_weights()
        num_tokens = bsz * block_size
        v_out = torch.empty(
            (num_tokens, num_heads * self.v_head_dim),
            dtype=latent_out.dtype,
            device=latent_out.device,
        )
        mla_project_value(
            latent_out.reshape(num_tokens, num_heads, self.kv_lora_rank),
            w_vc.transpose(1, 2),
            gate=None,
            out=v_out,
        )
        attn_out = v_out.view(num_tokens, num_heads, self.v_head_dim)

        flat_hidden = draft_hidden.reshape(num_tokens, draft_hidden.shape[-1])
        if self.linear_gate is not None:
            gate = self.linear_gate(flat_hidden)[0].view(
                num_tokens, num_heads, self.v_head_dim
            )
            attn_out = attn_out * torch.sigmoid(gate)

        projected = self.o_proj(
            attn_out.reshape(num_tokens, num_heads * self.v_head_dim)
        )[0]
        if self.post_proj_norm is not None:
            projected = self.post_proj_norm(projected)
        return projected.view(bsz, block_size, -1)

    def _absorb_q(self, q_nope: torch.Tensor, q_pe: torch.Tensor) -> torch.Tensor:
        """Compute absorbed query ``[B, S, H, kv_lora + qk_rope]``."""
        w_kc, _ = self._ensure_absorbed_weights()
        q_lat = torch.einsum("bshd,hdm->bshm", q_nope.float(), w_kc.float()).to(
            q_nope.dtype
        )
        return torch.cat((q_lat, q_pe), dim=-1)

    def _attend_draft_block_absorbed(
        self,
        q_absorbed: torch.Tensor,
        latent_draft: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact intra-block absorbed attention ``(out_latent, lse)``."""
        bsz, block_size, num_heads, _ = q_absorbed.shape
        # Attention logits shaped [B, H, S, S].
        scores = (
            torch.einsum(
                "bshd,btd->bhst",
                q_absorbed.float(),
                latent_draft.float(),
            )
            * self.scaling
        )
        if self.attn_causal:
            q_idx = torch.arange(block_size, device=scores.device).unsqueeze(1)
            k_idx = torch.arange(block_size, device=scores.device).unsqueeze(0)
            scores = scores.masked_fill(
                (k_idx > q_idx).unsqueeze(0).unsqueeze(0), float("-inf")
            )
        lse = torch.logsumexp(scores, dim=-1)  # [B, H, S]
        probs = torch.softmax(scores, dim=-1)  # [B, H, S, S]
        v_latent = latent_draft[..., : self.kv_lora_rank].float()  # [B, S, kv_lora]
        out_latent = torch.einsum("bhst,btm->bshm", probs, v_latent).to(
            q_absorbed.dtype
        )
        return out_latent, lse.transpose(1, 2).contiguous()  # [B, S, H, M], [B, S, H]

    def _attend_context_absorbed_from_slots(
        self,
        q_absorbed: torch.Tensor,
        target_kv_buffer: torch.Tensor,
        ctx_slots: torch.Tensor,
        ctx_lens: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend absorbed query ``[B, S, H, D]`` over target paged KV slots ``[B, K]``."""
        bsz, block_size, num_heads, head_dim = q_absorbed.shape
        max_ctx_k = ctx_slots.shape[1]
        if max_ctx_k == 0:
            empty_out = torch.zeros(
                (bsz, block_size, num_heads, self.kv_lora_rank),
                dtype=q_absorbed.dtype,
                device=q_absorbed.device,
            )
            empty_lse = torch.full(
                (bsz, block_size, num_heads),
                float("-inf"),
                dtype=torch.float32,
                device=q_absorbed.device,
            )
            return empty_out, empty_lse

        # On CUDA, route through Triton sparse MLA decode against the target KV
        # buffer without materializing a [B, K, 576] temporary tensor. For short
        # uncached prompts (0 < max_ctx_k < 512), right-pad ctx_slots with -1 to
        # the smallest registered bucket width (512) while preserving ctx_lens.
        page_size = int(target_kv_buffer.shape[1]) if target_kv_buffer.ndim == 4 else 64
        bucket_k = next(
            (w for w in (512, 1024, 2048, 2049, 2050, 2051) if w >= max_ctx_k),
            None,
        )
        if (
            q_absorbed.is_cuda
            and ctx_lens is not None
            and target_kv_buffer.ndim >= 2
            and page_size in (16, 64)
            and bucket_k is not None
            and self.kv_lora_rank in (128, 512)
            and self.qk_nope_head_dim in (128, 192, 256)
            and self.qk_rope_head_dim in (0, 64)
        ):
            slots_for_kernel = ctx_slots.to(torch.int32)
            if bucket_k > max_ctx_k:
                padded = torch.full(
                    (bsz, bucket_k), -1, dtype=torch.int32, device=ctx_slots.device
                )
                padded[:, :max_ctx_k] = slots_for_kernel
                slots_for_kernel = padded
            # Broadcast per-request ctx_slots [B, bucket_k] -> [B * S, bucket_k]
            # and ctx_lens [B] -> [B * S].
            q_flat = q_absorbed.reshape(
                bsz * block_size, num_heads, head_dim
            ).contiguous()
            topk_indices = (
                slots_for_kernel.unsqueeze(1)
                .expand(bsz, block_size, bucket_k)
                .reshape(bsz * block_size, bucket_k)
                .contiguous()
            )
            topk_lens_rep = (
                ctx_lens.unsqueeze(1)
                .expand(bsz, block_size)
                .reshape(bsz * block_size)
                .to(torch.int32)
                .contiguous()
            )
            out_buf = torch.zeros(
                (bsz * block_size, num_heads, self.kv_lora_rank),
                dtype=q_absorbed.dtype,
                device=q_absorbed.device,
            )
            out_ctx, lse_ctx = dsa_decode(
                q=q_flat,
                kv_cache=target_kv_buffer,
                sparse_kv_cache=None,
                topk_slots=topk_indices,
                topk_lens=topk_lens_rep,
                max_seqlen_k=bucket_k,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                softmax_scale=self.scaling,
                page_size=page_size,
                q_len_per_req=1,
                return_lse=True,
                out=out_buf,
                solution="triton",
                slot_order="selection",
            )
            # For requests with ctx_lens == 0, ensure lse_ctx is -inf so merge ignores context.
            zero_ctx = (topk_lens_rep <= 0).view(bsz, block_size, 1)
            out_ctx_4d = out_ctx.view(bsz, block_size, num_heads, self.kv_lora_rank)
            lse_ctx_3d = lse_ctx.view(bsz, block_size, num_heads).float()
            out_ctx_4d = torch.where(
                zero_ctx.unsqueeze(-1), torch.zeros_like(out_ctx_4d), out_ctx_4d
            )
            lse_ctx_3d = torch.where(
                zero_ctx,
                torch.full_like(lse_ctx_3d, float("-inf")),
                lse_ctx_3d,
            )
            return out_ctx_4d, lse_ctx_3d

        # Reference FP32 fallback for CPU execution or unsupported geometries
        # outside triton_dsa_decode's registered head/page/topk traits.
        ctx_positions = torch.arange(max_ctx_k, device=ctx_slots.device).unsqueeze(0)
        valid = (ctx_slots >= 0) & (ctx_positions < ctx_lens.unsqueeze(1))
        page_size = target_kv_buffer.shape[1]
        num_slots = target_kv_buffer.shape[0] * page_size
        safe_slots = ctx_slots.clamp(min=0, max=num_slots - 1).to(torch.int64)
        ctx_latent = target_kv_buffer[
            safe_slots // page_size, safe_slots % page_size, 0
        ]
        scores = (
            torch.einsum("bshd,bkd->bhsk", q_absorbed.float(), ctx_latent.float())
            * self.scaling
        )
        scores = scores.masked_fill(~valid.unsqueeze(1).unsqueeze(2), float("-inf"))
        has_any = valid.any(dim=-1)  # [B]
        safe_scores = torch.where(
            has_any.view(bsz, 1, 1, 1),
            scores,
            torch.zeros_like(scores),
        )
        lse = torch.logsumexp(safe_scores, dim=-1)  # [B, H, S]
        lse = torch.where(
            has_any.view(bsz, 1, 1),
            lse,
            torch.full_like(lse, float("-inf")),
        )
        probs = torch.where(
            has_any.view(bsz, 1, 1, 1),
            torch.softmax(safe_scores, dim=-1),
            torch.zeros_like(safe_scores),
        )
        out_ctx = torch.einsum(
            "bhsk,bkm->bshm",
            probs,
            ctx_latent[..., : self.kv_lora_rank].float(),
        ).to(q_absorbed.dtype)
        return out_ctx, lse.transpose(1, 2).contiguous()

    def forward_with_target_kv(
        self,
        draft_hidden: torch.Tensor,
        draft_positions: torch.Tensor,
        target_kv_buffer: torch.Tensor,
        ctx_slots: torch.Tensor,
        ctx_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Serving forward reusing target KV buffer at ``ctx_slots [B, K]``."""
        bsz, block_size, _ = draft_hidden.shape
        positions_3d = _normalize_block_positions_3d(
            draft_positions, batch_size=bsz, block_size=block_size
        )
        q_nope, q_pe, latent_draft = self._project_draft_q_and_latent(
            draft_hidden, positions_3d
        )
        q_absorbed = self._absorb_q(q_nope, q_pe)

        out_ctx, lse_ctx = self._attend_context_absorbed_from_slots(
            q_absorbed, target_kv_buffer, ctx_slots, ctx_lens
        )
        out_draft, lse_draft = self._attend_draft_block_absorbed(
            q_absorbed, latent_draft
        )
        merged_out, merged_lse = _merge_attention_states(
            out_ctx, lse_ctx, out_draft, lse_draft
        )
        if self.learnable_sink_param is not None:
            num_heads = merged_out.shape[2]
            out_flat = merged_out.reshape(
                bsz * block_size, num_heads, self.kv_lora_rank
            ).contiguous()
            lse_flat = merged_lse.reshape(bsz * block_size, num_heads).contiguous()
            apply_attention_sink(
                out_flat, lse_flat, self.learnable_sink_param, inplace=True
            )
            merged_out = out_flat.view(bsz, block_size, num_heads, self.kv_lora_rank)
        return self._project_output_tail(merged_out, draft_hidden)


class HYV4FlashDFlyMLP(nn.Module):
    """Dense SwiGLU MLP for DFly2 layers (FP8 ``128x128`` in FP8 checkpoints)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_act = hidden_act
        tp_rank = mapping.dense.tp_rank
        tp_size = mapping.dense.tp_size
        tp_group = mapping.dense.tp_group
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("down_proj", prefix),
        )

        self.act_fn = gated_activation(hidden_act, swiglu_limit=None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, orig_shape[-1])
        gate_up = self.gate_up_proj(flat)[0]
        out = self.down_proj(self.act_fn(gate_up))[0]
        return out.view(orig_shape)


class HYV4FlashDFlyLayer(nn.Module):
    """Single DFly2 decoder layer (pre-RMSNorm dual-source MLA + Dense SwiGLU MLP)."""

    def __init__(
        self,
        config: HYV4FlashDFlyConfig,
        layer_id: int,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = HYV4FlashDFlyAttention(
            config=config,
            layer_id=layer_id,
            mapping=mapping,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = HYV4FlashDFlyMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            mapping=mapping,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )

    def forward_with_target_kv(
        self,
        draft_hidden: torch.Tensor,
        draft_positions: torch.Tensor,
        target_kv_buffer: torch.Tensor,
        ctx_slots: torch.Tensor,
        ctx_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out = self.self_attn.forward_with_target_kv(
            self.input_layernorm(draft_hidden),
            draft_positions,
            target_kv_buffer,
            ctx_slots,
            ctx_lens=ctx_lens,
        )
        hidden = draft_hidden + attn_out
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


# ===----------------------------------------------------------------------=== #
# Top-Level DFly2 Backbone & CausalLM Entry Point
# ===----------------------------------------------------------------------=== #


class HYV4FlashDFlyModel(nn.Module):
    """5-layer Hy4-flash DFly2 draft backbone sharing target embeddings and KV cache."""

    def __init__(
        self,
        config: HYV4FlashDFlyConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.hidden_size = int(config.hidden_size)
        self.mask_token_id = int(config.mask_token_id)

        # Checkpoint modules_to_not_convert keys live under "model.dfly_layers.*".
        dfly_prefix = (
            add_prefix("dfly_layers", prefix) if prefix else "model.dfly_layers"
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.mtp_fusion: HYV4FlashDFlyMTPFusion | None = (
            HYV4FlashDFlyMTPFusion(
                hidden_size=config.hidden_size,
                mode=config.mtp_fusion,
                rms_norm_eps=config.rms_norm_eps,
                quant_config=quant_config,
                prefix=add_prefix("mtp_fusion", dfly_prefix),
            )
            if config.mtp_fusion is not None
            else None
        )
        self.layers = nn.ModuleList(
            [
                HYV4FlashDFlyLayer(
                    config=config,
                    layer_id=layer_id,
                    mapping=mapping,
                    quant_config=quant_config,
                    prefix=add_prefix(str(layer_id), dfly_prefix),
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_correction: HYV4FlashDFlyHiddenCorrection | None = (
            HYV4FlashDFlyHiddenCorrection(
                hidden_size=config.hidden_size,
                intermediate_size=config.hidden_correction_intermediate_size,
                rms_norm_eps=config.rms_norm_eps,
                quant_config=quant_config,
                prefix=add_prefix("hidden_correction", dfly_prefix),
            )
            if config.enable_hidden_correction
            else None
        )
        self.confidence_head: HYV4FlashDFlyConfidenceHead | None = (
            HYV4FlashDFlyConfidenceHead(config.hidden_size)
            if config.enable_confidence_head
            else None
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def build_block_inputs(
        self,
        anchor_tokens: torch.Tensor,
        prev_hidden: torch.Tensor | None,
        block_size: int,
    ) -> torch.Tensor:
        """Build ``[B, block_size, D]`` noise embeddings with optional MTP fusion."""
        bsz = anchor_tokens.shape[0]
        block_ids = torch.full(
            (bsz, block_size),
            self.mask_token_id,
            dtype=torch.int64,
            device=anchor_tokens.device,
        )
        block_ids[:, 0] = anchor_tokens.to(torch.int64)
        block_embeds = self.embed_tokens(block_ids.reshape(-1)).view(
            bsz, block_size, self.hidden_size
        )
        if self.mtp_fusion is not None and prev_hidden is not None:
            block_embeds = self.mtp_fusion.apply_to_block(block_embeds, prev_hidden)
        return block_embeds

    def forward_with_target_kv(
        self,
        anchor_tokens: torch.Tensor,
        prev_hidden: torch.Tensor | None,
        draft_positions: torch.Tensor,
        target_kv_pool: HybridHy4FlashTokenToKVPool,
        ctx_slots_per_layer: list[torch.Tensor],
        ctx_lens_per_layer: list[torch.Tensor | None] | None = None,
        *,
        block_size: int,
    ) -> torch.Tensor:
        """Run all DFly2 layers against the target's shared DSA KV pool."""
        hidden = self.build_block_inputs(anchor_tokens, prev_hidden, block_size)
        for idx, layer in enumerate(self.layers):
            target_kv_buf = target_kv_pool.get_key_buffer(
                layer.self_attn.target_kv_layer
            )
            ctx_lens = None if ctx_lens_per_layer is None else ctx_lens_per_layer[idx]
            hidden = layer.forward_with_target_kv(
                draft_hidden=hidden,
                draft_positions=draft_positions,
                target_kv_buffer=target_kv_buf,
                ctx_slots=ctx_slots_per_layer[idx],
                ctx_lens=ctx_lens,
            )
        return self.final_norm(hidden)

    def correct_hidden(
        self,
        slot_hidden: torch.Tensor,
        prev_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ``hidden_correction`` for one chain step (pass-through if disabled)."""
        if self.hidden_correction is None:
            return slot_hidden
        prev_embeds = self.embed_tokens(prev_token_ids.to(torch.int64))
        return self.hidden_correction(slot_hidden, prev_embeds)


def _canonicalize_dfly_weight_name(raw_name: str) -> str | None:
    """Map embedded ``model.dfly_layers.*`` or standalone DFly2 keys to runtime names.

    Returns ``None`` for non-DFly weights (target backbone, ViT, Engram, etc.)
    so loading from the shared Hy4-flash checkpoint skips them cleanly.
    """
    if raw_name.startswith(_DFLY_CHECKPOINT_PREFIX):
        suffix = raw_name[len(_DFLY_CHECKPOINT_PREFIX) :]
        # Layer weights in released checkpoint sit directly under model.dfly_layers.{i}.*
        head = suffix.split(".", 1)[0]
        if head.isdigit():
            return f"model.layers.{suffix}"
        return f"model.{suffix}"

    # Standalone AngelSpec DFly2 checkpoint keys: layers.{i}.*, mtp_fusion.*,
    # hidden_correction.*, confidence_head.*, final_norm.*
    if raw_name.startswith("layers."):
        return f"model.{raw_name}"
    if raw_name.startswith(
        ("mtp_fusion.", "hidden_correction.", "confidence_head.", "final_norm.")
    ):
        return f"model.{raw_name}"
    return None


def load_hy4_flash_dfly_weights(
    module: HYV4FlashForCausalLMDFly,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> set[str]:
    """Load DFly2 draft weights (BF16 or block-FP8 with BF16 ``scale_inv``)."""
    params_dict: dict[str, nn.Parameter] = dict(module.named_parameters())
    stacked_params_mapping = (
        (".mlp.gate_up_proj.", ".mlp.gate_proj.", 0),
        (".mlp.gate_up_proj.", ".mlp.up_proj.", 1),
    )
    loaded_params: set[str] = set()
    packed_shards: dict[str, set[int]] = {}

    for raw_name, loaded_weight in weights:
        name = _canonicalize_dfly_weight_name(raw_name)
        if name is None:
            continue

        # Released FP8 checkpoints store block weight_scale_inv in BF16; cast to FP32.
        if name.endswith("_scale_inv") and loaded_weight.dtype != torch.float32:
            loaded_weight = loaded_weight.to(torch.float32)

        for param_key, ckpt_key, shard_id in stacked_params_mapping:
            if ckpt_key in name:
                target_name = name.replace(ckpt_key, param_key)
                if target_name not in params_dict:
                    raise KeyError(
                        f"DFly2 stacked parameter {target_name!r} not found (from {raw_name!r})"
                    )
                param = params_dict[target_name]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(target_name)
                packed_shards.setdefault(target_name, set()).add(shard_id)
                break
        else:
            if name not in params_dict:
                raise KeyError(
                    f"Unexpected DFly2 weight {raw_name!r} (mapped to {name!r})"
                )
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

    incomplete_packed = sorted(
        k for k, shards in packed_shards.items() if shards != {0, 1}
    )
    if incomplete_packed:
        raise ValueError(
            "Incomplete packed DFly2 gate_up_proj weights (missing gate_proj or "
            f"up_proj half): {incomplete_packed}"
        )

    if not getattr(module, "_weights_initialized", False):
        # Embed tokens and LM head are shared with the target model at wire time.
        required = {
            k
            for k in params_dict
            if not k.startswith(("model.embed_tokens.", "lm_head."))
        }
        missing = sorted(required - loaded_params)
        if missing:
            raise ValueError(
                f"Missing required Hy4-flash DFly2 checkpoint weights: {missing}"
            )
        module._weights_initialized = True

    return loaded_params


class HYV4FlashForCausalLMDFly(BaseCausalLM):
    """Hy4-flash DFly2 speculative draft model entry point."""

    model_cls = HYV4FlashDFlyModel

    def __init__(
        self,
        config: HYV4FlashDFlyConfig | HYV4FlashConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        encoder_only: bool = False,
    ) -> None:
        dfly_config = (
            HYV4FlashDFlyConfig.from_target(config)
            if isinstance(config, HYV4FlashConfig)
            else config
        )
        super().__init__(
            dfly_config,
            mapping=mapping,
            quant_config=quant_config,
            prefix=prefix,
            encoder_only=encoder_only,
        )

    def resolve_lm_head(
        self,
        config: HYV4FlashDFlyConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> nn.Module:
        return build_hy4_lm_head(
            config=config,
            mapping=self.mapping,
            quant_config=quant_config,
            prefix=prefix,
        )

    def set_embed_and_head_module(
        self,
        embed_weight: torch.Tensor | None,
        lm_head: nn.Module,
    ) -> None:
        """Bind target's shared ``embed_tokens`` weight and FP32 ``lm_head`` module."""
        if embed_weight is not None and self.model is not None:
            self.model.embed_tokens.weight = embed_weight
        self.lm_head = lm_head

    def get_embed_and_head(self):
        embed = self.model.embed_tokens.weight if self.model is not None else None
        head = self.lm_head.weight if self.lm_head is not None else None
        return embed, head

    @staticmethod
    def checkpoint_weight_name_filter(name: str) -> bool:
        """Read only DFly2 shards when loading from an embedded Hy4-flash checkpoint."""
        return _canonicalize_dfly_weight_name(name) is not None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = load_hy4_flash_dfly_weights(self, weights)
        self.post_load_weights()
        return loaded

    def post_load_weights(self) -> None:
        if self.model is None:
            return
        for layer in self.model.layers:
            layer.self_attn.prepare_absorbed_mla_weights()


EntryClass = [HYV4FlashForCausalLMDFly]

__all__ = [
    "EntryClass",
    "HYV4FlashDFlyAttention",
    "HYV4FlashDFlyConfidenceHead",
    "HYV4FlashDFlyHiddenCorrection",
    "HYV4FlashDFlyLayer",
    "HYV4FlashDFlyMLP",
    "HYV4FlashDFlyMTPFusion",
    "HYV4FlashDFlyModel",
    "HYV4FlashForCausalLMDFly",
    "load_hy4_flash_dfly_weights",
]
