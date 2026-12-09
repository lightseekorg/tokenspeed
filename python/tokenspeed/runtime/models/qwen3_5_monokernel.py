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
"""Qwen3.5 dense decode monokernel layers.

With ``--decode-monokernel``, the model builds its decoder layers from the
monokernel classes (``Qwen3_5ForCausalLM.decoder_layer_cls``): subclasses of
the regular layers with :class:`DeltaMonokernelLayer` or
:class:`AttentionMonokernelLayer`. Such a layer runs a decode step of up to
``MAX_ROWS`` requests (no speculation) as the launches of
``tokenspeed_kernel.ops.model.qwen3_5.monokernel``, and every other forward
with its regular code. After loading, :func:`enable_decode_monokernels` packs
every layer and gives all of them one :class:`Qwen3_5MonokernelState`.

The launch boundary is the regular layer's: the layer input and residual
(None before the first layer), and the layer output and new residual.
"""

from __future__ import annotations

import logging

import torch
from tokenspeed_kernel.ops.model.qwen3_5.monokernel import (
    FusedDecodeLayer,
    prepare_qwen3_5_attention_layer,
    prepare_qwen3_5_delta_layer,
    qwen3_5_attention_layer_decode,
    qwen3_5_delta_layer_decode,
)

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.dense.mxfp4 import Mxfp4LinearMethod
from tokenspeed.runtime.models.monokernel import (
    MonokernelLayer,
    MonokernelState,
    NoMonokernel,
    unserved_error,
)
from tokenspeed.runtime.utils.env import global_server_args_dict

logger = logging.getLogger(__name__)

# Decode steps of up to this many token rows (requests) take the
# monokernels; larger steps keep the regular path.
MAX_ROWS = 2

# Why a layer has no monokernel. The startup error groups layers by these.
NOT_MXFP4 = "a projection is not MXFP4 in checkpoint order"
NOT_DENSE = "not a dense MLP"
ATTENTION_TP = "attention tensor parallelism"
NOT_SPLIT_IN_PROJ = "split in_proj_qkvz / in_proj_ba"
NOT_ROTARY = "a rotary cache that is not FP32 with 64 dims"
NOT_BF16_KV = "a KV cache that is not BF16"
NOT_SERVED = "no monokernel for this platform and these projection shapes"


class Qwen3_5MonokernelState(MonokernelState):
    """:class:`MonokernelState` with the workspace that every launch shares.

    Args:
        device: The device of the scratch and the workspace.
        scratch_pairs: Mailbox pairs of the scratch, the most a layer needs.
        workspace_bytes: Bytes of the zeroed workspace the launches share.
    """

    def __init__(
        self, device: torch.device, scratch_pairs: int, workspace_bytes: int
    ) -> None:
        super().__init__(torch.zeros(scratch_pairs, dtype=torch.int64, device=device))
        self.workspace = torch.zeros(workspace_bytes, dtype=torch.uint8, device=device)


def kv_reasons() -> list[str]:
    """Why the attention monokernel cannot read the server's KV cache: it
    reads BF16 keys and values ("auto" keeps the model's BF16)."""
    if global_server_args_dict["kv_cache_dtype"] in ("auto", "bfloat16", "bf16"):
        return []
    return [NOT_BF16_KV]


def _mxfp4(proj: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(weight, scale)`` of an MXFP4 projection in checkpoint order, else
    None."""
    if not isinstance(proj.quant_method, Mxfp4LinearMethod):
        return None
    prepared = proj.mxfp4_linear_weight
    if prepared is None or prepared.layout != "linear":
        return None
    return prepared.weight, prepared.weight_scale


def _mlp_tensors(layer: torch.nn.Module, reasons: list[str]) -> dict:
    """The tensors that both layer kinds share: the norms and the MLP."""
    if layer.is_moe:
        reasons.append(NOT_DENSE)
        return {}
    if layer.mapping.attn.tp_size != 1:
        reasons.append(ATTENTION_TP)
    return {
        "input_norm": layer.input_layernorm.weight.data,
        "post_attention_norm": layer.post_attention_layernorm.weight.data,
        "gate_up_proj": _mxfp4(layer.mlp.gate_up_proj),
        "down_proj": _mxfp4(layer.mlp.down_proj),
    }


def _pack(tensors: dict, reasons: list[str], prepare) -> FusedDecodeLayer:
    if any(v is None for v in tensors.values()):
        reasons.append(NOT_MXFP4)
    if reasons:
        raise NoMonokernel(*reasons)
    fused = prepare(max_rows=MAX_ROWS, tensors=tensors)
    if fused is None:
        raise NoMonokernel(NOT_SERVED)
    return fused


def forward_chain(rows: int, ctx: ForwardContext) -> int | None:
    """1 for a decode step of at most ``MAX_ROWS`` requests, one token each
    without speculation, else None (the regular path; fixed per graph)."""
    if (
        ctx.forward_mode.is_decode()
        and 1 <= rows <= MAX_ROWS
        and ctx.bs == rows
        and ctx.draft_narrowing is None
        and ctx.attn_backend.full_attn_backend.spec_num_tokens == 1
    ):
        return 1
    return None


class _Qwen3_5MonokernelLayer(MonokernelLayer):
    """A Qwen3.5 decoder layer whose one-row decode steps
    (:func:`forward_chain`) run as its monokernel's launches."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Set after loading by enable_decode_monokernels: the packed layer,
        # and the next layer's first weights for the launch to warm.
        self.fused: FusedDecodeLayer | None = None
        self.warm: torch.Tensor | None = None

    def prepare_monokernel(self) -> None:
        """Pack the layer into ``fused``.

        Raises:
            NoMonokernel: The layer cannot be packed.
        """
        raise NotImplementedError

    def launch_chain(self, rows: int, ctx: ForwardContext) -> int | None:
        return forward_chain(rows, ctx)

    def _boundary(self, hidden_states, residual):
        out = torch.empty_like(hidden_states)
        return hidden_states.contiguous(), residual, out, torch.empty_like(out)

    def _common(self) -> dict:
        state = self.monokernel_state
        return {
            "scratch": state.scratch,
            "step": state.step,
            "layer_index": self.layer_id,
            "workspace": state.workspace,
            "warm": self.warm,
            "eps": self.config.rms_norm_eps,
        }


class DeltaMonokernelLayer(_Qwen3_5MonokernelLayer):
    """A Gated DeltaNet decoder layer with a monokernel."""

    def prepare_monokernel(self) -> None:
        attn = self.linear_attn
        reasons = []
        tensors = _mlp_tensors(self, reasons)
        if attn._split_in_proj:
            reasons.append(NOT_SPLIT_IN_PROJ)
            raise NoMonokernel(*reasons)
        tensors.update(
            in_proj_qkvzba=_mxfp4(attn.in_proj_qkvzba),
            out_proj=_mxfp4(attn.out_proj),
            conv_w=attn.conv_weights,
            a_log=attn.A_log.data,
            dt_bias=attn.dt_bias.data,
            norm_w=attn.norm.weight.data,
        )
        self.fused = _pack(tensors, reasons, prepare_qwen3_5_delta_layer)

    def _decode(
        self, chain: int, *, hidden_states, residual, ctx: ForwardContext, **kwargs
    ):
        del chain, kwargs
        x, residual, out, residual_out = self._boundary(hidden_states, residual)
        gdn = ctx.attn_backend.linear_attn_backend
        state_in, state_out, conv_state, ssm_state = gdn.layer_state(self.layer_id)
        qwen3_5_delta_layer_decode(
            self.fused,
            x,
            residual,
            out,
            residual_out,
            conv_state=conv_state,
            ssm_state=ssm_state,
            state_in=state_in,
            state_out=state_out,
            **self._common(),
        )
        return out, residual_out


class AttentionMonokernelLayer(_Qwen3_5MonokernelLayer):
    """A full-attention decoder layer with a monokernel."""

    def prepare_monokernel(self) -> None:
        reasons = []
        tensors = _mlp_tensors(self, reasons)
        cos_sin = self.rotary_emb.cos_sin_cache
        if cos_sin.dtype != torch.float32 or cos_sin.shape[1] != 64:
            reasons.append(NOT_ROTARY)
        reasons.extend(kv_reasons())
        tensors.update(
            qkv_proj=_mxfp4(self.qkv_proj),
            o_proj=_mxfp4(self.o_proj),
            q_norm=self.q_norm.weight.data,
            k_norm=self.k_norm.weight.data,
            cos_sin=cos_sin.contiguous(),
        )
        self.fused = _pack(tensors, reasons, prepare_qwen3_5_attention_layer)

    def _decode(
        self,
        chain: int,
        *,
        positions: torch.Tensor,
        hidden_states,
        residual,
        ctx: ForwardContext,
        **kwargs,
    ):
        del chain, kwargs
        x, residual, out, residual_out = self._boundary(hidden_states, residual)
        view = self.attn.decode_kv_view(ctx)
        # Startup checked the cache dtype (kv_reasons); a last guard.
        if view is None or view.k_cache.dtype != torch.bfloat16:
            raise RuntimeError(
                f"layer {self.layer_id}: the decode monokernel reads a BF16 "
                "paged cache through the backend's decode_kv_view"
            )
        # Interleaved mRoPE rows agree for decode tokens: the first serves.
        qwen3_5_attention_layer_decode(
            self.fused,
            x,
            residual,
            out,
            residual_out,
            positions=positions[0] if positions.dim() == 2 else positions,
            k_cache=view.k_cache,
            v_cache=view.v_cache,
            page_table=view.page_table,
            seq_lens=view.seq_lens,
            cache_loc=ctx.attn_backend.padded_write_locations(
                self.attn, ctx.forward_mode, x.shape[0]
            ),
            **self._common(),
        )
        return out, residual_out


def enable_decode_monokernels(model: torch.nn.Module) -> None:
    """Pack the monokernel layers of ``model`` after loading, and give them
    and ``model.monokernel_state`` one :class:`Qwen3_5MonokernelState`.
    Without monokernel layers this does nothing.

    Args:
        model: The decoder backbone (``Qwen3_5ForCausalLM``) after its weights
            load and the quantization post-processing gives their final
            layout. Its ``layers`` are all monokernel layers or none is.

    Raises:
        ValueError: A layer cannot be packed. The error names every such
            layer with its reasons.
    """
    layers = model.layers
    if not any(isinstance(layer, MonokernelLayer) for layer in layers):
        return
    unserved: dict[int, list[str]] = {}
    for index, layer in enumerate(layers):
        try:
            layer.prepare_monokernel()
        except NoMonokernel as error:
            unserved[index] = error.reasons
    if unserved:
        raise ValueError(unserved_error(type(model).__name__, unserved))
    fused = [layer.fused for layer in layers]
    state = Qwen3_5MonokernelState(
        next(model.parameters()).device,
        max(f.scratch_pairs for f in fused),
        max(f.workspace_bytes for f in fused),
    )
    for index, layer in enumerate(layers):
        # The last layer warms the next step's first layer.
        layer.warm = fused[(index + 1) % len(layers)].first_weights
        layer.monokernel_state = state
    model.monokernel_state = state
    logger.info(f"Decode monokernel: all {len(layers)} {type(model).__name__} layers")


__all__ = [
    "MAX_ROWS",
    "AttentionMonokernelLayer",
    "DeltaMonokernelLayer",
    "Qwen3_5MonokernelState",
    "enable_decode_monokernels",
    "kv_reasons",
]
