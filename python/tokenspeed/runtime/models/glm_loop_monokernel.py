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

"""Run the GLM Loop attention front and MoE FFN on the target's small decode steps."""

from __future__ import annotations

import logging
from importlib.util import find_spec

import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.models.glm5 import GlmDsaIndexerOutput
from tokenspeed.runtime.models.glm_loop import GlmLoopAttention, GlmLoopDecoderLayer
from tokenspeed.runtime.models.monokernel import NO_KERNEL, NoMonokernel, unserved_error
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)
_MAX_ROWS = 16
# Below this the library's value product rounds in another order than the repeat visit's launch.
_REPEAT_ATTN_MIN_ROWS = 3

# The standalone launches have no registry ops. Keep vendor imports
# off other platforms during model discovery.
if current_platform().is_cdna4 and find_spec("tokenspeed_kernel_amd") is not None:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
        attn_layer,
        moe_ffn,
        repeat_attn,
    )
else:
    attn_layer = moe_ffn = repeat_attn = None


def _weights(layer: GlmLoopDecoderLayer) -> dict[str, torch.Tensor]:
    mlp = layer.mlp
    cfg = mlp.topk.topk_config
    bank = mlp.experts
    shared = mlp.shared_experts
    routes = bank.plan.get("block_scaled_routes")
    reasons = []
    if moe_ffn is None or current_platform().sm_count * 2 < 512:
        reasons.append(NO_KERNEL)
    if (
        layer.mapping.attn.tp_size,
        layer.mapping.dense.tp_size,
        bank.tp_size,
        bank.ep_size,
    ) != (8, 8, 8, 1):
        reasons.append("requires TP8 and EP1")
    if not mlp.gate.float32_logits:
        reasons.append("requires FP32 router logits")
    if mlp.router_topk_fused:
        reasons.append("requires router_topk_fused=False")
    if not cfg.uses_sigmoid_bias_topk or cfg.top_k != 8:
        reasons.append("requires sigmoid-bias top-8")
    if cfg.renormalize is not True:
        reasons.append("requires renormalize=True")
    if cfg.routed_scaling_factor != 2.5:
        reasons.append("requires routed_scaling_factor=2.5")
    if routes is None or routes.kernel.name != "gluon_block_scaled_moe_routes_gfx950":
        reasons.append("requires gluon_block_scaled_moe_routes_gfx950")
    elif not routes.w13_tiled:
        reasons.append("requires tiled gate/up weights")
    if shared is None:
        reasons.append("requires a separate shared expert")
    if reasons:
        raise NoMonokernel(*reasons)

    weights = {}
    device = mlp.gate.weight.device

    def check(name, tensor, shape, dtype):
        if (
            tensor is None
            or tensor.shape != shape
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            reasons.append(f"requires contiguous {name} {shape} {dtype} on {device}")
        weights[name] = tensor

    check("router_weight", mlp.gate.weight, (256, 6144), torch.bfloat16)
    check("router_bias", cfg.correction_bias, (256,), torch.float32)
    for name, owner, prefix, shape in (
        ("w13", bank, "w13_", (256, 512, 6144)),
        ("w2", bank, "w2_", (256, 6144, 256)),
        ("shared_w13", shared.gate_up_proj, "", (512, 6144)),
        ("shared_w2", shared.down_proj, "", (6144, 256)),
    ):
        params = dict(owner.named_parameters(recurse=False))
        check(name, params.get(f"{prefix}weight"), shape, torch.float8_e4m3fn)
        check(
            f"{name}_scale",
            params.get(f"{prefix}weight_scale_inv"),
            (*shape[:-1], shape[-1] // 32),
            torch.uint8,
        )
    if reasons:
        raise NoMonokernel(*reasons)
    return weights


def _front_weights(
    layer: GlmLoopDecoderLayer, device: torch.device
) -> dict[str, torch.Tensor]:
    attn = layer.self_attn
    mapping = layer.mapping.attn
    reasons = []
    if attn_layer is None or current_platform().sm_count * 2 < 512:
        reasons.append(NO_KERNEL)
    if (
        mapping.tp_size != 8
        or mapping.has_head_tp
        or mapping.has_kvp
        or mapping.has_qcp
        or layer.comm_manager.needs_pre_attn_all_gather()
    ):
        reasons.append("requires TP8 with replicated rows and KV")
    if global_server_args_dict["kv_cache_dtype"] not in ("auto", "bfloat16"):
        reasons.append("requires a BF16 MLA cache")
    if (
        attn.q_a_layernorm.variance_epsilon != 1e-5
        or attn.kv_a_layernorm.variance_epsilon != 1e-5
    ):
        reasons.append("requires Q and KV RMSNorm epsilon 1e-5")

    weights = {}

    def check(name, tensor, shape, dtype):
        if (
            tensor is None
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != device
            or (name != "w_kc" and not tensor.is_contiguous())
        ):
            reasons.append(f"invalid {name}, expected {shape} {dtype} on {device}")
        weights[name] = tensor

    def projection(name, proj, n, k):
        params = dict(proj.named_parameters(recurse=False))
        check(f"{name}_weight", params.get("weight"), (n, k), torch.float8_e4m3fn)
        check(
            f"{name}_scale", params.get("weight_scale_inv"), (n, k // 32), torch.uint8
        )

    def rotary(prefix, emb):
        table = emb.rope.cos_sin_cache
        if (
            emb.rope.is_neox_style
            or table is None
            or table.ndim != 2
            or table.dtype not in (torch.bfloat16, torch.float32)
        ):
            reasons.append(
                f"requires interleaved RoPE with a BF16 or FP32 {prefix}cos_sin_cache"
            )
        else:
            check(f"{prefix}cos_sin_cache", table, (table.size(0), 64), table.dtype)
        check(f"{prefix}rope_axes", emb._axis_rows, (64,), torch.int64)

    projection("qkv_a", attn.fused_qkv_a_proj_with_mqa, 2624, 6144)
    projection("q_b", attn.q_b_proj, 2048, 2048)
    check("q_norm_weight", attn.q_a_layernorm.weight, (2048,), torch.bfloat16)
    check("kv_norm_weight", attn.kv_a_layernorm.weight, (512,), torch.bfloat16)
    check("w_kc", attn.w_kc, (8, 192, 512), torch.bfloat16)
    if attn.loop_attn:
        w_vc = attn.w_vc
        if (
            w_vc is None
            or w_vc.shape != (8, 512, 256)
            or w_vc.dtype != torch.bfloat16
            or not w_vc.transpose(1, 2).is_contiguous()
        ):
            reasons.append("requires a K-major BF16 w_vc (8, 512, 256)")
    rotary("", attn.attn_mqa.rotary_emb)
    idx = attn.indexer
    if not attn.skip_indexer_topk and (idx is None or not idx._wk_weights_proj_loaded):
        reasons.append("requires the loaded merged WK and head weights")
    if idx is not None:
        if global_server_args_dict["dsa_index_k_format"] not in (None, "fp8_scaled"):
            reasons.append("requires an fp8_scaled index cache")
        if (
            idx.index_n_heads != 32
            or idx.index_head_dim != 128
            or idx.k_norm.variance_epsilon != 1e-6
        ):
            reasons.append(
                "requires 32 index heads of width 128 and LayerNorm epsilon 1e-6"
            )
        projection("index_q", idx.wq_b, 4096, 2048)
        check("index_wk", idx.wk_weights_proj.weight, (160, 6144), torch.bfloat16)
        check("index_norm_weight", idx.k_norm.weight, (128,), torch.float32)
        check("index_norm_bias", idx.k_norm.bias, (128,), torch.float32)
        rotary("index_", idx.rotary_emb)
    if reasons:
        raise NoMonokernel(*reasons)
    return weights


class GlmLoopMonokernelAttention(GlmLoopAttention):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.front_weights: dict[str, torch.Tensor] = {}
        self.front_plans: dict[int, tuple] = {}
        self.repeat_plans: dict[int, tuple] = {}

    def repeat_query(
        self, positions, hidden_states, ctx, comm_manager, layer, slots
    ) -> torch.Tensor:
        """A repeat visit projects with the first visit's weights and has no
        index of its own, so the front without an index serves it."""
        rows = hidden_states.shape[0]
        if not (ctx.forward_mode.is_decode() and 1 <= rows <= _MAX_ROWS):
            return super().repeat_query(
                positions, hidden_states, ctx, comm_manager, layer, slots
            )
        plan, buffers = self.repeat_plans[rows]
        cache = ctx.token_to_kv_pool.get_key_buffer(layer.layer_id)
        inputs = dict(
            self.front_weights,
            hidden=hidden_states,
            positions=positions,
            write_slots=slots,
            kv_cache=cache.view(-1, 64, 576),
        )
        return attn_layer.launch_gluon_glm_loop_attn_front_gfx950(
            plan,
            buffers,
            {name: inputs[name] for name in attn_layer.INPUT_KEYS["S"]},
            ticks=None,
            stuck=None,
        )["query"]

    def forward_repeat(
        self,
        positions,
        hidden_states,
        ctx,
        comm_manager,
        repeat,
        prefill,
        decode,
        window,
    ) -> torch.Tensor:
        """Attend the history and the loop window in one launch. A second one
        merges them and writes the output projection's quantized rows."""
        rows = hidden_states.shape[0]
        if not (
            ctx.forward_mode.is_decode() and _REPEAT_ATTN_MIN_ROWS <= rows <= _MAX_ROWS
        ):
            return super().forward_repeat(
                positions,
                hidden_states,
                ctx,
                comm_manager,
                repeat,
                prefill,
                decode,
                window,
            )
        layer = self.loop_attn[repeat]
        query = self.repeat_query(
            positions,
            hidden_states,
            ctx,
            comm_manager,
            layer,
            ctx.attn_backend.write_locations(layer, ForwardMode.DECODE),
        )
        pool = ctx.token_to_kv_pool
        _, codes, scales = repeat_attn.launch_gluon_glm_loop_repeat_attn_gfx950(
            query,
            (
                pool.get_key_buffer(self.attn_mqa.layer_id).view(-1, 576),
                *self._slice_decode_topk(decode, 0, rows),
            ),
            (pool.get_key_buffer(layer.layer_id).view(-1, 576), *window),
            self.w_vc.transpose(1, 2),
            softmax_scale=layer.scaling,
        )
        return self.o_proj(codes, scales)[0]

    def forward(
        self,
        positions,
        hidden_states,
        ctx,
        comm_manager,
        block_scale=None,
        hidden_fp8=None,
    ):
        rows = hidden_states.shape[0]
        if not (ctx.forward_mode.is_decode() and 1 <= rows <= _MAX_ROWS):
            return super().forward(
                positions, hidden_states, ctx, comm_manager, block_scale, hidden_fp8
            )

        if block_scale is not None or hidden_fp8 is not None:
            raise ValueError("The GLM Loop attention front requires BF16 input rows")

        backend = ctx.attn_backend
        pool = ctx.token_to_kv_pool
        layer = self.attn_mqa
        slots = backend.write_locations(layer, ctx.forward_mode)
        inputs = dict(
            self.front_weights,
            hidden=hidden_states,
            positions=positions,
            write_slots=slots,
            kv_cache=pool.get_key_buffer(layer.layer_id).view(-1, 64, 576),
        )
        if not self.skip_indexer_topk:
            if pool.index_k_page_size != 64:
                raise ValueError(
                    "The GLM Loop attention front requires 64-row index pages"
                )
            inputs.update(
                index_write_slots=slots,
                index_cache=pool.get_index_k_buffer(layer.layer_id).view(-1, 64 * 132),
            )
        plan, buffers = self.front_plans[rows]
        outputs = attn_layer.launch_gluon_glm_loop_attn_front_gfx950(
            plan, buffers, inputs, ticks=None, stuck=None
        )

        shared = backend.sparse_topk
        if not self.skip_indexer_topk:
            # The launch already wrote both cache planes at the backend's slots.
            index = GlmDsaIndexerOutput(
                query=outputs["index_query"],
                key=None,
                weights=outputs["index_head_weights"],
            )
            shared.decode = self._compute_decode_topk_indices(index, ctx)
        if shared.decode is None:
            raise RuntimeError("GLM DSA sparse decode requires computed top-k indices.")
        indices, lens = self._slice_decode_topk(shared.decode, 0, rows)
        output = hidden_states.new_empty((rows, self.num_local_heads * self.v_head_dim))
        self.forward_absorb_attn_v_proj(
            outputs["query"], ctx, output, topk_indices=indices, topk_lens=lens
        )
        return self.o_proj(output)[0]


class GlmLoopMonokernelDecoderLayer(GlmLoopDecoderLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ffn_weights: dict[str, torch.Tensor] = {}
        self.ffn_plans: dict[int, tuple] = {}

    @property
    def attention_cls(self):
        return GlmLoopMonokernelAttention

    def forward_mlp(
        self, hidden_states, residual, ctx, num_global_tokens, max_num_tokens_per_gpu
    ):
        rows = hidden_states.shape[0]
        if not (
            self.is_moe_layer
            and ctx.forward_mode.is_decode()
            and 1 <= rows <= _MAX_ROWS
        ):
            return super().forward_mlp(
                hidden_states, residual, ctx, num_global_tokens, max_num_tokens_per_gpu
            )

        comm = self.comm_manager
        hidden_states = comm.pre_mlp_comm(hidden_states, ctx)
        plan, buffers = self.ffn_plans[rows]
        outputs = moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
            plan,
            buffers,
            {"hidden": hidden_states, **self.ffn_weights},
            routed_scaling_factor=2.5,
            renormalize=True,
            ticks=None,
            stuck=None,
        )
        hidden_states, _ = comm.post_mlp_fused(outputs["partial"], residual, ctx)
        return hidden_states


def pack_monokernels(layers: torch.nn.ModuleList) -> None:
    """Check every target shard before installing the shared plans."""
    packed = []
    fronts = []
    unserved = {}
    front_errors = {}
    device = layers[0].input_layernorm.weight.device
    for layer in layers:
        try:
            weights = _front_weights(layer, device)
            kind = "S" if layer.self_attn.skip_indexer_topk else "Ib"
            fronts.append((layer.self_attn, kind, weights))
        except NoMonokernel as exc:
            front_errors[layer.layer_id] = exc.reasons
        if layer.is_moe_layer:
            try:
                packed.append((layer, _weights(layer)))
            except NoMonokernel as exc:
                unserved[layer.layer_id] = exc.reasons
    errors = []
    if front_errors:
        errors.append(unserved_error("GLM Loop attention", front_errors))
    if unserved:
        errors.append(unserved_error("GLM Loop MoE", unserved))
    if errors:
        raise ValueError("\n".join(errors))
    if not packed:
        raise ValueError("--decode-monokernel requires GLM Loop MoE layers")

    kinds = {kind for _, kind, _ in fronts}
    if any(attn.loop_attn for attn, _, _ in fronts):
        kinds.add("S")
    plans, front_plans = _allocate_plans(device, kinds)
    for attn, kind, weights in fronts:
        attn.front_weights = weights
        attn.front_plans = front_plans[kind]
        if attn.loop_attn:
            attn.repeat_plans = front_plans["S"]
    for layer, weights in packed:
        layer.ffn_weights = weights
        layer.ffn_plans = plans
    shared = sum(kind == "S" for _, kind, _ in fronts)
    logger.info(
        f"GLM Loop decode monokernel: packed attention fronts for {shared} S and {len(fronts) - shared} Ib layers"
    )
    logger.info(
        f"GLM Loop decode monokernel: packed the MoE FFN launch for {len(packed)} layers"
    )


def _allocate_plans(device: torch.device, kinds: set[str]):
    saver = TorchMemorySaverAdapter.create(
        enable=global_server_args_dict["enable_memory_saver"], device=device.type
    )
    plans = {}
    fronts = {kind: {} for kind in sorted(kinds)}
    with saver.named_region("workspace"):
        for rows in range(1, _MAX_ROWS + 1):
            plan = moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=None)
            plans[rows] = plan, moe_ffn.MoeFfnBuffers.allocate(plan, device)
            for kind, buffers in fronts.items():
                plan = attn_layer.attn_front_plan(kind, rows, poll_timeout_shift=None)
                buffers[rows] = plan, attn_layer.AttnFrontBuffers.allocate(plan, device)
    return plans, fronts
