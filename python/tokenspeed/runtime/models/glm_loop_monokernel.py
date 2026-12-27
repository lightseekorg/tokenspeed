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

import torch
from tokenspeed_kernel.ops.model.glm_loop.monokernel import (
    GlmLoopLaunch,
    compile_glm_loop_attn_front,
    compile_glm_loop_draft_moe,
    glm_loop_attn_front_decode,
    glm_loop_draft_moe_decode,
    glm_loop_moe_ffn_decode,
    glm_loop_monokernel_served,
    glm_loop_repeat_attn_decode,
    prepare_glm_loop_attn_front,
    prepare_glm_loop_draft_moe,
    prepare_glm_loop_moe_ffn,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution.breakable_cuda_graph import break_point
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
from tokenspeed.runtime.models.glm5 import GlmDsaIndexerOutput
from tokenspeed.runtime.models.glm_loop import GlmLoopAttention, GlmLoopDecoderLayer
from tokenspeed.runtime.models.monokernel import NO_KERNEL, NoMonokernel, unserved_error
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)
_MAX_ROWS = 16
# Below this the library's value product rounds in another order than the repeat visit's launch.
_REPEAT_ATTN_MIN_ROWS = 3


def _served() -> bool:
    # The launches fill 512 programs, two on a compute unit.
    return (
        glm_loop_monokernel_served(_MAX_ROWS) and current_platform().sm_count * 2 >= 512
    )


def _weights(layer: GlmLoopDecoderLayer) -> dict[str, torch.Tensor]:
    mlp = layer.mlp
    cfg = mlp.topk.topk_config
    bank = mlp.experts
    shared = mlp.shared_experts
    routes = bank.plan.get("block_scaled_routes")
    reasons = []
    if not _served():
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
    if mlp.topk.simulate_routing:
        reasons.append("does not simulate MoE routing")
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
    if not _served():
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
    selects = attn.is_nextn or not attn.skip_indexer_topk
    if selects and (idx is None or not idx._wk_weights_proj_loaded):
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
        # The launch of each kind and row count.
        self.front_launches: dict[str, dict[int, GlmLoopLaunch]] = {}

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
        cache = ctx.token_to_kv_pool.get_key_buffer(layer.layer_id)
        inputs = dict(
            self._weights_of("S"),
            hidden=hidden_states,
            positions=positions,
            write_slots=slots,
            kv_cache=cache.view(-1, 64, 576),
        )
        return glm_loop_attn_front_decode(self.front_launches["S"][rows], inputs)[
            "query"
        ]

    def _weights_of(self, kind: str) -> dict[str, torch.Tensor]:
        """The weights a front of ``kind`` reads. Kind S has no index."""
        if kind != "S":
            return self.front_weights
        return {
            name: weight
            for name, weight in self.front_weights.items()
            if not name.startswith("index_")
        }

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
        _, codes, scales = glm_loop_repeat_attn_decode(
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
        if not self.front_serves(hidden_states.shape[0], ctx):
            return super().forward(
                positions, hidden_states, ctx, comm_manager, block_scale, hidden_fp8
            )

        if block_scale is not None or hidden_fp8 is not None:
            raise ValueError("The GLM Loop attention front requires BF16 input rows")

        output = self.attend_decode(positions, hidden_states, ctx)
        if ctx.draft_narrowing is not None:
            output = output.index_select(0, ctx.gather_ids)
        return self.o_proj(output)[0]

    def front_serves(self, rows: int, ctx) -> bool:
        return (
            ctx.forward_mode.is_decode()
            and rows
            in self.front_launches[self.front_kind(ctx.attn_backend.sparse_topk)]
        )

    def layer_positions(self, positions, ctx):
        # A front rotates by the T/H/W positions; it reads no gathered table.
        # One answer holds for every visit: both kinds of target front and the
        # repeat visits serve the same row counts, and the draft has one layer.
        if self.front_serves(positions.shape[-1], ctx):
            return positions
        return super().layer_positions(positions, ctx)

    def front_kind(self, shared: SparseTopKShare) -> str:
        """The front launch of a decode step.

        S reuses a selected top-k and computes no index. I and Ib compute the
        index for a new top-k: Ib in the target layers, I in a draft step,
        where the index GEMVs sum in the library's order.
        """
        if not self.skip_indexer_topk:
            return "Ib"
        if self.is_nextn and shared.decode is None:
            return "I"
        return "S"

    @break_point
    def attend_decode(self, positions, hidden_states, ctx) -> torch.Tensor:
        """Run the front, the top-k and the sparse core. The draft's captured
        steps rebind the shared top-k and the write slots on each replay, so
        this is an eager break of a breakable graph."""
        rows = hidden_states.shape[0]
        backend = ctx.attn_backend
        kind = self.front_kind(backend.sparse_topk)
        pool = ctx.token_to_kv_pool
        layer = self.attn_mqa
        slots = backend.write_locations(layer, ctx.forward_mode)
        inputs = dict(
            self._weights_of(kind),
            hidden=hidden_states,
            positions=positions,
            write_slots=slots,
            kv_cache=pool.get_key_buffer(layer.layer_id).view(-1, 64, 576),
        )
        if kind != "S":
            if pool.index_k_page_size != 64:
                raise ValueError(
                    "The GLM Loop attention front requires 64-row index pages"
                )
            inputs.update(
                index_write_slots=slots,
                index_cache=pool.get_index_k_buffer(layer.layer_id).view(-1, 64 * 132),
            )
        if kind == "I":
            inputs["index_head_weights"] = self.indexer.head_weights(hidden_states)
        outputs = glm_loop_attn_front_decode(self.front_launches[kind][rows], inputs)

        shared = backend.sparse_topk
        if kind != "S":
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
        return output


class GlmLoopMonokernelDecoderLayer(GlmLoopDecoderLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ffn_weights: dict[str, torch.Tensor] = {}
        self.ffn_launches: dict[int, GlmLoopLaunch] = {}

    @property
    def attention_cls(self):
        return GlmLoopMonokernelAttention

    def ffn_serves(self, rows: int, ctx) -> bool:
        return (
            self.is_moe_layer
            and ctx.forward_mode.is_decode()
            and 1 <= rows <= _MAX_ROWS
        )

    def mlp_takes_group32_fp8_rows(self, rows: int, ctx) -> bool:
        # The launch quantizes its BF16 rows itself.
        return not self.ffn_serves(rows, ctx) and super().mlp_takes_group32_fp8_rows(
            rows, ctx
        )

    def forward_mlp(
        self,
        hidden_states,
        residual,
        ctx,
        num_global_tokens,
        max_num_tokens_per_gpu,
        input_fp8=None,
    ):
        if not self.ffn_serves(hidden_states.shape[0], ctx):
            return super().forward_mlp(
                hidden_states,
                residual,
                ctx,
                num_global_tokens,
                max_num_tokens_per_gpu,
                input_fp8,
            )

        comm = self.comm_manager
        hidden_states = comm.pre_mlp_comm(hidden_states, ctx)
        partial = self.launch_ffn(hidden_states)
        hidden_states, _ = comm.post_mlp_fused(partial, residual, ctx)
        return hidden_states

    def launch_ffn(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's partial MoE output for 1 to 16 rows."""
        outputs = glm_loop_moe_ffn_decode(
            self.ffn_launches[hidden_states.shape[0]],
            {"hidden": hidden_states, **self.ffn_weights},
        )
        return outputs["partial"]


class GlmLoopMonokernelDraftDecoderLayer(GlmLoopMonokernelDecoderLayer):
    """The MTP draft's layer. Its launch takes the regular router's experts:
    the router inside the target's launch sums in another order."""

    def launch_ffn(self, hidden_states):
        topk, _ = self.mlp.route(hidden_states)
        return glm_loop_draft_moe_decode(
            self.ffn_launches[hidden_states.shape[0]],
            dict(
                self.ffn_weights,
                hidden=hidden_states,
                ids=topk.topk_ids,
                gamma=topk.topk_weights,
            ),
        )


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
    ffns, front_launches = _prepare_launches(device, kinds)
    for attn, _, weights in fronts:
        attn.front_weights = weights
        attn.front_launches = front_launches
    for layer, weights in packed:
        layer.ffn_weights = weights
        layer.ffn_launches = ffns
    shared = sum(kind == "S" for _, kind, _ in fronts)
    logger.info(
        f"GLM Loop decode monokernel: packed attention fronts for {shared} S and {len(fronts) - shared} Ib layers"
    )
    logger.info(
        f"GLM Loop decode monokernel: packed the MoE FFN launch for {len(packed)} layers"
    )


def pack_draft_monokernels(layer: GlmLoopMonokernelDraftDecoderLayer) -> None:
    """Check the draft layer's shard and install its launches."""
    attn = layer.self_attn
    device = layer.input_layernorm.weight.device
    reasons = []
    try:
        attn.front_weights = _front_weights(layer, device)
    except NoMonokernel as exc:
        reasons.extend(exc.reasons)
    try:
        weights = _weights(layer)
    except NoMonokernel as exc:
        reasons.extend(exc.reasons)
    if reasons:
        raise ValueError(unserved_error("GLM Loop draft", {layer.layer_id: reasons}))
    layer.ffn_weights = {
        name: weight
        for name, weight in weights.items()
        if not name.startswith("router_")
    }
    layer.ffn_launches, attn.front_launches = _prepare_draft_launches(device)
    _compile_draft_launches(layer, device)
    logger.info("GLM Loop decode monokernel: packed the draft layer")


def _compile_draft_launches(
    layer: GlmLoopMonokernelDraftDecoderLayer, device: torch.device
) -> None:
    """Compile the draft's launch of every row count.

    The steps after a prefill run eagerly at the number of requests that start
    together, which startup does not otherwise reach.
    """
    hidden_size, experts_per_token, index_heads = 6144, 8, 32
    for rows, launch in layer.ffn_launches.items():
        inputs = dict(
            layer.ffn_weights,
            hidden=torch.zeros(rows, hidden_size, dtype=torch.bfloat16, device=device),
            ids=torch.zeros(rows, experts_per_token, dtype=torch.int32, device=device),
            gamma=torch.zeros(
                rows, experts_per_token, dtype=torch.float32, device=device
            ),
        )
        compile_glm_loop_draft_moe(launch, inputs)
    attn = layer.self_attn
    for kind, launches in attn.front_launches.items():
        for rows, launch in launches.items():
            slots = torch.zeros(rows, dtype=torch.int64, device=device)
            inputs = dict(
                attn._weights_of(kind),
                hidden=torch.zeros(
                    rows, hidden_size, dtype=torch.bfloat16, device=device
                ),
                positions=slots,
                write_slots=slots,
                kv_cache=torch.zeros(1, 64, 576, dtype=torch.bfloat16, device=device),
            )
            if kind == "I":
                inputs.update(
                    index_write_slots=slots,
                    index_cache=torch.zeros(
                        1, 64 * 132, dtype=torch.uint8, device=device
                    ),
                    index_head_weights=torch.zeros(
                        rows, index_heads, dtype=torch.float32, device=device
                    ),
                )
            compile_glm_loop_attn_front(launch, inputs)


def _workspace(device: torch.device):
    """The memory region of the launches' persistent buffers."""
    saver = TorchMemorySaverAdapter.create(
        enable=global_server_args_dict["enable_memory_saver"], device=device.type
    )
    return saver.named_region("workspace")


def _prepare_fronts(kind: str, min_rows: int, device: torch.device):
    return {
        rows: prepare_glm_loop_attn_front(kind, rows, device)
        for rows in range(min_rows, _MAX_ROWS + 1)
    }


def _prepare_draft_launches(device: torch.device):
    with _workspace(device):
        ffns = {
            rows: prepare_glm_loop_draft_moe(rows, device)
            for rows in range(1, _MAX_ROWS + 1)
        }
        # Kind I takes one row's WK projection from a launch of its own.
        fronts = {
            "I": _prepare_fronts("I", 2, device),
            "S": _prepare_fronts("S", 1, device),
        }
    return ffns, fronts


def _prepare_launches(device: torch.device, kinds: set[str]):
    with _workspace(device):
        ffns = {
            rows: prepare_glm_loop_moe_ffn(rows, device)
            for rows in range(1, _MAX_ROWS + 1)
        }
        fronts = {kind: _prepare_fronts(kind, 1, device) for kind in sorted(kinds)}
    return ffns, fronts
