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


"""MXFP4 expert-parallel MoE using the Ascend DeepGEMM ABI."""

from dataclasses import dataclass
from weakref import WeakValueDictionary

import deep_gemm
import torch
from tokenspeed_kernel_npu._triton import tl, triton

WeightPair = tuple[torch.Tensor, torch.Tensor]

# Low-latency metadata can describe 16 blocks of 256 source rows per expert.
_MAX_LOW_LATENCY_ROWS = 4096


@dataclass
class _Weights:
    gate_up: WeightPair
    down: WeightPair
    shared_gate_up: WeightPair | None = None
    shared_down: WeightPair | None = None
    buffer: deep_gemm.SymmBuffer | None = None


# Layers execute in order on the forward stream. Keep the HCOMM allocation
# alive through its users without keeping a model or process group alive.
_buffers = WeakValueDictionary()


def _pack(gate_up: WeightPair, down: WeightPair) -> tuple[WeightPair, WeightPair]:
    packed = deep_gemm.transform_weights_for_mega_moe(gate_up, down)

    def store(source: torch.Tensor, destination: torch.Tensor) -> torch.Tensor:
        # The checkpoint parameters already own storage in the weights region.
        view = destination.detach().view(source.dtype).view(source.shape)
        view.copy_(source)
        return view

    return (
        (store(packed[0][0], gate_up[0]), store(packed[0][1], gate_up[1])),
        (store(packed[1][0], down[0]), store(packed[1][1], down[1])),
    )


def process_weights(plan: dict, w: torch.nn.Module) -> _Weights:
    """Pack routed FP4 values and pairs of E8M0 scale bytes in their original storage."""
    group = plan["process_group"]
    if (
        w.tp_size != 1
        or group is None
        or group.size() * w.num_local_experts != w.num_experts
    ):
        raise ValueError(
            "Ascend MegaMoE requires unsharded experts on the EP process group"
        )
    gate_up, down = _pack(
        (w.w13_weight.view(torch.int8), w.w13_weight_scale.view(torch.int16)),
        (w.w2_weight.view(torch.int8), w.w2_weight_scale.view(torch.int16)),
    )
    state = _Weights(gate_up, down)
    w._moe_backend_state = state
    return state


def _fuse_shared(plan, w, gate_up_weight, gate_up_scale, down_weight, down_scale):
    state = w._moe_backend_state
    if state.buffer is not None or state.shared_gate_up is not None:
        raise RuntimeError(
            "Fuse shared weights once before reserving the communication buffer"
        )
    hidden, inter = w.hidden_size, w.intermediate_size
    for weight, scale, rows, cols in (
        (gate_up_weight, gate_up_scale, 2 * inter, hidden),
        (down_weight, down_scale, hidden, inter),
    ):
        if (
            weight.shape != (rows, cols)
            or weight.dtype != torch.float8_e4m3fn
            or scale.shape != (rows, cols // 32)
            or scale.dtype != torch.uint8
            or not weight.is_contiguous()
            or not scale.is_contiguous()
        ):
            return False
    state.shared_gate_up, state.shared_down = _pack(
        (gate_up_weight, gate_up_scale.view(torch.int16)),
        (down_weight, down_scale.view(torch.int16)),
    )
    return True


def _reserve_buffer(plan, w):
    state = w._moe_backend_state
    if state.buffer is None:
        key = (
            plan["process_group"],
            w.num_experts,
            plan["persistent_max_num_tokens_per_gpu"],
            w.top_k,
            w.hidden_size,
            w.intermediate_size,
            int(state.shared_gate_up is not None),
        )
        buffer = _buffers.get(key)
        if buffer is None:
            buffer = deep_gemm.SymmBuffer(*key)
            _buffers[key] = buffer
        state.buffer = buffer
    return state.buffer


def _prepare_input_buffers(plan, w):
    state = w._moe_backend_state

    def views(rows, max_rows):
        buffer = state.buffer
        if buffer is None:
            raise RuntimeError(
                "Warm up Ascend MegaMoE before requesting its input buffers"
            )
        if not 0 <= rows <= max_rows <= buffer.x.shape[0]:
            raise ValueError(
                "Requested rows exceed the Ascend MegaMoE communication buffer"
            )
        return (
            buffer.x[:rows],
            buffer.x_sf[:rows],
            buffer.topk_idx[:rows],
            buffer.topk_weights[:rows],
        )

    return views


def _same_view(source, target):
    return (
        source.device == target.device
        and source.dtype == target.dtype
        and source.shape == target.shape
        and source.stride() == target.stride()
        and source.data_ptr() == target.data_ptr()
    )


def _stage_activations(x, buffer):
    # Each group of 32 values shares the smallest power-of-two scale whose
    # E4M3 range covers the group. The communication ABI packs two scales per word.
    groups = x.float().unflatten(-1, (-1, 32))
    bits = (
        (groups.abs().amax(-1).clamp_min(1e-4) * (1.0 / 448.0))
        .contiguous()
        .view(torch.int32)
    )
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scales = (exponent << 23).view(torch.float32)
    codes = (
        (groups / scales.unsqueeze(-1))
        .flatten(-2)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    buffer.x[: x.size(0)].copy_(codes)
    buffer.x_sf[: x.size(0)].copy_(
        exponent.to(torch.uint8).contiguous().view(torch.int16)
    )


def ascend_deep_gemm_mxfp4_mega_moe_apply(
    plan,
    x,
    w,
    router_logits,
    topk_weights,
    topk_ids,
    num_tokens_global,
    max_num_tokens_per_gpu,
    do_finalize,
    enable_pdl,
    x_quantized=None,
    *,
    low_latency,
    routing_staged=False,
):
    """Combine the precomputed routes and optional shared expert into BF16 token rows."""
    if not do_finalize or enable_pdl:
        raise ValueError("Ascend MegaMoE requires finalized output and disabled PDL")
    # When the caller omits the batch maximum, the symmetric buffer capacity
    # gives every EP rank the same safe upper bound, including idle ranks.
    source_rows = (
        plan["persistent_max_num_tokens_per_gpu"]
        if max_num_tokens_per_gpu is None
        else max_num_tokens_per_gpu
    )
    if low_latency and source_rows > _MAX_LOW_LATENCY_ROWS:
        raise ValueError(
            f"Ascend low-latency MegaMoE supports at most {_MAX_LOW_LATENCY_ROWS} "
            f"source rows per rank, got {source_rows}"
        )
    n = x.size(0)
    if x.shape != (n, w.hidden_size) or x.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 token rows of the model hidden size")
    if topk_weights.shape != (n, w.top_k) or topk_ids.shape != (n, w.top_k):
        raise ValueError(
            "Expected one expert ID and routing weight per token and top-k slot"
        )
    if n > plan["persistent_max_num_tokens_per_gpu"]:
        raise ValueError("Batch exceeds Ascend MegaMoE communication buffer capacity")
    state = w._moe_backend_state
    buffer = _reserve_buffer(plan, w)
    if n:
        if x_quantized is None:
            _stage_activations(x, buffer)
        else:
            for produced, target in zip(
                x_quantized, (buffer.x[:n], buffer.x_sf[:n]), strict=True
            ):
                if not _same_view(produced, target):
                    raise ValueError(
                        "Ascend MegaMoE expects FP8 activations and scales in its own input buffers"
                    )
        for source, target in (
            (topk_ids, buffer.topk_idx[:n]),
            (topk_weights, buffer.topk_weights[:n]),
        ):
            if not _same_view(source, target):
                if routing_staged:
                    raise ValueError(
                        "Staged routing must use the MegaMoE routing buffers"
                    )
                target.copy_(source)
    y = torch.empty_like(x)
    deep_gemm.fp8_fp4_mega_moe(
        y,
        state.gate_up,
        state.down,
        buffer,
        shared_l1_weights=state.shared_gate_up,
        shared_l2_weights=state.shared_down,
        activation_clamp=None if w.swiglu_arg is None else w.swiglu_arg.limit,
        low_latency=low_latency if source_rows <= _MAX_LOW_LATENCY_ROWS else False,
        fast_math=plan["fast_math"],
    )
    return y


ascend_deep_gemm_mxfp4_mega_moe_apply._tokenspeed_decode_low_latency_rows = (
    _MAX_LOW_LATENCY_ROWS
)
ascend_deep_gemm_mxfp4_mega_moe_apply._tokenspeed_fuse_shared_expert = _fuse_shared
ascend_deep_gemm_mxfp4_mega_moe_apply._tokenspeed_warmup = _reserve_buffer
ascend_deep_gemm_mxfp4_mega_moe_apply._tokenspeed_prepare_input_buffers = (
    _prepare_input_buffers
)


@triton.jit(do_not_specialize=["num_routes", "ep_rank"])
def _map_random_gate_ids(
    ids,
    replicas,
    counts,
    num_routes,
    ep_rank,
    TOP_K: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(ids + offset, offset < num_routes, other=-1)
    live = logical >= 0
    if WIDTH == 1:
        address = logical
    else:
        count = tl.load(counts + logical, live, other=1)
        replica = (offset // TOP_K * 23333 + ep_rank) % count
        address = logical * WIDTH + replica
    physical = tl.load(replicas + address, live, other=-1)
    tl.store(ids + offset, physical, offset < num_routes)


def ascend_bf16_mega_gate(
    x,
    weight,
    top_k,
    renormalize,
    correction_bias,
    hash_indices_table,
    input_ids,
    scaling_factor,
    *,
    out=None,
    random_routing=None,
    prepared_routing=None,
):
    if not renormalize or hash_indices_table is not None or input_ids is not None:
        raise ValueError("MegaGate requires normalized score-based routing")
    # Philox keys each rank separately. The learned logical-ID path ignores ep_rank.
    valid_rows, ep_rank = (None, 0) if random_routing is None else random_routing
    force_random = valid_rows
    replica_map = replica_counts = None
    if prepared_routing is not None:
        valid_rows = prepared_routing.valid_rows
        rank = prepared_routing.random_rank
        ep_rank = 0 if rank is None else rank
        force_random = None if rank is None else valid_rows
        if prepared_routing.dispatch is not None:
            replica_map = prepared_routing.dispatch.replicas
            replica_counts = prepared_routing.dispatch.num_replicas
    ids, weights = deep_gemm.bf16_mega_gate(
        x.contiguous(),
        weight.contiguous(),
        num_topk=top_k,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=scaling_factor,
        ep_rank=ep_rank,
        mask=valid_rows,
        force_random=force_random,
        to_physical_map=replica_map if force_random is None else None,
        logical_count=replica_counts if force_random is None else None,
        out=(out[1], out[0]) if out is not None else None,
        scoring_func="sqrtsoftplus",
        bias=correction_bias.contiguous() if correction_bias is not None else None,
    )
    if force_random is not None and replica_map is not None and ids.numel():
        # The native random branch emits logical IDs even when a replica map
        # is supplied. Remap in the final ID buffer, preserving masked -1s.
        _map_random_gate_ids[(triton.cdiv(ids.numel(), 128),)](
            ids,
            replica_map,
            replica_counts,
            ids.numel(),
            ep_rank,
            top_k,
            replica_map.shape[1],
            128,
        )
    return weights, ids
