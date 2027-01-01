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

"""Shims that register the AMD Gluon GLM-5.3 decode monokernels."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# Only an absent AMD package skips the registration; an import error inside
# an installed one propagates.
if importlib.util.find_spec("tokenspeed_kernel_amd") is not None:
    # The package defines its dataclasses before it imports this module.
    from tokenspeed_kernel.ops.model.glm5.monokernel import (
        Glm5AttentionInputs,
        Glm5CoreInputs,
        Glm5IndexFrontInputs,
        Glm5IndexFrontOutputs,
        Glm5IndexSelectInputs,
        Glm5LaunchSizes,
        Glm5LaunchState,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (
        n16_mxfp4_shape,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import attn_core as _core
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import attn_layer as _attn
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
        attn_words as _attn_words,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims as _dims
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import ffn_layer as _ffn
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import head as _head
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import index_front as _front
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import index_proj as _index
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
        index_select as _index_select,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import index_topk as _topk
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import layer as _layer

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    _SIGNATURES = format_signatures("h", "dense", {torch.bfloat16})
    # The row counts that each part's launches serve, by the ranks of the TP
    # group: those that fit the kernel's LDS and at which a launch is
    # measured faster than the regular kernels. A part without an entry has no
    # launch on so many ranks.
    _ROWS = {
        "attention": {4: (4, 6, 8), 8: (1, 2, 4, 6, 8, 12)},
        "index_front": {4: (4, 6, 8), 8: (4, 6, 8, 12)},
        # Of these, the rows of the launches that also select, where the
        # selection serves the requests.
        "index_select": {4: (4, 6, 8), 8: (4, 6, 8, 12)},
        "ffn": {4: (4, 6, 8), 8: (1, 2, 4, 6, 8, 12)},
        # Of these, the rows of the launches that join two parts.
        "layer": {4: (4, 6, 8), 8: (4, 6, 8, 12)},
        "layer_back": {4: (4, 6, 8), 8: (4, 6, 8, 12)},
        "head": {8: (1, 2)},
    }
    # How the head launch cuts a shard: vocabulary rows and waves of a CTA, and
    # pairs of columns that a lane loads at once.
    _HEAD_CUT = (8, 4, 4)
    # The model constants that the FFN kernel bakes in.
    _FFN_CONSTANTS = {
        "norm_eps": _dims.RMS_EPS,
        "routed_scale": _dims.ROUTED_SCALE,
        "top_k": _dims.TOP_K,
        # One expert group: the plain top 8 of the biased sigmoid scores.
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "scoring_func": "sigmoid",
        "swiglu_limit": None,
    }

    def _require(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(f"GLM-5.3 monokernel: unsupported {what}")

    def _dims_of(part: str, world: int) -> Any:
        known = {d.world: d for d in (_dims.GLM53_TP4, _dims.GLM53_TP8)}
        _require(world in known, f"TP {world} of the {part} launch")
        return known[world]

    @register_kernel(
        "monokernel",
        "glm5_launch_rows",
        name="gluon_glm5_launch_rows_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_launch_rows_gfx950(
        part: str, world: int, tokens_per_request: int
    ) -> tuple[int, ...]:
        rows, chain = _ROWS[part].get(world, ()), tokens_per_request
        if part != "index_select":
            return rows
        # The selection's launch serves few requests, of a few rows each.
        return tuple(
            r
            for r in rows
            if r % chain == 0
            and r // chain <= _topk.MAX_REQS
            and chain <= _topk.MAX_CHAIN
        )

    # The rotary table's columns: 32 cosines, 32 sines.
    _ROTARY = 64
    _CACHE_DIM = int(_core.KV_DIM)
    _SELECTED = int(_core.TOPK)

    def _require_tensors(part: str, tensors: Any) -> None:
        """Each of ``(name, tensor, dtype, shape)`` is contiguous, of that
        dtype and shape."""
        for name, tensor, dtype, shape in tensors:
            _require(
                tensor.dtype == dtype
                and tuple(tensor.shape) == shape
                and tensor.is_contiguous(),
                f"{part} {name} ({tensor.dtype} {tuple(tensor.shape)}, needs "
                f"contiguous {dtype} {shape})",
            )

    def _state_operands(state: Glm5LaunchState) -> tuple[torch.Tensor, ...]:
        return state.local_words, state.heap_words, state.counts, state.bases

    def _projection_weights(dims: Any) -> dict[str, tuple[torch.dtype, tuple]]:
        """The weights up to the sparse core's query."""
        H, A = dims.hidden, dims.attn
        bf16, fp8, fp32 = torch.bfloat16, torch.float8_e4m3fn, torch.float32
        return {
            "input_norm": (bf16, (H,)),
            "qkv": (fp8, (2688, H)),
            "qkv_scales": (fp32, (21, H // 128)),
            "q_norm": (bf16, (2048,)),
            "kv_norm": (bf16, (512,)),
            "q_b": (fp8, (A, 2048)),
            "q_b_scales": (fp32, (A // 128, 16)),
            "absorb": (bf16, (A // 256, 512, 192)),
        }

    def _require_weights(
        part: str,
        weights: dict[str, torch.Tensor],
        expected: dict[str, tuple[torch.dtype, tuple]],
    ) -> None:
        _require(weights.keys() == expected.keys(), f"weights {sorted(weights)}")
        _require_tensors(
            f"{part} weight", ((n, weights[n], *expected[n]) for n in expected)
        )

    def _projection_operands(
        w: dict[str, torch.Tensor],
        inputs: Glm5AttentionInputs | Glm5IndexFrontInputs,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """The fields of the kernel's ProjOps, in order."""
        return (
            x, w["input_norm"], w["qkv"], w["qkv_scales"], w["q_norm"], w["kv_norm"],
            w["q_b"], w["q_b_scales"], w["absorb"], inputs.kv_cache,
            inputs.write_slots, inputs.positions, inputs.cos_sin,
        )  # fmt: skip

    def _core_operands(
        w: dict[str, torch.Tensor],
        inputs: Glm5AttentionInputs | Glm5CoreInputs,
        rows: int,
    ) -> tuple[torch.Tensor, ...]:
        """The fields of the kernel's CoreOps, in order."""
        kv, slots, counts = inputs.kv_cache, inputs.selected, inputs.selected_counts
        int32 = torch.int32
        _require_tensors(
            "attention",
            (
                ("cache", kv, torch.float8_e4m3fn, (kv.shape[0], _CACHE_DIM)),
                ("write slots", inputs.write_slots, torch.int64, (rows,)),
                ("selected slots", slots, int32, (rows, _SELECTED)),
                ("selected counts", counts, int32, (rows,)),
            ),
        )
        # The kernel reads finite codes for an entry behind the count: any weight
        # has them.
        return kv, slots, counts, inputs.write_slots, w["value"], w["qkv"]

    def _attention_operands(
        weights: _AttentionWeights,
        inputs: Glm5AttentionInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], ...]:
        """The kernel's ProjOps, CoreOps and OutOps."""
        R, w, cos_sin = x.shape[0], weights.weights, inputs.cos_sin
        _require_tensors(
            "attention",
            (
                ("positions", inputs.positions, torch.int64, (R,)),
                ("rotary table", cos_sin, torch.float32, (cos_sin.shape[0], _ROTARY)),
            ),
        )
        return (
            _projection_operands(w, inputs, x),
            _core_operands(w, inputs, R),
            _out_operands(weights, x, out),
        )

    def _out_operands(
        weights: _AttentionWeights, x: torch.Tensor, out: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """The fields of the kernel's OutOps, in order."""
        shape, w = (x.shape[0], weights.dims.hidden), weights.weights
        _require_tensors(
            "attention",
            (
                ("rows", x, torch.bfloat16, shape),
                ("output rows", out, torch.bfloat16, shape),
            ),
        )
        return x, w["out"], w["out_scales"], out

    @dataclass(frozen=True)
    class _AttentionWeights:
        dims: Any
        tokens_per_request: int
        weights: dict[str, torch.Tensor]
        softmax_scale: float
        input_eps: float
        latent_eps: float

    @register_kernel(
        "monokernel",
        "glm5_attention_prepare",
        name="gluon_glm5_attention_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_attention_prepare_gfx950(
        weights: dict[str, torch.Tensor],
        constants: dict[str, float],
        tokens_per_request: int,
        world: int,
    ) -> tuple[_AttentionWeights, tuple[int, ...], Glm5LaunchSizes]:
        dims = _dims_of("attention", world)
        H, A = dims.hidden, dims.attn
        expected = _projection_weights(dims) | {
            "value": (torch.bfloat16, (A // 256, 256, 512)),
            "out": (torch.float8_e4m3fn, (H, A)),
            "out_scales": (torch.float32, (H // 128, A // 128)),
        }
        _require_weights("attention", weights, expected)
        # The buffers are the same for every row count.
        plan = _attn.attn_plan(dims, 1, 1)
        sizes = Glm5LaunchSizes(
            heap_words=_attn.peer_table(dims).words,
            local_words=_attn_words.buffer_words(plan),
            counts=_dims.GRID,
        )
        packed = _AttentionWeights(
            dims,
            tokens_per_request,
            weights,
            constants["softmax_scale"],
            constants["input_eps"],
            constants["latent_eps"],
        )
        rows = gluon_glm5_launch_rows_gfx950("attention", world, tokens_per_request)
        return packed, rows, sizes

    def _attention_call(
        weights: _AttentionWeights,
        state: Glm5LaunchState,
        inputs: Glm5AttentionInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The arguments that the launch and its compile-only entry share."""
        _require(x.data_ptr() != out.data_ptr(), "attention output over its input")
        operands = (
            *_state_operands(state),
            *_attention_operands(weights, inputs, x, out),
        )
        plan = _attn.attn_plan(weights.dims, x.shape[0], weights.tokens_per_request)
        return (plan, operands, None), dict(
            rank=state.rank,
            softmax_scale=weights.softmax_scale,
            input_eps=weights.input_eps,
            latent_eps=weights.latent_eps,
        )

    @register_kernel(
        "monokernel",
        "glm5_attention_decode",
        name="gluon_glm5_attention_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_attention_gfx950(
        weights: _AttentionWeights,
        state: Glm5LaunchState,
        inputs: Glm5AttentionInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        args, options = _attention_call(weights, state, inputs, x, out)
        _attn.launch_gluon_glm5_attn_gfx950(*args, **options)

    @register_kernel(
        "monokernel",
        "glm5_attention_compile",
        name="gluon_glm5_attention_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_attention_compile_gfx950(
        weights: _AttentionWeights,
        state: Glm5LaunchState,
        inputs: Glm5AttentionInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        args, options = _attention_call(weights, state, inputs, x, out)
        _attn.compile_gluon_glm5_attn_gfx950(*args, **options)

    _PLANE_PAGE = 4 * int(_index.PAGE_WORDS)  # bytes of a page of index keys

    @dataclass(frozen=True)
    class _IndexFrontWeights:
        dims: Any
        tokens_per_request: int
        weights: dict[str, torch.Tensor]
        input_eps: float
        latent_eps: float
        key_eps: float

    @register_kernel(
        "monokernel",
        "glm5_index_front_prepare",
        name="gluon_glm5_index_front_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_index_front_prepare_gfx950(
        weights: dict[str, torch.Tensor],
        constants: dict[str, float],
        tokens_per_request: int,
        world: int,
    ) -> tuple[_IndexFrontWeights, tuple[int, ...], Glm5LaunchSizes]:
        dims = _dims_of("index_front", world)
        expected = _projection_weights(dims) | {
            "index_q": (torch.float8_e4m3fn, (4096, 2048)),
            "index_q_scales": (torch.float32, (32, 16)),
            "index_key": (torch.bfloat16, (160, dims.hidden)),
            "key_norm": (torch.float32, (128,)),
            "key_bias": (torch.float32, (128,)),
        }
        _require_weights("index front", weights, expected)
        # The buffers are the same for every row count.
        plan = _front.index_front_plan(dims, 1, 1)
        sizes = Glm5LaunchSizes(
            heap_words=0,
            local_words=_attn_words.buffer_words(plan),
            counts=_dims.GRID,
        )
        packed = _IndexFrontWeights(
            dims,
            tokens_per_request,
            weights,
            constants["input_eps"],
            constants["latent_eps"],
            constants["key_eps"],
        )
        rows = gluon_glm5_launch_rows_gfx950("index_front", world, tokens_per_request)
        return packed, rows, sizes

    def _index_front_operands(
        weights: _IndexFrontWeights,
        inputs: Glm5IndexFrontInputs,
        x: torch.Tensor,
        out: Glm5IndexFrontOutputs,
    ) -> tuple[Any, ...]:
        """The kernel's ProjOps and IndexOps, and the query that it writes."""
        R, d, w = x.shape[0], weights.dims, weights.weights
        kv, plane, slots = inputs.kv_cache, inputs.index_plane, inputs.write_slots
        table, index_table = inputs.cos_sin, inputs.index_cos_sin
        e4m3, fp32, bf16 = torch.float8_e4m3fn, torch.float32, torch.bfloat16
        _require_tensors(
            "index front",
            (
                ("rows", x, bf16, (R, d.hidden)),
                ("cache", kv, e4m3, (kv.shape[0], _CACHE_DIM)),
                ("index plane", plane, torch.uint8, (plane.shape[0], _PLANE_PAGE)),
                ("write slots", slots, torch.int64, (R,)),
                ("positions", inputs.positions, torch.int64, (R,)),
                ("rotary table", table, fp32, (table.shape[0], _ROTARY)),
                ("index table", index_table, fp32, (index_table.shape[0], _ROTARY)),
                ("query", out.query, e4m3, (R, d.attn // 256, _CACHE_DIM)),
                ("index query", out.index_query, e4m3, (R, 32, 128)),
                ("index scales", out.index_scales, fp32, (R, 32)),
                ("head weights", out.head_weights, bf16, (R, 32)),
            ),
        )
        # The fields of the kernel's IndexOps, in order.
        index = (
            w["index_q"], w["index_q_scales"], w["index_key"], w["key_norm"],
            w["key_bias"], plane, slots, inputs.positions, index_table,
            out.index_query, out.index_scales, out.head_weights,
        )  # fmt: skip
        return _projection_operands(w, inputs, x), index, out.query

    def _index_front_options(weights: _IndexFrontWeights) -> dict[str, float]:
        return dict(
            input_eps=weights.input_eps,
            latent_eps=weights.latent_eps,
            key_eps=weights.key_eps,
        )

    def _index_front_call(
        weights: _IndexFrontWeights,
        state: Glm5LaunchState,
        inputs: Glm5IndexFrontInputs,
        x: torch.Tensor,
        out: Glm5IndexFrontOutputs,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The arguments that the launch and its compile-only entry share."""
        operands = (
            state.local_words,
            state.counts,
            *_index_front_operands(weights, inputs, x, out),
        )
        plan = _front.index_front_plan(
            weights.dims, x.shape[0], weights.tokens_per_request
        )
        return (plan, operands, None), _index_front_options(weights)

    @register_kernel(
        "monokernel",
        "glm5_index_front_decode",
        name="gluon_glm5_index_front_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_index_front_gfx950(
        weights: _IndexFrontWeights,
        state: Glm5LaunchState,
        inputs: Glm5IndexFrontInputs,
        x: torch.Tensor,
        out: Glm5IndexFrontOutputs,
    ) -> None:
        args, options = _index_front_call(weights, state, inputs, x, out)
        _front.launch_gluon_glm5_index_front_gfx950(*args, **options)

    @register_kernel(
        "monokernel",
        "glm5_index_front_compile",
        name="gluon_glm5_index_front_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_index_front_compile_gfx950(
        weights: _IndexFrontWeights,
        state: Glm5LaunchState,
        inputs: Glm5IndexFrontInputs,
        x: torch.Tensor,
        out: Glm5IndexFrontOutputs,
    ) -> None:
        args, options = _index_front_call(weights, state, inputs, x, out)
        _front.compile_gluon_glm5_index_front_gfx950(*args, **options)

    @dataclass(frozen=True)
    class _IndexSelectWeights:
        front: _IndexFrontWeights
        softmax_scale: float

    @register_kernel(
        "monokernel",
        "glm5_index_select_prepare",
        name="gluon_glm5_index_select_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_index_select_prepare_gfx950(
        front: _IndexFrontWeights, softmax_scale: float
    ) -> tuple[_IndexSelectWeights, tuple[int, ...], Glm5LaunchSizes]:
        dims = front.dims
        rows = gluon_glm5_launch_rows_gfx950(
            "index_select", dims.world, front.tokens_per_request
        )
        # The launch's own words, the same for every shape, then those that the
        # selection hands on, which every launch leaves zero.
        plan = _index_select.index_select_plan(dims, 1, 1)
        sizes = Glm5LaunchSizes(
            heap_words=0,
            local_words=_attn_words.buffer_words(plan) + _topk.WORDS,
            counts=_dims.GRID,
        )
        return _IndexSelectWeights(front, softmax_scale), rows, sizes

    def _index_select_call(
        weights: _IndexSelectWeights,
        state: Glm5LaunchState,
        inputs: Glm5IndexSelectInputs,
        x: torch.Tensor,
        out: Glm5IndexFrontOutputs,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The arguments that the launch and its compile-only entry share."""
        front, rows = weights.front, x.shape[0]
        chain, int32 = front.tokens_per_request, torch.int32
        table, chosen = inputs.block_table, inputs.selected
        _require_tensors(
            "index select",
            (
                ("sequence lengths", inputs.seq_lens, int32, (rows // chain,)),
                ("block table", table, int32, (rows // chain, table.shape[1])),
                ("selected slots", chosen, int32, (rows, _SELECTED)),
                ("selected counts", inputs.selected_counts, int32, (rows,)),
            ),
        )
        plan = _index_select.index_select_plan(front.dims, rows, chain)
        words = _attn_words.buffer_words(plan)
        operands = (
            state.local_words[:words],
            state.counts,
            state.local_words[words:],
            *_index_front_operands(front, inputs.front, x, out),
            inputs.seq_lens,
            table,
            chosen,
            inputs.selected_counts,
        )
        options = _index_front_options(front)
        return (plan, operands, None), options | {
            "softmax_scale": weights.softmax_scale
        }

    @register_kernel(
        "monokernel",
        "glm5_index_select_decode",
        name="gluon_glm5_index_select_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_index_select_gfx950(
        weights: _IndexSelectWeights,
        state: Glm5LaunchState,
        inputs: Glm5IndexSelectInputs,
        x: torch.Tensor,
        out: Glm5IndexFrontOutputs,
    ) -> None:
        args, options = _index_select_call(weights, state, inputs, x, out)
        _index_select.launch_gluon_glm5_index_select_gfx950(*args, **options)

    @register_kernel(
        "monokernel",
        "glm5_index_select_compile",
        name="gluon_glm5_index_select_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_index_select_compile_gfx950(
        weights: _IndexSelectWeights,
        state: Glm5LaunchState,
        inputs: Glm5IndexSelectInputs,
        x: torch.Tensor,
        out: Glm5IndexFrontOutputs,
    ) -> None:
        args, options = _index_select_call(weights, state, inputs, x, out)
        _index_select.compile_gluon_glm5_index_select_gfx950(*args, **options)

    @dataclass(frozen=True)
    class _FfnWeights:
        dims: Any
        norm: torch.Tensor  # BF16 [H]
        gate: torch.Tensor  # BF16 [E, H]
        bias: torch.Tensor  # FP32 [E]
        # The fields of the kernel's ExpertOps, in order: the routed N16
        # banks, then the shared expert.
        experts: tuple[torch.Tensor, ...]

    @register_kernel(
        "monokernel",
        "glm5_ffn_prepare",
        name="gluon_glm5_ffn_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_ffn_prepare_gfx950(
        norm: torch.Tensor,
        gate: torch.Tensor,
        bias: torch.Tensor,
        experts: torch.nn.Module,
        constants: dict[str, Any],
        world: int,
    ) -> tuple[_FfnWeights, tuple[int, ...], Glm5LaunchSizes]:
        for name, value in _FFN_CONSTANTS.items():
            _require(constants[name] == value, f"model constant {name}")
        H = norm.shape[0]
        _require(
            norm.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and gate.shape == (_dims.EXPERTS, H)
            and bias.dtype == torch.float32
            and bias.shape == (_dims.EXPERTS,),
            "FFN norm or router",
        )
        routed = (
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
        )
        try:
            num_experts, hidden, inter = n16_mxfp4_shape(*routed)
        except ValueError:
            _require(False, "routed experts (not the gfx950 A4W4 N16 banks)")
        _require(num_experts == _dims.EXPERTS and hidden == H, "routed expert shapes")
        fused = experts._moe_backend_state
        _require(fused is not None, "MoE without the shared expert in its launch")
        shared = (fused.w13, fused.w13_scale, fused.w2, fused.w2_scale)
        _require(
            shared[0].shape == (2 * inter, H // 2)
            and shared[2].shape == (H, inter // 2),
            "shared expert shapes",
        )
        for tensor in (norm, gate, bias, *shared):
            _require(tensor.is_contiguous(), "FFN weight (not contiguous)")
        dims = _dims_of("ffn", world)
        _require(
            (dims.hidden, dims.inter) == (H, inter),
            f"dimensions (H {H}, expert width {inter} a rank, TP {world})",
        )
        weights = _FfnWeights(dims, norm, gate, bias, (*routed, *shared))
        sizes = Glm5LaunchSizes(
            heap_words=_ffn.word_table(dims).words,
            local_words=0,
            counts=_dims.GRID,
        )
        return weights, _ROWS["ffn"].get(world, ()), sizes

    def _ffn_operands(
        weights: _FfnWeights,
        state: Glm5LaunchState,
        a: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[Any, ...]:
        """The arguments that the launch and its compile-only entry share."""
        for rows in (a, out):
            _require(
                rows.dtype == torch.bfloat16 and rows.is_contiguous(),
                "FFN rows (not contiguous BF16)",
            )
        return (
            _ffn.ffn_plan(weights.dims, a.shape[0]),
            state.heap_words,
            state.counts,
            state.bases,
            state.rank,
            a,
            out,
            weights.norm,
            weights.gate,
            weights.bias,
            weights.experts,
            None,
            None,
        )

    @register_kernel(
        "monokernel",
        "glm5_ffn_decode",
        name="gluon_glm5_ffn_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_ffn_gfx950(
        weights: _FfnWeights,
        state: Glm5LaunchState,
        a: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        _ffn.launch_gluon_glm5_ffn_gfx950(*_ffn_operands(weights, state, a, out))

    @register_kernel(
        "monokernel",
        "glm5_ffn_compile",
        name="gluon_glm5_ffn_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_ffn_compile_gfx950(
        weights: _FfnWeights, state: Glm5LaunchState, rows: int
    ) -> None:
        a = torch.empty(
            rows,
            weights.dims.hidden,
            dtype=torch.bfloat16,
            device=state.counts.device,
        )
        _ffn.compile_gluon_glm5_ffn_gfx950(*_ffn_operands(weights, state, a, a))

    @dataclass(frozen=True)
    class _LayerWeights:
        """A layer's packed attention and FFN, for a launch that joins them."""

        attention: _AttentionWeights
        ffn: _FfnWeights

        @property
        def ffn_operands(self) -> tuple[Any, ...]:
            return self.ffn.norm, self.ffn.gate, self.ffn.bias, self.ffn.experts

    def _prepare_layer(
        part: str, make_plan: Any, attention: _AttentionWeights, ffn: _FfnWeights
    ) -> tuple[_LayerWeights, tuple[int, ...], Glm5LaunchSizes]:
        dims = attention.dims
        _require(ffn.dims == dims, f"attention and FFN of different {part} groups")
        rows = _ROWS[part].get(dims.world, ())
        # The buffers are the same for every row count.
        sizes = Glm5LaunchSizes(
            heap_words=_layer.word_table(dims).words,
            local_words=_attn_words.buffer_words(make_plan(dims, 1, 1)),
            counts=_dims.GRID,
        )
        return _LayerWeights(attention, ffn), rows, sizes

    @register_kernel(
        "monokernel",
        "glm5_layer_prepare",
        name="gluon_glm5_layer_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_layer_prepare_gfx950(
        attention: _AttentionWeights, ffn: _FfnWeights
    ) -> tuple[_LayerWeights, tuple[int, ...], Glm5LaunchSizes]:
        return _prepare_layer("layer", _layer.layer_plan, attention, ffn)

    def _layer_call(
        weights: _LayerWeights,
        state: Glm5LaunchState,
        inputs: Glm5AttentionInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The arguments that the launch and its compile-only entry share."""
        w = weights.attention
        return (
            _layer.layer_plan(w.dims, x.shape[0], w.tokens_per_request),
            _state_operands(state),
            _attention_operands(w, inputs, x, out),
            weights.ffn_operands,
            None,
            None,
        ), dict(
            rank=state.rank,
            softmax_scale=w.softmax_scale,
            input_eps=w.input_eps,
            latent_eps=w.latent_eps,
        )

    @register_kernel(
        "monokernel",
        "glm5_layer_decode",
        name="gluon_glm5_layer_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_layer_gfx950(
        weights: _LayerWeights,
        state: Glm5LaunchState,
        inputs: Glm5AttentionInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        args, options = _layer_call(weights, state, inputs, x, out)
        _layer.launch_gluon_glm5_layer_gfx950(*args, **options)

    @register_kernel(
        "monokernel",
        "glm5_layer_compile",
        name="gluon_glm5_layer_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_layer_compile_gfx950(
        weights: _LayerWeights,
        state: Glm5LaunchState,
        inputs: Glm5AttentionInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        args, options = _layer_call(weights, state, inputs, x, out)
        _layer.compile_gluon_glm5_layer_gfx950(*args, **options)

    @register_kernel(
        "monokernel",
        "glm5_layer_back_prepare",
        name="gluon_glm5_layer_back_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_layer_back_prepare_gfx950(
        attention: _AttentionWeights, ffn: _FfnWeights
    ) -> tuple[_LayerWeights, tuple[int, ...], Glm5LaunchSizes]:
        return _prepare_layer("layer_back", _layer.layer_back_plan, attention, ffn)

    def _layer_back_call(
        weights: _LayerWeights,
        state: Glm5LaunchState,
        inputs: Glm5CoreInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The arguments that the launch and its compile-only entry share."""
        w, R = weights.attention, x.shape[0]
        query_shape = (R, w.dims.attn // 256, _CACHE_DIM)
        _require_tensors(
            "attention",
            (("query", inputs.query, torch.float8_e4m3fn, query_shape),),
        )
        return (
            _layer.layer_back_plan(w.dims, R, w.tokens_per_request),
            _state_operands(state),
            (
                inputs.query,
                _core_operands(w.weights, inputs, R),
                _out_operands(w, x, out),
            ),
            weights.ffn_operands,
            None,
            None,
        ), dict(rank=state.rank, softmax_scale=w.softmax_scale)

    @register_kernel(
        "monokernel",
        "glm5_layer_back_decode",
        name="gluon_glm5_layer_back_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_layer_back_gfx950(
        weights: _LayerWeights,
        state: Glm5LaunchState,
        inputs: Glm5CoreInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        args, options = _layer_back_call(weights, state, inputs, x, out)
        _layer.launch_gluon_glm5_layer_back_gfx950(*args, **options)

    @register_kernel(
        "monokernel",
        "glm5_layer_back_compile",
        name="gluon_glm5_layer_back_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_layer_back_compile_gfx950(
        weights: _LayerWeights,
        state: Glm5LaunchState,
        inputs: Glm5CoreInputs,
        x: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        args, options = _layer_back_call(weights, state, inputs, x, out)
        _layer.compile_gluon_glm5_layer_back_gfx950(*args, **options)

    @register_kernel(
        "monokernel",
        "glm5_head_prepare",
        name="gluon_glm5_head_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_head_prepare_gfx950(
        vocab_rows: int, hidden: int, norm_eps: float, world: int
    ) -> tuple[Any, tuple[int, ...], Glm5LaunchSizes]:
        _require(world in _ROWS["head"], f"TP {world} of the head launch")
        _require(norm_eps == _dims.RMS_EPS, f"final norm epsilon {norm_eps}")
        dims = _head.HeadDims(hidden, vocab_rows, world, *_HEAD_CUT)
        sizes = Glm5LaunchSizes(
            heap_words=_head.head_pairs(dims), local_words=0, counts=1
        )
        return dims, _ROWS["head"][world], sizes

    def _head_operands(
        weights: Any,
        state: Glm5LaunchState,
        norm: torch.Tensor,
        head: torch.Tensor,
        a: torch.Tensor,
        normed: torch.Tensor,
        tokens: torch.Tensor,
    ) -> tuple[Any, ...]:
        """The arguments that the launch and its compile-only entry share."""
        return (
            _head.head_plan(weights, a.shape[0]),
            state.heap_words,
            state.counts,
            state.bases,
            state.rank,
            a,
            norm,
            head,
            normed,
            tokens,
            None,
        )

    @register_kernel(
        "monokernel",
        "glm5_head_decode",
        name="gluon_glm5_head_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_head_gfx950(
        weights: Any,
        state: Glm5LaunchState,
        norm: torch.Tensor,
        head: torch.Tensor,
        a: torch.Tensor,
        normed: torch.Tensor,
        tokens: torch.Tensor,
    ) -> None:
        _head.launch_gluon_glm5_head_gfx950(
            *_head_operands(weights, state, norm, head, a, normed, tokens)
        )

    @register_kernel(
        "monokernel",
        "glm5_head_compile",
        name="gluon_glm5_head_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
    )
    def gluon_glm5_head_compile_gfx950(
        weights: Any,
        state: Glm5LaunchState,
        norm: torch.Tensor,
        head: torch.Tensor,
        a: torch.Tensor,
        normed: torch.Tensor,
        tokens: torch.Tensor,
    ) -> None:
        _head.compile_gluon_glm5_head_gfx950(
            *_head_operands(weights, state, norm, head, a, normed, tokens)
        )
