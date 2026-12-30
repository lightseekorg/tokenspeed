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
        Glm5LaunchSizes,
        Glm5LaunchState,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import attn_core as _core
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import attn_layer as _attn
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
        attn_words as _attn_words,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims as _dims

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
    def gluon_glm5_launch_rows_gfx950(part: str, world: int) -> tuple[int, ...]:
        return _ROWS[part].get(world, ())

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
        inputs: Glm5AttentionInputs,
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
        inputs: Glm5AttentionInputs,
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
        rows = gluon_glm5_launch_rows_gfx950("attention", world)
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
