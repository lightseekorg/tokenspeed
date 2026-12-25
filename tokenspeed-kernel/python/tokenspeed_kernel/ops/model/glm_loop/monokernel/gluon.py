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

"""Shims that register the AMD Gluon GLM-5.4 monokernels."""

from __future__ import annotations

import importlib.util
from typing import Any

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# Only an absent AMD package skips the registration; an import error inside
# an installed one propagates.
if importlib.util.find_spec("tokenspeed_kernel_amd") is not None:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
        attn_layer as _attn_layer,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
        draft_moe as _draft_moe,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import moe_ffn as _moe_ffn
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
        repeat_attn as _repeat_attn,
    )

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    _SIGNATURES = format_signatures("h", "dense", {torch.bfloat16})
    _TRAITS = {"rows": frozenset(range(1, 17))}

    @register_kernel(
        "monokernel",
        "glm_loop_attn_front_prepare",
        name="gluon_glm_loop_attn_front_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_attn_front_prepare_gfx950(
        kind: str, rows: int, device: torch.device
    ) -> tuple[Any, Any]:
        plan = _attn_layer.attn_front_plan(kind, rows, poll_timeout_shift=None)
        return plan, _attn_layer.AttnFrontBuffers.allocate(plan, device)

    @register_kernel(
        "monokernel",
        "glm_loop_attn_front_decode",
        name="gluon_glm_loop_attn_front_decode_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_attn_front_decode_gfx950(
        plan: Any, buffers: Any, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return _attn_layer.launch_gluon_glm_loop_attn_front_gfx950(
            plan, buffers, inputs, ticks=None, stuck=None
        )

    @register_kernel(
        "monokernel",
        "glm_loop_attn_front_compile",
        name="gluon_glm_loop_attn_front_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_attn_front_compile_gfx950(
        plan: Any, buffers: Any, inputs: dict[str, torch.Tensor]
    ) -> None:
        _attn_layer.compile_gluon_glm_loop_attn_front_gfx950(plan, buffers, inputs)

    @register_kernel(
        "monokernel",
        "glm_loop_moe_ffn_prepare",
        name="gluon_glm_loop_moe_ffn_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_moe_ffn_prepare_gfx950(
        rows: int, device: torch.device
    ) -> tuple[Any, Any]:
        plan = _moe_ffn.moe_ffn_plan(rows, poll_timeout_shift=None, test_outputs=False)
        return plan, _moe_ffn.MoeFfnBuffers.allocate(plan, device)

    @register_kernel(
        "monokernel",
        "glm_loop_moe_ffn_decode",
        name="gluon_glm_loop_moe_ffn_decode_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_moe_ffn_decode_gfx950(
        plan: Any, buffers: Any, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return _moe_ffn.launch_gluon_glm_loop_moe_ffn_gfx950(
            plan,
            buffers,
            inputs,
            routed_scaling_factor=2.5,
            renormalize=True,
            ticks=None,
            stuck=None,
        )

    @register_kernel(
        "monokernel",
        "glm_loop_draft_moe_prepare",
        name="gluon_glm_loop_draft_moe_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_draft_moe_prepare_gfx950(
        rows: int, device: torch.device
    ) -> tuple[Any, Any]:
        plan = _draft_moe.draft_moe_plan(
            rows, poll_timeout_shift=None, test_outputs=False
        )
        return plan, _moe_ffn.MoeFfnBuffers.allocate(plan, device)

    @register_kernel(
        "monokernel",
        "glm_loop_draft_moe_decode",
        name="gluon_glm_loop_draft_moe_decode_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_draft_moe_decode_gfx950(
        plan: Any, buffers: Any, inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return _draft_moe.launch_gluon_glm_loop_draft_moe_gfx950(
            plan, buffers, inputs, ticks=None, stuck=None
        )

    @register_kernel(
        "monokernel",
        "glm_loop_draft_moe_compile",
        name="gluon_glm_loop_draft_moe_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_draft_moe_compile_gfx950(
        plan: Any, buffers: Any, inputs: dict[str, torch.Tensor]
    ) -> None:
        _draft_moe.compile_gluon_glm_loop_draft_moe_gfx950(plan, buffers, inputs)

    @register_kernel(
        "monokernel",
        "glm_loop_repeat_attn_decode",
        name="gluon_glm_loop_repeat_attn_decode_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm_loop_repeat_attn_decode_gfx950(
        query: torch.Tensor,
        history: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        window: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        weight: torch.Tensor,
        *,
        softmax_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _repeat_attn.launch_gluon_glm_loop_repeat_attn_gfx950(
            query, history, window, weight, softmax_scale=softmax_scale
        )
