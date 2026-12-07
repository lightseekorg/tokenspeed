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

"""Shims that register the AMD Gluon DeepSeek V4.1 FFN monokernel."""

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
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd._triton import compile_ahead
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._common import (
        _extract_gluon_raw_s,
        _extract_gluon_raw_w,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        dims as _dsv41_dims,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        layer as _dsv41_layer,
    )

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    _SIGNATURES = format_signatures("h", "dense", {torch.bfloat16})
    _TRAITS = {"rows": frozenset(range(1, _dsv41_layer.MAX_ROWS + 1))}
    # The constants the kernel bakes in.
    _CONSTANTS = {
        "rms_eps": _dsv41_layer.RMS_EPS,
        "hc_eps": _dsv41_layer.HC_EPS,
        "sinkhorn_iters": 20,
        "routed_scale": _dsv41_dims.ROUTED_SCALE,
        # Plain SwiGLU: the MoE layer leaves alpha and beta unset.
        "swiglu": (None, _dsv41_dims.SWIGLU_LIMIT, None),
        "top_k": _dsv41_dims.TOP_K,
        "hash_routing": False,
    }

    @dataclass(frozen=True)
    class _Weights:
        dims: Any
        hc: tuple  # (fn, scale, base)
        norm_ops: tuple
        router_ops: tuple
        shared_ops: tuple
        experts: tuple  # raw gdot128 (w13, s13, w2, s2)
        # The next layer's attention boundary (fn, scale, base, norm), or None.
        tail: tuple | None

    def _require(cond: bool, what: str) -> None:
        if not cond:
            raise ValueError(f"DeepSeek V4.1 FFN monokernel: {what}")

    def _pack(tensors: dict[str, Any], world: int) -> _Weights:
        t = tensors
        for name, value in _CONSTANTS.items():
            _require(t["constants"][name] == value, f"{name} is not {value}")
        fn, scale, base = t["hc_fn"], t["hc_scale"], t["hc_base"]
        norm, gate, bias = t["norm"], t["gate"], t["bias"]
        w13, s13, w2, s2 = t["shared"]
        H = norm.shape[0]
        inter = w13.shape[0] // 2
        E = _dsv41_dims.EXPERTS
        _require(fn.dtype == torch.float32 and fn.shape == (24, 4 * H), "hc_fn")
        _require(scale.dtype == torch.float32 and scale.shape == (3,), "hc_scale")
        _require(base.dtype == torch.float32 and base.shape == (24,), "hc_base")
        _require(norm.dtype == torch.bfloat16 and norm.shape == (H,), "norm")
        _require(gate.dtype == torch.bfloat16 and gate.shape == (E, H), "router")
        _require(bias.dtype == torch.float32 and bias.shape == (E,), "router bias")
        _require(
            w13.dtype == torch.float8_e4m3fn
            and w13.shape == (2 * inter, H)
            and s13.dtype == torch.uint8
            and s13.shape == (2 * inter, H // 32)
            and w2.dtype == torch.float8_e4m3fn
            and w2.shape == (H, inter)
            and s2.dtype == torch.uint8
            and s2.shape == (H, inter // 32),
            "shared expert layout",
        )
        ex = t["experts"]
        rw13 = _extract_gluon_raw_w(ex.w13_weight_triton_tensor)
        rs13 = _extract_gluon_raw_s(ex.w13_precision_config.b_mx_scale)
        rw2 = _extract_gluon_raw_w(ex.w2_weight_triton_tensor)
        rs2 = _extract_gluon_raw_s(ex.w2_precision_config.b_mx_scale)
        for w in (rw13, rw2):
            _require(
                w.is_shuffled_for_gluon_dot
                and w.gluon_dot_block_k_pk == 128
                and w.gluon_dot_block_n == 128,
                "routed experts not in the gdot128 layout",
            )
        _require(
            rw13.shape[0] == E
            and rw13.shape[2] == 2 * inter
            and rw2.shape[0] == E
            and rw2.shape[2] == H
            and rs13.stride(-2) == 1
            and rs2.stride(-2) == 1,
            "routed expert shapes",
        )
        for tensor in (fn, scale, base, norm, gate, bias, w13, s13, w2, s2):
            _require(tensor.is_contiguous(), "a weight is not contiguous")
        tail = t.get("tail")
        if tail is not None:
            _require(tail["rms_eps"] == _dsv41_layer.RMS_EPS, "next norm's rms_eps")
            tail = (tail["hc_fn"], tail["hc_scale"], tail["hc_base"], tail["norm"])
            for tensor, like in zip(tail, (fn, scale, base, norm)):
                _require(
                    tensor.dtype == like.dtype
                    and tensor.shape == like.shape
                    and tensor.is_contiguous(),
                    "the next layer's attention boundary",
                )
        return _Weights(
            dims=_dsv41_dims.Dims(hidden=H, inter=inter, world=world),
            hc=(fn, scale, base),
            norm_ops=(norm,),
            router_ops=(gate, bias),
            shared_ops=(w13, s13, w2, s2),
            experts=(rw13, rs13, rw2, rs2),
            tail=tail,
        )

    def _expert_ops(w: _Weights, out: torch.Tensor) -> tuple:
        rw13, rs13, rw2, rs2 = w.experts
        return (
            rw13,
            rs13,
            rw2,
            rs2,
            out,
            rw13.stride(0),
            rs13.stride(0),
            rs13.stride(-2),
            rs13.stride(-1),
            rw2.stride(0),
            rs2.stride(0),
            rs2.stride(-2),
            rs2.stride(-1),
        )

    def _seam_ops(w: _Weights, attn_part, residual, post, comb, pre, outs) -> tuple:
        fn, scale, base = w.hc
        return (
            attn_part.view(torch.int32),
            residual,
            post,
            comb,
            pre,
            fn,
            scale,
            base,
            *outs,
        )

    def _tail_ops(w: _Weights, residual_out, outs) -> tuple:
        """The join's operands: it reads back ``residual_out`` (res'); outs
        are res'', the next attention mixes and input."""
        return (residual_out, *w.tail, *outs)

    @register_kernel(
        "monokernel",
        "deepseek_v41_ffn_prepare",
        name="gluon_deepseek_v41_ffn_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_deepseek_v41_ffn_prepare_gfx950(
        tensors: dict[str, Any], max_rows: int, world: int
    ) -> tuple[_Weights, int]:
        """Check and pack a layer's FFN weights for the gfx950 launch.

        Args:
            tensors: The layer's weights by role (see prepare_deepseek_v41_ffn).
            max_rows: The most token rows a launch will serve.
            world: Ranks of the tensor-parallel group.

        Returns:
            The packed weights (the weights are referenced, not copied) and
            the int64 mailbox pairs the widest launch needs.

        Raises:
            ValueError: A weight or model constant does not match the kernel.
        """
        weights = _pack(tensors, world)
        # Every row count lays the mailbox out alike; the widest needs the most.
        plan = _dsv41_layer.ffn_plan(
            weights.dims, max_rows, 1, weights.tail is not None
        )
        return weights, plan.scratch_pairs

    @register_kernel(
        "monokernel",
        "deepseek_v41_ffn_decode",
        name="gluon_deepseek_v41_ffn_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_deepseek_v41_ffn_gfx950(
        weights: _Weights,
        attn_part: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        residual_out: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        out: torch.Tensor,
        scratch: torch.Tensor,
        step: torch.Tensor,
        layer_index: int,
        parity: int,
        bases: torch.Tensor,
        rank: int,
        tail_outputs: tuple | None = None,
    ) -> None:
        """Launch the FFN half of one layer for one decode step on this rank.

        The arguments are those of deepseek_v41_ffn_decode, with the packed
        weights in place of the layer. The launch writes residual_out,
        pre_out, post_out, comb_out and out (or, with tail_outputs, the next
        layer's attention boundary), and it exchanges partials with the other
        ranks through scratch.
        """
        tail = tail_outputs is not None
        _require(not tail or weights.tail is not None, "no next layer's boundary")
        plan = _dsv41_layer.ffn_plan(weights.dims, attn_part.shape[0], 1, tail)
        _dsv41_layer.launch_gluon_deepseek_v41_ffn_gfx950(
            plan,
            scratch=scratch,
            step=step,
            layer=layer_index,
            bases=bases,
            parity=parity,
            rank=rank,
            seam_ops=_seam_ops(
                weights,
                attn_part,
                residual,
                post,
                comb,
                pre,
                (residual_out, pre_out, post_out, comb_out),
            ),
            norm_ops=weights.norm_ops,
            router_ops=weights.router_ops,
            shared_ops=weights.shared_ops,
            expert_ops=_expert_ops(weights, out),
            trace_buf=None,
            tail_ops=(_tail_ops(weights, residual_out, tail_outputs) if tail else None),
        )

    @register_kernel(
        "monokernel",
        "deepseek_v41_ffn_compile",
        name="gluon_deepseek_v41_ffn_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_deepseek_v41_ffn_compile_gfx950(
        weights: _Weights, rows: int, device: torch.device, rank: int, tail: bool
    ) -> None:
        """Compile the launch for rows token rows on rank without running it.

        The kernel is compiled from placeholder tensors of the launch's
        dtypes and shapes, so no device memory the launch uses is touched.

        Args:
            weights: The packed weights from the prepare entry point.
            rows: The launch's token rows.
            device: The device to compile for.
            rank: This rank in the tensor-parallel group.
            tail: Whether the launch ends with the next layer's attention
                boundary.
        """
        H = weights.dims.hidden
        part = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        res = torch.empty(rows, 4, H, dtype=torch.bfloat16, device=device)
        mix = torch.empty(rows, 4, dtype=torch.float32, device=device)
        comb = torch.empty(rows, 4, 4, dtype=torch.float32, device=device)
        plan = _dsv41_layer.ffn_plan(weights.dims, rows, 1, tail)
        seam_ops = _seam_ops(weights, part, res, mix, comb, mix, (res, mix, mix, comb))
        if tail:
            fn, scale, base = weights.hc
            tail_ops = (
                *(res, fn, scale, base, weights.norm_ops[0], res, mix, mix, comb),
                part,
                torch.empty(rows, H, dtype=torch.float8_e4m3fn, device=device),
                torch.empty(rows, H // 32, dtype=torch.uint8, device=device),
            )
        else:
            tail_ops = _dsv41_layer.unread_tail_ops(seam_ops, weights.norm_ops)
        compile_ahead(
            _dsv41_layer.gluon_deepseek_v41_ffn_gfx950,
            torch.empty(16, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            0,
            torch.zeros(weights.dims.world, dtype=torch.int64, device=device),
            0,
            seam_ops,
            weights.norm_ops,
            weights.router_ops,
            weights.shared_ops,
            _expert_ops(weights, part),
            tail_ops,
            None,
            plan.key,
            rank,
            _dsv41_layer.RMS_EPS,
            _dsv41_layer.HC_EPS,
            num_warps=_dsv41_layer.NUM_WARPS,
            **extern_compile_options(),
        )
