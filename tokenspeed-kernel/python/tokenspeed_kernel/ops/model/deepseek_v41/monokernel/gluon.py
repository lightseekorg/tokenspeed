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

import math
from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

try:
    from tokenspeed_kernel_amd._extern import extern_compile_options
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
except ImportError:
    _dsv41_layer = None


if _dsv41_layer is not None:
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
        "swiglu": (1.0, _dsv41_dims.SWIGLU_LIMIT, 0.0),
        "top_k": _dsv41_dims.TOP_K,
    }

    @dataclass(frozen=True)
    class _Weights:
        dims: Any
        hc: tuple  # (fn, scale, base)
        norm_ops: tuple
        router_ops: tuple
        shared_ops: tuple
        experts: tuple  # raw (w13, s13, w2, s2)

    def _check(cond: bool, what: str, errors: list[str]) -> None:
        if not cond:
            errors.append(what)

    def _same(a: Any, b: Any) -> bool:
        if isinstance(a, tuple):
            return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=0.0)

    def _pack(tensors: dict[str, Any], world: int) -> _Weights | None:
        """The layer's operands, or None (with the reasons raised) for
        weights other than the kernel reads."""
        t = tensors
        errors: list[str] = []
        for name, value in _CONSTANTS.items():
            _check(_same(t["constants"][name], value), f"{name} != {value}", errors)
        fn, scale, base = t["hc_fn"], t["hc_scale"], t["hc_base"]
        H = t["norm"].shape[0]
        w13, s13, w2, s2 = t["shared"]
        inter = w13.shape[0] // 2
        try:
            dims = _dsv41_dims.Dims(hidden=H, inter=inter, world=world)
        except ValueError as exc:
            raise ValueError(str(exc)) from None
        _check(fn.dtype == torch.float32 and fn.shape == (24, 4 * H), "hc_fn", errors)
        _check(scale.dtype == torch.float32 and scale.shape == (3,), "hc_scale", errors)
        _check(base.dtype == torch.float32 and base.shape == (24,), "hc_base", errors)
        _check(t["norm"].dtype == torch.bfloat16, "norm dtype", errors)
        gate, bias = t["gate"], t["bias"]
        E = _dsv41_dims.EXPERTS
        _check(gate.dtype == torch.bfloat16 and gate.shape == (E, H), "router", errors)
        _check(bias.dtype == torch.float32 and bias.shape == (E,), "bias", errors)
        _check(
            w13.dtype == torch.float8_e4m3fn
            and w13.shape == (2 * inter, H)
            and s13.dtype == torch.uint8
            and s13.shape == (2 * inter, H // 32)
            and w2.dtype == torch.float8_e4m3fn
            and w2.shape == (H, inter)
            and s2.dtype == torch.uint8
            and s2.shape == (H, inter // 32),
            "shared expert layout",
            errors,
        )
        ex = t["experts"]
        rw13 = _extract_gluon_raw_w(ex.w13_weight_triton_tensor)
        rs13 = _extract_gluon_raw_s(ex.w13_precision_config.b_mx_scale)
        rw2 = _extract_gluon_raw_w(ex.w2_weight_triton_tensor)
        rs2 = _extract_gluon_raw_s(ex.w2_precision_config.b_mx_scale)
        shuffled = all(
            bool(getattr(w, "is_shuffled_for_gluon_dot", False))
            and int(getattr(w, "gluon_dot_block_k_pk", 0)) == 128
            and int(getattr(w, "gluon_dot_block_n", 0)) == 128
            for w in (rw13, rw2)
        )
        _check(shuffled, "routed experts not in the gdot128 layout", errors)
        _check(
            rw13.dtype == torch.uint8
            and rw13.shape[0] == E
            and rw13.shape[2] == 2 * inter
            and rw2.shape[0] == E
            and rw2.shape[2] == H
            and rs13.stride(-2) == 1
            and rs2.stride(-2) == 1,
            "routed expert shapes",
            errors,
        )
        for tensor in (fn, scale, base, t["norm"], gate, bias, w13, s13, w2, s2):
            _check(tensor.is_contiguous(), "a tensor is not contiguous", errors)
        if errors:
            raise ValueError("; ".join(sorted(set(errors))))
        return _Weights(
            dims=dims,
            hc=(fn, scale, base),
            norm_ops=(t["norm"],),
            router_ops=(gate, bias),
            shared_ops=(w13, s13, w2, s2),
            experts=(rw13, rs13, rw2, rs2),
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
        *, tensors: dict[str, Any], max_rows: int, world: int
    ) -> tuple[_Weights, int]:
        weights = _pack(tensors, world)
        # Every row count's plan lays the regions alike; the widest needs
        # the most rows of them.
        plan = _dsv41_layer.ffn_plan(weights.dims, max_rows, 1)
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
        *,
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
    ) -> None:
        rows = attn_part.shape[0]
        H = weights.dims.hidden
        if (
            attn_part.shape != (rows, H)
            or attn_part.dtype != torch.bfloat16
            or residual.shape != (rows, 4, H)
            or residual_out.shape != (rows, 4, H)
            or out.shape != (rows, H)
            or not all(
                t.is_contiguous()
                for t in (attn_part, residual, post, comb, pre, residual_out, out)
            )
        ):
            raise ValueError("deepseek_v41_ffn_decode: operands of the wrong shape")
        plan = _dsv41_layer.ffn_plan(weights.dims, rows, 1)
        fn, scale, base = weights.hc
        _dsv41_layer.launch_gluon_deepseek_v41_ffn_gfx950(
            plan,
            scratch=scratch,
            step=step,
            layer=layer_index,
            bases=bases,
            parity=parity,
            rank=rank,
            seam_ops=(
                attn_part.view(torch.int32),
                residual,
                post,
                comb,
                pre,
                fn,
                scale,
                base,
                residual_out,
                pre_out,
                post_out,
                comb_out,
            ),
            norm_ops=weights.norm_ops,
            router_ops=weights.router_ops,
            shared_ops=weights.shared_ops,
            expert_ops=_expert_ops(weights, out),
            trace_buf=None,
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
        *, weights: _Weights, rows: int, device: torch.device, rank: int
    ) -> None:
        H = weights.dims.hidden
        f32 = dict(dtype=torch.float32, device=device)
        part = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        res = torch.empty(rows, 4, H, dtype=torch.bfloat16, device=device)
        mix = torch.empty(rows, 4, **f32)
        comb = torch.empty(rows, 4, 4, **f32)
        plan = _dsv41_layer.ffn_plan(weights.dims, rows, 1)
        fn, scale, base = weights.hc
        scratch = torch.empty(16, dtype=torch.int64, device=device)
        compiled = _dsv41_layer.gluon_deepseek_v41_ffn_gfx950.warmup(
            scratch,
            torch.zeros(1, dtype=torch.int32, device=device),
            0,
            torch.zeros(weights.dims.world, dtype=torch.int64, device=device),
            0,
            (
                part.view(torch.int32),
                res,
                mix,
                comb,
                mix,
                fn,
                scale,
                base,
                res,
                mix,
                mix,
                comb,
            ),
            weights.norm_ops,
            weights.router_ops,
            weights.shared_ops,
            _expert_ops(weights, part),
            None,
            plan.key,
            rank,
            _dsv41_layer.RMS_EPS,
            _dsv41_layer.HC_EPS,
            num_warps=_dsv41_layer.NUM_WARPS,
            grid=(plan.grid,),
            **extern_compile_options(),
        )
        if compiled is not None:
            compiled._init_handles()
