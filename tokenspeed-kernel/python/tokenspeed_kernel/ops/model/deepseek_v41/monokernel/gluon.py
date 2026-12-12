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
    # The package defines its dataclasses before it imports this module.
    from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import CompressorWrite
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
        front as _dsv41_front,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        head as _dsv41_head,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        index as _dsv41_index,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        layer as _dsv41_layer,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        seam as _dsv41_seam,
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
        # The attention front's operands (wqkv, wqkv_s, q_norm, kv_norm, wqb,
        # wqb_s, cos_sin) and norm epsilons (q, kv), or None.
        front: tuple | None
        front_eps: tuple | None
        # An index source's indexer query operands (wqb, wqb_s, weights_proj)
        # and head weight scale, or None.
        index: tuple | None
        index_scale: float
        # A KV source's compressor (w, norm, wk, k_norm), its (ratio, eps,
        # k_eps), or None.
        compress: tuple | None
        compress_dims: tuple
        # The attention entry's mixes and norm (fn, scale, base, norm), or None.
        entry: tuple | None
        # The next layer's Engram (table, table_s, start, end, total, wkv,
        # wkv_s, qw, kw) and its epsilon, or None.
        engram: tuple | None
        engram_eps: float
        # The output projections (woa, wob, wob_s), or None.
        head: tuple | None

    @dataclass(frozen=True)
    class _IndexSelectionShape:
        """An ``IndexSelection``'s fields, for compiling ahead."""

        kind: str
        cache: torch.Tensor
        table: torch.Tensor
        visible: torch.Tensor
        candidates: torch.Tensor | None
        slot_table: torch.Tensor
        ratio: int
        slot_pages: int
        positions: torch.Tensor
        requests: torch.Tensor
        rows_out: torch.Tensor
        lens_out: torch.Tensor
        slots_out: torch.Tensor
        blocks_out: torch.Tensor
        block_lens: torch.Tensor
        group: int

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
            for tensor, like in zip(tail, (fn, scale, base, norm), strict=True):
                _require(
                    tensor.dtype == like.dtype
                    and tensor.shape == like.shape
                    and tensor.is_contiguous(),
                    "the next layer's attention boundary",
                )
        front, front_eps = _pack_front(t.get("front"), H, world)
        index, index_scale = _pack_index((t.get("front") or {}).get("index"), H)
        compress, compress_dims = _pack_compress(
            (t.get("front") or {}).get("compress"), H
        )
        engram, engram_eps = _pack_engram(t.get("engram"), H)
        entry = (t.get("front") or {}).get("entry")
        if entry is not None:
            entry = (entry["hc_fn"], entry["hc_scale"], entry["hc_base"], entry["norm"])
            for tensor, like in zip(entry, (fn, scale, base, norm), strict=True):
                _require(
                    tensor.dtype == like.dtype
                    and tensor.shape == like.shape
                    and tensor.is_contiguous(),
                    "the attention entry's mixes",
                )
        return _Weights(
            dims=_dsv41_dims.Dims(hidden=H, inter=inter, world=world),
            hc=(fn, scale, base),
            norm_ops=(norm,),
            router_ops=(gate, bias),
            shared_ops=(w13, s13, w2, s2),
            experts=(rw13, rs13, rw2, rs2),
            tail=tail,
            front=front,
            front_eps=front_eps,
            index=index,
            index_scale=index_scale,
            compress=compress,
            compress_dims=compress_dims,
            entry=entry,
            engram=engram,
            engram_eps=engram_eps,
            head=_pack_head(t.get("head"), H, world),
        )

    def _pack_front(front: dict | None, H: int, world: int):
        if front is None:
            return None, None
        e4m3, u8, bf16 = torch.float8_e4m3fn, torch.uint8, torch.bfloat16
        n = _dsv41_front.local_heads(world) * 512
        want = {
            "wqkv": (e4m3, (1792, H)),
            "wqkv_s": (u8, (1792, H // 32)),
            "q_norm": (bf16, (1280,)),
            "kv_norm": (bf16, (512,)),
            "wqb": (e4m3, (n, 1280)),
            "wqb_s": (u8, (n, 40)),
        }
        for name, (dtype, shape) in want.items():
            tensor = front[name]
            _require(
                tensor.dtype == dtype
                and tensor.shape == shape
                and tensor.is_contiguous(),
                f"attention front {name}",
            )
        cos_sin = front["cos_sin"]
        _require(
            cos_sin.dtype == torch.float32
            and cos_sin.shape[1] == 64
            and cos_sin.is_contiguous(),
            "attention front RoPE table",
        )
        ops = tuple(front[name] for name in want) + (cos_sin,)
        return ops, (front["q_eps"], front["kv_eps"])

    def _pack_index(index: dict | None, H: int):
        if index is None:
            return None, 0.0
        heads, dim = _dsv41_front.IQ_HEADS, _dsv41_front.IQ_DIM
        want = {
            "wqb": (torch.float8_e4m3fn, (heads * dim, 1280)),
            "wqb_s": (torch.uint8, (heads * dim, 40)),
            "wp": (torch.bfloat16, (heads, H)),
        }
        for name, (dtype, shape) in want.items():
            tensor = index[name]
            _require(
                tensor.dtype == dtype
                and tensor.shape == shape
                and tensor.is_contiguous(),
                f"indexer query {name}",
            )
        return tuple(index[name] for name in want), float(index["scale"])

    def _pack_compress(compress: dict | None, H: int):
        if compress is None:
            return None, (0, 0.0, 0.0)
        ratio = compress["ratio"]
        _require(ratio in (1, 2), "the compressor's ratio")
        bf16 = torch.bfloat16
        want = {
            "w": (bf16, (512 * ratio, H)),
            "norm": (bf16, (512,)),
            "wk": (bf16, (128, 512)),
            "k_norm": (bf16, (128,)),
        }
        for name, (dtype, shape) in want.items():
            tensor = compress[name]
            _require(
                tensor.dtype == dtype
                and tensor.shape == shape
                and tensor.is_contiguous(),
                f"compressor {name}",
            )
        return tuple(compress[name] for name in want), (
            ratio,
            float(compress["eps"]),
            float(compress["k_eps"]),
        )

    def _pack_engram(engram: dict | None, H: int):
        if engram is None:
            return None, 0.0
        table, table_s, wkv, wkv_s = (
            engram["table"],
            engram["table_s"],
            engram["wkv"],
            engram["wkv_s"],
        )
        _require(
            table.dtype == torch.float8_e4m3fn
            and table.shape[1] == 256
            and table.stride(1) == 1
            and table_s.dtype == torch.uint8
            and table_s.shape == (table.shape[0], 8)
            and table_s.stride(1) == 1
            and wkv.dtype == torch.float8_e4m3fn
            and wkv.shape == (5 * H, 6144)
            and wkv_s.dtype == torch.uint8
            and wkv_s.shape == (5 * H, 192)
            and wkv.is_contiguous()
            and wkv_s.is_contiguous(),
            "the Engram's table and wkv",
        )
        for name in ("qw", "kw"):
            _require(
                engram[name].dtype == torch.bfloat16
                and engram[name].shape == (4, H)
                and engram[name].is_contiguous(),
                f"the Engram's {name}",
            )
        return (
            table,
            table_s,
            engram["start"],
            engram["end"],
            engram["total"],
            wkv,
            wkv_s,
            engram["qw"],
            engram["kw"],
        ), float(engram["eps"])

    def _engram_ops(weights, inputs, residual_out, rows: int) -> tuple:
        """Return engram.EngramOps's fields for the next layer.

        ``engram.EngramOps``'s fields (its epsilon last) for the next
        layer's hash ids and row mask, with fresh scratch.
        """
        hashes, mask = inputs
        table, table_s, start, end, total, wkv, wkv_s, qw, kw = weights.engram
        _require(
            hashes.dtype == torch.int64
            and hashes.shape == (rows, 24)
            and hashes.stride(1) == 1
            and mask.dtype == torch.bool
            and mask.shape == (rows,),
            "the Engram's hash ids and mask",
        )
        return (
            hashes,
            hashes.stride(0),
            mask.view(torch.uint8),
            table.view(torch.uint8),
            table_s,
            table.stride(0),
            table_s.stride(0),
            start,
            end,
            total,
            wkv,
            wkv_s,
            qw,
            kw,
            residual_out,
            weights.engram_eps,
        )

    def _compress_ops(weights, comp, x, rows: int) -> tuple:
        """Return compress.CompressOps's fields for a CompressorWrite.

        ``compress.CompressOps``'s fields (its constants apart) for a
        ``CompressorWrite``, with fresh scratch.
        """
        ratio = weights.compress_dims[0]
        w, norm, wk, k_norm = weights.compress
        tail = comp.tail
        _require((tail is not None) == (ratio == 2), "the compressor tail")
        if tail is not None:
            _require(
                tail.dtype == torch.float32
                and tail.shape[1:] == (2, 2, 512)
                and tail.stride(3) == 1,
                "the compressor tail",
            )
        for cache, width in ((comp.glb, 288), (comp.idx, 68)):
            _require(
                cache.dtype == torch.uint8
                and cache.shape[1:] == (64, width)
                and cache.stride(1) == width
                and cache.stride(2) == 1,
                "a page-planar global cache",
            )
        _require(
            comp.table.dtype == torch.int32 and comp.table.stride(1) == 1,
            "the owner's block table",
        )
        for t in (
            comp.pair_positions,
            comp.pair_requests,
            comp.previous,
            comp.read_slots,
            comp.write_slots,
            comp.positions,
            comp.requests,
        ):
            _require(t.dtype == torch.int64 and t.shape == (rows,), "the pair plan")
        tail = tail if tail is not None else comp.glb
        return (
            x,
            w,
            norm,
            wk,
            k_norm,
            torch.empty(rows, 512 * ratio, dtype=torch.float32, device=x.device),
            comp.active.view(torch.uint8),
            comp.pair_positions,
            comp.pair_requests,
            comp.previous,
            comp.read_slots,
            comp.write_slots,
            tail,
            tail.stride(0) if ratio == 2 else 0,
            tail.stride(1) if ratio == 2 else 0,
            tail.stride(2) if ratio == 2 else 0,
            tail.shape[0] if ratio == 2 else 0,
            comp.positions,
            comp.requests,
            comp.table,
            comp.table.stride(0),
            comp.table.shape[0],
            comp.table.shape[1],
            comp.pages,
            comp.glb,
            comp.glb.stride(0),
            comp.idx,
            comp.idx.stride(0),
        )

    def _select_ops(select, index_out, rows: int) -> tuple[tuple, tuple]:
        """Return index.SelectOps's fields for an IndexSelection.

        ``index.SelectOps``'s fields (its constants apart) for an
        ``IndexSelection``, with fresh scratch.
        """
        _require(
            select.kind in ("full", "produce", "reindex")
            and (select.candidates is None) == (select.kind != "reindex"),
            "the selection's kind",
        )
        iq, iqs, iqw = index_out
        cache, table, visible = select.cache, select.table, select.visible
        _require(
            cache.dtype == torch.uint8
            and cache.shape[1:] == (64, 68)
            and cache.stride(1) == 68
            and cache.stride(2) == 1
            and table.dtype == torch.int32
            and table.shape[0] == rows
            and table.stride(1) == 1
            and visible.dtype == torch.int32
            and visible.shape == (rows,)
            and visible.is_contiguous()
            and select.slot_table.dtype == torch.int32
            and select.slot_table.stride(1) == 1,
            "the selection's geometry",
        )
        # The selection picks index.TOPK rows a query row.
        topk = int(_dsv41_index.TOPK)
        _require(
            select.rows_out.dtype == torch.int32
            and select.rows_out.shape == (rows, topk)
            and select.rows_out.is_contiguous()
            and select.slots_out.dtype == torch.int32
            and select.slots_out.shape == (rows, topk)
            and select.slots_out.is_contiguous()
            and select.lens_out.dtype == torch.int32
            and select.lens_out.shape == (rows,),
            "the selection's outputs",
        )
        device = iq.device
        f32 = {"dtype": torch.float32, "device": device}
        i32 = {"dtype": torch.int32, "device": device}
        cand = select.candidates
        if cand is not None:
            _require(
                cand.dtype == torch.int32
                and cand.shape[0] == rows
                and cand.stride(1) == 1,
                "the candidate blocks",
            )
            width = cand.shape[1] * 8
        else:
            width = table.shape[1] * 64
        c = _dsv41_index.chunks(rows)
        produce = select.kind == "produce"
        blocks = select.blocks_out
        ops = (
            iq,
            iqs.view(torch.uint8),
            iqw,
            cache,
            cache.stride(0),
            cache.shape[0],
            table,
            table.stride(0),
            table.shape[1],
            visible,
            cand if cand is not None else table,
            cand.stride(0) if cand is not None else 0,
            torch.empty(rows, width, **f32),
            width,
            torch.empty(rows, c * 512, **f32),
            torch.empty(rows, c * 512, **i32),
            torch.empty(rows, c, **f32),
            torch.empty(rows * c, 512, **i32),
            torch.empty(rows * c, **i32),
            select.rows_out,
            select.lens_out,
            select.slots_out,
            select.positions,
            select.requests,
            select.slot_table,
            select.slot_table.stride(0),
            select.slot_table.shape[0],
            select.slot_table.shape[1],
            select.slot_pages,
            torch.empty(rows, width // 8 if produce else 1, **f32),
            torch.empty(rows, **i32),
            blocks,
            select.block_lens,
            blocks.shape[1],
        )
        return ops, (cand.shape[1] if cand is not None else -1, select.ratio)

    def _pack_head(head: dict | None, H: int, world: int):
        if head is None:
            return None
        g = _dsv41_head.groups(world)
        woa, wob, wob_s = head["woa"], head["wob"], head["wob_s"]
        _require(
            woa.dtype == torch.bfloat16
            and woa.shape == (g, 1024, 4096)
            and wob.dtype == torch.float8_e4m3fn
            and wob.shape == (H, g * 1024)
            and wob_s.dtype == torch.uint8
            and wob_s.shape == (H, g * 32)
            and all(t.is_contiguous() for t in (woa, wob, wob_s)),
            "output projections",
        )
        return (woa, wob, wob_s)

    def _core_ops(core: tuple) -> tuple[tuple, tuple[int, int]]:
        """Return core.CoreOps's fields and the core's widths.

        ``core.CoreOps``'s fields (its constants last) from the attention
        core's operands, and the core's (window, top-k) widths.
        """
        q, swa, swa_slots, swa_lens, glb, glb_slots, glb_lens = core[:7]
        sink, positions, rope, scale = core[7:]
        rows, heads = q.shape[:2]
        _require(
            q.dtype == torch.bfloat16 and q.shape[2] == 512 and q.is_contiguous(),
            "the rotated query",
        )
        for cache, width in ((swa, 528), (glb, 288)):
            _require(
                cache.dtype == torch.uint8
                and cache.shape[1:] == (64, width)
                and cache.stride(1) == width
                and cache.stride(2) == 1
                and cache.stride(0) % 16 == 0,
                "a page-planar KV cache",
            )
        for slots, lens in ((swa_slots, swa_lens), (glb_slots, glb_lens)):
            _require(
                slots.dtype == torch.int32
                and slots.shape[0] == rows
                and slots.is_contiguous()
                and lens.dtype == torch.int32
                and lens.shape == (rows,),
                "the attention core's slots",
            )
        _require(
            sink.dtype == torch.float32 and sink.shape[0] >= heads, "attention sink"
        )
        _require(
            rope.dtype == torch.float32
            and rope.shape[1] == 64
            and rope.is_contiguous()
            and positions.shape == (rows,),
            "the inverse RoPE table",
        )
        widths = (swa_slots.shape[1], glb_slots.shape[1])
        ops = (
            q,
            swa,
            swa.stride(0),
            swa.shape[0] * 64,
            swa_slots,
            swa_lens,
            glb,
            glb.stride(0),
            glb.shape[0] * 64,
            glb_slots,
            glb_lens,
            sink,
            positions,
            rope,
            *widths,
            float(scale),
        )
        return ops, widths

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
    ) -> tuple[_Weights, int, int, int]:
        """Check and pack a layer's FFN weights for the gfx950 launch.

        Args:
            tensors: The layer's weights by role (see prepare_deepseek_v41_ffn).
            max_rows: The most token rows a launch will serve.
            world: Ranks of the tensor-parallel group.

        Returns:
            The packed weights (the weights are referenced, not copied), the
            int64 mailbox pairs the widest FFN launch needs, those of the
            widest attention front (0 without one), and the most rows of a
            launch that writes the next layer's Engram.

        Raises:
            ValueError: A weight or model constant does not match the kernel.
        """
        weights = _pack(tensors, world)
        # Every row count lays the mailbox out alike; the widest needs the most.
        proj = weights.head is not None
        plan = _dsv41_layer.ffn_plan(
            weights.dims, max_rows, 1, weights.tail is not None, proj, None, False
        )
        # Every FFN plan lays the mailbox out alike (``ffn_plan``).
        front_pairs = 0
        if weights.front is not None:
            # An index source's front has the selection's regions too.
            front_pairs = _dsv41_layer.front_plan(
                weights.dims,
                max_rows,
                1,
                "produce" if weights.index is not None else None,
                weights.compress_dims[0],
                weights.entry is not None,
                False,
            ).scratch_pairs
        return weights, plan.scratch_pairs, front_pairs, _dsv41_layer.ENGRAM_MAX_ROWS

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
        proj: bool,
        core: tuple | None,
        tail_outputs: tuple | None = None,
        engram: tuple | None = None,
    ) -> None:
        """Launch the FFN half of one layer for one decode step on this rank.

        The arguments are those of deepseek_v41_ffn_decode, with the packed
        weights in place of the layer. The launch writes residual_out,
        pre_out, post_out, comb_out and out (or, with tail_outputs, the next
        layer's attention boundary), and it exchanges partials with the other
        ranks through scratch. With proj, attn_part is the attention output
        and the launch runs wo_a and wo_b first; with core as well, the
        launch starts with the attention core from the rotated query.
        """
        tail = tail_outputs is not None
        _require(not tail or weights.tail is not None, "no next layer's boundary")
        _require(not proj or weights.head is not None, "no output projections")
        _require(core is None or proj, "the attention core feeds the projections")
        core_ops = None
        widths = None
        if core is not None:
            core_ops, widths = _core_ops(core)
        _require(
            engram is None or (tail and weights.engram is not None),
            "the next layer's Engram write",
        )
        plan = _dsv41_layer.ffn_plan(
            weights.dims,
            attn_part.shape[0],
            1,
            tail,
            proj=proj,
            core_widths=widths,
            engram_tail=engram is not None,
        )
        head_ops = None
        if proj:
            head_ops = (attn_part, attn_part.stride(0), *weights.head)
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
            head_ops=head_ops,
            core_ops=core_ops,
            engram_ops=(
                None
                if engram is None
                else _engram_ops(weights, engram, residual_out, attn_part.shape[0])
            ),
        )

    @register_kernel(
        "monokernel",
        "deepseek_v41_front_decode",
        name="gluon_deepseek_v41_front_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_deepseek_v41_front_gfx950(
        weights: _Weights,
        x8: torch.Tensor,
        x8s: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        swa: torch.Tensor,
        q_out: torch.Tensor,
        qc_out: torch.Tensor,
        qs_out: torch.Tensor,
        scratch: torch.Tensor,
        step: torch.Tensor,
        layer_index: int,
        x: torch.Tensor | None,
        index_out: tuple | None,
        select: Any,
        compress: Any,
        entry: tuple | None,
        mixes: tuple | None,
    ) -> None:
        """Launch one layer's attention front for one decode step.

        Launch one layer's attention front for one decode step on this
        rank: the rotated query to q_out, its normed latent's E4M3 codes and
        exponents to qc_out and qs_out, and the rows' SWA records into swa;
        with index_out, the indexer's packed query and head weights from the
        BF16 input x, and the select's top-k selection; with entry, x8 and
        x8s (and x) from the residual streams first. The arguments are those
        of deepseek_v41_front_decode, with the packed weights in place of the
        layer.
        """
        _require(entry is None or weights.entry is not None, "no attention entry")
        _require(weights.front is not None, "no attention front")
        _require(index_out is None or weights.index is not None, "no indexer query")
        _require(
            (index_out is None) == (select is None), "an indexer query and selection"
        )
        _require(
            (compress is None) == (weights.compress is None or select is None),
            "a KV source's compressor write",
        )
        wqkv, wqkv_s, q_norm, kv_norm, wqb, wqb_s, cos_sin = weights.front
        rows = x8.shape[0]
        chain = 1 if select is None or rows % select.group else select.group
        plan = _dsv41_layer.front_plan(
            weights.dims,
            rows,
            chain,
            None if select is None else select.kind,
            0 if compress is None else weights.compress_dims[0],
            entry is not None,
            mixes is not None,
        )
        index_ops = None
        select_ops, select_dims = None, (-1, 1)
        compress_ops = None
        entry_ops = None
        if mixes is not None:
            hc_scale, hc_base, pre_out, post_out, comb_out, mix_part = mixes
            f32 = (hc_scale, hc_base, pre_out, post_out, comb_out, mix_part)
            # fmx reads the join partials [rows, H / 32 seam tasks, SP].
            parts = rows * (weights.dims.hidden // 32) * int(_dsv41_seam.SP)
            _require(
                all(t.dtype == torch.float32 and t.is_contiguous() for t in f32)
                and hc_scale.shape == (3,)
                and hc_base.shape == (24,)
                and pre_out.shape == (rows, 4)
                and post_out.shape == (rows, 4)
                and comb_out.shape == (rows, 4, 4)
                and mix_part.numel() >= parts,
                "the attention mixes' operands",
            )
        if entry is not None:
            res, pre_in, pre_out, post_out, comb_out, x_out = entry
            H = weights.dims.hidden
            _require(
                res.dtype == torch.bfloat16
                and res.shape == (rows, 4, H)
                and pre_in.shape == (rows, 4)
                and x_out.shape == (rows, H)
                and all(
                    t.is_contiguous()
                    for t in (res, pre_in, pre_out, post_out, comb_out, x_out)
                ),
                "the attention entry's operands",
            )
            entry_ops = (
                res,
                pre_in,
                *weights.entry,
                pre_out,
                post_out,
                comb_out,
                x_out,
                x8,
                x8s,
            )
        if index_out is not None:
            iq, iqs, iqw = index_out
            _require(
                x.dtype == torch.bfloat16
                and x.shape == x8.shape
                and x.is_contiguous()
                and iq.shape == (rows, 32, 64)
                and iq.dtype == torch.uint8
                and iqs.shape == (rows, 32)
                and iqs.dtype == torch.int32
                and iqw.shape == (rows, 32)
                and iqw.dtype == torch.float32
                and all(t.is_contiguous() for t in index_out),
                "the indexer query's operands",
            )
            index_ops = (x, *weights.index, iq, iqs.view(torch.uint8), iqw)
            select_ops, select_dims = _select_ops(select, index_out, rows)
            if compress is not None:
                compress_ops = _compress_ops(weights, compress, x, rows)
        _dsv41_layer.launch_gluon_deepseek_v41_front_gfx950(
            plan,
            scratch,
            step,
            layer_index,
            (
                x8,
                x8s,
                wqkv,
                wqkv_s,
                q_norm,
                kv_norm,
                wqb,
                wqb_s,
                positions,
                cos_sin,
                slots,
                swa,
                q_out,
                qc_out,
                qs_out,
            ),
            index_ops,
            select_ops,
            compress_ops,
            entry_ops,
            swa.stride(0),
            swa.shape[0],
            *weights.front_eps,
            weights.index_scale,
            select_dims,
            weights.compress_dims,
            None,
            mixes,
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
        weights: _Weights,
        rows: int,
        device: torch.device,
        rank: int,
        tail: bool,
        proj: bool,
        core_widths: tuple[int, int] | None,
        engram_tail: bool,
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
            proj: Whether the launch starts from the attention output.
            core_widths: The attention core's (window, top-k) widths, for a
                launch that starts from the rotated query; else None.
            engram_tail: Whether the launch writes the next layer's Engram
                before its boundary (needs ``tail``, a layer packed with
                ``engram`` and at most ``_dsv41_layer.ENGRAM_MAX_ROWS``
                rows); False for every other launch.
        """
        H = weights.dims.hidden
        part = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        res = torch.empty(rows, 4, H, dtype=torch.bfloat16, device=device)
        mix = torch.empty(rows, 4, dtype=torch.float32, device=device)
        comb = torch.empty(rows, 4, 4, dtype=torch.float32, device=device)
        plan = _dsv41_layer.ffn_plan(
            weights.dims,
            rows,
            1,
            tail,
            proj=proj,
            core_widths=core_widths,
            engram_tail=engram_tail,
        )
        seam_ops = _seam_ops(weights, part, res, mix, comb, mix, (res, mix, mix, comb))
        core_ops, core_dims = (torch.empty(16, dtype=torch.int64, device=device),), (
            0,
            0,
            0.0,
        )
        if core_widths is not None:
            # Placeholders that specialize as the serving operands do: the
            # caches' page strides and capacities are multiples of 16.
            heads = _dsv41_front.local_heads(weights.dims.world)
            i32 = {"dtype": torch.int32, "device": device}
            swa = torch.empty(1, 64, 528, dtype=torch.uint8, device=device)
            glb = torch.empty(1, 64, 288, dtype=torch.uint8, device=device)
            f32 = torch.empty(64, 64, dtype=torch.float32, device=device)
            core_ops, _ = _core_ops(
                (
                    torch.empty(rows, heads, 512, dtype=torch.bfloat16, device=device),
                    swa,
                    torch.empty(rows, core_widths[0], **i32),
                    torch.empty(rows, **i32),
                    glb,
                    torch.empty(rows, core_widths[1], **i32),
                    torch.empty(rows, **i32),
                    f32[0],
                    torch.empty(rows, dtype=torch.int64, device=device),
                    f32,
                    512**-0.5,
                )
            )
            core_ops, core_dims = core_ops[:-3], core_ops[-3:]
        head_ops = _dsv41_layer.unread_head_ops(seam_ops)
        if proj:
            heads = _dsv41_front.local_heads(weights.dims.world)
            attn = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device=device)
            head_ops = (attn, attn.stride(0), *weights.head)
        if tail:
            fn, scale, base = weights.hc
            tail_ops = (
                *(res, fn, scale, base, weights.norm_ops[0], res, mix, mix, comb),
                part,
                torch.empty(rows, H, dtype=torch.float8_e4m3fn, device=device),
                torch.empty(rows, H // 32, dtype=torch.uint8, device=device),
                part,
                torch.empty(rows * (H // 32) * 26, dtype=torch.float32, device=device),
            )
        else:
            tail_ops = _dsv41_layer.unread_tail_ops(seam_ops, weights.norm_ops)
        engram_ops, engram_eps = (
            torch.empty(16, dtype=torch.int64, device=device),
        ), 0.0
        if engram_tail:
            _require(tail and weights.engram is not None, "no next layer's Engram")
            engram_ops = _engram_ops(
                weights,
                (
                    torch.empty(rows, 24, dtype=torch.int64, device=device),
                    torch.empty(rows, dtype=torch.bool, device=device),
                ),
                res,
                rows,
            )
            engram_ops, engram_eps = engram_ops[:-1], engram_ops[-1]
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
            head_ops,
            core_ops,
            engram_ops,
            None,
            plan.key,
            rank,
            _dsv41_layer.RMS_EPS,
            _dsv41_layer.HC_EPS,
            core_dims,
            engram_eps,
            num_warps=_dsv41_layer.NUM_WARPS,
            **extern_compile_options(),
        )

    @register_kernel(
        "monokernel",
        "deepseek_v41_front_compile",
        name="gluon_deepseek_v41_front_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_deepseek_v41_front_compile_gfx950(
        weights: _Weights,
        rows: int,
        device: torch.device,
        select: str | None,
        select_shapes: tuple[int, ...],
        entered: bool,
        mixes: bool,
    ) -> None:
        """Compile the attention front for rows token rows without running it.

        Args:
            weights: The packed weights from the prepare entry point.
            rows: The launch's token rows.
            device: The device to compile for.
            select: None, or the selection kind the front runs.
            select_shapes: With select, the index table's pages, the
                candidate blocks a Reindex row, the candidate capacity, the
                global cache's ratio and the group: the rows of a request
                (1 for decode, k + 1 for a verify of k; the selection's
                IndexSelection.group). The plan chains the rows by the group
                when it divides rows, else row by row (chain 1).
            entered: Whether the front starts from the residual streams.
            mixes: Whether the front computes the layer's attention mixes
                from the previous launch's join partials first.
        """
        _require(not entered or weights.entry is not None, "no attention entry")
        index = select is not None
        _require(not index or weights.index is not None, "no indexer query")
        H = weights.dims.hidden
        heads = _dsv41_front.local_heads(weights.dims.world)
        x8 = torch.empty(rows, H, dtype=torch.float8_e4m3fn, device=device)
        x8s = torch.empty(rows, H // 32, dtype=torch.uint8, device=device)
        rows_i64 = torch.empty(rows, dtype=torch.int64, device=device)
        swa = torch.empty(1, 64, 528, dtype=torch.uint8, device=device)
        wqkv, wqkv_s, q_norm, kv_norm, wqb, wqb_s, cos_sin = weights.front
        c_ratio = weights.compress_dims[0] if index else 0
        group = select_shapes[4] if index else 1
        chain = 1 if rows % group else group
        plan = _dsv41_layer.front_plan(
            weights.dims, rows, chain, select, c_ratio, entered, mixes
        )
        index_ops = (torch.empty(16, dtype=torch.int64, device=device),)
        select_ops, select_dims = index_ops, (-1, 1)
        compress_ops = index_ops
        if index:
            u8 = {"dtype": torch.uint8, "device": device}
            i32 = {"dtype": torch.int32, "device": device}
            f32 = {"dtype": torch.float32, "device": device}
            index_out = (
                torch.empty(rows, 32, 64, **u8),
                torch.empty(rows, 32, **i32),
                torch.empty(rows, 32, dtype=torch.float32, device=device),
            )
            index_ops = (
                torch.empty(rows, H, dtype=torch.bfloat16, device=device),
                *weights.index,
                index_out[0],
                index_out[1].view(torch.uint8),
                index_out[2],
            )
            # Placeholders that specialize as the serving operands do.
            pages, cand_blocks, capacity, ratio, group = select_shapes
            produce = select == "produce"
            select_ops, select_dims = _select_ops(
                _IndexSelectionShape(
                    kind=select,
                    cache=torch.empty(32, 64, 68, **u8),
                    table=torch.empty(rows, pages, **i32),
                    visible=torch.empty(rows, **i32),
                    candidates=(
                        torch.empty(rows, cand_blocks, **i32)
                        if select == "reindex"
                        else None
                    ),
                    slot_table=torch.empty(48, pages, **i32),
                    ratio=ratio,
                    slot_pages=33,
                    positions=rows_i64,
                    requests=rows_i64,
                    rows_out=torch.empty(rows, 512, **i32),
                    lens_out=torch.empty(rows, **i32),
                    slots_out=torch.empty(rows, 512, **i32),
                    blocks_out=torch.empty(rows, capacity if produce else 0, **i32),
                    block_lens=torch.empty(rows, **i32),
                    group=group,
                ),
                index_out,
                rows,
            )
            if c_ratio:
                i64 = {"dtype": torch.int64, "device": device}
                pairs = [torch.empty(rows, **i64) for _ in range(7)]
                compress_ops = _compress_ops(
                    weights,
                    CompressorWrite(
                        active=torch.empty(rows, dtype=torch.bool, device=device),
                        pair_positions=pairs[0],
                        pair_requests=pairs[1],
                        previous=pairs[2],
                        read_slots=pairs[3],
                        write_slots=pairs[4],
                        tail=(
                            torch.empty(32, 2, 2, 512, **f32) if c_ratio == 2 else None
                        ),
                        positions=pairs[5],
                        requests=pairs[6],
                        table=torch.empty(48, pages, **i32),
                        pages=33,
                        glb=torch.empty(32, 64, 288, **u8),
                        idx=torch.empty(32, 64, 68, **u8),
                    ),
                    index_ops[0],
                    rows,
                )
        entry_ops = (torch.empty(16, dtype=torch.int64, device=device),)
        if entered:
            f32 = {"dtype": torch.float32, "device": device}
            entry_ops = (
                torch.empty(rows, 4, H, dtype=torch.bfloat16, device=device),
                torch.empty(rows, 4, **f32),
                *weights.entry,
                torch.empty(rows, 4, **f32),
                torch.empty(rows, 4, **f32),
                torch.empty(rows, 4, 4, **f32),
                torch.empty(rows, H, dtype=torch.bfloat16, device=device),
                x8,
                x8s,
            )
        compile_ahead(
            _dsv41_layer.gluon_deepseek_v41_front_gfx950,
            torch.empty(16, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            0,
            (
                x8,
                x8s,
                wqkv,
                wqkv_s,
                q_norm,
                kv_norm,
                wqb,
                wqb_s,
                rows_i64,
                cos_sin,
                rows_i64,
                swa,
                torch.empty(rows, heads, 512, dtype=torch.bfloat16, device=device),
                torch.empty(rows, 1280, dtype=torch.float8_e4m3fn, device=device),
                torch.empty(rows, 40, dtype=torch.uint8, device=device),
            ),
            index_ops,
            select_ops,
            compress_ops,
            entry_ops,
            (
                (
                    *(torch.empty(24, dtype=torch.float32, device=device),) * 2,
                    *(torch.empty(rows, 16, dtype=torch.float32, device=device),) * 3,
                    torch.empty(
                        rows * (H // 32) * 26, dtype=torch.float32, device=device
                    ),
                )
                if mixes
                else index_ops
            ),
            swa.stride(0),
            swa.shape[0],
            None,
            plan.key,
            *weights.front_eps,
            weights.index_scale,
            select_dims,
            weights.compress_dims,
            num_warps=_dsv41_layer.NUM_WARPS,
            **extern_compile_options(),
        )
