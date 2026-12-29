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
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused._common import (
        _extract_gluon_raw_s,
        _extract_gluon_raw_w,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        context as _dsv41_context,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        dims as _dsv41_dims,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        embed as _dsv41_embed,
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
        plain as _dsv41_plain,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        seam as _dsv41_seam,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (
        walk as _dsv41_walk,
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
        "hash_routing": False,
    }
    # The routed experts and the routes a row: the target's, or its DSpark
    # draft's.
    _ROUTING = ((_dsv41_dims.EXPERTS, _dsv41_dims.TOP_K), (128, 3))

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
        # The output projections (woa E4M3 codes and UE8M0 exponents, wob,
        # wob_s), or None.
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
        split: bool = False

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
        E = gate.shape[0]
        top_k = t["constants"]["top_k"]
        _require((E, top_k) in _ROUTING, f"{E} routed experts, top {top_k}")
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
        front, front_eps = _pack_front(t.get("front"), H, world)
        index, index_scale = _pack_index((t.get("front") or {}).get("index"), H)
        compress, compress_dims = _pack_compress(
            (t.get("front") or {}).get("compress"), H
        )
        engram, engram_eps = _pack_engram(t.get("engram"), H)
        entry = (t.get("front") or {}).get("entry")
        if entry is not None:
            entry = (entry["hc_fn"], entry["hc_scale"], entry["hc_base"], entry["norm"])
            for tensor, like in zip(entry, (fn, scale, base, norm)):
                _require(
                    tensor.dtype == like.dtype
                    and tensor.shape == like.shape
                    and tensor.is_contiguous(),
                    "the attention entry's mixes",
                )
        return _Weights(
            dims=_dsv41_dims.Dims(
                hidden=H, inter=inter, world=world, experts=E, top_k=top_k
            ),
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
            # cpj's K split planes (compress.KSPLIT).
            torch.empty(5 * rows, 512 * ratio, dtype=torch.float32, device=x.device),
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

    def _select_ops(
        select, index_out, rows: int, own: int | None = None
    ) -> tuple[tuple, tuple]:
        """Return index.SelectOps's fields for an IndexSelection.

        ``index.SelectOps``'s fields (its constants apart) for an
        ``IndexSelection``, with fresh scratch. ``own``: the rows a rank
        selects (the rows a chunk count, ``index.chunks``, comes from;
        ``rows`` when None).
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
        c = _dsv41_index.chunks(rows if own is None else own)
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
        return (*_e4m3_groups(woa), wob, wob_s)

    def _e4m3_groups(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return BF16 ``w [..., K]`` as E4M3 codes and UE8M0 exponents.

        Group-32 E4M3 codes ``[..., K]`` and UE8M0 exponents ``[..., K /
        32]`` of BF16 ``w`` that dequantize to it exactly: a group's
        exponent is the smallest whose scale brings the group's largest
        magnitude within 448. A checkpoint's FP8 weights, dequantized by
        power-of-two scales, come back exactly.

        Raises:
            ValueError: A weight is no E4M3 code times its group's scale.
        """
        x = w.float().view(*w.shape[:-1], w.shape[-1] // 32, 32)
        amax = x.abs().amax(dim=-1)
        bits = (amax / 448.0).view(torch.int32)
        e = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        e = torch.where(amax > 0, e, torch.full_like(e, 127))
        scale = (e << 23).view(torch.float32)
        codes = (x / scale[..., None]).to(torch.float8_e4m3fn)
        _require(
            torch.equal((codes.float() * scale[..., None]).bfloat16(), w.view_as(x)),
            "wo_a's BF16 weights are not E4M3 codes of group-32 power-of-two scales",
        )
        return codes.view(w.shape).contiguous(), e.to(torch.uint8).contiguous()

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

    def _ffn_args(
        weights: _Weights,
        attn_part: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        outs: tuple,
        out: torch.Tensor,
        proj: bool,
        core: tuple | None,
        tail_outputs: tuple | None,
        engram: tuple | None,
    ) -> tuple[tuple, Any]:
        """Check a launch's FFN operands.

        Returns the FFN plan's (tail, core widths, Engram tail) and the
        launch's ``FfnArgs``; ``outs`` are residual_out, pre_out, post_out
        and comb_out.
        """
        tail = tail_outputs is not None
        _require(not tail or weights.tail is not None, "no next layer's boundary")
        _require(not proj or weights.head is not None, "no output projections")
        _require(core is None or proj, "the attention core feeds the projections")
        _require(
            engram is None or (tail and weights.engram is not None),
            "the next layer's Engram write",
        )
        core_ops = None
        widths = None
        if core is not None:
            core_ops, widths = _core_ops(core)
        head_ops = None
        if proj:
            head_ops = (attn_part, attn_part.stride(0), *weights.head)
        residual_out = outs[0]
        args = _dsv41_layer.FfnArgs(
            _seam_ops(weights, attn_part, residual, post, comb, pre, outs),
            weights.norm_ops,
            weights.router_ops,
            weights.shared_ops,
            _expert_ops(weights, out),
            _tail_ops(weights, residual_out, tail_outputs) if tail else None,
            head_ops,
            core_ops,
            (
                None
                if engram is None
                else _engram_ops(weights, engram, residual_out, attn_part.shape[0])
            ),
        )
        return (tail, widths, engram is not None), args

    def _front_args(
        weights: _Weights,
        x8: torch.Tensor,
        x8s: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        swa: torch.Tensor,
        q_out: torch.Tensor,
        qc_out: torch.Tensor,
        qs_out: torch.Tensor,
        x: torch.Tensor | None,
        index_out: tuple | None,
        select: Any,
        compress: Any,
        entry: tuple | None,
        mixes: tuple | None,
        swa_null_page: bool = True,
    ) -> tuple[tuple, Any]:
        """Check a launch's front operands.

        Returns the front plan's (chain, selection kind, compressor ratio,
        entered, mixes) and the launch's ``FrontArgs``.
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
            # A split selection's rank selects its requests' rows: its
            # chunks a row are those of that count (index.stages).
            owners = (
                _dsv41_index.split_owners(rows, chain, weights.dims.world)
                if select.split
                else 1
            )
            select_ops, select_dims = _select_ops(
                select, index_out, rows, rows // owners
            )
            if compress is not None:
                compress_ops = _compress_ops(weights, compress, x, rows)
        plan_args = (
            chain,
            None if select is None else select.kind,
            0 if compress is None else weights.compress_dims[0],
            entry is not None,
            mixes is not None,
        )
        args = _dsv41_layer.FrontArgs(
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
            swa.stride(0),
            swa.shape[0] if swa_null_page else -swa.shape[0],
            *weights.front_eps,
            index_ops,
            select_ops,
            compress_ops,
            entry_ops,
            mixes,
            weights.index_scale,
            select_dims,
            weights.compress_dims,
        )
        return plan_args, args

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
    ) -> tuple[_Weights, int, int]:
        """Check and pack a layer's weights for the gfx950 launches.

        Args:
            tensors: The layer's weights by role (see prepare_deepseek_v41_ffn).
            max_rows: The most token rows a launch will serve.
            world: Ranks of the tensor-parallel group.

        Returns:
            The packed weights (the weights are referenced, not copied), the
            int64 mailbox pairs the widest launch needs, and the most rows
            of a launch that writes the next layer's Engram.

        Raises:
            ValueError: A weight or model constant does not match the kernel.
        """
        weights = _pack(tensors, world)
        # Every plan lays the mailbox out alike (``ffn_plan``, also a
        # layer's); the widest needs the most.
        proj = weights.head is not None
        plan = _dsv41_layer.ffn_plan(
            weights.dims, max_rows, 1, weights.tail is not None, proj, None, False
        )
        return weights, plan.scratch_pairs, _dsv41_layer.ENGRAM_MAX_ROWS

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
        warmup: bool = False,
    ) -> None:
        """Launch the FFN half of one layer for one decode step on this rank.

        The arguments are those of deepseek_v41_ffn_decode, with the packed
        weights in place of the layer. The launch writes residual_out,
        pre_out, post_out, comb_out and out (or, with tail_outputs, the next
        layer's attention boundary), and it exchanges partials with the other
        ranks through scratch. With proj, attn_part is the attention output
        and the launch runs wo_a and wo_b first; with core as well, the
        launch starts with the attention core from the rotated query. With
        warmup, it only compiles and loads the launch's binary.
        """
        (tail, widths, engram_tail), args = _ffn_args(
            weights,
            attn_part,
            residual,
            post,
            comb,
            pre,
            (residual_out, pre_out, post_out, comb_out),
            out,
            proj,
            core,
            tail_outputs,
            engram,
        )
        plan = _dsv41_layer.ffn_plan(
            weights.dims,
            attn_part.shape[0],
            1,
            tail,
            proj=proj,
            core_widths=widths,
            engram_tail=engram_tail,
        )
        _dsv41_layer.launch_gluon_deepseek_v41_layer_gfx950(
            plan,
            scratch,
            step,
            layer_index,
            bases,
            parity,
            rank,
            None,
            args,
            None,
            warmup,
        )

    @register_kernel(
        "monokernel",
        "deepseek_v41_layer_decode",
        name="gluon_deepseek_v41_layer_decode_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_deepseek_v41_layer_decode_gfx950(
        weights: _Weights,
        x8: torch.Tensor,
        x8s: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        swa: torch.Tensor,
        q_out: torch.Tensor,
        qc_out: torch.Tensor,
        qs_out: torch.Tensor,
        x: torch.Tensor | None,
        index_out: tuple | None,
        select: Any,
        compress: Any,
        entry: tuple | None,
        mixes: tuple | None,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        residual_out: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        out: torch.Tensor,
        core: tuple,
        scratch: torch.Tensor,
        step: torch.Tensor,
        layer_index: int,
        parity: int,
        bases: torch.Tensor,
        rank: int,
        tail_outputs: tuple | None = None,
        engram: tuple | None = None,
        warmup: bool = False,
        fold: tuple[bool, bool] = (False, False),
        swa_null_page: bool = True,
        token: tuple[bool, bool, int] = (False, False, 0),
        advance: bool = False,
    ) -> bool:
        """Launch one decoder layer for one decode step on this rank.

        The arguments are those of deepseek_v41_layer_decode, with the
        packed weights in place of the layer: the front's, then the FFN
        launch's from the rotated query (q_out, core's first operand). With
        warmup, it only compiles and loads the launch's binary.
        """
        _require(
            core[0].data_ptr() == q_out.data_ptr(),
            "the attention core reads the front's rotated query",
        )
        (chain, kind, ratio, entered, with_mixes), front_args = _front_args(
            weights,
            x8,
            x8s,
            positions,
            slots,
            swa,
            q_out,
            qc_out,
            qs_out,
            x,
            index_out,
            select,
            compress,
            entry,
            mixes,
            swa_null_page,
        )
        (tail, widths, engram_tail), ffn_args = _ffn_args(
            weights,
            q_out,
            residual,
            post,
            comb,
            pre,
            (residual_out, pre_out, post_out, comb_out),
            out,
            True,
            core,
            tail_outputs,
            engram,
        )
        plan = _dsv41_layer.layer_plan(
            weights.dims,
            q_out.shape[0],
            chain,
            kind,
            ratio,
            entered,
            with_mixes,
            tail,
            engram_tail,
            widths,
            select is not None and select.split,
            *token,
        )
        # A plain layer (no selection, compressor, entry or Engram write; the
        # next boundary in the launch) runs the plain layer's own kernel.
        plain = kind is None and ratio == 0 and not entered and tail and not engram_tail
        if any(fold):
            # An entered launch folds out only (its front starts from the
            # residual, not a folded boundary).
            _require(
                not engram_tail and not (entered and fold[0]) and (tail or not fold[1]),
                "an Engram-writing launch does not fold its attention norm, "
                "nor an entered one in",
            )
            plan = _dsv41_layer.fold_plan(plan, *fold)
        # A plain layer's launch moves the step on as it ends.
        advanced = advance and plain
        if advanced:
            plan = _dsv41_layer.advance_plan(plan)
        _dsv41_layer.launch_gluon_deepseek_v41_layer_gfx950(
            plan,
            scratch,
            step,
            layer_index,
            bases,
            parity,
            rank,
            front_args,
            ffn_args,
            None,
            warmup,
            _dsv41_plain.gluon_deepseek_v41_plain_gfx950 if plain else None,
        )
        return advanced

    def _ffn_placeholders(weights: _Weights, rows: int, device, tail, engram_tail):
        """Placeholder FFN operands of a launch of ``rows`` rows: the
        residual, post, comb, pre, the outputs and ``out``, the tail outputs
        and the Engram inputs (or None)."""
        H = weights.dims.hidden
        bf16 = {"dtype": torch.bfloat16, "device": device}
        f32 = {"dtype": torch.float32, "device": device}
        res = torch.empty(rows, 4, H, **bf16)
        mix = torch.empty(rows, 4, **f32)
        comb = torch.empty(rows, 4, 4, **f32)
        part = torch.empty(rows, H, **bf16)
        tail_outputs = None
        if tail:
            tail_outputs = (
                res,
                mix,
                mix,
                comb,
                part,
                torch.empty(rows, H, dtype=torch.float8_e4m3fn, device=device),
                torch.empty(rows, H // 32, dtype=torch.uint8, device=device),
                part,
                torch.empty(rows * (H // 32) * 26, **f32),
            )
        engram = None
        if engram_tail:
            _require(tail and weights.engram is not None, "no next layer's Engram")
            engram = (
                torch.empty(rows, 24, dtype=torch.int64, device=device),
                torch.empty(rows, dtype=torch.bool, device=device),
            )
        return (res, mix, comb, mix, res, mix, mix, comb, part), tail_outputs, engram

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
        engram_tail: bool,
    ) -> None:
        """Compile the FFN launch from the attention output partial for
        rows token rows on rank without running it.

        The kernel is compiled from placeholder tensors of the launch's
        dtypes and shapes, so no device memory the launch uses is touched.

        Args:
            weights: The packed weights from the prepare entry point.
            rows: The launch's token rows.
            device: The device to compile for.
            rank: This rank in the tensor-parallel group.
            tail: Whether the launch ends with the next layer's attention
                boundary.
            engram_tail: Whether the launch writes the next layer's Engram
                before its boundary (needs ``tail``, a layer packed with
                ``engram`` and at most ``_dsv41_layer.ENGRAM_MAX_ROWS``
                rows).
        """
        ffn, tail_outputs, engram = _ffn_placeholders(
            weights, rows, device, tail, engram_tail
        )
        gluon_deepseek_v41_ffn_gfx950(
            weights,
            ffn[-1],
            *ffn,
            torch.empty(16, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            0,
            0,
            torch.zeros(weights.dims.world, dtype=torch.int64, device=device),
            rank,
            False,
            None,
            tail_outputs,
            engram,
            True,
        )

    @register_kernel(
        "monokernel",
        "deepseek_v41_layer_compile",
        name="gluon_deepseek_v41_layer_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_deepseek_v41_layer_compile_gfx950(
        weights: _Weights,
        rows: int,
        device: torch.device,
        rank: int,
        select: str | None,
        select_shapes: tuple[int, ...],
        entered: bool,
        mixes: bool,
        tail: bool,
        core_widths: tuple[int, int],
        engram_tail: bool,
        fold: tuple[bool, bool] = (False, False),
        token: tuple[bool, bool, int] = (False, False, 0),
        advance: bool = False,
    ) -> None:
        """Compile a decoder layer's launch for rows token rows without
        running it (from placeholders, as the FFN compile).

        Args:
            weights: The packed weights from the prepare entry point.
            rows: The launch's token rows.
            device: The device to compile for.
            rank: This rank in the tensor-parallel group.
            select: None, or the selection kind the front runs.
            select_shapes: With select, the index table's pages, the
                candidate blocks a Reindex row, the candidate capacity, the
                global cache's ratio and the group: the rows of a request
                (1 for decode, k + 1 for a verify of k; the selection's
                IndexSelection.group). The plan chains the rows by the group
                when it divides rows, else row by row (chain 1). An optional
                sixth, IndexSelection.split.
            entered: Whether the front starts from the residual streams.
            mixes: Whether the front computes the layer's attention mixes
                from the previous launch's join partials first.
            tail: Whether the launch ends with the next layer's attention
                boundary.
            core_widths: The attention core's (window, top-k) widths.
            engram_tail: Whether the launch writes the next layer's Engram
                before its boundary.
            fold: As the decode's (a plain layer's attention norm folds).
            token: As the decode's (token parallel, its input from the last
                launch's owners, and its exit).
            advance: As the decode's (the forward's last launch).
        """
        _require(not entered or weights.entry is not None, "no attention entry")
        index = select is not None
        _require(not index or weights.index is not None, "no indexer query")
        H = weights.dims.hidden
        heads = _dsv41_front.local_heads(weights.dims.world)
        u8 = {"dtype": torch.uint8, "device": device}
        i32 = {"dtype": torch.int32, "device": device}
        i64 = {"dtype": torch.int64, "device": device}
        f32 = {"dtype": torch.float32, "device": device}
        x8 = torch.empty(rows, H, dtype=torch.float8_e4m3fn, device=device)
        x8s = torch.empty(rows, H // 32, **u8)
        positions = torch.empty(rows, **i64)
        swa = torch.empty(1, 64, 528, **u8)
        q = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device=device)
        x = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        index_out = select_shape = compress = None
        if index:
            index_out = (
                torch.empty(rows, 32, 64, **u8),
                torch.empty(rows, 32, **i32),
                torch.empty(rows, 32, **f32),
            )
            # Placeholders that specialize as the serving operands do.
            pages, cand_blocks, capacity, ratio, group = select_shapes[:5]
            produce = select == "produce"
            select_shape = _IndexSelectionShape(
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
                positions=positions,
                requests=positions,
                rows_out=torch.empty(rows, 512, **i32),
                lens_out=torch.empty(rows, **i32),
                slots_out=torch.empty(rows, 512, **i32),
                blocks_out=torch.empty(rows, capacity if produce else 0, **i32),
                block_lens=torch.empty(rows, **i32),
                group=group,
                split=len(select_shapes) > 5 and bool(select_shapes[5]),
            )
            c_ratio = weights.compress_dims[0]
            if c_ratio:
                pairs = [torch.empty(rows, **i64) for _ in range(7)]
                compress = CompressorWrite(
                    active=torch.empty(rows, dtype=torch.bool, device=device),
                    pair_positions=pairs[0],
                    pair_requests=pairs[1],
                    previous=pairs[2],
                    read_slots=pairs[3],
                    write_slots=pairs[4],
                    tail=torch.empty(32, 2, 2, 512, **f32) if c_ratio == 2 else None,
                    positions=pairs[5],
                    requests=pairs[6],
                    table=torch.empty(48, pages, **i32),
                    pages=33,
                    glb=torch.empty(32, 64, 288, **u8),
                    idx=torch.empty(32, 64, 68, **u8),
                )
        ffn, tail_outputs, engram = _ffn_placeholders(
            weights, rows, device, tail, engram_tail
        )
        res, mix, comb = ffn[0], ffn[1], ffn[2]
        entry = None
        if entered:
            entry = (res, mix, mix, mix, comb, x)
        mixes_ops = None
        if mixes:
            mixes_ops = (
                torch.empty(3, **f32),
                torch.empty(24, **f32),
                mix,
                mix,
                comb,
                torch.empty(rows * (H // 32) * int(_dsv41_seam.SP), **f32),
            )
        core = (
            q,
            swa,
            torch.empty(rows, core_widths[0], **i32),
            torch.empty(rows, **i32),
            torch.empty(1, 64, 288, **u8),
            torch.empty(rows, core_widths[1], **i32),
            torch.empty(rows, **i32),
            torch.empty(heads, **f32),
            positions,
            torch.empty(64, 64, **f32),
            512**-0.5,
        )
        gluon_deepseek_v41_layer_decode_gfx950(
            weights,
            x8,
            x8s,
            positions,
            positions,
            swa,
            q,
            torch.empty(rows, 1280, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(rows, 40, **u8),
            x if index else None,
            index_out,
            select_shape,
            compress,
            entry,
            mixes_ops,
            *ffn[:-1],
            ffn[-1],
            core,
            torch.empty(16, **i64),
            torch.zeros(1, **i32),
            0,
            0,
            torch.zeros(weights.dims.world, **i64),
            rank,
            tail_outputs,
            engram,
            True,
            fold,
            True,
            token,
            advance,
        )

    # A walk's requests are the MFMA's rows.
    _WALK_TRAITS = {"rows": frozenset(range(1, _dsv41_walk.MAX_REQUESTS.value + 1))}

    @register_kernel(
        "monokernel",
        "deepseek_v41_draft_walk_prepare",
        name="gluon_deepseek_v41_draft_walk_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_WALK_TRAITS,
    )
    def gluon_deepseek_v41_draft_walk_prepare_gfx950(
        max_requests: int, local_vocab: int, block: int, world: int
    ) -> int:
        """The int64 mailbox pairs of any walk of up to max_requests
        requests (a direct walk of few requests can need more than a wider
        one)."""
        return max(
            _dsv41_walk.walk_pairs(requests, local_vocab, block, world)
            for requests in range(1, max_requests + 1)
        )

    @register_kernel(
        "monokernel",
        "deepseek_v41_draft_walk",
        name="gluon_deepseek_v41_draft_walk_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_WALK_TRAITS,
    )
    def gluon_deepseek_v41_draft_walk_gfx950(
        logits: torch.Tensor,
        anchors: torch.Tensor,
        embedding: torch.Tensor,
        projection: torch.Tensor,
        vocab_start: int,
        num_valid: int,
        out: torch.Tensor,
        scratch: torch.Tensor,
        counter: torch.Tensor,
        bases: torch.Tensor | None,
        rank: int,
        world: int,
        warmup: bool = False,
    ) -> None:
        """Launch deepseek_v41_draft_walk on this rank."""
        _require(
            logits.dtype == torch.float32
            and logits.ndim == 3
            and logits.stride(2) == 1
            and logits.stride(1) == logits.shape[2],
            "walk logits layout",
        )
        _require(
            embedding.dtype == torch.bfloat16
            and projection.dtype == torch.bfloat16
            and embedding.is_contiguous()
            and projection.is_contiguous()
            and embedding.shape[1] == projection.shape[1],
            "walk Markov tables",
        )
        _require(out.dtype == torch.int32 and out.stride(1) == 1, "walk output layout")
        _dsv41_walk.launch_dspark_walk_gfx950(
            scratch,
            counter,
            bases,
            rank,
            world,
            logits,
            anchors,
            embedding,
            projection,
            vocab_start,
            num_valid,
            out,
            warmup,
        )

    _CONTEXT_TRAITS = {"rows": frozenset(range(1, _dsv41_context.MAX_ROWS + 1))}

    @register_kernel(
        "monokernel",
        "deepseek_v41_peer_embed",
        name="gluon_deepseek_v41_peer_embed_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits={"rows": frozenset(range(1, 1025))},
    )
    def gluon_deepseek_v41_peer_embed_gfx950(
        ids: torch.Tensor,
        out: torch.Tensor,
        weight: torch.Tensor,
        bases: torch.Tensor | None,
        rank: int,
        world: int,
        vocab: int,
        warmup: bool = False,
    ) -> None:
        """Launch deepseek_v41_peer_embed on this rank."""
        _require(
            out.dtype == torch.bfloat16
            and out.is_contiguous()
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and out.shape[2] == weight.shape[1],
            "peer embedding layout",
        )
        _dsv41_embed.launch_peer_embed_gfx950(
            ids, out, weight, bases, rank, world, vocab, warmup
        )

    @register_kernel(
        "monokernel",
        "deepseek_v41_draft_context_prepare",
        name="gluon_deepseek_v41_draft_context_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_CONTEXT_TRAITS,
    )
    def gluon_deepseek_v41_draft_context_prepare_gfx950(
        max_rows: int, hidden: int, taps: int, world: int = 1
    ) -> int:
        """The int64 mailbox pairs of the widest context write."""
        return _dsv41_context.context_pairs(max_rows, hidden, taps, world)

    @register_kernel(
        "monokernel",
        "deepseek_v41_draft_context",
        name="gluon_deepseek_v41_draft_context_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_CONTEXT_TRAITS,
    )
    def gluon_deepseek_v41_draft_context_gfx950(
        taps: torch.Tensor,
        main_proj: tuple[torch.Tensor, torch.Tensor],
        main_norm: tuple[torch.Tensor, float],
        context_wkv: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        slots: torch.Tensor,
        kv_norms: tuple[torch.Tensor, ...],
        kv_eps: float,
        cos_sins: tuple[torch.Tensor, ...],
        windows: tuple[torch.Tensor, ...],
        scratch: torch.Tensor,
        counter: torch.Tensor,
        warmup: bool = False,
        bases: torch.Tensor | None = None,
        rank: int = 0,
        world: int = 1,
    ) -> None:
        """Launch deepseek_v41_draft_context on this rank."""
        _require(
            taps.dtype == torch.bfloat16 and taps.ndim == 2 and taps.stride(1) == 1,
            "context taps layout",
        )
        _require(
            all(
                w.dtype == torch.uint8
                and w.stride(0) == windows[0].stride(0)
                and w.shape[0] == windows[0].shape[0]
                for w in windows
            ),
            "context windows share one page geometry",
        )
        _dsv41_context.launch_dspark_context_gfx950(
            scratch,
            counter,
            taps,
            main_proj,
            main_norm,
            context_wkv,
            positions,
            slots,
            kv_norms,
            kv_eps,
            cos_sins,
            windows,
            warmup,
            bases,
            rank,
            world,
        )
