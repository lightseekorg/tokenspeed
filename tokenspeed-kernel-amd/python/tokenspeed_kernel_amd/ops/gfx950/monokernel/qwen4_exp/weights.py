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

"""Host packing of Qwen4-Exp weights (Qwen3.8-Flash-Next, Qwen4-35B-A3B, ...)
for the decode monokernel.

:func:`delta_dims` and :func:`qsa_dims` read a layer's dimensions
(``dims.DeltaDims`` / ``dims.QsaDims``) from its tensors and list the
preconditions the layer breaks; the ``pack_*`` functions then pack the
tensors for those dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import dims as _dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import (
    gdn,
    moe_bf16,
    ple,
    qsa,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (
    bf16_tiles,
    mxfp4_tiles,
    n32_scales,
)


@dataclass(frozen=True)
class MixerWeights:
    """One hyper-connection mixer, in the layouts ``hc.py`` reads."""

    norm_w: torch.Tensor  # BF16 [4 * HIDDEN], raw Gemma weight
    w_down: torch.Tensor  # BF16 [LOWRANK, 4 * HIDDEN], W_down / 4 (bf16_tiles)
    w_inj: torch.Tensor  # BF16 [4, 4 * HIDDEN], W_inj / 4
    w_up: torch.Tensor  # BF16 [4 * HIDDEN, LOWRANK] (bf16_tiles)

    def kernel_args(self) -> tuple:
        """The kernel operand of ``hc.Mixer``."""
        return (self.norm_w, self.w_down, self.w_inj, self.w_up)


def pack_mixer(
    norm_w: torch.Tensor,
    projection: torch.Tensor,
    up: torch.Tensor,
    dims: _dims.Dims,
) -> MixerWeights:
    """Pack TokenSpeed's ``GatedResidualSimple`` weights for the monokernel.

    The down and up projections are copied into the GEMV's tile order
    (``bf16_tiles``).

    Args:
        norm_w: ``hc_norm.weight`` ``[4 * HIDDEN]``.
        projection: ``mix_inject_proj.weight``. Rows ``[0, LOWRANK)`` are the
            down projection and rows ``[LOWRANK, LOWRANK + 4)`` are the
            inject projection. Both have the ``1 / 4`` scale folded in. This
            function ignores storage padding rows. A mixer without injection
            (the model's final mixer) has only the down rows. Its inject
            weights are then zero, and nothing reads its inject logits.
        up: ``input_mix_weight_up.weight`` ``[4 * HIDDEN, LOWRANK]``.
        dims: The layer's dimensions.

    Raises:
        ValueError: A weight is not contiguous BF16 of the mixer's shape.
    """
    lowrank, width = dims.lowrank, dims.width
    rows = projection.shape[0]
    if rows == lowrank:
        inject = projection.new_zeros(4, width)
    elif rows >= lowrank + 4:
        inject = projection[lowrank : lowrank + 4]
    else:
        raise ValueError(
            f"projection must have {lowrank} or at least {lowrank + 4} rows, got {rows}"
        )
    _check_shapes(
        {
            "norm_w": (norm_w, (width,)),
            "projection": (projection, (rows, width)),
            "up": (up, (width, lowrank)),
        }
    )
    for name, t in (("projection", projection), ("up", up)):
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous BF16, got {t.dtype}")
    return MixerWeights(
        norm_w=norm_w.contiguous(),
        w_down=bf16_tiles(projection[:lowrank]),
        w_inj=inject.contiguous(),
        w_up=bf16_tiles(up),
    )


def alternate_gate_up(rows: torch.Tensor) -> torch.Tensor:
    """``[gate; up]`` rows (a weight, its N16 tiles or its scales) in the
    routed MoE banks' order: 16-row gate and up blocks alternate."""
    n = rows.shape[0]
    if n % 32:
        raise ValueError(f"gate / up rows must be 16-row blocks, got {n}")
    return rows.view(2, n // 32, 16, -1).transpose(0, 1).reshape(rows.shape)


@dataclass(frozen=True)
class MoeWeights:
    """The sparse MoE block (router, routed and shared experts) of a layer."""

    router_w: torch.Tensor  # BF16 [EXPERTS, HIDDEN]
    shared_gate_w: torch.Tensor  # BF16 [HIDDEN]
    w13: torch.Tensor  # TokenSpeed's N16 expert banks
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    # Shared expert gate / up: N16 tiles and n32 cells, gate and up blocks
    # alternating as in the banks (alternate_gate_up).
    shared_gu_tiles: torch.Tensor
    shared_gu_scales: torch.Tensor
    shared_dn_tiles: torch.Tensor  # shared expert down, N16 tiles
    shared_dn_scales: torch.Tensor  # n32 cells (batched with the banks)

    def kernel_args(self) -> tuple:
        """The kernel operand of ``moe.Weights``."""
        return (
            self.router_w,
            self.shared_gate_w,
            self.w13,
            self.s13,
            self.shared_gu_tiles,
            self.shared_gu_scales,
            self.w2,
            self.s2,
            self.shared_dn_tiles,
            self.shared_dn_scales,
        )


def pack_moe(
    *,
    router_w: torch.Tensor,
    shared_gate_w: torch.Tensor,
    banks: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    shared_gu: tuple[torch.Tensor, torch.Tensor],
    shared_dn: tuple[torch.Tensor, torch.Tensor],
    dense_tiled: bool,
    dims: _dims.Dims,
) -> MoeWeights:
    """Pack a layer's MoE block.

    Args:
        router_w, shared_gate_w: Router ``[EXPERTS, HIDDEN]`` and shared
            expert gate ``[1, HIDDEN]`` weights.
        banks: ``(w13, s13, w2, s2)`` of the routed experts as
            ``preprocess_n16_mxfp4_weights`` lays them out (TokenSpeed's W4A4
            MoE pipeline).
        shared_gu, shared_dn: ``(weight, scale)`` of the shared expert's
            ``gate_up_proj`` (gate rows over up rows) and ``down_proj``
            (MXFP4, linear scales ``[N, K/32]``).
        dense_tiled: Whether the shared expert's weights are already in N16
            tile order (TokenSpeed's MFMA linear layout), so they are used in
            place.
        dims: The layer's dimensions.

    Raises:
        ValueError: A tensor has an unexpected shape.
    """
    hidden, inter = dims.hidden, dims.inter
    _check_shapes(
        {
            "router_w": (router_w, (dims.experts, hidden)),
            "shared_gate_w": (shared_gate_w.reshape(-1), (hidden,)),
        }
    )
    w13, s13, w2, s2 = banks
    experts = dims.experts
    _check_shapes(
        {
            "w13": (w13, (experts, 2 * inter // 16, hidden // 128, 4, 16, 16)),
            "s13": (s13, (experts, 2 * inter // 32, hidden // 256, 4, 16, 4)),
            "w2": (w2, (experts, hidden // 16, 8 * inter)),
            "s2": (s2, (experts, hidden // 32, dims.w2_cells, 4, 16, 4)),
        }
    )
    gu_weight, gu_scale = shared_gu
    dn_weight, dn_scale = shared_dn
    return MoeWeights(
        router_w=router_w.to(torch.bfloat16).contiguous(),
        shared_gate_w=shared_gate_w.reshape(-1).to(torch.bfloat16).contiguous(),
        w13=w13,
        s13=s13,
        w2=w2,
        s2=s2,
        shared_gu_tiles=alternate_gate_up(
            gu_weight if dense_tiled else mxfp4_tiles(gu_weight, hidden)
        ),
        shared_gu_scales=n32_scales(alternate_gate_up(gu_scale), hidden),
        shared_dn_tiles=dn_weight if dense_tiled else mxfp4_tiles(dn_weight, inter),
        shared_dn_scales=n32_scales(dn_scale, inter),
    )


@dataclass(frozen=True)
class MoeBf16Weights:
    """A layer's MoE block with BF16 experts, or block-scaled FP8 routed
    experts beside a BF16 shared expert, read in place (``moe_bf16.py``)."""

    router_w: torch.Tensor  # BF16 [EXPERTS, HIDDEN]
    shared_gate_w: torch.Tensor  # BF16 [HIDDEN]
    # BF16 or E4M3 [EXPERTS, 2 INTER, HIDDEN]: gate rows, then up
    w13: torch.Tensor
    w2: torch.Tensor  # BF16 or E4M3 [EXPERTS, HIDDEN, INTER]
    shared_gu: torch.Tensor  # BF16 [2 INTER, HIDDEN]: gate rows, then up
    shared_dn: torch.Tensor  # BF16 [HIDDEN, INTER]
    # FP32 inverse scales of E4M3 w13 [EXPERTS, 2 INTER / 128, HIDDEN / 128]
    # and w2 [EXPERTS, HIDDEN / 128, INTER / 128]; None for BF16 experts.
    s13: torch.Tensor | None = None
    s2: torch.Tensor | None = None
    # Whether the E4M3 w13 / w2 are packed into N16/K32 tiles
    # (``fp8.weight_preprocess.pack_fp8_weight_n16k32``), not row-major.
    fp8_n16k32: bool = False

    def kernel_args(self) -> tuple:
        """The kernel operand of ``moe_bf16.Weights``."""
        return (
            self.router_w,
            self.shared_gate_w,
            self.w13,
            self.w2,
            self.shared_gu,
            self.shared_dn,
            self.s13,
            self.s2,
        )


def pack_moe_bf16(
    *,
    router_w: torch.Tensor,
    shared_gate_w: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    shared_gu: torch.Tensor,
    shared_dn: torch.Tensor,
    dims: _dims.Dims,
) -> MoeBf16Weights:
    """Pack a layer's MoE block whose experts are BF16 (TokenSpeed's
    unquantized MoE weights and BF16 shared expert). The kernel reads the
    expert weights in place.

    Args:
        router_w, shared_gate_w: Router ``[EXPERTS, HIDDEN]`` and shared
            expert gate ``[1, HIDDEN]`` weights.
        w13, w2: The routed experts' ``w13_weight`` ``[EXPERTS, 2 INTER,
            HIDDEN]`` (gate rows, then up rows) and ``w2_weight``
            ``[EXPERTS, HIDDEN, INTER]``.
        shared_gu, shared_dn: The shared expert's ``gate_up_proj``
            ``[2 INTER, HIDDEN]`` (gate rows, then up rows) and
            ``down_proj`` ``[HIDDEN, INTER]``.
        dims: The layer's dimensions.

    Raises:
        ValueError: A tensor has an unexpected shape, or a weight is not
            contiguous BF16.
    """
    hidden, inter, experts = dims.hidden, dims.inter, dims.experts
    expected = {
        "router_w": (router_w, (experts, hidden)),
        "shared_gate_w": (shared_gate_w.reshape(-1), (hidden,)),
        "w13": (w13, (experts, 2 * inter, hidden)),
        "w2": (w2, (experts, hidden, inter)),
        "shared_gu": (shared_gu, (2 * inter, hidden)),
        "shared_dn": (shared_dn, (hidden, inter)),
    }
    _check_shapes(expected)
    for name in ("w13", "w2", "shared_gu", "shared_dn"):
        t = expected[name][0]
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous BF16, got {t.dtype}")
    return MoeBf16Weights(
        router_w=router_w.to(torch.bfloat16).contiguous(),
        shared_gate_w=shared_gate_w.reshape(-1).to(torch.bfloat16).contiguous(),
        w13=w13,
        w2=w2,
        shared_gu=shared_gu,
        shared_dn=shared_dn,
    )


def pack_moe_fp8(
    *,
    router_w: torch.Tensor,
    shared_gate_w: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    shared_gu: torch.Tensor,
    shared_dn: torch.Tensor,
    dims: _dims.Dims,
    n16k32: bool,
) -> MoeBf16Weights:
    """Pack a layer's MoE block whose routed experts are block-scaled FP8
    (TokenSpeed's ``triton_fp8_block_precomputed_moe_apply`` weights) and
    whose shared expert is BF16. The kernel reads the expert weights and
    scales in place.

    Args:
        router_w, shared_gate_w, shared_gu, shared_dn: As in
            :func:`pack_moe_bf16`.
        w13, w2: The routed experts' E4M3 ``w13_weight`` ``[EXPERTS, 2 INTER,
            HIDDEN]`` (gate rows, then up rows) and ``w2_weight``
            ``[EXPERTS, HIDDEN, INTER]``.
        s13, s2: Their FP32 inverse scales per 128 x 128 block,
            ``w13_weight_scale_inv`` ``[EXPERTS, 2 INTER / 128, HIDDEN /
            128]`` and ``w2_weight_scale_inv`` ``[EXPERTS, HIDDEN / 128,
            INTER / 128]``.
        dims: The layer's dimensions.
        n16k32: Whether ``w13`` and ``w2`` are packed into N16/K32 tiles
            (TokenSpeed's Gluon FP8 path packs experts it runs on exact MFMA),
            rather than row-major. The scales are not packed.

    Raises:
        ValueError: A tensor has an unexpected shape, dtype or layout.
    """
    hidden, inter, experts = dims.hidden, dims.inter, dims.experts
    block = int(moe_bf16.SCALE_BLOCK)
    if hidden % block or inter % block:
        raise ValueError(f"HIDDEN and INTER must be multiples of {block}")
    expected = {
        "router_w": (router_w, (experts, hidden)),
        "shared_gate_w": (shared_gate_w.reshape(-1), (hidden,)),
        "w13": (w13, (experts, 2 * inter, hidden)),
        "s13": (s13, (experts, 2 * inter // block, hidden // block)),
        "w2": (w2, (experts, hidden, inter)),
        "s2": (s2, (experts, hidden // block, inter // block)),
        "shared_gu": (shared_gu, (2 * inter, hidden)),
        "shared_dn": (shared_dn, (hidden, inter)),
    }
    _check_shapes(expected)
    for name, dtype in (
        ("w13", torch.float8_e4m3fn),
        ("w2", torch.float8_e4m3fn),
        ("s13", torch.float32),
        ("s2", torch.float32),
        ("shared_gu", torch.bfloat16),
        ("shared_dn", torch.bfloat16),
    ):
        t = expected[name][0]
        if t.dtype != dtype or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous {dtype}, got {t.dtype}")
    return MoeBf16Weights(
        router_w=router_w.to(torch.bfloat16).contiguous(),
        shared_gate_w=shared_gate_w.reshape(-1).to(torch.bfloat16).contiguous(),
        w13=w13,
        w2=w2,
        shared_gu=shared_gu,
        shared_dn=shared_dn,
        s13=s13,
        s2=s2,
        fp8_n16k32=bool(n16k32),
    )


def _check_shapes(expected: dict) -> None:
    for name, (tensor, shape) in expected.items():
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name}: expected {shape}, got {tuple(tensor.shape)}")


def _bf16_weight(
    name: str, weight: torch.Tensor, shape: tuple[int, int]
) -> torch.Tensor:
    """A copy of the BF16 projection ``weight`` in the GEMV's tile order
    (``bf16_tiles``)."""
    _check_shapes({name: (weight, shape)})
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError(f"{name} must be contiguous BF16, got {weight.dtype}")
    return bf16_tiles(weight)


# A dense projection as the prepare ops take it: a BF16 weight ``[N, K]``,
# or a weight-only FP8 one as ``(E4M3 weight [N, K], FP32 scales [N])``
# (TokenSpeed's per-channel FP8 linears, whose decode GEMV keeps the
# activations in BF16).
DenseWeight = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def _dense_weight(
    name: str, weight: DenseWeight, shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(tiles, scales)`` of a dense projection (:data:`DenseWeight`): the
    weight in the GEMV's tile order (``bf16_tiles``), BF16 or FP8 E4M3, and
    the FP32 scale of each row for an FP8 weight (None for BF16)."""
    if isinstance(weight, torch.Tensor):
        return _bf16_weight(name, weight, shape), None
    codes, scales = weight
    _check_shapes({name: (codes, shape)})
    if codes.dtype != torch.float8_e4m3fn or not codes.is_contiguous():
        raise ValueError(f"{name} must be contiguous FP8 E4M3, got {codes.dtype}")
    if scales.dtype != torch.float32 or scales.numel() != shape[0]:
        raise ValueError(
            f"{name} needs {shape[0]} FP32 row scales, got {scales.dtype} "
            f"{tuple(scales.shape)}"
        )
    return bf16_tiles(codes), scales.reshape(-1).contiguous()


@dataclass(frozen=True)
class PleWeights:
    """The PLE block of a decoder layer, in the layouts ``ple.py`` reads."""

    kv_w: torch.Tensor  # kv_proj, BF16 [key 4 * HIDDEN | value HIDDEN, HIDDEN]
    norm_key: torch.Tensor  # BF16 [4 * HIDDEN], 1 + w rounded to BF16
    norm_query: torch.Tensor
    norm_conv: torch.Tensor
    conv_w: torch.Tensor  # BF16 [4 * HIDDEN, 4], depthwise conv
    # n-gram embedding table [rows, HIDDEN / 16]: BF16, or FP8 E4M3 whose
    # rows are value * table_scale
    table: torch.Tensor
    table_scale: float | None  # the FP8 table's scale; None for BF16
    multipliers: torch.Tensor  # int64 [3], the n-gram hash multipliers
    sizes: torch.Tensor  # int64 [16], per-head vocabulary sizes
    offsets: torch.Tensor  # int64 [16], per-head table offsets
    eos: int  # the EOS token id (blocks older context)

    def kernel_args(self) -> tuple:
        """The kernel operand of ``ple.Weights``."""
        return (
            self.kv_w,
            self.norm_key,
            self.norm_query,
            self.norm_conv,
            self.conv_w,
            self.table,
            # A BF16 table reads no scale (any float).
            1.0 if self.table_scale is None else self.table_scale,
            self.multipliers,
            self.sizes,
            self.offsets,
            self.eos,
        )


def pack_ple(
    *,
    kv: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    conv_w: torch.Tensor,
    table: torch.Tensor,
    table_scale: float | None,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos: int,
    dims: _dims.Dims,
) -> PleWeights:
    """Pack a PLE block.

    Args:
        kv: The BF16 ``kv_proj`` weight (key rows, then value). The kernel
            reads a tiled copy (``bf16_tiles``).
        norm_key, norm_query, norm_conv: The three Gemma norms' BF16 ``1 + w``
            ``[4 * HIDDEN]`` (``gemma_weight``).
        conv_w: Depthwise conv weight ``[4 * HIDDEN, 1, 4]`` or ``[.., 4]``.
        table: The n-gram embedding table ``[rows, HIDDEN / 16]`` (device,
            unsharded): BF16, or FP8 E4M3 (``torch.float8_e4m3fn``) that
            the kernel dequantizes as TokenSpeed's device lookup does,
            ``bf16(float(row) * table_scale)``.
        table_scale: The FP8 table's scalar scale, exactly when ``table`` is
            FP8; None for a BF16 table.
        multipliers, sizes, offsets: The n-gram hash parameters (int64 ``[3]``,
            ``[16]``, ``[16]``).
        eos: The EOS token id.
        dims: The layer's dimensions.
    """
    width = dims.width
    _check_shapes(
        {
            "norm_key": (norm_key, (width,)),
            "norm_query": (norm_query, (width,)),
            "norm_conv": (norm_conv, (width,)),
            "conv_w": (conv_w.reshape(width, -1), (width, 4)),
            "multipliers": (multipliers, (3,)),
            "sizes": (sizes, (int(ple.NGRAM_HEADS),)),
            "offsets": (offsets, (int(ple.NGRAM_HEADS),)),
        }
    )
    if (
        table.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or table.shape[-1] != dims.ngram_dim
        or (not table.is_contiguous())
    ):
        raise ValueError(
            f"n-gram table must be dense BF16 or FP8 E4M3 [rows, {dims.ngram_dim}], "
            f"got {table.dtype} {tuple(table.shape)}"
        )
    if (table.dtype == torch.float8_e4m3fn) != (table_scale is not None):
        raise ValueError("table_scale must be given exactly for an FP8 table")

    def bf16(t):
        return t.to(torch.bfloat16).contiguous()

    return PleWeights(
        kv_w=_bf16_weight("kv", kv, (dims.ple_rows, dims.hidden)),
        norm_key=bf16(norm_key),
        norm_query=bf16(norm_query),
        norm_conv=bf16(norm_conv),
        conv_w=bf16(conv_w.reshape(width, 4)),
        table=table,
        table_scale=None if table_scale is None else float(table_scale),
        multipliers=multipliers.to(torch.int64).contiguous(),
        sizes=sizes.to(torch.int64).contiguous(),
        offsets=offsets.to(torch.int64).contiguous(),
        eos=int(eos),
    )


@dataclass(frozen=True)
class DeltaLayerWeights:
    """One Gated DeltaNet decoder layer, in the layouts ``layer.py`` reads."""

    dims: _dims.DeltaDims  # the layer's dimensions (the plans' Plan.dims)
    attn_mixer: MixerWeights
    # in_proj_qkvzba, BF16 or FP8 E4M3 [QKV + VALUE + 2 * VALUE_HEADS,
    # HIDDEN] (bf16_tiles), and for FP8 the FP32 scale of each row.
    qkvzba: torch.Tensor
    qkvzba_s: torch.Tensor | None
    conv_w: torch.Tensor  # BF16 [QKV, 4]
    a_log: torch.Tensor  # FP32 [VALUE_HEADS]
    dt_bias: torch.Tensor  # FP32 [VALUE_HEADS]
    norm_w: torch.Tensor  # BF16 [HEAD], gated RMS norm
    # out_proj, BF16 or FP8 E4M3 [HIDDEN, VALUE] (bf16_tiles), and its FP8
    # row scales.
    out_w: torch.Tensor
    out_s: torch.Tensor | None
    mlp_mixer: MixerWeights
    moe: MoeWeights | MoeBf16Weights
    ple: PleWeights | None  # the PLE block, for the layer that has one

    def gdn_args(self) -> tuple:
        """The kernel operand of ``gdn.Weights``."""
        return (
            self.qkvzba,
            self.conv_w,
            self.a_log,
            self.dt_bias,
            self.norm_w,
            self.qkvzba_s,
        )

    def out_args(self) -> tuple:
        """The output projection operand ``(weight, scales)`` of C1."""
        return (self.out_w, self.out_s)


def pack_delta_layer(
    *,
    dims: _dims.DeltaDims,
    attn_mixer: MixerWeights,
    qkvzba: DenseWeight,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    out: DenseWeight,
    mlp_mixer: MixerWeights,
    moe: MoeWeights | MoeBf16Weights,
    ple: PleWeights | None,
) -> DeltaLayerWeights:
    """Pack a Gated DeltaNet layer's TokenSpeed tensors for ``layer.py``.

    Args:
        dims: The layer's dimensions (:func:`delta_dims`).
        attn_mixer, mlp_mixer: The two hyper-connection mixers (``pack_mixer``).
        qkvzba, out: The ``in_proj_qkvzba`` (``q | k | v``, ``z``, then
            ``b``, ``a``) and ``out_proj`` weights, BF16 or weight-only FP8
            (:data:`DenseWeight`). The kernel reads tiled copies
            (``bf16_tiles``).
        conv_w: Conv weight ``[QKV, 4]``.
        a_log, dt_bias: Decay parameters ``[VALUE_HEADS]``.
        norm_w: Gated RMS norm weight ``[HEAD]``.
        moe: The MoE block (:func:`pack_moe` or :func:`pack_moe_bf16`).
        ple: The PLE block (:func:`pack_ple`), or None for a layer without.

    Raises:
        ValueError: A tensor has an unexpected shape.
    """
    hidden, value = dims.hidden, dims.value_dim
    _check_shapes({"conv_w": (conv_w, (dims.qkv, int(gdn.CONV)))})
    qkvzba_w, qkvzba_s = _dense_weight("qkvzba", qkvzba, (dims.proj_rows, hidden))
    out_w, out_s = _dense_weight("out", out, (hidden, value))
    return DeltaLayerWeights(
        dims=dims,
        attn_mixer=attn_mixer,
        qkvzba=qkvzba_w,
        qkvzba_s=qkvzba_s,
        conv_w=conv_w.to(torch.bfloat16).contiguous(),
        a_log=a_log.float().contiguous(),
        dt_bias=dt_bias.float().contiguous(),
        norm_w=norm_w.to(torch.bfloat16).contiguous(),
        out_w=out_w,
        out_s=out_s,
        mlp_mixer=mlp_mixer,
        moe=moe,
        ple=ple,
    )


@dataclass(frozen=True)
class QsaLayerWeights:
    """One QSA full-attention decoder layer, in the layouts ``layer.py`` reads."""

    dims: _dims.QsaDims  # the layer's dimensions (the plans' Plan.dims)
    attn_mixer: MixerWeights
    # qkv_proj ([q | gate] per head, k, v) and index_qk_proj, BF16 or FP8
    # E4M3 (bf16_tiles), with FP32 row scales for FP8 (else None).
    qkv_w: torch.Tensor
    qkv_s: torch.Tensor | None
    idx_w: torch.Tensor
    idx_s: torch.Tensor | None
    q_norm_w: torch.Tensor  # BF16 [HEAD], raw Gemma weight
    k_norm_w: torch.Tensor  # BF16 [HEAD], raw Gemma weight
    iq_norm_w: torch.Tensor  # BF16 [IDX_DIM], 1 + w rounded to BF16
    ik_norm_w: torch.Tensor  # BF16 [IDX_DIM], 1 + w rounded to BF16
    # o_proj, BF16 or FP8 E4M3 [HIDDEN, HEADS * HEAD], and its FP8 row scales.
    out_w: torch.Tensor
    out_s: torch.Tensor | None
    mlp_mixer: MixerWeights
    moe: MoeWeights | MoeBf16Weights
    # The model's final mixer when this is the last layer (it then runs in
    # the layer's launch), else None.
    final_mixer: MixerWeights | None

    def qsa_args(self) -> tuple:
        """The kernel operand of ``qsa.Weights``."""
        return (
            self.qkv_w,
            self.idx_w,
            self.q_norm_w,
            self.k_norm_w,
            self.iq_norm_w,
            self.ik_norm_w,
            self.qkv_s,
            self.idx_s,
        )

    def out_args(self) -> tuple:
        """The output projection operand ``(weight, scales)`` of C1."""
        return (self.out_w, self.out_s)


def pack_qsa_layer(
    *,
    dims: _dims.QsaDims,
    attn_mixer: MixerWeights,
    qkv: DenseWeight,
    index_qk: DenseWeight,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    iq_norm_w: torch.Tensor,
    ik_norm_w: torch.Tensor,
    out: DenseWeight,
    mlp_mixer: MixerWeights,
    moe: MoeWeights | MoeBf16Weights,
    final_mixer: MixerWeights | None,
) -> QsaLayerWeights:
    """Pack a QSA layer's TokenSpeed tensors for ``layer.py``.

    Args:
        dims: The layer's dimensions (:func:`qsa_dims`).
        attn_mixer, mlp_mixer: The two hyper-connection mixers (``pack_mixer``).
        qkv, index_qk, out: The ``qkv_proj``, ``index_qk_proj`` and
            ``o_proj`` weights, BF16 or weight-only FP8 (:data:`DenseWeight`;
            ``qkv`` and ``index_qk`` in one format). The kernel reads tiled
            copies (``bf16_tiles``).
        q_norm_w, k_norm_w: ``q_norm`` / ``k_norm`` weights ``[HEAD]`` (raw
            Gemma ``w``). The kernel forms ``1 + w`` in FP32 as TokenSpeed's
            attention prologue does.
        iq_norm_w, ik_norm_w: The indexer's ``q_layernorm`` / ``k_layernorm``
            weights (raw ``w``). This function packs them as the BF16 ``1 + w``
            that the indexer's kernels read.
        moe: The MoE block (:func:`pack_moe` or :func:`pack_moe_bf16`).
        final_mixer: The model's final mixer (``pack_mixer``) when this is
            the last layer, else ``None``.

    Raises:
        ValueError: A tensor has an unexpected shape.
    """
    hidden = dims.hidden
    _check_shapes(
        {
            "q_norm_w": (q_norm_w, (int(qsa.HEAD),)),
            "k_norm_w": (k_norm_w, (int(qsa.HEAD),)),
            "iq_norm_w": (iq_norm_w, (int(qsa.IDX_DIM),)),
            "ik_norm_w": (ik_norm_w, (int(qsa.IDX_DIM),)),
        }
    )

    def plus_one(w):
        return (w.to(torch.bfloat16) + 1.0).to(torch.bfloat16).contiguous()

    qkv_w, qkv_s = _dense_weight("qkv", qkv, (dims.qkv_n, hidden))
    idx_w, idx_s = _dense_weight("index_qk", index_qk, (_dims.INDEX_ROWS, hidden))
    if (qkv_s is None) != (idx_s is None):
        # Q1 tasks pick either weight at run time: one format.
        raise ValueError("qkv and index_qk must both be BF16 or both FP8")
    out_w, out_s = _dense_weight("out", out, (hidden, dims.out_k))
    return QsaLayerWeights(
        dims=dims,
        attn_mixer=attn_mixer,
        qkv_w=qkv_w,
        qkv_s=qkv_s,
        idx_w=idx_w,
        idx_s=idx_s,
        q_norm_w=q_norm_w.to(torch.bfloat16).contiguous(),
        k_norm_w=k_norm_w.to(torch.bfloat16).contiguous(),
        iq_norm_w=plus_one(iq_norm_w),
        ik_norm_w=plus_one(ik_norm_w),
        out_w=out_w,
        out_s=out_s,
        mlp_mixer=mlp_mixer,
        moe=moe,
        final_mixer=final_mixer,
    )


def _rows(weight: Any) -> tuple[int, ...]:
    """The shape of a dense projection (:data:`DenseWeight`)."""
    return tuple((weight if isinstance(weight, torch.Tensor) else weight[0]).shape)


def _shared_dims(t: dict[str, Any]) -> tuple[dict[str, int], list[str]]:
    """``(Dims fields, reasons)``: the mixers' and the MoE block's
    dimensions from a layer's prepare tensors (``t``, as the kernel
    boundary's ``prepare_*`` takes them), and the fixed dimensions they
    break."""
    norm_w, _, up = t["attn_mixer"]
    router_w = t["router_w"]
    if t["experts"] in ("bf16", "fp8"):
        inter = t["w2"].shape[-1]
    else:
        # The N16 down bank [experts, hidden / 16, 8 inter].
        inter = t["banks"][2].shape[-1] // 8
    fields = {
        "hidden": router_w.shape[1],
        "lowrank": up.shape[1],
        "experts": router_w.shape[0],
        "top_k": int(t["top_k"]),
        "inter": inter,
    }
    reasons = []
    if norm_w.numel() != int(_dims.STREAMS) * fields["hidden"]:
        reasons.append(
            f"{norm_w.numel()} mixer norm weights: not {_dims.STREAMS} streams"
        )
    return fields, reasons


def delta_dims(t: dict[str, Any]) -> tuple[_dims.DeltaDims, list[str]]:
    """``(dims, reasons)`` of a Gated DeltaNet layer's prepare tensors ``t``:
    its dimensions, and why the stages do not serve it (empty when they
    do)."""
    fields, reasons = _shared_dims(t)
    value_heads = t["a_log"].numel()
    qkv = t["conv_w"].shape[0]
    dims = _dims.DeltaDims(
        **fields,
        key_heads=(qkv - value_heads * _dims.GDN_HEAD) // (2 * _dims.GDN_HEAD),
        value_heads=value_heads,
    )
    if t["norm_w"].numel() != _dims.GDN_HEAD:
        reasons.append(f"GDN heads of {t['norm_w'].numel()}: not {_dims.GDN_HEAD}")
    if t["conv_w"].reshape(qkv, -1).shape[1] != int(gdn.CONV):
        reasons.append(f"GDN conv: not {gdn.CONV} taps")
    if dims.qkv != qkv:
        reasons.append(f"{qkv} GDN conv channels: no whole key heads")
    if "ple" in t:
        ple_t = t["ple"]
        if _rows(ple_t["kv"]) != (dims.ple_rows, dims.hidden):
            reasons.append(
                f"PLE kv_proj shape is {tuple(_rows(ple_t['kv']))}: it must be "
                f"{(dims.ple_rows, dims.hidden)}"
            )
        if ple_t["table"].shape[-1] != dims.ngram_dim:
            reasons.append(
                f"PLE table rows of {ple_t['table'].shape[-1]}: not 16 heads of "
                "the hidden width"
            )
    reasons += dims.unsupported() + gdn.unsupported(dims) + _expert_reasons(t, dims)
    return dims, reasons


def qsa_dims(t: dict[str, Any]) -> tuple[_dims.QsaDims, list[str]]:
    """``(dims, reasons)`` of a QSA layer's prepare tensors ``t`` (see
    :func:`delta_dims`)."""
    fields, reasons = _shared_dims(t)
    heads = _rows(t["out"])[1] // _dims.QSA_HEAD
    qkv_n = _rows(t["qkv"])[0]
    dims = _dims.QsaDims(
        **fields,
        heads=heads,
        kv_heads=(qkv_n - 2 * heads * _dims.QSA_HEAD) // (2 * _dims.QSA_HEAD),
        # The contexts the layer serves: every position of the rotary cache.
        max_blocks=_dims.QsaDims.blocks_of(t["index_max_positions"]),
    )
    if t["q_norm_w"].numel() != _dims.QSA_HEAD:
        reasons.append(
            f"q_norm weight has {t['q_norm_w'].numel()} elements: it must have "
            f"{_dims.QSA_HEAD}"
        )
    if _rows(t["out"])[1] % _dims.QSA_HEAD:
        reasons.append(
            f"out_proj input width is {_rows(t['out'])[1]}: it must be a "
            f"multiple of {_dims.QSA_HEAD}"
        )
    if dims.qkv_n != qkv_n:
        reasons.append(f"{qkv_n} qkv_proj rows: no whole KV heads")
    if _rows(t["index_qk"])[0] != _dims.INDEX_ROWS:
        reasons.append(
            f"index_qk_proj has {_rows(t['index_qk'])[0]} rows: it must have "
            f"{_dims.INDEX_ROWS} ({qsa.IDX_HEADS} heads of {qsa.IDX_DIM} and a key)"
        )
    if t["iq_norm_w"].numel() != int(qsa.IDX_DIM):
        reasons.append(
            f"indexer q_layernorm weight has {t['iq_norm_w'].numel()} elements: "
            f"it must have {qsa.IDX_DIM}"
        )
    if (t["index_compress"], t["index_topk_blocks"]) != (
        int(qsa.COMPRESS),
        int(qsa.TOPK_BLOCKS),
    ):
        reasons.append(
            f"indexer top {t['index_topk_blocks']} blocks of "
            f"{t['index_compress']} tokens: not {qsa.TOPK_BLOCKS} of {qsa.COMPRESS}"
        )
    reasons += dims.unsupported() + _expert_reasons(t, dims)
    return dims, reasons


def _expert_reasons(t: dict[str, Any], dims: _dims.Dims) -> list[str]:
    if t["experts"] == "bf16":
        return moe_bf16.unsupported(dims)
    if t["experts"] == "fp8":
        return moe_bf16.unsupported(dims) + moe_bf16.unsupported_fp8(dims)
    return []


__all__ = [
    "DeltaLayerWeights",
    "DenseWeight",
    "MixerWeights",
    "MoeBf16Weights",
    "MoeWeights",
    "PleWeights",
    "QsaLayerWeights",
    "alternate_gate_up",
    "delta_dims",
    "pack_delta_layer",
    "pack_mixer",
    "pack_moe",
    "pack_moe_bf16",
    "pack_moe_fp8",
    "pack_ple",
    "pack_qsa_layer",
    "qsa_dims",
]
