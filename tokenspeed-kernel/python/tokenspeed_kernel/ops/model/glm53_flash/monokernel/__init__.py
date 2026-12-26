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

"""GLM-5.3-Flash decode monokernel (``docs/design/monokernel.md``).

The FFN launch runs a layer's FFN half as one persistent launch a
tensor-parallel rank: the attention output's all-reduce, the attention
sublayer's mHC post, the FFN sublayer's mixes and norm, a MoE layer's router
and shared and routed MXFP4 experts (a dense layer's block-FP8 MLP), the FFN
output's all-reduce and the FFN sublayer's mHC post; with a tail also the
next layer's attention mixes and input. Before a DSA layer the tail also runs that layer's attention front
(the projections, norms and indexer, the MLA cache and KPool writes) to the
sparse core's query and the indexer's query. The runtime packs a layer once
after loading (:func:`prepare_glm53_flash_ffn`) and runs it each decode step
(:func:`glm53_flash_ffn_decode`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "Glm53FlashDsaCaches",
    "Glm53FlashDsaFront",
    "Glm53FlashFfnLayer",
    "Glm53FlashFfnOutputs",
    "glm53_flash_ffn_compile",
    "glm53_flash_ffn_decode",
    "glm53_flash_ffn_outputs",
    "prepare_glm53_flash_ffn",
]


@dataclass(frozen=True)
class Glm53FlashFfnLayer:
    """A layer's FFN half packed for its monokernel.

    Attributes:
        decode: The selected launch kernel.
        compile: The selected compile-only kernel.
        allocate: The selected kernel's output and workspace allocator.
        weights: The kernel's packed operands (opaque to the caller).
        scratch_pairs: int64 mailbox pairs the widest launch needs, on the
            TP group's symmetric heap. One buffer serves every layer.
        max_rows: The most token rows a launch serves.
        tail: Whether the layer was packed with the next layer's attention
            boundary (its launches may end with it).
        dsa: Whether the layer was packed with the next layer's DSA
            attention front (its launches with a tail run it).
        dense: Whether the layer is a dense layer (its launches run its
            dense MLP), not a MoE layer.
        refusals: Why its launches refuse some row counts below
            ``max_rows``, by row count: the regular path runs another tile
            there, which the launch does not reproduce (a DSA front's
            indexer query on one row). Empty when every count launches.
    """

    decode: Any
    compile: Any
    allocate: Any
    weights: Any
    scratch_pairs: int
    max_rows: int
    tail: bool
    dsa: bool
    dense: bool
    refusals: dict[int, str]


@dataclass(frozen=True)
class Glm53FlashDsaFront:
    """A DSA front's outputs (a launch's tail before a DSA layer),
    ``max_rows`` rows each (a launch writes the leading rows).

    Attributes:
        query: E4M3 ``[rows, heads, kv_lora]``: the absorbed query, the
            sparse core's (the regular MLA prologue's output).
        index_query: BF16 ``[rows, index_heads, index_dim]``: the indexer's
            rotated query.
        index_kwg: BF16 ``[rows, 2 index_dim + index_heads]``: the indexer's
            key (before its norm), head weights and pool gate.
        workspace: The front's own buffers (opaque to the caller).
    """

    query: torch.Tensor
    index_query: torch.Tensor
    index_kwg: torch.Tensor
    workspace: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class Glm53FlashDsaCaches:
    """The caches a DSA front writes in a decode step and their addressing,
    as the regular MLA prologue and KPool append take them.

    Attributes:
        kv_cache: The layer's E4M3 MLA cache: ``[slots, 1, kv_lora]`` rows
            or a ``[pages, page, 1, kv_lora]`` view of them.
        locs: int32 or int64 ``[rows]``: the rows' cache write locations.
        tail_k, tail_g: BF16 ``[slots, tail, index_dim]``: the layer's
            KPool tail rings (keys and gates).
        seq_lens: int32 or int64 ``[requests]``: the lengths after the
            verify.
        slots: int32 or int64 ``[requests]``: the requests' pool slots.
        table: int32 or int64 ``[requests, columns]``: the page table.
        index_k: E4M3 ``[pages, index_rows, index_dim]``: the index plane's
            values; ``index_s``: FP32 ``[pages, index_rows, 1]``: its scales.
    """

    kv_cache: torch.Tensor
    locs: torch.Tensor
    tail_k: torch.Tensor
    tail_g: torch.Tensor
    seq_lens: torch.Tensor
    slots: torch.Tensor
    table: torch.Tensor
    index_k: torch.Tensor
    index_s: torch.Tensor


@dataclass(frozen=True)
class Glm53FlashFfnOutputs:
    """A launch's outputs and workspaces, ``max_rows`` rows each (a launch
    uses the leading rows). Allocate them with :func:`glm53_flash_ffn_outputs`.

    Attributes:
        residual: BF16 ``[rows, 4, H]``: the streams after the FFN
            sublayer's post (the layer's output).
        post, comb: With a tail, the next layer's attention post ``[rows,
            4]`` and comb ``[rows, 4, 4]`` mixes (FP32).
        x: With a tail, the next layer's BF16 attention input ``[rows, H]``.
        codes, scales: With a tail, ``x``'s E4M3 codes ``[rows, H]`` and FP32
            group-128 scales ``[rows, H / 128]`` (``mhc_pre_fp8_group128``'s
            form).
        workspace: The launch's own buffers (opaque to the caller), among
            them the expert tasks' int32 ticket counter, 0 between launches.
        dsa: A DSA front's outputs (allocated for a layer packed with one),
            or None.
    """

    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    x: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    workspace: tuple[torch.Tensor, ...]
    dsa: Glm53FlashDsaFront | None


def _select(mode: str, max_rows: int):
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    return select_kernel("monokernel", mode, signature, traits={"rows": max_rows})


def prepare_glm53_flash_ffn(
    max_rows: int, tensors: dict[str, Any], world: int
) -> Glm53FlashFfnLayer:
    """Pack a GLM-5.3-Flash layer's FFN half for its monokernel: a MoE
    layer's, or with ``dense`` a dense layer's.

    Args:
        max_rows: The most token rows a decode step will launch it with.
        tensors: The layer's weights by role, as the regular path holds them:

            * ``hc_fn``, ``hc_scale``, ``hc_base``: the FFN sublayer's mHC
              mixing projection (FP32 ``[24, 4 H]``), scales ``[3]`` and
              biases ``[24]``;
            * ``norm``: the FFN norm's BF16 weight ``[H]``;
            * a MoE layer's ``gate``: the router's BF16 weight ``[E, H]``;
              ``bias``: its FP32 ``e_score_correction_bias`` ``[E]``;
              ``experts``: the routed experts' MoE layer, with the gfx950
              A4W4 MXFP4 N16 banks and the shared expert it runs (read in
              place);
            * a dense layer's ``dense``: its MLP, as the regular path's
              block-FP8 projections hold it (read in place): ``w13`` and
              ``s13`` (``gate_up_proj``'s E4M3 weight ``[2 I, H]``, the
              gate rows then the up rows, and its FP32 128x128 block
              scales), ``w2`` and ``s2`` (``down_proj``'s ``[H, I]``);
              ``expert_inter``: the MoE layers' expert width a rank holds
              (every launch shares their mailbox layout); ``fp8_rows``: the
              row counts at which the regular path's producers quantize the
              projections' inputs (``takes_group_fp8_rows``; the regular
              GEMM's tile, which the launch reproduces, depends on it);
            * ``constants``: the model constants the kernel bakes in, checked
              against them, and the epsilons it takes: ``rms_eps`` (the mHC
              mixes' RMS), ``hc_eps``, ``norm_eps`` (the FFN norm's),
              ``sinkhorn_iters``, ``swiglu_limit``, and a MoE layer's
              ``routed_scale``, ``top_k``, ``n_group``, ``topk_group``,
              ``norm_topk_prob``, ``scoring_func``;
            * ``tail`` (optional): the next layer's attention boundary, for
              launches that end with it: its mHC ``hc_fn``, ``hc_scale``,
              ``hc_base``, its attention norm's BF16 weight ``norm`` and
              ``norm_eps``;
            * ``dsa`` (optional, with ``tail``): the next layer's DSA
              attention front, as the regular layer holds it: ``w_qkv`` and
              ``s_qkv`` (the fused ``q_a | kv_a`` projection's E4M3 weight
              and FP32 128x128 block scales), ``w_qn`` and ``w_kvn`` (the
              latent norms' weights), ``w_qb`` and ``s_qb`` (``q_b``), the
              indexer's BF16 ``w_ik`` (``wk | weights_proj``), ``w_ig`` (the
              pool gate) and ``w_iq`` (``wq_b``), its key norm's FP32
              ``ln_w`` and ``ln_b``, its FP32 ``ape`` ``[pool, index_dim]``,
              the BF16 absorbed key projection ``w_kc`` ``[heads, kv_lora,
              nope]``, and ``constants``: ``tokens`` (a request's tokens a
              step), ``page`` (the MLA cache's page), ``index_rows`` (pools
              of an index page), ``norm_eps`` (the latent norms') and
              ``index_eps`` (the key norm's).
        world: Ranks of the tensor-parallel group.

    Returns:
        The packed layer.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform or
            max_rows.
        ValueError: A weight's dtype, shape or layout, or a model constant,
            is not the one the kernel supports.
    """
    prepare = _select("glm53_flash_ffn_prepare", max_rows)
    weights, scratch_pairs, refusals = prepare(
        tensors=tensors, max_rows=max_rows, world=world
    )
    return Glm53FlashFfnLayer(
        decode=_select("glm53_flash_ffn_decode", max_rows),
        compile=_select("glm53_flash_ffn_compile", max_rows),
        allocate=_select("glm53_flash_ffn_outputs", max_rows),
        weights=weights,
        scratch_pairs=scratch_pairs,
        max_rows=max_rows,
        tail="tail" in tensors,
        dsa="dsa" in tensors,
        dense="dense" in tensors,
        refusals=refusals,
    )


def glm53_flash_ffn_outputs(
    layer: Glm53FlashFfnLayer, device: torch.device
) -> Glm53FlashFfnOutputs:
    """Allocate one launch's outputs and workspaces for ``layer.max_rows``
    rows (any packed layer of the model, MoE or dense: they share the
    shapes; a layer packed with a DSA front also allocates the front's)."""
    return layer.allocate(weights=layer.weights, rows=layer.max_rows, device=device)


def glm53_flash_ffn_decode(
    layer: Glm53FlashFfnLayer,
    *,
    attn_part: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    outputs: Glm53FlashFfnOutputs,
    tail: bool,
    scratch: torch.Tensor,
    step: torch.Tensor,
    layer_index: int,
    parity: int,
    bases: torch.Tensor,
    rank: int,
    dsa: Glm53FlashDsaCaches | None,
) -> None:
    """One decode step of a packed layer's FFN half (every rank of the TP
    group runs it at once).

    Args:
        layer: From :func:`prepare_glm53_flash_ffn`.
        attn_part: This rank's BF16 attention output partial ``[rows, H]``
            (``o_proj``'s output, not reduced), contiguous; ``rows <=
            layer.max_rows``.
        residual: BF16 ``[rows, 4, H]`` residual streams entering the layer.
        post, comb: The attention sublayer's FP32 mixes ``[rows, 4]`` and
            ``[rows, 4, 4]`` (``[input stream, output stream]``).
        outputs: The launch's outputs and workspaces
            (:func:`glm53_flash_ffn_outputs`); the launch writes the leading
            ``rows`` rows.
        tail: Whether the launch ends with the next layer's attention
            boundary (a layer packed with ``tail``).
        scratch: int64 mailbox pairs on the TP group's symmetric heap, at
            least ``layer.scratch_pairs``. Nothing clears it.
        step: int32 ``[1]`` device step counter (moves once a forward).
        layer_index: The layer's launch slot, below 64.
        parity: The peer regions' copy: alternates from one launch to the
            next on every rank.
        bases: int64 ``[world]`` symmetric heap bases of the group.
        rank: This rank in the group.
        dsa: With a tail of a layer packed with a DSA front, the caches the
            front writes (into ``outputs.dsa``); None otherwise.

    A launch of a dense layer runs its dense MLP in place of the router and
    the experts; the outputs are the same.
    """
    if tail and not layer.tail:
        raise ValueError("a launch with a tail needs a layer packed with one")
    if (dsa is not None) != (tail and layer.dsa):
        raise ValueError(
            "a launch with a tail of a layer packed with a DSA front, and only "
            "such a launch, takes the front's caches"
        )
    rows = attn_part.shape[0]
    if not 1 <= rows <= layer.max_rows:
        raise ValueError(f"a launch serves 1 to {layer.max_rows} rows, got {rows}")
    layer.decode(
        weights=layer.weights,
        attn_part=attn_part,
        residual=residual,
        post=post,
        comb=comb,
        outputs=outputs,
        tail=tail,
        scratch=scratch,
        step=step,
        layer_index=layer_index,
        parity=parity,
        bases=bases,
        rank=rank,
        dsa=dsa,
    )


def glm53_flash_ffn_compile(
    layer: Glm53FlashFfnLayer,
    rows: int,
    device: torch.device,
    rank: int,
    tail: bool,
) -> None:
    """Compile a launch without running it, so every rank holds its binary
    before the first launch that waits on the others.

    Args:
        layer: A packed layer from :func:`prepare_glm53_flash_ffn`; every
            layer shares its binaries.
        rows: The launch's token rows (at most ``layer.max_rows``).
        device: The device to compile for.
        rank: This rank in the tensor-parallel group (the rank is part of the
            binary).
        tail: Whether the launch ends with the next layer's attention
            boundary (with a layer packed with a DSA front, also the front).
    """
    layer.compile(weights=layer.weights, rows=rows, device=device, rank=rank, tail=tail)


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.model.glm53_flash.monokernel.gluon  # noqa: E402,F401
