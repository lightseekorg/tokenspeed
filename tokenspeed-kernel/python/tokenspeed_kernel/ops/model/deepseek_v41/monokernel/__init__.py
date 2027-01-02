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

"""DeepSeek V4.1 decode monokernels (``docs/design/monokernel.md``).

The layer launch runs a decoder layer as one persistent launch a
tensor-parallel rank: the attention front (projections, norms, RoPE, the
step's SWA rows, an index source's selection), the attention core, the
output projections, the attention output's all-reduce, the attention
sublayer's mHC post, the FFN sublayer's mixes and norm, the router, the
shared and routed experts and the MoE output's all-reduce. The FFN launch
runs only the FFN half, from the attention output partial. The runtime packs
a layer once after loading (:func:`prepare_deepseek_v41_ffn`) and runs it each
decode step (:func:`deepseek_v41_layer_decode`, :func:`deepseek_v41_ffn_decode`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "CompressorWrite",
    "DraftContext",
    "DraftWalk",
    "FusedFfnLayer",
    "IndexSelection",
    "deepseek_v41_draft_context",
    "deepseek_v41_draft_walk",
    "deepseek_v41_ffn_compile",
    "deepseek_v41_ffn_decode",
    "deepseek_v41_layer_compile",
    "deepseek_v41_layer_decode",
    "deepseek_v41_peer_embed",
    "deepseek_v41_woa_codes",
    "prepare_deepseek_v41_draft_context",
    "prepare_deepseek_v41_draft_walk",
    "prepare_deepseek_v41_ffn",
    "prepare_deepseek_v41_peer_embed",
]


@dataclass(frozen=True)
class FusedFfnLayer:
    """A decoder layer's FFN half packed for its monokernel.

    Attributes:
        decode: The selected FFN launch kernel.
        compile: The selected compile-only kernel of the FFN launch. It takes
            the packed weights, the row count, the device and the rank, not
            decode's arguments.
        weights: The kernel's packed operands (opaque to the caller).
        scratch_pairs: int64 mailbox pairs the widest launch needs, on the
            TP group's symmetric heap. One buffer serves every layer.
        max_rows: The most token rows a launch serves.
        layer: The selected layer launch kernel (a layer packed with
            ``front`` and ``head``), else None.
        layer_compile: Its compile-only kernel, else None.
        engram_max_rows: The most token rows of a launch that writes the next
            layer's Engram (``engram_tail``).
    """

    decode: Any
    compile: Any
    weights: Any
    scratch_pairs: int
    max_rows: int
    layer: Any
    layer_compile: Any
    engram_max_rows: int


@dataclass(frozen=True)
class IndexSelection:
    """An index source's top-k selection for its attention front.

    An index source's top-k selection for its attention front: the
    geometry the regular ``index_topk`` scores with and the outputs it fills.

    Attributes:
        kind: ``"full"`` (score the visible rows), ``"produce"`` (also select
            the candidate blocks) or ``"reindex"`` (score the candidates).
        cache: The owner's MXFP4 index cache, uint8 ``[pages, 64, 68]``.
        table: int32 ``[rows, pages]`` a row's index cache pages (-1 none).
        visible: int32 ``[rows]`` a row's visible index rows.
        candidates: int32 ``[rows, blocks]`` a Reindex row's candidate
            blocks, else None.
        slot_table: The owner's int32 block table ``[requests, pages]``.
        ratio: Raw tokens a global cache row.
        slot_pages: The owner's global cache pages.
        positions: int64 ``[rows]`` and ``requests`` int ``[rows]``.
        rows_out: int32 ``[rows, 512]`` the selected logical rows,
            position-sorted, then -1; ``lens_out`` int32 ``[rows]``.
        slots_out: int32 ``[rows, 512]`` their global cache slots (-1 none).
        blocks_out: int32 ``[rows, capacity]`` the candidate source's
            selected blocks, position-sorted, then -1; ``block_lens`` int32
            ``[rows]`` (unused but for ``"produce"``).
        group: Consecutive rows of one request (a decode step's tokens a
            request), whose Full scores read the same keys.
        split: Whether ``rows_out``, ``lens_out`` and ``slots_out`` sit at
            one offset of the group's symmetric heap on every rank, so the
            ranks may split the selection's requests (each writes its own to
            every rank).
    """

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


@dataclass(frozen=True)
class CompressorWrite:
    """A KV source's compressor write for its attention front.

    A KV source's compressor write for its attention front: the step's
    pair plan and the caches the regular ``compress`` and ``write_global``
    fill.

    Attributes:
        active: bool ``[rows]`` a pair ends at the row (ratio 2).
        pair_positions, pair_requests: int64 ``[rows]`` the pair's start
            position (-1 none) and request (ratio 2).
        previous: int64 ``[rows]`` the pair's first row in the step, else -1.
        read_slots, write_slots: int64 ``[rows]`` the tail slots the pair
            reads and the row writes (-1 none).
        tail: The FP32 compressor tail ``[pages, 2, 2, 512]`` (ratio 2), else
            None.
        positions, requests: int64 ``[rows]`` the rows' positions and
            requests (ratio 1).
        table: The owner's int32 block table ``[requests, pages]``;
            ``pages`` its cache pages.
        glb: The owner's global cache, uint8 ``[pages, 64, 288]``.
        idx: Its index cache, uint8 ``[pages, 64, 68]``.
    """

    active: torch.Tensor
    pair_positions: torch.Tensor
    pair_requests: torch.Tensor
    previous: torch.Tensor
    read_slots: torch.Tensor
    write_slots: torch.Tensor
    tail: torch.Tensor | None
    positions: torch.Tensor
    requests: torch.Tensor
    table: torch.Tensor
    pages: int
    glb: torch.Tensor
    idx: torch.Tensor


@dataclass(frozen=True)
class DraftWalk:
    """The DSpark draft's greedy block walk, packed for its kernel.

    Attributes:
        launch: The selected walk kernel.
        scratch_pairs: The int64 mailbox pairs its widest walk needs.
        max_requests: The most requests a walk serves.
    """

    launch: Any
    scratch_pairs: int
    max_requests: int


@dataclass(frozen=True)
class DraftContext:
    """The DSpark draft's context KV write, packed for its kernel.

    Attributes:
        launch: The selected kernel.
        scratch_pairs: The int64 mailbox pairs its widest launch needs.
        max_rows: The most rows a launch serves.
    """

    launch: Any
    scratch_pairs: int
    max_rows: int


def _select(mode: str, max_rows: int):
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    return select_kernel("monokernel", mode, signature, traits={"rows": max_rows})


def deepseek_v41_woa_codes(
    woa: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Encode a BF16 wo_a as the layer launch reads it.

    Args:
        woa: BF16 ``[groups, 1024, 4096]``.

    Returns:
        The group-32 E4M3 codes ``[groups, 1024, 4096]`` and UE8M0
        exponents ``[groups, 1024, 128]`` that dequantize to ``woa``
        exactly (a group's exponent is the smallest whose scale brings its
        largest magnitude within 448), as a dequantized FP8 checkpoint holds
        it; None when no such codes exist.
    """
    x = woa.float().view(*woa.shape[:-1], woa.shape[-1] // 32, 32)
    amax = x.abs().amax(dim=-1)
    bits = (amax / 448.0).view(torch.int32)
    e = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    e = torch.where(amax > 0, e, torch.full_like(e, 127))
    scale = (e << 23).view(torch.float32)
    codes = (x / scale[..., None]).to(torch.float8_e4m3fn)
    if not torch.equal((codes.float() * scale[..., None]).bfloat16(), woa.view_as(x)):
        return None
    return codes.view(woa.shape).contiguous(), e.to(torch.uint8).contiguous()


def prepare_deepseek_v41_ffn(
    max_rows: int, tensors: dict[str, Any], world: int
) -> FusedFfnLayer:
    """Pack a DeepSeek V4.1 decoder layer's FFN half for its monokernel.

    Args:
        max_rows: The most token rows a decode step will launch it with.
        tensors: The layer's weights by role, as the regular path holds them:

            * ``hc_fn``, ``hc_scale``, ``hc_base``: the FFN sublayer's mHC
              mixing projection (FP32 ``[24, 4 H]``), scales ``[3]`` and
              biases ``[24]``;
            * ``norm``: the FFN norm's BF16 weight ``[H]``;
            * ``gate``: the router's BF16 weight ``[E, H]``; ``bias``: its
              FP32 ``e_score_correction_bias`` ``[E]``;
            * ``shared``: the shared expert's E4M3 ``gate_up`` ``[2 I, H]``
              and UE8M0 scales ``[2 I, H / 32]``, its ``down`` ``[H, I]`` and
              scales ``[H, I / 32]`` (this rank's ``I``);
            * ``experts``: the routed experts' MoE layer (its gfx950 Gluon
              MXFP4 weights, read in place);
            * ``constants``: the model constants the kernel bakes in, checked
              against them;
            * ``tail`` (optional): the next layer's attention boundary, for
              launches that end with it (:func:`deepseek_v41_ffn_decode`'s
              ``tail_outputs``): its mHC ``hc_fn``, ``hc_scale``, ``hc_base``
              (as above), its attention norm's BF16 weight ``norm`` and
              ``rms_eps``;
            * ``front`` (optional): the layer's attention front for
              :func:`deepseek_v41_layer_decode`: ``wqkv`` E4M3 ``[1792, H]``
              (wq_a's rows, then wkv's) and ``wqkv_s`` UE8M0 ``[1792, H /
              32]``, ``q_norm`` BF16 ``[1280]`` and ``kv_norm`` BF16
              ``[512]`` with their epsilons ``q_eps`` and ``kv_eps``, ``wqb``
              E4M3 ``[heads 512, 1280]`` and ``wqb_s`` ``[heads 512, 40]``,
              and ``cos_sin``, the FP32 RoPE table ``[positions, 64]``
              (cosines, then sines); for an index source, ``index``: the
              indexer's ``wqb`` E4M3 ``[32 x 128, 1280]`` and ``wqb_s``
              ``[32 x 128, 40]``, ``wp`` (``weights_proj``) BF16 ``[32, H]``
              and the head weight ``scale``; ``entry``: the layer's
              attention mixes (``hc_fn``, ``hc_scale``, ``hc_base``) and
              norm ``norm``, for a front from the residual streams; for a KV
              source,
              ``compress``: the compressor's BF16 projection ``w``
              (``wkv_wgate`` ``[1024, H]`` at ``ratio`` 2, ``wkv``
              ``[512, H]`` at 1), its norm ``norm`` ``[512]`` and ``eps``,
              the indexer's key projection ``wk`` ``[128, 512]`` and key
              norm ``k_norm`` ``[128]`` and ``k_eps``;
            * ``engram`` (optional): the next layer's Engram, for launches
              that write it before the next boundary: this rank's rows
              ``start`` .. ``end`` of the E4M3 ``table`` ``[part, 256]``
              and UE8M0 ``table_s`` ``[part, 8]`` of ``total`` rows, ``wkv``
              E4M3 ``[5 H, 6144]`` and ``wkv_s`` ``[5 H, 192]``, ``qw`` and
              ``kw`` BF16 ``[4, H]`` and ``eps``;
            * ``head`` (optional): the output projections that a launch from
              the attention output runs first (``proj``): ``woa`` E4M3
              ``[groups, 1024, 4096]`` and ``woa_s`` UE8M0 ``[groups, 1024,
              128]`` (:func:`deepseek_v41_woa_codes`; the launch runs wo_a in
              E4M3 on the E4M3-rounded attention output), or ``woa`` BF16
              without ``woa_s``, which packing encodes (a copy), ``wob`` E4M3
              ``[H, groups 1024]`` and ``wob_s`` UE8M0 ``[H, groups 32]``.
        world: Ranks of the tensor-parallel group.

    Returns:
        The packed layer: the selected FFN decode and compile-only kernels,
        the packed weights, the int64 mailbox pairs (``scratch_pairs``) its
        widest launch needs and ``max_rows``, the most rows a launch serves;
        for a layer packed with ``front`` and ``head``, ``layer`` and
        ``layer_compile``, the selected layer launch and its compile-only
        kernel (:func:`deepseek_v41_layer_decode`,
        :func:`deepseek_v41_layer_compile`), else None, and
        ``engram_max_rows``, the most rows of a launch that writes the next
        layer's Engram.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform or
            max_rows.
        ValueError: A weight's dtype, shape or layout, or a model constant,
            is not the one the kernel supports.
    """
    prepare = _select("deepseek_v41_ffn_prepare", max_rows)
    weights, scratch_pairs, engram_max_rows = prepare(
        tensors=tensors, max_rows=max_rows, world=world
    )
    fused = "front" in tensors and "head" in tensors
    return FusedFfnLayer(
        decode=_select("deepseek_v41_ffn_decode", max_rows),
        compile=_select("deepseek_v41_ffn_compile", max_rows),
        weights=weights,
        scratch_pairs=scratch_pairs,
        max_rows=max_rows,
        layer=_select("deepseek_v41_layer_decode", max_rows) if fused else None,
        layer_compile=(
            _select("deepseek_v41_layer_compile", max_rows) if fused else None
        ),
        engram_max_rows=engram_max_rows,
    )


def deepseek_v41_ffn_decode(
    layer: FusedFfnLayer,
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
    tail_outputs: tuple[torch.Tensor, ...] | None = None,
    engram: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """One decode step of a packed layer's FFN half (every rank of the TP
    group runs it at once).

    Args:
        layer: From :func:`prepare_deepseek_v41_ffn`.
        attn_part: This rank's BF16 attention output partial ``[rows, H]``
            (``wo_b``'s output, not reduced); ``rows <= layer.max_rows``.
        residual: BF16 ``[rows, 4, H]`` residual streams entering the layer.
        post, comb, pre: The attention sublayer's FP32 mixes ``[rows, 4]``,
            ``[rows, 4, 4]`` (``[input stream, output stream]``), ``[rows,
            4]``.
        residual_out: BF16 ``[rows, 4, H]``: the streams after the attention
            sublayer's post.
        pre_out, post_out, comb_out: The FFN sublayer's mixes, as ``pre``,
            ``post``, ``comb``.
        out: BF16 ``[rows, H]``: the MoE output, all-reduced.
        scratch: int64 mailbox pairs on the TP group's symmetric heap, at least
            ``layer.scratch_pairs``. Nothing clears it.
        step: int32 ``[1]`` device step counter (moves once a forward).
        layer_index: The layer's launch slot, below 64.
        parity: The peer regions' copy: alternates from one launch to the
            next on every rank.
        bases: int64 ``[world]`` symmetric heap bases of the group.
        rank: This rank in the group.
        proj: With a layer packed with ``head``: attn_part is instead the
            attention output, BF16 ``[rows, heads, 512]`` (rows may be
            strided), and the launch runs wo_a and wo_b first.
        core: With ``proj``: None, or the attention core's operands, and
            the launch starts from the rotated query (attn_part): the query
            BF16 ``[rows, heads, 512]``, the layer's SWA cache, the window's
            int32 slots ``[rows, 128]`` and lengths, the global cache, the
            int32 top-k slots ``[rows, 512]`` (``[rows, 0]`` for a layer
            that attends only its window) and lengths, the FP32 sink,
            the positions, the FP32 inverse RoPE table ``[positions, 64]``
            and the softmax scale.
        tail_outputs: None, or (for a layer packed with ``tail``) the next
            layer's attention boundary, which the launch then ends with
            instead of ``out`` (left unwritten): BF16 ``[rows, 4, H]`` the
            streams after the FFN sublayer's post, FP32 ``[rows, 4]``,
            ``[rows, 4]``, ``[rows, 4, 4]`` the next layer's attention pre,
            post and comb mixes, BF16 ``[rows, H]`` its attention input
            (normed), that input's group-32 E4M3 codes ``[rows, H]``
            and uint8 UE8M0 scales ``[rows, H / 32]``, BF16 ``[rows, H]``
            the streams' mean (the next layer's DSpark input tap), and last
            FP32 ``[rows, H / 32, 26]`` (contiguous, may be flat) the join's
            partial sums of the next layer's attention mixes, which the
            launch stores for that layer's front (its ``mixes``).
        engram: With ``tail_outputs``, for a layer packed with ``engram``
            (the next layer's Engram): its int64 hash ids ``[rows, 24]``
            and bool row mask ``[rows]``; the launch writes the Engram into
            the streams before the next boundary. Else None.
    """
    layer.decode(
        weights=layer.weights,
        attn_part=attn_part,
        residual=residual,
        post=post,
        comb=comb,
        pre=pre,
        residual_out=residual_out,
        pre_out=pre_out,
        post_out=post_out,
        comb_out=comb_out,
        out=out,
        scratch=scratch,
        step=step,
        layer_index=layer_index,
        parity=parity,
        bases=bases,
        rank=rank,
        tail_outputs=tail_outputs,
        proj=proj,
        core=core,
        engram=engram,
    )


def deepseek_v41_ffn_compile(
    layer: FusedFfnLayer,
    rows: int,
    device: torch.device,
    rank: int,
    tail: bool,
    engram_tail: bool,
) -> None:
    """Compile an FFN launch from the attention output partial without
    running it, so every rank holds its binary before the first launch that
    waits on the others.

    Args:
        layer: A packed layer from :func:`prepare_deepseek_v41_ffn`; every
            layer shares its binaries.
        rows: The launch's token rows (at most ``layer.max_rows``).
        device: The device to compile for.
        rank: This rank in the tensor-parallel group (the rank is part of the
            binary).
        tail: Whether the launch ends with the next layer's attention
            boundary.
        engram_tail: Whether the launch writes the next layer's Engram
            before its boundary (needs ``tail``, a layer packed with
            ``engram`` and at most ``layer.engram_max_rows`` rows).
    """
    layer.compile(
        weights=layer.weights,
        rows=rows,
        device=device,
        rank=rank,
        tail=tail,
        engram_tail=engram_tail,
    )


def deepseek_v41_layer_decode(
    layer: FusedFfnLayer,
    x8: torch.Tensor,
    x8s: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    swa: torch.Tensor,
    q_out: torch.Tensor,
    qc_out: torch.Tensor,
    qs_out: torch.Tensor,
    x: torch.Tensor | None,
    index_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    select: IndexSelection | None,
    compress: CompressorWrite | None,
    entry: tuple | None,
    mixes: tuple[torch.Tensor, ...] | None,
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
    tail_outputs: tuple[torch.Tensor, ...] | None = None,
    engram: tuple[torch.Tensor, torch.Tensor] | None = None,
    fold: tuple[bool, bool] = (False, False),
    swa_null_page: bool = True,
    token: tuple[bool, bool, int] = (False, False, 0),
    advance: bool = False,
) -> bool:
    """One decode step of a packed decoder layer as one launch (every rank
    of the TP group runs it at once).

    The attention front (wq_a_wkv, the q and kv norms, wq_b and the RoPE of
    the query and of the SWA rows; for an index source also the indexer's
    query and its top-k selection, after a KV source's compressor), then
    the FFN launch's stages from the rotated query (the attention core, the
    output projections and the FFN half).

    Args:
        layer: From :func:`prepare_deepseek_v41_ffn`, packed with ``front``
            and ``head``.
        x8, x8s: The attention input's group-32 E4M3 codes ``[rows, H]`` and
            uint8 UE8M0 exponents ``[rows, H / 32]``.
        positions: int64 ``[rows]`` token positions.
        slots: int64 ``[rows]`` the rows' SWA slots (a slot of page 0, or
            past the cache, writes nothing).
        swa: The layer's page-planar SWA cache, uint8 ``[pages, 64, 528]``.
        q_out: BF16 ``[rows, heads, 512]``: the rotated query (also
            ``core``'s first operand).
        qc_out, qs_out: The normed q latent's E4M3 codes ``[rows, 1280]``
            and uint8 exponents ``[rows, 40]``.
        x: The attention input, BF16 ``[rows, H]``, with ``index_out``.
        index_out: For a layer packed with ``front``'s ``index``, the
            indexer's query as the gfx950 scorer reads it: E2M1 codes uint8
            ``[rows, 32, 64]``, UE8M0 exponents int32 ``[rows, 32]`` (four
            bytes a head, little-endian) and the scaled FP32 head weights
            ``[rows, 32]``; else None.
        select: With ``index_out``, the top-k selection the front runs
            from the indexer's query.
        compress: For a layer packed with ``front``'s ``compress``, the
            compressor write the front runs (before the selection), else
            None.
        entry: For a layer packed with ``front``'s ``entry`` whose input no
            launch computed: the complete BF16 residual streams ``[rows, 4,
            H]``, the FP32 incoming pre mix ``[rows, 4]``, and the outputs:
            the attention sublayer's FP32 pre, post and comb mixes and the
            BF16 attention input ``[rows, H]``; the front then writes
            ``x8``, ``x8s`` (and reads ``x`` as) that input. Else None.
        mixes: For a front whose previous launch ended with this layer's
            boundary but not its mixes: the layer's FP32 ``hc_attn_scale``
            ``[3]`` and ``hc_attn_base`` ``[24]``, the FP32 pre, post and comb
            outputs ``[rows, 4]``, ``[rows, 4]``, ``[rows, 4, 4]`` and that
            launch's join partials (its ``tail_outputs``' last). Else None.
        residual, post, comb, pre, residual_out, pre_out, post_out,
            comb_out, out: As :func:`deepseek_v41_ffn_decode`'s; ``post``,
            ``comb`` and ``pre`` are the front's mix outputs with ``entry``
            or ``mixes`` (the launch hands them over itself).
        core: The attention core's operands, as
            :func:`deepseek_v41_ffn_decode`'s, the query first.
        scratch, step, layer_index, parity, bases, rank, tail_outputs,
            engram: As :func:`deepseek_v41_ffn_decode`'s.
        fold: For a plain layer (no selection, compressor, entry or Engram
            write, with the next boundary): (fold_in, fold_out). With
            fold_out the launch leaves the next layer's input codes
            unnormalized (no xa); with fold_in its front applies the last
            launch's join's rsqrt (that launch had fold_out).
        swa_null_page: Whether ``swa``'s page 0 is the null page, which
            the front does not write (a slot in it writes nothing). Without
            it, ``slots`` may address page 0 (a DSpark draft window's block
            rows).
        token: ``(token_parallel, token_input, token_exit)``: the per-row
            stages run on the rank's own rows of ``rows / TP``; the front's
            input comes from the last (token-parallel) launch's owners; the
            launch ends with the peers' rows of its boundary (2) or of its
            tap (1) copied into this rank's ``tail_outputs`` (which then sit
            at one offset of the symmetric heap on every rank).
        advance: Whether the launch is the forward's last: a plain layer's
            launch then also moves ``step`` on as it ends.

    Returns:
        Whether the launch moved ``step`` on (the caller then does not).
    """
    return layer.layer(
        weights=layer.weights,
        x8=x8,
        x8s=x8s,
        positions=positions,
        slots=slots,
        swa=swa,
        q_out=q_out,
        qc_out=qc_out,
        qs_out=qs_out,
        x=x,
        index_out=index_out,
        select=select,
        compress=compress,
        entry=entry,
        mixes=mixes,
        residual=residual,
        post=post,
        comb=comb,
        pre=pre,
        residual_out=residual_out,
        pre_out=pre_out,
        post_out=post_out,
        comb_out=comb_out,
        out=out,
        core=core,
        scratch=scratch,
        step=step,
        layer_index=layer_index,
        parity=parity,
        bases=bases,
        rank=rank,
        tail_outputs=tail_outputs,
        engram=engram,
        fold=fold,
        swa_null_page=swa_null_page,
        token=token,
        advance=advance,
    )


def deepseek_v41_layer_compile(
    layer: FusedFfnLayer,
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
    """Compile a layer launch for ``rows`` rows without running it.

    Args:
        layer: A layer packed with ``front`` and ``head`` (with its
            ``index`` for a ``select``); every layer shares its binaries.
        rows: The launch's token rows (at most ``layer.max_rows``).
        device: The device to compile for.
        rank: This rank in the tensor-parallel group.
        select: None, or the :class:`IndexSelection` ``kind`` the front runs.
        select_shapes: With ``select``, the index table's pages, the
            candidate blocks a Reindex row, the candidate capacity, the
            global cache's ratio and the rows of a request, optionally
            :attr:`IndexSelection.split`; else (). A
            ``select`` of a layer packed with ``compress`` compiles its front
            with the compressor.
        entered: Whether the front starts from the residual streams (its
            ``entry``).
        mixes: Whether the front first computes the layer's attention mixes
            from the previous launch's join partials (its ``mixes``).
        tail: Whether the launch ends with the next layer's attention
            boundary.
        core_widths: The attention core's (window, top-k) widths.
        engram_tail: Whether the launch writes the next layer's Engram
            before its boundary.
        fold: As :func:`deepseek_v41_layer_decode`'s.
        token: As :func:`deepseek_v41_layer_decode`'s.
        advance: As :func:`deepseek_v41_layer_decode`'s.
    """
    layer.layer_compile(
        weights=layer.weights,
        rows=rows,
        device=device,
        rank=rank,
        select=select,
        select_shapes=select_shapes,
        entered=entered,
        mixes=mixes,
        tail=tail,
        core_widths=core_widths,
        engram_tail=engram_tail,
        fold=fold,
        token=token,
        advance=advance,
    )


def prepare_deepseek_v41_draft_walk(
    max_requests: int, local_vocab: int, block: int, world: int
) -> DraftWalk:
    """Select the DSpark draft's greedy block walk for walks of up to
    ``max_requests`` requests over shards of ``local_vocab`` ids, ``block``
    positions and ``world`` ranks.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform or
            max_requests.
    """
    prepare = _select("deepseek_v41_draft_walk_prepare", max_requests)
    return DraftWalk(
        launch=_select("deepseek_v41_draft_walk", max_requests),
        scratch_pairs=prepare(
            max_requests=max_requests,
            local_vocab=local_vocab,
            block=block,
            world=world,
        ),
        max_requests=max_requests,
    )


def prepare_deepseek_v41_draft_context(
    max_rows: int, hidden: int, taps: int, world: int = 1
) -> DraftContext:
    """Select the DSpark draft's context KV write for launches of up to
    ``max_rows`` rows of ``taps`` captured ``hidden``-wide states, on a group
    of ``world`` ranks.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform or
            max_rows.
    """
    prepare = _select("deepseek_v41_draft_context_prepare", max_rows)
    return DraftContext(
        launch=_select("deepseek_v41_draft_context", max_rows),
        scratch_pairs=prepare(max_rows=max_rows, hidden=hidden, taps=taps, world=world),
        max_rows=max_rows,
    )


def deepseek_v41_draft_context(
    context: DraftContext,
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
    """Write every DSpark stage's SWA record of the captured rows in one
    launch: ``kv = context_wkv(main_norm(main_proj(taps)))``, stage ``s``'s
    record of ``kv[:, 512 s ..]`` (its kv_norm, RoPE, E4M3) at each row's
    slot of window ``s``. Past one rank each rank projects its rows of
    main_proj and puts them to every rank.

    Args:
        context: The packed write (:func:`prepare_deepseek_v41_draft_context`).
        taps: ``[rows, taps x hidden]`` BF16 captured states.
        main_proj: E4M3 weight ``[hidden, taps x hidden]`` and its UE8M0
            scales; past one rank this rank's ``hidden / world`` rows.
        main_norm: Its weight and epsilon.
        context_wkv: E4M3 weight ``[3 x 512, hidden]`` and its UE8M0 scales.
        positions: ``[rows]`` positions.
        slots: ``[rows]`` SWA slots; a slot in the null page writes nothing.
        kv_norms: Each stage's kv_norm weight.
        kv_eps: kv_norm's epsilon.
        cos_sins: Each stage's FP32 RoPE table ``[positions, 64]``.
        windows: Each stage's uint8 ``[pages, 64, 528]`` SWA-record view.
        scratch: int64 mailbox pairs (``context.scratch_pairs``); past one
            rank on the group's symmetric heap.
        counter: int32 ``[2]`` device counter, zeroed once.
        warmup: Compile and load the kernel without launching it.
        bases: Past one rank, the int64 ``[world]`` heap bases of the group.
        rank: This rank in the group.
        world: The group's ranks (the context's ``world``).
    """
    context.launch(
        taps=taps,
        main_proj=main_proj,
        main_norm=main_norm,
        context_wkv=context_wkv,
        positions=positions,
        slots=slots,
        kv_norms=kv_norms,
        kv_eps=kv_eps,
        cos_sins=cos_sins,
        windows=windows,
        scratch=scratch,
        counter=counter,
        warmup=warmup,
        bases=bases,
        rank=rank,
        world=world,
    )


def prepare_deepseek_v41_peer_embed(max_rows: int) -> Any:
    """Select the embedding read from the owner's shard for lookups of up to
    ``max_rows`` rows.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform or
            max_rows.
    """
    return _select("deepseek_v41_peer_embed", max_rows)


def deepseek_v41_peer_embed(
    launch: Any,
    ids: torch.Tensor,
    out: torch.Tensor,
    weight: torch.Tensor,
    bases: torch.Tensor | None,
    rank: int,
    world: int,
    vocab: int,
    warmup: bool = False,
) -> None:
    """``out[r, k] = table[ids[r]]`` for every ``k``, each rank reading every
    row from its owner's shard of a vocabulary-sharded table on the group's
    symmetric heap (no all-reduce).

    Args:
        launch: The selected kernel (:func:`prepare_deepseek_v41_peer_embed`).
        ids: ``[rows]`` token ids.
        out: ``[rows, copies, hidden]`` BF16, contiguous.
        weight: This rank's ``[per, hidden]`` BF16 shard (ids ``per rank``
            ..) on the symmetric heap, at the same offset on every rank.
        bases: int64 ``[world]`` heap bases; None at world 1.
        rank: This rank in the group.
        world: Ranks of the group.
        vocab: Real ids.
        warmup: Compile and load the kernel without launching it.
    """
    launch(
        ids=ids,
        out=out,
        weight=weight,
        bases=bases,
        rank=rank,
        world=world,
        vocab=vocab,
        warmup=warmup,
    )


def deepseek_v41_draft_walk(
    walk: DraftWalk,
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
    """Sample a DSpark block greedily in one launch on every rank:
    ``out[b, j] = argmax_v (logits[b, j, v] + embedding[x_{j-1}] .
    projection[v])`` over every rank's shard, ``x_{-1}`` the anchor
    ``anchors[b]`` (``dspark_block_greedy_step``'s walk).

    Args:
        walk: The packed walk (:func:`prepare_deepseek_v41_draft_walk`).
        logits: ``[requests, block, local_vocab]`` FP32 base logits of this
            rank's shard, contiguous.
        anchors: ``[requests]`` int32 tokens before the block.
        embedding: ``[vocab, r]`` BF16 bigram table.
        projection: ``[>= num_valid, r]`` BF16 projection shard.
        vocab_start: First id of this rank's shard.
        num_valid: Shard columns that are real ids.
        out: ``[requests, block]`` int32 ids, unit column stride.
        scratch: int64 mailbox pairs (``walk.scratch_pairs``) on the
            group's symmetric heap, at the same offset on every rank.
        counter: int32 ``[1]`` device walk counter (the launch's tags).
        bases: int64 ``[world]`` heap bases; None at world 1.
        rank: This rank in the group.
        world: Ranks of the group.
        warmup: Compile and load the kernel without launching it.
    """
    walk.launch(
        logits=logits,
        anchors=anchors,
        embedding=embedding,
        projection=projection,
        vocab_start=vocab_start,
        num_valid=num_valid,
        out=out,
        scratch=scratch,
        counter=counter,
        bases=bases,
        rank=rank,
        world=world,
        warmup=warmup,
    )


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.model.deepseek_v41.monokernel.gluon  # noqa: E402,F401
