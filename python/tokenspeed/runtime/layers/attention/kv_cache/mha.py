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

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import torch
from tokenspeed_kernel.ops.attention.mxfp4_kv import (
    mxfp4_cache_planes,
    mxfp4_store_kv,
)
from tokenspeed_kernel.ops.attention.prologue import (
    FP4BlockScales,
    HeadKVCache,
    MXFP4Scales,
    MXFP8Scales,
)
from tokenspeed_kernel.ops.kvcache import valid_fp4_kv_layout
from tokenspeed_kernel.ops.kvcache.triton import (
    dequant_gather_kv_mxfp8,
    quantize_store_kv_fp4,
    quantize_store_kv_mxfp8,
    store_kv_cache,
)
from typing_extensions import override

from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    FP4_KV_SCALE_BLOCK_SIZE,
    FP4_VALUE_SCALE_PLANE,
    MXFP8_KV_SCALE_TILE_TOKENS,
    MXFP8_SCALE_BLOCK_SIZE,
    is_flat_kv_plane,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)


GB = 1024 * 1024 * 1024


def _head_rows_are_never_masked(write_mask: torch.Tensor | None) -> None:
    if write_mask is not None:
        raise ValueError("head caches are never sharded; the prologue writes every row")


class MHATokenToKVPool(CachePool):
    # A reused page keeps its previous owner's bytes past the new owner's
    # length. Attention masks those keys (P = 0), but 0 x NaN is NaN, so a
    # page freed by a request that produced NaN would poison its next owner.
    # Zeroing every newly granted page that is not filled whole keeps those
    # tails finite.
    requires_page_zeroing = True

    def zero_new_blocks(self, new_page_ids: Mapping[str, np.ndarray]) -> None:
        """Zero every arena field of newly granted pages.

        Args:
            new_page_ids: Cache group id to this rank's local page ids. An
                empty mapping does nothing.

        The arena is shared by every view over it, so this also clears those
        pages for a draft view of the same arena.
        """
        if new_page_ids:
            self.arena.zero_blocks(new_page_ids)

    def __init__(
        self,
        arena: CacheArena,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        rank: int,
        *,
        layer_kv_head_counts: tuple[int, ...] | None = None,
        kv_alloc_head_count: int | None = None,
        field_layer_offset: int = 0,
    ):
        super().__init__(
            arena,
            dtype,
            rank,
            field_layer_offset=field_layer_offset,
        )

        self.head_num = head_num
        self.head_dim = head_dim
        self.layer_num = layer_num
        # Fewer-head layers reinterpret the allocation width as more rows.
        self._layer_kv_head_counts = (
            tuple(int(h) for h in layer_kv_head_counts)
            if layer_kv_head_counts
            else None
        )
        # Pre-TP head count ``head_num`` is the per-rank shard of — the view
        # normalization base. Falling back to max(counts) is only correct
        # when the pool's own layers include an alloc-width layer: an
        # all-narrow pool (Inkling MTP draft with full-attention-only
        # depths, alloc'd at the config max) would silently collapse the
        # reinterpretation and write narrow rows into wide strides (the
        # #65/1.82-accept GQA-stride corruption).
        self._kv_alloc_head_count = (
            int(kv_alloc_head_count) if kv_alloc_head_count else None
        )
        self._bind_layer_planes()

        k_size, v_size = self.get_kv_size_bytes()
        logger.info(
            f"KV Cache is allocated. K size: {k_size / GB:.2f} GB, V size: "
            f"{v_size / GB:.2f} GB.",
        )

    layer_plane_bindings: ClassVar[dict[str, str]] = {
        "k": "k_buffer",
        "v": "v_buffer",
    }

    @override
    def atom_pages_per_block(
        self, group_id: str, kernel_page_size: int, *, write_slot_dtype: torch.dtype
    ) -> int:
        for (_, plane), field_id in self.layer_fields.items():
            if plane not in ("k", "v"):
                continue
            field = self.arena.plan.field(field_id)
            if field.group_id != group_id:
                continue
            if not is_flat_kv_plane(field.plane_id):
                continue
            if self._layer_kv_head_counts is not None:
                raise NotImplementedError(
                    "FlatKV atom pages currently require uniform K/V head geometry"
                )
        return super().atom_pages_per_block(
            group_id, kernel_page_size, write_slot_dtype=write_slot_dtype
        )

    def get_kv_size_bytes(self):
        # Count planned payload, not the atom view's span across neighboring
        # fields. Aliased layer views still count once by their base address.
        def planned_size(buffers, plane):
            sizes = {}
            for layer, buf in enumerate(buffers):
                if buf is None:
                    continue
                field = self.arena.plan.field(self.layer_fields[(layer, plane)])
                group = self.arena.plan.group(field.group_id)
                sizes[buf.data_ptr()] = group.page_count * field.payload_bytes
            return sum(sizes.values())

        return (
            planned_size(self.k_buffer, "k"),
            planned_size(self.v_buffer, "v"),
        )

    def _layer_row_view(self, buf: torch.Tensor, layer_id: int) -> torch.Tensor:
        """Per-layer token-row view over one byte-uniform cache field.

        A layer serving fewer heads than the field's planned head count
        reinterprets the same bytes as proportionally more rows of
        ``heads_l`` heads; a field planned at the layer's own head count is
        served as is.
        """
        if self._layer_kv_head_counts is None:
            return buf
        heads_l = self._layer_heads_per_rank(layer_id)
        if heads_l == self.head_num:
            return buf
        return (
            buf.view(buf.shape[0], -1, heads_l, self.head_dim)
            if buf.ndim == 4
            else buf.view(-1, heads_l, self.head_dim)
        )

    def _layer_heads_per_rank(self, layer_id: int) -> int:
        counts = self._layer_kv_head_counts
        if counts is None:
            # Uniform head counts (hetero off): every layer serves head_num.
            return self.head_num
        served = counts[layer_id]
        # head_num is the per-rank shard of the ALLOCATION width (the config
        # max); scale the pre-TP served count proportionally. max(counts) is
        # only a valid stand-in when some layer serves the alloc width — an
        # all-narrow pool must still reinterpret every layer.
        alloc = self._kv_alloc_head_count or max(counts)
        return max(1, self.head_num * served // alloc)

    def _get_key_buffer(self, layer_id: int):
        # for internal use of referencing
        buf = self.k_buffer[layer_id]
        if buf is None:
            raise ValueError(f"layer {layer_id} is a state layer; it has no KV buffer")
        if self.store_dtype != self.dtype:
            buf = buf.view(self.dtype)
        return self._layer_row_view(buf, layer_id)

    def get_key_buffer(self, layer_id: int):
        # note: get_key_buffer is hooked with synchronization for layer-wise KV cache loading
        # it is supposed to be used only by attention backend not for information purpose
        # same applies to get_value_buffer and get_kv_buffer
        if self.layerwise_load_tracker is not None:
            self.layerwise_load_tracker.wait_for_layer(layer_id)
        return self._get_key_buffer(layer_id)

    def _get_value_buffer(self, layer_id: int):
        # for internal use of referencing
        buf = self.v_buffer[layer_id]
        if buf is None:
            raise ValueError(f"layer {layer_id} is a state layer; it has no KV buffer")
        if self.store_dtype != self.dtype:
            buf = buf.view(self.dtype)
        return self._layer_row_view(buf, layer_id)

    def get_value_buffer(self, layer_id: int):
        if self.layerwise_load_tracker is not None:
            self.layerwise_load_tracker.wait_for_layer(layer_id)
        return self._get_value_buffer(layer_id)

    def get_kv_buffer(self, layer_id: int):
        return self.get_key_buffer(layer_id), self.get_value_buffer(layer_id)

    def kv_write_target(
        self, layer_id: int, slots: torch.Tensor, write_mask: torch.Tensor | None
    ) -> HeadKVCache:
        """Where the attention prologue writes this layer's K/V rows."""
        _head_rows_are_never_masked(write_mask)
        k_cache, v_cache = self.get_kv_buffer(layer_id)
        return HeadKVCache(
            k_cache=k_cache,
            v_cache=v_cache,
            scales=None,
            slots=slots,
        )

    def set_kv_buffer(
        self,
        layer: PagedAttention,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ):
        layer_id = layer.layer_id
        # Wait for the layer's Host load: a tail hit loads the page these
        # rows land in whole.
        if self.layerwise_load_tracker is not None:
            self.layerwise_load_tracker.wait_for_layer(layer_id)
        if cache_k.dtype != self.dtype:
            cache_k = cache_k.to(self.dtype)
            cache_v = cache_v.to(self.dtype)
        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
            cache_v = cache_v.view(self.store_dtype)
        # Locs are in per-layer view rows: the store must target the same view get_key_buffer serves
        store_kv_cache(
            cache_k,
            cache_v,
            self._layer_row_view(self.k_buffer[layer_id], layer_id),
            self._layer_row_view(self.v_buffer[layer_id], layer_id),
            loc,
        )


class MHATokenToKVPoolMXFP8(MHATokenToKVPool):
    """MHA KV pool storing MXFP8 block-scaled FP8 (data + UE8M0 scales).

    Data buffers hold float8_e4m3fn; scale buffers hold one float8_e8m0fnu
    per 32 elements of head_dim. ``set_kv_buffer`` quantizes K/V rows and
    stores their scales, as the attention prologue does through
    ``kv_write_target``.

    Scales live in the page-major interleaved layout the FA4 blockscaled
    kernel consumes -- ``(num_pages, heads, page_tokens // 128, 32, sf, sf)``
    BlockScaledBasicChunk atoms written by ``quantize_store_kv_mxfp8`` -- the
    one shape ``plan.mxfp8_kv_scale_fields`` declares.

    When the plan aliases fields, data and scale views remain layer-local
    Python objects while addressing the same physical bytes.
    """

    layer_plane_bindings: ClassVar[dict[str, str]] = {
        **MHATokenToKVPool.layer_plane_bindings,
        "k_scale": "k_scale_buffer",
        "v_scale": "v_scale_buffer",
    }

    def _bind_layer_planes(self) -> None:
        if self.head_dim % MXFP8_SCALE_BLOCK_SIZE:
            raise ValueError(
                f"MXFP8 head_dim must be divisible by {MXFP8_SCALE_BLOCK_SIZE}"
            )
        # These writes go through dtype-aware kernels, so the fp8 view the
        # plan hands out is the one to keep for input reinterpretation too.
        self.store_dtype = torch.float8_e4m3fn
        super()._bind_layer_planes()
        for layer_id in range(self.layer_num):
            for plane in (self.k_scale_buffer[layer_id], self.v_scale_buffer[layer_id]):
                if plane is not None:
                    self._check_scale_plane(plane, layer_id)

    def _check_scale_plane(self, plane: torch.Tensor, layer_id: int) -> None:
        """Reject a scale plane the layer's interleaved view cannot factor."""
        sf_dim = self.head_dim // MXFP8_SCALE_BLOCK_SIZE
        heads_l = self._layer_heads_per_rank(layer_id)
        if (
            plane.ndim != 6
            or plane.shape[3:] != (32, sf_dim, sf_dim)
            or (plane.shape[1] * plane.shape[2]) % heads_l
        ):
            raise ValueError(
                f"layer {layer_id} mxfp8 scale plane {tuple(plane.shape)} is not "
                f"the interleaved (pages, heads, tiles, 32, {sf_dim}, {sf_dim}) "
                f"layout for {heads_l} served heads"
            )

    def _layer_page_tokens(self, layer_id: int) -> int:
        """Tokens one page id spans in this layer's view.

        The plan fixes how many head columns and 128-token tiles a page
        holds; a layer serving fewer heads than its planned columns folds
        the spare columns into further token rows of the same page.
        """
        planned_heads, planned_tiles = self.k_scale_buffer[layer_id].shape[1:3]
        heads_l = self._layer_heads_per_rank(layer_id)
        return planned_heads * planned_tiles * MXFP8_KV_SCALE_TILE_TOKENS // heads_l

    def _layer_scale_view(self, buf: torch.Tensor, layer_id: int) -> torch.Tensor:
        """(num_ids, heads_l, k_l, 32, sf, sf) view over a layer's SF slots
        (the paged interleaved layout the blockscaled kernels consume)."""
        heads_l = self._layer_heads_per_rank(layer_id)
        k_l = self._layer_page_tokens(layer_id) // MXFP8_KV_SCALE_TILE_TOKENS
        sf_dim = self.head_dim // MXFP8_SCALE_BLOCK_SIZE
        return buf.view(buf.shape[0], heads_l, k_l, 32, sf_dim, sf_dim)

    def get_kv_scale_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(k_scale, v_scale) views for the blockscaled attention kernel."""
        k_sf = self.k_scale_buffer[layer_id]
        v_sf = self.v_scale_buffer[layer_id]
        if k_sf is None or v_sf is None:
            raise ValueError(f"layer {layer_id} is a state layer; it has no KV scales")
        return (
            self._layer_scale_view(k_sf, layer_id),
            self._layer_scale_view(v_sf, layer_id),
        )

    def dequant_kv_view(
        self,
        layer_id: int,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_lens: torch.Tensor | int,
        window_left: int,
        kernel_page_size: int,
        *,
        scratch: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """BF16 paged view of the pages one attention call reads.

        Dequantizes the pages a BF16 kernel would read for each request --
        all of them, or for a sliding window those holding the last
        ``query_lens + window_left`` keys plus a spare page -- into
        ``scratch`` (contiguous BF16 key and value buffers), and returns
        ``(k_cache, v_cache, page_table)`` in the ``[pages, kernel_page_size,
        heads, head_dim]`` shape the backends pass to their kernels. The values equal the cache's dequantized values
        bit for bit, so the kernel's result is that of the MXFP8 cache.
        The caller sizes ``scratch`` for the call's pages: pages past its end
        are not gathered.
        """
        heads = self._layer_heads_per_rank(layer_id)
        k_rows = self.get_key_buffer(layer_id).view(-1, heads, self.head_dim)
        v_rows = self.get_value_buffer(layer_id).view(-1, heads, self.head_dim)
        kp = kernel_page_size
        last = torch.div(seq_lens + kp - 1, kp, rounding_mode="floor")
        if window_left >= 0:
            start = seq_lens - query_lens - window_left - 1
            first = torch.div(start, kp, rounding_mode="floor") - 1
            first = torch.minimum(torch.clamp(first, min=0), last)
        else:
            first = torch.zeros_like(last)
        rows = scratch[0].numel() // (heads * self.head_dim) // kp * kp
        elements = rows * heads * self.head_dim
        k_out = scratch[0].view(-1)[:elements].view(rows, heads, -1)
        v_out = scratch[1].view(-1)[:elements].view(rows, heads, -1)
        out_page_table = torch.empty_like(page_table)
        dequant_gather_kv_mxfp8(
            k_rows,
            v_rows,
            self.k_scale_buffer[layer_id],
            self.v_scale_buffer[layer_id],
            page_table,
            seq_lens,
            first.to(torch.int32),
            (last - first).to(torch.int32),
            k_out,
            v_out,
            out_page_table,
            kernel_page_size=kp,
            page_tokens=self._layer_page_tokens(layer_id),
        )
        return (
            k_out.view(-1, kp, heads, self.head_dim),
            v_out.view(-1, kp, heads, self.head_dim),
            out_page_table,
        )

    def kv_write_target(
        self, layer_id: int, slots: torch.Tensor, write_mask: torch.Tensor | None
    ) -> HeadKVCache:
        """Where the attention prologue writes this layer's K/V rows and scales."""
        _head_rows_are_never_masked(write_mask)
        k_cache, v_cache = self.get_kv_buffer(layer_id)
        return HeadKVCache(
            k_cache=k_cache,
            v_cache=v_cache,
            scales=MXFP8Scales(
                k=self.k_scale_buffer[layer_id],
                v=self.v_scale_buffer[layer_id],
                page_tokens=self._layer_page_tokens(layer_id),
            ),
            slots=slots,
        )

    def set_kv_buffer(
        self,
        layer: PagedAttention,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ):
        """Quantize K/V rows to MXFP8 and scatter them with their block scales."""
        layer_id = layer.layer_id
        # Wait for the layer's Host load: a tail hit loads the page these
        # rows land in whole.
        if self.layerwise_load_tracker is not None:
            self.layerwise_load_tracker.wait_for_layer(layer_id)
        # Locs are per-layer view rows: target the served view
        k_rows = self._layer_row_view(self.k_buffer[layer_id], layer_id)
        v_rows = self._layer_row_view(self.v_buffer[layer_id], layer_id)
        quantize_store_kv_mxfp8(
            cache_k.view(-1, *k_rows.shape[1:]),
            cache_v.view(-1, *v_rows.shape[1:]),
            k_rows,
            v_rows,
            self.k_scale_buffer[layer_id],
            self.v_scale_buffer[layer_id],
            loc,
            page_tokens=self._layer_page_tokens(layer_id),
        )

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        for sf in {
            buffer.data_ptr(): buffer for buffer in self.k_scale_buffer
        }.values():
            k_size += sf.numel() * sf.element_size()
        for sf in {
            buffer.data_ptr(): buffer for buffer in self.v_scale_buffer
        }.values():
            v_size += sf.numel() * sf.element_size()
        return k_size, v_size


class MHATokenToKVPoolFP4(MHATokenToKVPool):
    """MHA KV pool storing packed E2M1 payloads with per-16 E4M3 scales.

    Data buffers hold uint8 payloads of ``head_dim // 2`` bytes per head row
    (two E2M1 channels per byte, even channel in the low nibble). FlatKV
    stores each head's E4M3 scales immediately after its payload. Plane-based
    caches store separate K scales in token-major order and separate V scales
    interleaved over four consecutive tokens per head.
    """

    layer_plane_bindings: ClassVar[dict[str, str]] = {
        **MHATokenToKVPool.layer_plane_bindings,
        "k_scale": "k_scale_buffer",
        FP4_VALUE_SCALE_PLANE: "v_scale_buffer",
    }

    def _bind_layer_planes(self) -> None:
        if self.head_dim % FP4_KV_SCALE_BLOCK_SIZE:
            raise ValueError(
                f"FP4 head_dim must be divisible by {FP4_KV_SCALE_BLOCK_SIZE}"
            )
        # The kernels read and write uint8 payload bytes; keep that view.
        self.store_dtype = torch.uint8
        super()._bind_layer_planes()
        for layer_id, (k, v, ks, vs) in enumerate(
            zip(self.k_buffer, self.v_buffer, self.k_scale_buffer, self.v_scale_buffer)
        ):
            if k is None and v is None and ks is None and vs is None:
                continue
            if (
                k is None
                or v is None
                or not valid_fp4_kv_layout(k, v, ks, vs, head_dim=self.head_dim)
                or k.shape[1] != self.head_num
                or any(
                    plane is not None and not plane.is_contiguous()
                    for plane in (ks, vs)
                )
            ):
                raise ValueError(
                    f"layer {layer_id} FP4 KV requires matching payload rows and "
                    "inline or dense separate scale planes"
                )

    def _layer_row_view(self, buf: torch.Tensor, layer_id: int) -> torch.Tensor:
        """Per-layer token rows of a packed payload or scale field.

        Like the base reinterpretation for fewer-head layers, at the field's
        own byte width, including any inline scales.
        """
        if self._layer_kv_head_counts is None:
            return buf
        heads_l = self._layer_heads_per_rank(layer_id)
        if heads_l == self.head_num:
            return buf
        width = buf.shape[-1]
        return (
            buf.view(buf.shape[0], -1, heads_l, width)
            if buf.ndim == 4
            else buf.view(-1, heads_l, width)
        )

    def _get_key_buffer(self, layer_id: int):
        buf = self.k_buffer[layer_id]
        if buf is None:
            raise ValueError(f"layer {layer_id} is a state layer; it has no KV buffer")
        return self._layer_row_view(buf, layer_id)

    def _get_value_buffer(self, layer_id: int):
        buf = self.v_buffer[layer_id]
        if buf is None:
            raise ValueError(f"layer {layer_id} is a state layer; it has no KV buffer")
        return self._layer_row_view(buf, layer_id)

    def get_kv_scale_buffer(
        self, layer_id: int
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Return separate K and V scales, or two None values for inline scales."""
        if self.layerwise_load_tracker is not None:
            self.layerwise_load_tracker.wait_for_layer(layer_id)
        k_sf = self.k_scale_buffer[layer_id]
        v_sf = self.v_scale_buffer[layer_id]
        if self.k_buffer[layer_id] is None:
            raise ValueError(f"layer {layer_id} is a state layer; it has no KV scales")
        if k_sf is None:
            return None, None
        assert v_sf is not None
        return (
            self._layer_row_view(k_sf, layer_id),
            self._layer_row_view(v_sf, layer_id),
        )

    def kv_write_target(
        self, layer_id: int, slots: torch.Tensor, write_mask: torch.Tensor | None
    ) -> HeadKVCache:
        """Where the attention prologue writes this layer's K/V rows and scales."""
        _head_rows_are_never_masked(write_mask)
        k_cache, v_cache = self.get_kv_buffer(layer_id)
        k_scale, v_scale = self.get_kv_scale_buffer(layer_id)
        return HeadKVCache(
            k_cache=k_cache,
            v_cache=v_cache,
            scales=None if k_scale is None else FP4BlockScales(k=k_scale, v=v_scale),
            slots=slots,
        )

    def set_kv_buffer(
        self,
        layer: PagedAttention,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ):
        """Quantize K/V rows to block-16 E2M1 and scatter them with their scales."""
        layer_id = layer.layer_id
        k_scale, v_scale = self.get_kv_scale_buffer(layer_id)
        # Locs are per-layer view rows: target the served view.
        quantize_store_kv_fp4(
            cache_k,
            cache_v,
            self._get_key_buffer(layer_id),
            self._get_value_buffer(layer_id),
            k_scale,
            v_scale,
            loc,
        )

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        # Recurrent layers leave the hybrid pool's KV scale entries empty.
        for sf in {
            buffer.data_ptr(): buffer
            for buffer in self.k_scale_buffer
            if buffer is not None
        }.values():
            k_size += sf.numel() * sf.element_size()
        for sf in {
            buffer.data_ptr(): buffer
            for buffer in self.v_scale_buffer
            if buffer is not None
        }.values():
            v_size += sf.numel() * sf.element_size()
        return k_size, v_size


class MHATokenToKVPoolMXFP4(MHATokenToKVPool):
    """MHA KV pool storing OCP MXFP4 head rows.

    A layer's K (or V) field is ``[rows, heads, head_dim // 2 + head_dim //
    32]`` uint8, so the arena sizes it exactly, and its bytes are kernel
    pages: each holds ``[page, heads, head_dim // 2]`` packed E2M1 rows (even
    channel in the low nibble), then their ``[page, heads, head_dim // 32]``
    UE8M0 exponents (``tokenspeed_kernel.ops.attention.mxfp4_kv``).

    The layout depends on the attention kernel's page size, which the
    attention backend states when it sizes its page tables
    (``atom_pages_per_block``); the planes are defined from then on.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self._layer_kv_head_counts is not None:
            raise NotImplementedError("mxfp4 KV cache needs uniform K/V head counts")
        self._kernel_page_size: dict[str, int] = {}
        self._planes: dict[int, tuple[tuple, tuple]] = {}

    @override
    def atom_pages_per_block(
        self, group_id: str, kernel_page_size: int, *, write_slot_dtype: torch.dtype
    ) -> int:
        bound = self._kernel_page_size.setdefault(group_id, kernel_page_size)
        if bound != kernel_page_size:
            raise ValueError(
                f"cache group {group_id!r} holds MXFP4 pages of {bound} rows; "
                f"a kernel reads them as {kernel_page_size}"
            )
        return super().atom_pages_per_block(
            group_id, kernel_page_size, write_slot_dtype=write_slot_dtype
        )

    def kernel_planes(self, layer_id: int) -> tuple[tuple, tuple]:
        """``((k_data, k_scales), (v_data, v_scales))`` of one layer
        (``mxfp4_cache_planes``), after its layer-wise load."""
        k_buffer, v_buffer = self.get_kv_buffer(layer_id)
        planes = self._planes.get(layer_id)
        if planes is None:
            group = self.history_group_by_layer()[layer_id]
            page_size = self._kernel_page_size.get(group)
            if page_size is None:
                raise RuntimeError(
                    f"layer {layer_id}: no attention kernel has bound the "
                    f"MXFP4 page size of cache group {group!r}"
                )
            planes = (
                mxfp4_cache_planes(k_buffer, page_size, self.head_dim),
                mxfp4_cache_planes(v_buffer, page_size, self.head_dim),
            )
            self._planes[layer_id] = planes
        return planes

    @override
    def kv_write_target(
        self, layer_id: int, slots: torch.Tensor, write_mask: torch.Tensor | None
    ) -> HeadKVCache:
        """The data planes, with the scale planes as the cache's scales: the
        prologue quantizes the rows as it writes them."""
        _head_rows_are_never_masked(write_mask)
        (k_data, k_scales), (v_data, v_scales) = self.kernel_planes(layer_id)
        return HeadKVCache(
            k_cache=k_data,
            v_cache=v_data,
            scales=MXFP4Scales(k=k_scales, v=v_scales),
            slots=slots,
        )

    @override
    def set_kv_buffer(self, layer, loc, cache_k, cache_v):
        k_planes, v_planes = self.kernel_planes(layer.layer_id)
        mxfp4_store_kv(
            cache_k.view(-1, self.head_num, self.head_dim),
            cache_v.view(-1, self.head_num, self.head_dim),
            loc,
            k_planes,
            v_planes,
        )
