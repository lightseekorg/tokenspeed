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

from typing import TYPE_CHECKING, ClassVar

import torch
from tokenspeed_kernel.ops.attention.dsa.triton import (
    index_k_layernorm_fp8_scatter_and_quantize_query,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    index_k_layernorm_scatter_and_pack_query,
)
from tokenspeed_kernel.ops.attention.prologue.types import RopeStyle
from tokenspeed_kernel.ops.kvcache.index_k_scale import index_k_scale_dtype
from tokenspeed_kernel.ops.kvcache.triton import (
    index_k_block_split_scatter,
    index_k_layernorm_fp8_scatter,
    index_k_layernorm_rope_fp8_scatter,
    index_k_layernorm_rope_fp8_scatter_and_quantize_query,
    index_k_layernorm_scatter,
    quantize_index_k_rows,
)

from tokenspeed.runtime.layers.attention.configs.dsa import (
    index_k_plane_dtype,
    index_k_row_bytes,
)
from tokenspeed.runtime.layers.attention.kv_cache.mla import (
    MLATokenToKVPool,
    _get_tensor_size_bytes,
)

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.prologue.types import Rotary
    from tokenspeed_kernel.ops.embedding.triton import MLARopeSetKVBufferLaunch

    from tokenspeed.runtime.layers.layernorm import LayerNorm

_INDEX_K_FP8_GROUP_SIZE = 128


def split_index_k_rows(
    packed: torch.Tensor, *, index_head_dim: int, index_k_format: str
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """View packed index-K rows as the keys (and scales) of their format.

    The inverse of :meth:`DSATokenToKVPool.gather_index_k_rows`'s packing:
    no copy, the views share ``packed``'s storage. The pair is what
    ``dsa_prefill_topk`` takes as rows in workspace-row order:
    ``index_k_fp8`` / ``index_k_scale`` for ``fp8_scaled``, ``index_k_bf16``
    (scale ``None``) for ``bf16``.

    Args:
        packed: ``[rows, index_k_row_bytes(index_head_dim, index_k_format)]``
            uint8 rows.
        index_head_dim: Elements of one key.
        index_k_format: The plane's format (``configs/dsa.py``
            ``INDEX_K_FORMATS``).

    Returns:
        ``fp8_scaled``: ``[rows, index_head_dim]`` uint8 FP8 keys and
        ``[rows, groups]`` scale words in the plane's encoding
        (``tokenspeed_kernel.ops.kvcache.index_k_scale``). ``bf16``: ``[rows,
        index_head_dim]`` bf16 keys and ``None``.
    """
    row_bytes = index_k_row_bytes(index_head_dim, index_k_format)
    if packed.dim() != 2 or packed.dtype != torch.uint8:
        raise ValueError(f"packed index-K rows are 2-D uint8, got {packed.dtype}")
    if packed.shape[1] != row_bytes:
        raise ValueError(
            f"packed {index_k_format} index-K rows are {packed.shape[1]} bytes "
            f"wide, not {row_bytes}"
        )
    if index_k_format == "fp8_scaled":
        return (
            packed[:, :index_head_dim],
            packed[:, index_head_dim:].view(index_k_scale_dtype()),
        )
    if index_k_format == "mxfp4":
        raise NotImplementedError("no top-k leaf takes mxfp4 workspace rows")
    return packed.view(index_k_plane_dtype(index_k_format)), None


class DSATokenToKVPool(MLATokenToKVPool):
    # The plane's format (configs/dsa.py INDEX_K_FORMATS); a uint8 plane is
    # fp8_scaled or mxfp4, which its dtype does not tell apart.
    index_k_format: str = "fp8_scaled"

    def __init__(
        self,
        *args,
        index_head_dim: int,
        index_k_format: str = "fp8_scaled",
        **kwargs,
    ):
        self.index_head_dim = int(index_head_dim)
        self.index_k_format = index_k_format
        super().__init__(*args, **kwargs)

    layer_plane_bindings: ClassVar[dict[str, str]] = {
        **MLATokenToKVPool.layer_plane_bindings,
        "index_k": "index_k_buffer",
    }

    def get_kv_size_bytes(self):
        return super().get_kv_size_bytes() + sum(
            _get_tensor_size_bytes(buffer)
            for buffer in self.index_k_buffer
            if buffer is not None
        )

    @property
    def index_k_page_size(self) -> int:
        """Tokens per page of the index-K plane's ``fp8_scaled`` layout.

        The block-split write, the packed-row gather and the top-k scorers
        all address the plane in pages of this many rows, and the scorers'
        page tables count the same pages. The ordinary DSA family runs its
        kernel page at the arena page; a pool whose arena page holds several
        kernel pages (Kimi-K3.1) overrides this with the kernel page.
        """
        return int(self.arena.kv_page_size)

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        if self.layerwise_load_tracker is not None:
            self.layerwise_load_tracker.wait_for_layer(layer_id)
        buffer = self.index_k_buffer[layer_id]
        if buffer is None:
            raise ValueError(f"layer {layer_id} has no DSA index-K plane")
        return buffer

    def gather_index_k_rows(
        self, layer_id: int, slots: torch.Tensor, *, index_k_format: str
    ) -> torch.Tensor:
        """Read index-K rows out of the plane as packed bytes, one row per slot.

        The read side of :meth:`set_index_k_buffer`, for the rows a
        query-context-parallel history gather contributes. The caller names
        the format it packs rows in (``DSAConfig.index_k_format``) and the
        plane must be that format's dtype (``index_k_plane_dtype``). An
        ``fp8_scaled`` plane stores every page as its ``page_size`` FP8 rows
        followed by their fp32 scales (``index_k_block_split_scatter``), and
        each row comes back as its FP8 bytes followed by its scale bytes so
        one gather moves both; a ``bf16`` plane's row is its key's bytes.
        :func:`split_index_k_rows` views the packed rows apart again.

        Args:
            layer_id: The indexer layer whose plane to read.
            slots: ``[rows]`` int64 local cache slots.
            index_k_format: The format to pack rows in, one of
                ``configs/dsa.py`` ``INDEX_K_FORMATS``.

        Returns:
            ``[rows, index_k_row_bytes(index_head_dim, index_k_format)]`` uint8
            rows in ``slots`` order.
        """
        buf = self.get_index_k_buffer(layer_id)
        plane_dtype = index_k_plane_dtype(index_k_format)
        if buf.dtype != plane_dtype:
            raise ValueError(
                f"layer {layer_id} index-K plane is {buf.dtype}, not the "
                f"{plane_dtype} of index_k_format={index_k_format!r}"
            )
        head_dim = self.index_head_dim
        if index_k_format not in ("fp8_scaled", "mxfp4"):
            # A plain plane: the row is the key's bytes.
            return buf.reshape(-1, head_dim)[slots].view(torch.uint8)
        page_size = self.index_k_page_size
        row_bytes = index_k_row_bytes(head_dim, index_k_format)
        code_bytes = head_dim if index_k_format == "fp8_scaled" else head_dim // 2
        scale_bytes = row_bytes - code_bytes
        page_bytes = page_size * row_bytes
        num_pages = buf.numel() // page_bytes
        pages = buf.reshape(-1)[: num_pages * page_bytes].view(num_pages, page_bytes)
        codes = pages[:, : page_size * code_bytes].view(
            num_pages, page_size, code_bytes
        )
        scale = pages[:, page_size * code_bytes :].view(
            num_pages, page_size, scale_bytes
        )
        page = torch.div(slots, page_size, rounding_mode="floor")
        offset = slots - page * page_size
        return torch.cat((codes[page, offset], scale[page, offset]), dim=1)

    def set_index_k_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        *,
        write_mask: torch.Tensor | None,
        key_norm: LayerNorm | None = None,
        scale_pow2: bool = False,
    ) -> None:
        """Write one layer's index keys into its plane, in the plane's format.

        The plane's dtype is its format (``configs/dsa.py`` INDEX_K_FORMATS):
        a uint8 plane takes FP8 keys with per-128 fp32 scales, a bf16 plane
        takes the keys unquantized. Nothing is converted between formats.
        ``key_norm`` is a LayerNorm the keys still need; both planes apply it
        inside their write (a uint8 plane before quantizing). ``scale_pow2``
        rounds a uint8 plane's scales up to powers of two on every device; it
        needs the fused LayerNorm write.
        """
        # Wait for the layer's Host load: a tail hit loads these rows' whole page.
        buf = self.get_index_k_buffer(layer_id)
        if scale_pow2 and (
            key_norm is None
            or buf.dtype != torch.uint8
            or self.index_k_format != "fp8_scaled"
            or index_k.dtype != self.model_dtype
        ):
            raise NotImplementedError(
                "power-of-two index-K scales need an fp8_scaled plane and the "
                "model-dtype pre-norm keys with their LayerNorm"
            )
        if self.index_k_format == "mxfp4":
            # The fused LayerNorm write is mxfp4's only quantizer.
            if key_norm is None or index_k.dtype != self.model_dtype:
                raise NotImplementedError(
                    "mxfp4 index-K writes take the model-dtype pre-norm keys "
                    "and their LayerNorm"
                )
            index_k_layernorm_fp8_scatter(
                buf,
                index_k.view(-1, self.index_head_dim),
                key_norm.weight,
                key_norm.bias,
                loc,
                eps=key_norm.variance_epsilon,
                page_size=self.index_k_page_size,
                group_size=32,
                write_mask=write_mask,
                index_k_format="mxfp4",
            )
            return
        if key_norm is not None:
            if buf.dtype == torch.bfloat16:
                index_k_layernorm_scatter(
                    buf,
                    index_k.view(-1, self.index_head_dim),
                    key_norm.weight,
                    key_norm.bias,
                    loc,
                    eps=key_norm.variance_epsilon,
                    write_mask=write_mask,
                )
                return
            if buf.dtype == torch.uint8 and index_k.dtype == self.model_dtype:
                index_k_layernorm_fp8_scatter(
                    buf,
                    index_k.view(-1, self.index_head_dim),
                    key_norm.weight,
                    key_norm.bias,
                    loc,
                    eps=key_norm.variance_epsilon,
                    page_size=self.index_k_page_size,
                    group_size=_INDEX_K_FP8_GROUP_SIZE,
                    write_mask=write_mask,
                    scale_pow2=scale_pow2,
                )
                return
            index_k = key_norm(index_k)
        if index_k.dtype != self.model_dtype:
            index_k = index_k.to(self.model_dtype)
        index_k = index_k.view(-1, self.index_head_dim)
        if buf.dtype == torch.bfloat16:
            rows = index_k.to(buf.dtype)
            slots = loc.to(torch.int64)
            if write_mask is not None:
                # Rows this rank does not own keep what the plane holds; the
                # gather keeps the shapes static for graph capture.
                rows = torch.where(write_mask.unsqueeze(1), rows, buf[slots])
            buf[slots] = rows
            return
        if buf.dtype != torch.uint8:
            raise TypeError(
                f"index-K plane dtype {buf.dtype} has no write path: uint8 "
                "(fp8_scaled) or bfloat16 (bf16)"
            )
        index_k_fp8, index_k_scale = quantize_index_k_rows(
            index_k, group_size=_INDEX_K_FP8_GROUP_SIZE
        )
        # Fused scatter; (page, slot_in_page) is derived from loc in-kernel.
        index_k_block_split_scatter(
            buf,
            index_k_fp8,
            index_k_scale,
            loc,
            page_size=self.index_k_page_size,
            head_dim=self.index_head_dim,
            group_size=_INDEX_K_FP8_GROUP_SIZE,
            write_mask=write_mask,
        )

    def set_index_k_buffer_and_rotate_query(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        *,
        write_mask: torch.Tensor | None,
        key_norm: LayerNorm,
        rotary: Rotary,
        query: torch.Tensor,
    ) -> torch.Tensor:
        """Write pre-norm, pre-RoPE index keys and rotate the same rows'
        queries in one launch.

        The keys go through ``key_norm`` (FP32, rounded to their dtype), then
        ``rotary`` on their leading ``rotary.rotary_dim`` lanes, then into the
        uint8 (``fp8_scaled``) plane exactly as :meth:`set_index_k_buffer`
        quantizes and scatters normalized keys; ``query`` is rotated in place
        as ``apply_rope`` rotates it.

        Args:
            layer_id: The indexer layer whose plane to write.
            loc: ``[rows]`` cache slots of the keys.
            index_k: ``[rows, index_head_dim]`` pre-norm keys in the model dtype.
            write_mask: Optional bool ``[rows]`` ownership mask of the keys;
                every query row is rotated.
            key_norm: The LayerNorm the keys still need.
            rotary: The keys' and queries' RoPE (1-D positions of the rows).
            query: ``[rows, heads, index_head_dim]`` pre-RoPE index queries.

        Returns:
            ``query``, rotated in place.
        """
        return index_k_layernorm_rope_fp8_scatter(
            self._rotating_index_k_buffer(layer_id, index_k, rotary),
            index_k.view(-1, self.index_head_dim),
            key_norm.weight,
            key_norm.bias,
            loc,
            eps=key_norm.variance_epsilon,
            page_size=self.index_k_page_size,
            group_size=_INDEX_K_FP8_GROUP_SIZE,
            write_mask=write_mask,
            positions=rotary.positions,
            cos_sin_cache=rotary.cos_sin_cache,
            is_neox=rotary.style == RopeStyle.NEOX,
            query=query,
            query_out=query,
        )

    def set_index_k_buffer_rotate_and_quantize_query(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        *,
        write_mask: torch.Tensor | None,
        key_norm: LayerNorm,
        rotary: Rotary,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`set_index_k_buffer_and_rotate_query` that hands back the
        rotated queries quantized to FP8 E4M3, in the same launch.

        The plane receives the same bytes. Each head of the rotated query is
        quantized with one FP32 scale ``max(amax, 1e-10) / 448``, as the
        Triton ``quantize_fp8(..., granularity="token_group",
        group_size=index_head_dim)`` quantizes it on its division path.

        Args:
            As for :meth:`set_index_k_buffer_and_rotate_query`; ``query`` is
            not modified.

        Returns:
            ``[rows, heads, index_head_dim]`` E4M3 queries and contiguous FP32
            ``[rows, heads]`` scales.
        """
        return index_k_layernorm_rope_fp8_scatter_and_quantize_query(
            self._rotating_index_k_buffer(layer_id, index_k, rotary),
            index_k.view(-1, self.index_head_dim),
            key_norm.weight,
            key_norm.bias,
            loc,
            eps=key_norm.variance_epsilon,
            page_size=self.index_k_page_size,
            group_size=_INDEX_K_FP8_GROUP_SIZE,
            write_mask=write_mask,
            positions=rotary.positions,
            cos_sin_cache=rotary.cos_sin_cache,
            is_neox=rotary.style == RopeStyle.NEOX,
            query=query,
        )

    def _rotating_index_k_buffer(
        self, layer_id: int, index_k: torch.Tensor, rotary: Rotary
    ) -> torch.Tensor:
        """The layer's plane, once the rotating writes' inputs are checked."""
        buf = self.get_index_k_buffer(layer_id)
        if self.index_k_format != "fp8_scaled" or buf.dtype != torch.uint8:
            raise ValueError(
                "the rotating index-K write takes an fp8_scaled plane, got "
                f"{self.index_k_format!r}"
            )
        if rotary.mrope is not None or rotary.positions.ndim != 1:
            raise ValueError("the rotating index-K write takes 1-D RoPE positions")
        if index_k.dtype != self.model_dtype:
            raise ValueError(
                f"the rotating index-K write takes {self.model_dtype} keys, got "
                f"{index_k.dtype}"
            )
        return buf

    def set_index_k_buffer_and_quantize_query(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        *,
        write_mask: torch.Tensor | None,
        key_norm: LayerNorm,
        query: torch.Tensor,
        query_weights: torch.Tensor,
        softmax_scale: float,
        weights_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write pre-norm index keys and quantize the same rows' queries in one launch.

        The write is :meth:`set_index_k_buffer` of pre-norm keys into a uint8
        (``fp8_scaled``) plane, and the same rows' index queries are quantized in
        the write's launch. The plane receives exactly the bytes
        ``set_index_k_buffer(..., key_norm=key_norm)`` writes, and the query
        comes back exactly as ``quantize_index_query_weights`` returns it.

        Args:
            layer_id: The indexer layer whose plane to write.
            loc: ``[rows]`` cache slots of the keys.
            index_k: ``[rows, index_head_dim]`` pre-norm keys in the model dtype.
            write_mask: Optional bool ``[rows]`` ownership mask of the keys.
            key_norm: The LayerNorm the keys still need.
            query: ``[rows, heads, index_head_dim]`` BF16 index queries.
            query_weights: ``[rows, heads]`` head weights.
            softmax_scale: The score scale folded into the head weights.
            weights_out: Optional contiguous BF16 or FP32 output for folded weights.

        Returns:
            ``[rows, heads, index_head_dim]`` E4M3 queries and ``[rows,
            heads]`` folded weights in the supplied buffer, or FP32 if omitted.
        """
        buf = self.get_index_k_buffer(layer_id)
        if self.index_k_format == "mxfp4":
            raise ValueError("the fused index-K write takes an fp8_scaled plane")
        if buf.dtype != torch.uint8 or index_k.dtype != self.model_dtype:
            raise ValueError(
                f"the fused index-K write takes {self.model_dtype} keys into a "
                f"uint8 plane, got {index_k.dtype} keys and a {buf.dtype} plane"
            )
        return index_k_layernorm_fp8_scatter_and_quantize_query(
            buf,
            index_k.view(-1, self.index_head_dim),
            key_norm.weight,
            key_norm.bias,
            loc,
            query,
            query_weights,
            weights_out=weights_out,
            eps=key_norm.variance_epsilon,
            page_size=self.index_k_page_size,
            group_size=_INDEX_K_FP8_GROUP_SIZE,
            write_mask=write_mask,
            softmax_scale=softmax_scale,
        )

    def set_index_k_buffer_and_pack_query(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        *,
        write_mask: torch.Tensor | None,
        key_norm: LayerNorm,
        query: torch.Tensor,
        query_weights: torch.Tensor | None = None,
        weights_out: torch.Tensor | None = None,
        softmax_scale: float | None = None,
        mla_rope: MLARopeSetKVBufferLaunch | None = None,
        mla_absorb: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write pre-norm index keys into an mxfp4 plane and pack the same rows'
        queries to mxfp4 in one launch.

        The plane receives exactly the bytes ``set_index_k_buffer(...,
        key_norm=key_norm)`` writes, and the query comes back exactly as
        ``dsa_quantize_index_query_mxfp4`` returns it.

        Args:
            layer_id: The indexer layer whose plane to write.
            loc: ``[rows]`` cache slots of the keys.
            index_k: ``[rows, index_head_dim]`` pre-norm keys in the model dtype.
            write_mask: Optional bool ``[rows]`` ownership mask of the keys.
            key_norm: The LayerNorm the keys still need.
            query: ``[rows, heads, index_head_dim]`` BF16 index queries.
            query_weights: Optional ``[rows, heads]`` head weights with unit
                inner stride to fold with ``softmax_scale`` into
                ``weights_out``.
            weights_out: Optional contiguous BF16 or FP32 ``[rows, heads]``
                output buffer for ``query_weights * softmax_scale``.
            softmax_scale: Score scale folded into ``query_weights`` when
                ``query_weights`` and ``weights_out`` are supplied.
            mla_rope: Optional NoPE MLA query assembly and latent write of the
                same rows for the launch to make too
                (``mla_rope_set_kv_buffer_args``).
            mla_absorb: Optional ``(q_nope, w_kc, out)`` MLA query absorption
                for the launch to make too, with ``mla_rope``.

        Returns:
            uint8 ``[rows, heads, index_head_dim / 2]`` E2M1 codes and int32
            ``[rows, heads]`` UE8M0 scale words.
        """
        if self.index_k_format != "mxfp4":
            raise ValueError(
                "the fused index-K write and query pack takes an mxfp4 plane"
            )
        if index_k.dtype != self.model_dtype:
            raise ValueError(
                f"the fused index-K write takes {self.model_dtype} keys, got "
                f"{index_k.dtype}"
            )
        return index_k_layernorm_scatter_and_pack_query(
            self.get_index_k_buffer(layer_id),
            index_k.view(-1, self.index_head_dim),
            key_norm.weight,
            key_norm.bias,
            loc,
            query,
            eps=key_norm.variance_epsilon,
            page_size=self.index_k_page_size,
            write_mask=write_mask,
            query_weights=query_weights,
            weights_out=weights_out,
            softmax_scale=softmax_scale,
            mla_rope=mla_rope,
            mla_absorb=mla_absorb,
        )
