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

"""Pixtral-style vision encoder, patch merger, and language adapter.

Implements the vision tower and multimodal projector used by Mistral Pixtral /
Mistral3 / NemoChonk models.

Checkpoint tensor mapping (Mistral native consolidated safetensors -> module
parameters on :class:`PixtralVisionPath`):

* ``vision_encoder.patch_conv.weight``
  -> ``vision_encoder.patch_conv.weight`` ``[hidden, C, P, P]``
* ``vision_encoder.ln_pre.weight``
  -> ``vision_encoder.ln_pre.weight`` ``[hidden]``
* ``vision_encoder.transformer.layers.{i}.attention_norm.weight``
  -> ``vision_encoder.transformer.layers.{i}.attention_norm.weight``
* ``vision_encoder.transformer.layers.{i}.attention.wq.weight``
  -> ``vision_encoder.transformer.layers.{i}.attention.qkv_proj.weight`` (shard ``"q"``)
* ``vision_encoder.transformer.layers.{i}.attention.wk.weight``
  -> ``vision_encoder.transformer.layers.{i}.attention.qkv_proj.weight`` (shard ``"k"``)
* ``vision_encoder.transformer.layers.{i}.attention.wv.weight``
  -> ``vision_encoder.transformer.layers.{i}.attention.qkv_proj.weight`` (shard ``"v"``)
* ``vision_encoder.transformer.layers.{i}.attention.wo.weight``
  -> ``vision_encoder.transformer.layers.{i}.attention.proj.weight``
* ``vision_encoder.transformer.layers.{i}.ffn_norm.weight``
  -> ``vision_encoder.transformer.layers.{i}.ffn_norm.weight``
* ``vision_encoder.transformer.layers.{i}.feed_forward.w1.weight``
  -> ``vision_encoder.transformer.layers.{i}.feed_forward.gate_up_proj.weight`` (shard ``0``, gate)
* ``vision_encoder.transformer.layers.{i}.feed_forward.w3.weight``
  -> ``vision_encoder.transformer.layers.{i}.feed_forward.gate_up_proj.weight`` (shard ``1``, up)
* ``vision_encoder.transformer.layers.{i}.feed_forward.w2.weight``
  -> ``vision_encoder.transformer.layers.{i}.feed_forward.down_proj.weight``
* ``pre_mm_projector_norm.weight``
  -> ``pre_mm_projector_norm.weight`` ``[hidden]``
* ``patch_merger.merging_layer.weight``
  -> ``patch_merger.merging_layer.weight`` ``[hidden, hidden * merge**2]``
* ``vision_language_adapter.w_in.weight`` (and optional ``.bias``)
  -> ``vision_language_adapter.w_in.weight`` ``[text_hidden, hidden]``
* ``vision_language_adapter.w_out.weight`` (and optional ``.bias``)
  -> ``vision_language_adapter.w_out.weight`` ``[text_hidden, text_hidden]``

Embedding placement contract for conditional-generation model shells (e.g.
``Mistral5ForConditionalGeneration``):

1. SMG preprocesses each image into normalized CHW float pixels of resized size
   ``(H, W)`` (both divisible by ``patch_size * spatial_merge_size``) and
   expands the image prompt placeholder into ``rows * (cols + 1)`` tokens where
   ``rows = H // (P * m)`` and ``cols = W // (P * m)``: each row is ``cols``
   copies of ``[IMG]`` (10) followed by ``[IMG_BREAK]`` (12), except the final
   row which ends with ``[IMG_END]`` (13).
2. Each :class:`MultimodalDataItem` carries:
   * ``modality = Modality.IMAGE``
   * ``feature``: ``[1, C, H_pad, W_pad]`` (or ``[C, H, W]``) normalized pixels
   * ``model_specific_data["image_sizes"]``: optional ``[1, 2]`` (or ``[2]``)
     int64 tensor ``[[H, W]]`` giving the unpadded pixel dimensions; when
     present, each image is top-left cropped to ``[:, :H, :W]``.
   * ``offsets``: ``rows`` inclusive ``(start, end)`` spans covering only the
     ``[IMG]`` positions (excluding ``[IMG_BREAK]`` and ``[IMG_END]``), whose
     lengths sum to ``rows * cols``.
3. ``pad_input_tokens`` rewrites only the ``offsets`` spans (``[IMG]``) to each
   item's content-hash ``pad_value``; ``[IMG_BREAK]`` and ``[IMG_END]`` remain
   in-vocab token IDs.
4. During extend/prefill, the model shell delegates to
   :class:`VisionEmbedder` with ``EncoderSpec`` from
   :meth:`PixtralVisionPath.make_encoder_spec`. ``VisionEmbedder.apply`` runs
   the text embedding lookup for all positions (including ``[IMG_BREAK]`` and
   ``[IMG_END]``), encodes missed images to ``[sum(rows_i * cols_i), text_dim]``
   in row-major order, and scatters each image's encoded rows into its
   ``[IMG]`` spans (including across chunked-prefill boundaries).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from math import ceil
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.attention.mm_encoder_attention import VisionAttention
from tokenspeed.runtime.layers.conv import Conv2dLayer
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.multimodal.embedder import EncoderSpec
from tokenspeed.runtime.multimodal.encoder_cudagraph import (
    PADDING_SEQUENCE_ROWS,
    EncoderCudaGraphBatch,
    EncoderForwardStepRunner,
    pad_cu_seqlens,
)
from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.host_sync import host_to_device

PIXTRAL_VISION_WEIGHT_PREFIXES: tuple[str, ...] = (
    "vision_encoder.",
    "pre_mm_projector_norm.",
    "patch_merger.",
    "vision_language_adapter.",
)

_STACKED_PARAM_MAPPING: tuple[tuple[str, str, str | int], ...] = (
    (".attention.qkv_proj.", ".attention.wq.", "q"),
    (".attention.qkv_proj.", ".attention.wk.", "k"),
    (".attention.qkv_proj.", ".attention.wv.", "v"),
    (".feed_forward.gate_up_proj.", ".feed_forward.w1.", 0),
    (".feed_forward.gate_up_proj.", ".feed_forward.w3.", 1),
)

_RENAMED_PARAM_MAPPING: tuple[tuple[str, str], ...] = (
    (".attention.wo.", ".attention.proj."),
    (".feed_forward.w2.", ".feed_forward.down_proj."),
)


def is_pixtral_vision_weight(name: str) -> bool:
    """Return whether ``name`` belongs to :class:`PixtralVisionPath`."""
    return name.startswith(PIXTRAL_VISION_WEIGHT_PREFIXES)


def precompute_freqs_cis_2d(
    dim: int,
    height: int,
    width: int,
    theta: float,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Precompute Pixtral's 2D complex RoPE table of shape ``(height, width, dim // 2)``.

    Height positions use the even frequency indices ``freqs[::2]`` and occupy
    the first half of the complex dimension; width positions use the odd
    frequency indices ``freqs[1::2]`` and occupy the second half (matching
    ``pixtral.py:precompute_freqs_cis_2d``).
    """
    if dim <= 0 or dim % 4 != 0:
        raise ValueError(
            f"Pixtral 2D RoPE head_dim must be a positive multiple of 4, got {dim}"
        )
    if height <= 0 or width <= 0:
        raise ValueError(
            f"Pixtral 2D RoPE grid must be positive, got ({height}, {width})"
        )
    if theta <= 0:
        raise ValueError(f"Pixtral 2D RoPE theta must be positive, got {theta}")

    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )
    h = torch.arange(height, dtype=torch.float32, device=device)
    w = torch.arange(width, dtype=torch.float32, device=device)

    freqs_h = torch.outer(h, freqs[::2])
    freqs_w = torch.outer(w, freqs[1::2])
    freqs_2d = torch.cat(
        [
            freqs_h[:, None, :].expand(height, width, -1),
            freqs_w[None, :, :].expand(height, width, -1),
        ],
        dim=-1,
    )
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def _apply_complex_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
    x_shape: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate packed ``[tokens, heads, head_dim]`` Q and K by ``[tokens, head_dim // 2]`` complex freqs."""
    del x_shape
    freqs = freqs_cis.unsqueeze(-2)
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs).flatten(-2).type_as(xq)
    xk_out = torch.view_as_real(xk_ * freqs).flatten(-2).type_as(xk)
    return xq_out, xk_out


def pack_image_patches(
    images: Sequence[torch.Tensor],
    *,
    num_channels: int,
    patch_size: int,
    spatial_merge_size: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Pack CHW images into one ``[total_patches, C * P * P]`` tensor.

    Patches are laid out row-major per image with each patch flattened in
    ``(C, P, P)`` order, matching ``patch_conv.weight.reshape(out_channels, -1)``.
    Returns the packed patch matrix and the ``(rows, cols)`` patch grid per image.
    """
    if not images:
        raise ValueError("Pixtral vision encoder requires at least one image")

    grid_sizes: list[tuple[int, int]] = []
    for image in images:
        if image.ndim != 3 or image.shape[0] != num_channels:
            raise ValueError(
                f"Expected CHW image with {num_channels} channels, got shape {tuple(image.shape)}"
            )
        _, height, width = image.shape
        if height <= 0 or width <= 0:
            raise ValueError(
                f"Image spatial dimensions must be positive, got {(height, width)}"
            )
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(
                f"Image spatial size {(height, width)} is not divisible by patch_size={patch_size}"
            )
        rows = height // patch_size
        cols = width // patch_size
        if rows % spatial_merge_size != 0 or cols % spatial_merge_size != 0:
            raise ValueError(
                f"Image patch grid {(rows, cols)} is not divisible by "
                f"spatial_merge_size={spatial_merge_size}"
            )
        grid_sizes.append((rows, cols))

    patch_counts = [rows * cols for rows, cols in grid_sizes]
    packed = torch.empty(
        (sum(patch_counts), num_channels * patch_size * patch_size),
        dtype=dtype,
        device=images[0].device,
    )
    offset = 0
    for image, (rows, cols), count in zip(images, grid_sizes, patch_counts):
        source = image.reshape(
            num_channels, rows, patch_size, cols, patch_size
        ).permute(1, 3, 0, 2, 4)
        packed[offset : offset + count].view(
            rows, cols, num_channels, patch_size, patch_size
        ).copy_(source)
        offset += count
    return packed, grid_sizes


def make_merge_indices(
    grid_sizes: Sequence[tuple[int, int]],
    spatial_merge_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build ``[total_merged_tokens, m * m]`` gather indices for :class:`PixtralPatchMerger`.

    Each row lists the ``m * m`` patch token indices belonging to one ``m x m``
    spatial block in row-major order. Gathering ``features[merge_indices]`` and
    transposing ``(1, 2)`` reproduces ``F.unfold``'s channel-major layout.
    """
    m = spatial_merge_size
    blocks: list[np.ndarray] = []
    offset = 0
    for rows, cols in grid_sizes:
        if rows % m != 0 or cols % m != 0:
            raise ValueError(
                f"Patch grid {(rows, cols)} is not divisible by spatial_merge_size={m}"
            )
        grid = np.arange(offset, offset + rows * cols, dtype=np.int64).reshape(
            rows // m, m, cols // m, m
        )
        blocks.append(grid.transpose(0, 2, 1, 3).reshape(-1, m * m))
        offset += rows * cols
    return host_to_device(
        torch.from_numpy(np.concatenate(blocks, axis=0)),
        dtype=torch.int64,
        device=device,
    )


def _extract_images_from_items(
    items: Sequence[MultimodalDataItem],
    *,
    num_channels: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Unpack normalized CHW images from multimodal items, applying ``image_sizes`` crops."""
    images: list[torch.Tensor] = []
    for item in items:
        if item.feature is None:
            raise ValueError("Pixtral multimodal image item is missing feature tensor")
        feature = item.feature.to(device=device, non_blocking=True)
        image_sizes = item.model_specific_data.get("image_sizes")

        if feature.ndim == 3:
            if feature.shape[0] != num_channels:
                raise ValueError(
                    f"Expected {num_channels} image channels, got shape {tuple(feature.shape)}"
                )
            if image_sizes is not None:
                size_vals = image_sizes.reshape(-1).tolist()
                if len(size_vals) != 2:
                    raise ValueError(
                        f"Expected 2 elements in image_sizes for 3D image, got {size_vals}"
                    )
                h_px, w_px = int(size_vals[0]), int(size_vals[1])
                if not (0 < h_px <= feature.shape[1] and 0 < w_px <= feature.shape[2]):
                    raise ValueError(
                        f"image_sizes={(h_px, w_px)} out of bounds for tensor shape "
                        f"{tuple(feature.shape)}"
                    )
                images.append(feature[:, :h_px, :w_px])
            else:
                images.append(feature)
        elif feature.ndim == 4:
            if feature.shape[1] != num_channels:
                raise ValueError(
                    f"Expected {num_channels} image channels, got shape {tuple(feature.shape)}"
                )
            num_images = feature.shape[0]
            if image_sizes is not None:
                if image_sizes.numel() != num_images * 2:
                    raise ValueError(
                        f"image_sizes has {image_sizes.numel()} entries for "
                        f"{num_images} images"
                    )
                sizes = image_sizes.reshape(num_images, 2).tolist()
                for img, (h_raw, w_raw) in zip(feature, sizes):
                    h_px, w_px = int(h_raw), int(w_raw)
                    if not (0 < h_px <= img.shape[1] and 0 < w_px <= img.shape[2]):
                        raise ValueError(
                            f"image_sizes={(h_px, w_px)} out of bounds for tensor shape "
                            f"{tuple(img.shape)}"
                        )
                    images.append(img[:, :h_px, :w_px])
            else:
                for img in feature:
                    images.append(img)
        else:
            raise ValueError(
                f"Expected 3D (C, H, W) or 4D (N, C, H, W) image tensor, got shape "
                f"{tuple(feature.shape)}"
            )
    return images


class PixtralRotaryEmbedding2D(nn.Module):
    """Precomputed 2D complex RoPE table kept in ``complex64`` across model dtype casts.

    Allocated at construction time (never lazily during forward) so the buffer
    joins the memory-saver ``weights`` region alongside model parameters.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        max_patches_per_side: int,
        rope_theta: float,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_patches_per_side = max_patches_per_side
        self.rope_theta = rope_theta
        freqs_cis = precompute_freqs_cis_2d(
            dim=head_dim,
            height=max_patches_per_side,
            width=max_patches_per_side,
            theta=rope_theta,
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        # Preserve complex64 precision when parent modules run `.to(dtype=torch.bfloat16)`
        # while still honoring `.to(device=...)`.
        freqs = self.freqs_cis
        self.freqs_cis = freqs.new_empty(0, dtype=torch.float32)
        super()._apply(fn, recurse)
        target_device = self.freqs_cis.device
        self.freqs_cis = (
            freqs
            if freqs.device == target_device and freqs.dtype == torch.complex64
            else freqs.to(device=target_device, dtype=torch.complex64)
        )
        return self

    def forward(self, grid_sizes: Sequence[tuple[int, int]]) -> torch.Tensor:
        """Gather contiguous ``[sum(h * w), head_dim // 2]`` complex freqs for ``grid_sizes``."""
        half_dim = self.head_dim // 2
        chunks: list[torch.Tensor] = []
        for rows, cols in grid_sizes:
            if not (
                1 <= rows <= self.max_patches_per_side
                and 1 <= cols <= self.max_patches_per_side
            ):
                raise ValueError(
                    f"Image patch grid {(rows, cols)} exceeds max_patches_per_side="
                    f"{self.max_patches_per_side}"
                )
            chunks.append(self.freqs_cis[:rows, :cols].reshape(-1, half_dim))
        return torch.cat(chunks, dim=0).contiguous()


class PixtralFeedForward(nn.Module):
    """SwiGLU feed-forward block for Pixtral vision transformer layers."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        mapping: Mapping,
        bias: bool,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        vision = mapping.vision
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size, intermediate_size],
            bias=bias,
            quant_config=quant_config,
            tp_size=vision.tp_size,
            tp_rank=vision.tp_rank,
            tp_group=vision.tp_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=bias,
            reduce_results=True,
            quant_config=quant_config,
            tp_size=vision.tp_size,
            tp_rank=vision.tp_rank,
            tp_group=vision.tp_group,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        hidden = self.act_fn(gate_up)
        out, _ = self.down_proj(hidden)
        return out


class PixtralTransformerBlock(nn.Module):
    """Pre-RMSNorm Pixtral ViT block with 2D complex RoPE attention and SwiGLU FFN."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        norm_eps: float,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        mm_attention_backend: str | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"num_attention_heads ({num_attention_heads})"
            )
        head_dim = hidden_size // num_attention_heads
        self.attention_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.attention = VisionAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            head_size=head_dim,
            mapping=mapping,
            qkv_bias=False,
            proj_bias=False,
            quant_config=quant_config,
            prefix=add_prefix("attention", prefix),
            customized_position_embedding_applier=_apply_complex_rotary_emb,
            position_embedding_mode="complex_rope",
            mm_attention_backend=mm_attention_backend,
        )
        self.ffn_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.feed_forward = PixtralFeedForward(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            mapping=mapping,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("feed_forward", prefix),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        if not isinstance(max_seqlen, int):
            raise TypeError(
                f"max_seqlen must be a Python int for capture-safety, got {type(max_seqlen)}"
            )
        attn_out = self.attention(
            self.attention_norm(x),
            cu_seqlens=cu_seqlens,
            position_embeddings=freqs_cis,
            max_seqlen=max_seqlen,
        ).squeeze(0)
        h = x + attn_out
        return h + self.feed_forward(self.ffn_norm(h))


class PixtralTransformer(nn.Module):
    """Stack of :class:`PixtralTransformerBlock` layers."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        num_hidden_layers: int,
        norm_eps: float,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        mm_attention_backend: str | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                PixtralTransformerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    intermediate_size=intermediate_size,
                    norm_eps=norm_eps,
                    mapping=mapping,
                    quant_config=quant_config,
                    mm_attention_backend=mm_attention_backend,
                    prefix=add_prefix(f"layers.{layer_idx}", prefix),
                )
                for layer_idx in range(num_hidden_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(
                x,
                freqs_cis=freqs_cis,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
        return x


class PixtralVisionTransformer(nn.Module):
    """Pixtral ViT tower: bias-free patch conv, pre-RMSNorm, 2D RoPE, transformer."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_channels: int,
        image_size: int,
        patch_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        rope_theta: float,
        norm_eps: float,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        mm_attention_backend: str | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if mm_attention_backend == "flashinfer_cudnn":
            raise NotImplementedError(
                "Pixtral vision encoder does not support the flashinfer_cudnn attention backend"
            )
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"num_attention_heads ({num_attention_heads})"
            )
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})"
            )

        self.hidden_size = hidden_size
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.max_patches_per_side = image_size // patch_size
        self.head_dim = hidden_size // num_attention_heads

        self.patch_conv = Conv2dLayer(
            in_channels=num_channels,
            out_channels=hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        self.ln_pre = RMSNorm(hidden_size, eps=norm_eps)
        self.rotary_emb = PixtralRotaryEmbedding2D(
            head_dim=self.head_dim,
            max_patches_per_side=self.max_patches_per_side,
            rope_theta=rope_theta,
        )
        self.transformer = PixtralTransformer(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            norm_eps=norm_eps,
            mapping=mapping,
            quant_config=quant_config,
            mm_attention_backend=mm_attention_backend,
            prefix=add_prefix("transformer", prefix),
        )

    @property
    def device(self) -> torch.device:
        return self.patch_conv.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_conv.weight.dtype

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    def forward_packed(
        self,
        patches: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Capture-safe body: patch projection, ``ln_pre``, and transformer blocks."""
        weight = self.patch_conv.weight
        patch_embeds = F.linear(
            patches.to(dtype=weight.dtype), weight.reshape(weight.shape[0], -1)
        )
        hidden_states = self.ln_pre(patch_embeds)
        return self.transformer(
            hidden_states,
            freqs_cis=freqs_cis,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

    def forward(self, images: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Encode variable-size CHW images; returns one ``[rows * cols, hidden]`` tensor per image."""
        patches, grid_sizes = pack_image_patches(
            images,
            num_channels=self.num_channels,
            patch_size=self.patch_size,
            spatial_merge_size=1,
            dtype=self.dtype,
        )
        lengths = [rows * cols for rows, cols in grid_sizes]
        cu_seqlens = host_to_device(
            [0, *accumulate(lengths)], dtype=torch.int32, device=patches.device
        )
        freqs_cis = self.rotary_emb(grid_sizes)
        out = self.forward_packed(
            patches,
            freqs_cis=freqs_cis,
            cu_seqlens=cu_seqlens,
            max_seqlen=max(lengths),
        )
        return torch.split(out, lengths, dim=0)


class PixtralPatchMerger(nn.Module):
    """Spatial ``m x m`` patch merger in channel-major ``F.unfold`` layout."""

    def __init__(
        self,
        *,
        vision_hidden_size: int,
        spatial_merge_size: int,
        bias: bool,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if spatial_merge_size < 1:
            raise ValueError(
                f"spatial_merge_size must be positive, got {spatial_merge_size}"
            )
        self.spatial_merge_size = spatial_merge_size
        mlp_input_dim = vision_hidden_size * (spatial_merge_size**2)
        self.merging_layer = ReplicatedLinear(
            input_size=mlp_input_dim,
            output_size=vision_hidden_size,
            bias=bias,
            quant_config=quant_config,
            prefix=add_prefix("merging_layer", prefix),
        )

    def forward_packed(
        self, features: torch.Tensor, merge_indices: torch.Tensor
    ) -> torch.Tensor:
        """Merge packed patch features using precomputed ``[N_merged, m * m]`` indices."""
        # Channel-major layout: (N_merged, m^2, D) -> (N_merged, D, m^2) -> (N_merged, D * m^2).
        merged = (
            features[merge_indices].transpose(1, 2).reshape(merge_indices.shape[0], -1)
        )
        out, _ = self.merging_layer(merged)
        return out

    def forward(
        self, features: torch.Tensor, grid_sizes: Sequence[tuple[int, int]]
    ) -> torch.Tensor:
        merge_indices = make_merge_indices(
            grid_sizes, self.spatial_merge_size, device=features.device
        )
        return self.forward_packed(features, merge_indices)


class PixtralVisionLanguageAdapter(nn.Module):
    """Two-layer MLP mapping merged vision tokens to text model hidden size."""

    def __init__(
        self,
        *,
        vision_hidden_size: int,
        text_hidden_size: int,
        bias: bool,
        gelu_tanh_approximate: bool,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.w_in = ReplicatedLinear(
            input_size=vision_hidden_size,
            output_size=text_hidden_size,
            bias=bias,
            quant_config=quant_config,
            prefix=add_prefix("w_in", prefix),
        )
        self.gelu = nn.GELU(approximate="tanh" if gelu_tanh_approximate else "none")
        self.w_out = ReplicatedLinear(
            input_size=text_hidden_size,
            output_size=text_hidden_size,
            bias=bias,
            quant_config=quant_config,
            prefix=add_prefix("w_out", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.w_in(x)
        x = self.gelu(x)
        x, _ = self.w_out(x)
        return x


@dataclass
class PixtralEncoderBatch:
    """Packed Pixtral images for :class:`EncoderForwardStepRunner`.

    ``patches`` holds ``[sum(h * w), C * P * P]`` pixel patches; ``grid_sizes``
    holds each image's ``(rows, cols)`` patch grid. When ``grid_sizes`` is
    empty (a synthetic CUDA-graph capture batch), ``patch_lengths`` carries the
    per-sequence patch counts directly.
    """

    patches: torch.Tensor
    grid_sizes: list[tuple[int, int]]
    spatial_merge_size: int
    patch_lengths: list[int] | None = None

    @property
    def input_tensors(self) -> dict[str, torch.Tensor]:
        return {"patches": self.patches}

    @property
    def _lengths(self) -> list[int]:
        if self.patch_lengths is not None:
            return self.patch_lengths
        return [rows * cols for rows, cols in self.grid_sizes]

    @property
    def encoder_output_tokens(self) -> list[int]:
        merge_area = self.spatial_merge_size**2
        return [length // merge_area for length in self._lengths]

    @property
    def metadata_sequences(self) -> list[int]:
        return [1] * len(self._lengths)

    def num_items(self) -> int:
        return len(self._lengths)

    def select(self, indices: list[int]) -> PixtralEncoderBatch:
        """Sub-batch at ``indices``, preserving order."""
        lengths = self._lengths
        chunks = self.patches.split(lengths, dim=0)
        selected_patches = (
            torch.cat([chunks[i] for i in indices], dim=0)
            if indices
            else self.patches.new_empty((0, self.patches.shape[1]))
        )
        selected_grids = (
            [self.grid_sizes[i] for i in indices] if self.grid_sizes else []
        )
        selected_lengths = (
            [self.patch_lengths[i] for i in indices]
            if self.patch_lengths is not None
            else None
        )
        return PixtralEncoderBatch(
            patches=selected_patches,
            grid_sizes=selected_grids,
            spatial_merge_size=self.spatial_merge_size,
            patch_lengths=selected_lengths,
        )


@dataclass
class PixtralEncoderCudaGraphAdapter:
    """Encoder CUDA graph adapter capturing the full Pixtral tower + projector.

    Budgets count post-merge output tokens (each merged token corresponds to
    ``spatial_merge_size ** 2`` input patches). One CUDA graph replay runs
    ``patch_conv``, ``ln_pre``, all transformer blocks,
    ``pre_mm_projector_norm``, ``patch_merger``, and ``vision_language_adapter``.
    """

    vision_path: PixtralVisionPath
    capture_tp_size: int
    capture_tp_group: Any | None
    modality_name: str = "image"

    @property
    def device(self) -> torch.device:
        return self.vision_path.device

    @property
    def dtype(self) -> torch.dtype:
        return self.vision_path.dtype

    @property
    def _max_image_patches(self) -> int:
        return self.vision_path.vision_encoder.max_patches_per_side**2

    def batch_from_items(self, items: list[MultimodalDataItem]) -> PixtralEncoderBatch:
        images = _extract_images_from_items(
            items,
            num_channels=self.vision_path.num_channels,
            device=self.device,
        )
        patches, grid_sizes = pack_image_patches(
            images,
            num_channels=self.vision_path.num_channels,
            patch_size=self.vision_path.patch_size,
            spatial_merge_size=self.vision_path.spatial_merge_size,
            dtype=self.dtype,
        )
        return PixtralEncoderBatch(
            patches=patches,
            grid_sizes=grid_sizes,
            spatial_merge_size=self.vision_path.spatial_merge_size,
        )

    def capture_batch_for_budget(
        self,
        encoder_output_token_budget: int,
        _max_batch_size: int,
        _metadata_sequence_budget: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> PixtralEncoderBatch:
        m = self.vision_path.spatial_merge_size
        budget_patches = encoder_output_token_budget * m * m
        patches = torch.zeros(
            (budget_patches, self.vision_path.vision_encoder.patch_dim),
            device=device,
            dtype=dtype,
        )
        max_patches = self._max_image_patches
        full, rest = divmod(budget_patches, max_patches)
        patch_lengths = [max_patches] * full + ([rest] if rest else [])
        return PixtralEncoderBatch(
            patches=patches,
            grid_sizes=[],
            spatial_merge_size=m,
            patch_lengths=patch_lengths,
        )

    def prepare_metadata(
        self,
        batch: EncoderCudaGraphBatch,
        encoder_output_token_budget: int | None,
        metadata_sequence_budget: int,
    ) -> dict[str, Any]:
        if not isinstance(batch, PixtralEncoderBatch):
            raise TypeError(
                f"{self.modality_name} encoder cudagraph expected "
                f"PixtralEncoderBatch, got {type(batch).__name__}"
            )
        m = self.vision_path.spatial_merge_size
        lengths = batch._lengths
        real_patches = sum(lengths)
        cu_seqlens = host_to_device(
            [0, *accumulate(lengths)], dtype=torch.int32, device=self.device
        )

        if batch.grid_sizes:
            freqs_cis = self.vision_path.vision_encoder.rotary_emb(batch.grid_sizes)
            merge_indices = (
                make_merge_indices(batch.grid_sizes, m, device=self.device)
                if m > 1
                else None
            )
        else:
            # Synthetic capture batch: unit complex frequencies and contiguous indices.
            half_dim = self.vision_path.vision_encoder.head_dim // 2
            freqs_cis = torch.ones(
                (real_patches, half_dim),
                dtype=torch.complex64,
                device=self.device,
            )
            merge_indices = (
                torch.arange(real_patches, dtype=torch.int64, device=self.device).view(
                    real_patches // (m * m), m * m
                )
                if m > 1
                else None
            )

        if encoder_output_token_budget is None:
            max_seqlen = max(lengths)
        else:
            budget_patches = encoder_output_token_budget * m * m
            cu_seqlens = pad_cu_seqlens(
                cu_seqlens,
                real_patches,
                budget_patches,
                metadata_sequence_budget,
                self.modality_name,
            )
            max_seqlen = min(
                budget_patches,
                max(self._max_image_patches, PADDING_SEQUENCE_ROWS),
            )

        metadata: dict[str, Any] = {
            "freqs_cis": freqs_cis,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
        }
        if merge_indices is not None:
            metadata["merge_indices"] = merge_indices
        return metadata

    def forward(
        self,
        input_tensors: dict[str, torch.Tensor],
        metadata: dict[str, Any],
    ) -> torch.Tensor:
        return self.vision_path.forward_packed(
            input_tensors["patches"],
            freqs_cis=metadata["freqs_cis"],
            cu_seqlens=metadata["cu_seqlens"],
            max_seqlen=metadata["max_seqlen"],
            merge_indices=metadata.get("merge_indices"),
        )

    def postprocess(
        self,
        encoder_outs: list[torch.Tensor],
        batch: EncoderCudaGraphBatch,
    ) -> torch.Tensor:
        del batch
        return torch.cat(encoder_outs, dim=0)


class PixtralVisionPath(nn.Module):
    """Self-contained Pixtral vision tower + norm + patch merger + language adapter.

    Designed for integration into conditional-generation models (such as
    ``Mistral5ForConditionalGeneration``) without depending on a model-specific
    config class. All architectural and behavioral parameters are explicit.

    Submodule names match the Mistral consolidated checkpoint layout so
    :meth:`load_weight` / :meth:`load_weights` map checkpoint tensors directly:

    * ``vision_encoder.*`` -> :class:`PixtralVisionTransformer`
    * ``pre_mm_projector_norm.*`` -> :class:`RMSNorm` (optional)
    * ``patch_merger.*`` -> :class:`PixtralPatchMerger` (when ``spatial_merge_size > 1``)
    * ``vision_language_adapter.*`` -> :class:`PixtralVisionLanguageAdapter`
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_channels: int,
        image_size: int,
        patch_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        rope_theta: float,
        vision_norm_eps: float,
        text_hidden_size: int,
        spatial_merge_size: int,
        add_pre_mm_projector_layer_norm: bool,
        pre_mm_projector_norm_eps: float,
        adapter_bias: bool,
        projector_gelu_tanh_approximate: bool,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        mm_attention_backend: str | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if spatial_merge_size < 1:
            raise ValueError(
                f"spatial_merge_size must be positive, got {spatial_merge_size}"
            )
        merged_patch_size = patch_size * spatial_merge_size
        if image_size % merged_patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by "
                f"patch_size * spatial_merge_size ({merged_patch_size})"
            )

        self.hidden_size = hidden_size
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.text_hidden_size = text_hidden_size
        self.spatial_merge_size = spatial_merge_size

        self.vision_encoder = PixtralVisionTransformer(
            hidden_size=hidden_size,
            num_channels=num_channels,
            image_size=image_size,
            patch_size=patch_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            rope_theta=rope_theta,
            norm_eps=vision_norm_eps,
            mapping=mapping,
            quant_config=quant_config,
            mm_attention_backend=mm_attention_backend,
            prefix=add_prefix("vision_encoder", prefix),
        )
        self.pre_mm_projector_norm: RMSNorm | None = (
            RMSNorm(hidden_size, eps=pre_mm_projector_norm_eps)
            if add_pre_mm_projector_layer_norm
            else None
        )
        self.patch_merger: PixtralPatchMerger | None = (
            PixtralPatchMerger(
                vision_hidden_size=hidden_size,
                spatial_merge_size=spatial_merge_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("patch_merger", prefix),
            )
            if spatial_merge_size > 1
            else None
        )
        self.vision_language_adapter = PixtralVisionLanguageAdapter(
            vision_hidden_size=hidden_size,
            text_hidden_size=text_hidden_size,
            bias=adapter_bias,
            gelu_tanh_approximate=projector_gelu_tanh_approximate,
            quant_config=quant_config,
            prefix=add_prefix("vision_language_adapter", prefix),
        )

    @property
    def device(self) -> torch.device:
        return self.vision_encoder.device

    @property
    def dtype(self) -> torch.dtype:
        return self.vision_encoder.dtype

    def forward_packed(
        self,
        patches: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        merge_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        """Capture-safe full forward from packed patches to text-space image embeddings."""
        features = self.vision_encoder.forward_packed(
            patches,
            freqs_cis=freqs_cis,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        if self.pre_mm_projector_norm is not None:
            features = self.pre_mm_projector_norm(features)
        if self.patch_merger is not None:
            if merge_indices is None:
                raise ValueError(
                    "merge_indices is required when spatial_merge_size > 1"
                )
            features = self.patch_merger.forward_packed(features, merge_indices)
        return self.vision_language_adapter(features)

    def forward(self, images: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Encode variable-size CHW images to per-image ``[rows * cols, text_dim]`` embeddings."""
        patches, grid_sizes = pack_image_patches(
            images,
            num_channels=self.num_channels,
            patch_size=self.patch_size,
            spatial_merge_size=self.spatial_merge_size,
            dtype=self.dtype,
        )
        patch_lengths = [rows * cols for rows, cols in grid_sizes]
        cu_seqlens = host_to_device(
            [0, *accumulate(patch_lengths)], dtype=torch.int32, device=patches.device
        )
        freqs_cis = self.vision_encoder.rotary_emb(grid_sizes)
        merge_indices = (
            make_merge_indices(
                grid_sizes, self.spatial_merge_size, device=patches.device
            )
            if self.patch_merger is not None
            else None
        )
        embeds = self.forward_packed(
            patches,
            freqs_cis=freqs_cis,
            cu_seqlens=cu_seqlens,
            max_seqlen=max(patch_lengths),
            merge_indices=merge_indices,
        )
        merge_area = self.spatial_merge_size**2
        merged_lengths = [length // merge_area for length in patch_lengths]
        return torch.split(embeds, merged_lengths, dim=0)

    def embed_media(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        """Encode multimodal image items into concatenated ``[total_tokens, text_dim]`` rows."""
        images = _extract_images_from_items(
            items,
            num_channels=self.num_channels,
            device=self.device,
        )
        patches, grid_sizes = pack_image_patches(
            images,
            num_channels=self.num_channels,
            patch_size=self.patch_size,
            spatial_merge_size=self.spatial_merge_size,
            dtype=self.dtype,
        )
        patch_lengths = [rows * cols for rows, cols in grid_sizes]
        cu_seqlens = host_to_device(
            [0, *accumulate(patch_lengths)], dtype=torch.int32, device=patches.device
        )
        freqs_cis = self.vision_encoder.rotary_emb(grid_sizes)
        merge_indices = (
            make_merge_indices(
                grid_sizes, self.spatial_merge_size, device=patches.device
            )
            if self.patch_merger is not None
            else None
        )
        return self.forward_packed(
            patches,
            freqs_cis=freqs_cis,
            cu_seqlens=cu_seqlens,
            max_seqlen=max(patch_lengths),
            merge_indices=merge_indices,
        )

    def make_image_warmup_items(self) -> list[MultimodalDataItem]:
        """Build one synthetic image item sized to a small valid merged grid."""
        merged_patch_size = self.patch_size * self.spatial_merge_size
        target_side = max(
            merged_patch_size, (224 // merged_patch_size) * merged_patch_size
        )
        side = min(self.image_size, target_side)
        merged_side = side // merged_patch_size
        num_tokens = merged_side * merged_side
        feature = torch.zeros(
            (1, self.num_channels, side, side),
            dtype=self.dtype,
            device="cpu",
        )
        return [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(0, num_tokens - 1)],
                feature=feature,
                model_specific_data={
                    "image_sizes": torch.tensor([[side, side]], dtype=torch.int64)
                },
            )
        ]

    def make_encoder_spec(
        self,
        encoder_fn: Callable[[list[MultimodalDataItem]], torch.Tensor] | None = None,
    ) -> EncoderSpec:
        """Build the :class:`EncoderSpec` registered under ``Modality.IMAGE``."""
        return EncoderSpec(
            fn=self.embed_media if encoder_fn is None else encoder_fn,
            make_warmup_items=self.make_image_warmup_items,
        )

    def make_encoder_cudagraph_wrapper(
        self,
        mapping: Mapping,
        *,
        budget_range: tuple[int, int] | None = None,
        max_metadata_sequences_per_batch: int | None = None,
    ) -> EncoderForwardStepRunner:
        """Build a budget-bucketed CUDA-graph runner capturing the tower and projector."""
        max_merged_per_image = (
            self.vision_encoder.max_patches_per_side // self.spatial_merge_size
        ) ** 2
        if budget_range is None:
            min_budget = min(64, max_merged_per_image)
            # Round up to next power of 2, capped at 4096 (covers 1540x1540 -> 3025 tokens).
            max_pow2 = 1 << (max_merged_per_image - 1).bit_length()
            max_budget = max(min_budget, min(4096, max_pow2))
            budget_range = (min_budget, max_budget)

        min_budget, max_budget = budget_range
        min_required_seqs = ceil(max_budget / max_merged_per_image)
        if (
            max_metadata_sequences_per_batch is not None
            and max_metadata_sequences_per_batch < min_required_seqs
        ):
            raise ValueError(
                f"max_metadata_sequences_per_batch ({max_metadata_sequences_per_batch}) "
                f"must be at least {min_required_seqs} for budget_range={budget_range}"
            )

        adapter = PixtralEncoderCudaGraphAdapter(
            vision_path=self,
            capture_tp_size=mapping.vision.tp_size,
            capture_tp_group=mapping.vision.tp_group,
        )
        max_batch_size = max(max_budget // max(1, min_budget), min_required_seqs)
        return EncoderForwardStepRunner(
            adapter=adapter,
            budget_range=(min_budget, max_budget),
            max_batch_size=max_batch_size,
            max_metadata_sequences_per_batch=max_metadata_sequences_per_batch,
        )

    def load_weight(self, name: str, loaded_weight: torch.Tensor) -> str:
        """Load one Mistral-native checkpoint tensor into this module.

        Returns the target parameter name on this module. Raises
        ``AttributeError`` if ``name`` does not correspond to a parameter of
        this module.
        """
        for target_substr, source_substr, shard_id in _STACKED_PARAM_MAPPING:
            if source_substr in name:
                param_name = name.replace(source_substr, target_substr, 1)
                param = self.get_parameter(param_name)
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                return param_name

        param_name = name
        for source_substr, target_substr in _RENAMED_PARAM_MAPPING:
            if source_substr in param_name:
                param_name = param_name.replace(source_substr, target_substr, 1)
                break

        param = self.get_parameter(param_name)
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, loaded_weight)
        return param_name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load an iterable of ``(checkpoint_name, tensor)`` pairs for the vision path."""
        loaded_params: set[str] = set()
        for name, tensor in weights:
            loaded_params.add(self.load_weight(name, tensor))
        return loaded_params
