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

"""Correctness, CUDA-graph, placement-contract, and real-weight tests for Pixtral vision."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.models.pixtral_vision import (
    PixtralEncoderBatch,
    PixtralEncoderCudaGraphAdapter,
    PixtralVisionPath,
    is_pixtral_vision_weight,
    precompute_freqs_cis_2d,
)
from tokenspeed.runtime.multimodal.embedder import VisionEmbedder, pad_input_tokens
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    MultimodalForwardContext,
    MultimodalInputs,
)

# Local mistralai/NemoChonk-Nano-95B-A7B-Preview checkout for the real-weight test.
NANO_CHECKPOINT_DIR = Path(os.environ.get("NEMOCHONK_NANO_CKPT", ""))

IMG_TOKEN_ID = 10
IMG_BREAK_TOKEN_ID = 12
IMG_END_TOKEN_ID = 13


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms).to(x.dtype) * weight


def _ref_apply_rope_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [tokens, heads, head_dim]; freqs_cis: [tokens, head_dim // 2] complex64
    freqs = freqs_cis.unsqueeze(1)
    q_c = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_c = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    q_out = torch.view_as_real(q_c * freqs).flatten(-2).to(q.dtype)
    k_out = torch.view_as_real(k_c * freqs).flatten(-2).to(k.dtype)
    return q_out, k_out


class _PlainPyTorchPixtralReference:
    """Plain-PyTorch Pixtral vision tower, patch merger and adapter."""

    def __init__(
        self,
        *,
        weights: dict[str, torch.Tensor],
        num_layers: int,
        num_heads: int,
        patch_size: int,
        image_size: int,
        rope_theta: float,
        vision_norm_eps: float,
        spatial_merge_size: int,
        add_pre_mm_projector_layer_norm: bool,
        pre_mm_projector_norm_eps: float,
        projector_gelu_tanh_approximate: bool,
    ) -> None:
        self.weights = weights
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.max_patches_per_side = image_size // patch_size
        self.rope_theta = rope_theta
        self.vision_norm_eps = vision_norm_eps
        self.spatial_merge_size = spatial_merge_size
        self.add_pre_mm_projector_layer_norm = add_pre_mm_projector_layer_norm
        self.pre_mm_projector_norm_eps = pre_mm_projector_norm_eps
        self.gelu_approx = "tanh" if projector_gelu_tanh_approximate else "none"

        hidden_size = weights["vision_encoder.ln_pre.weight"].shape[0]
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.freqs_table = precompute_freqs_cis_2d(
            dim=self.head_dim,
            height=self.max_patches_per_side,
            width=self.max_patches_per_side,
            theta=rope_theta,
            device=weights["vision_encoder.ln_pre.weight"].device,
        )

    @torch.inference_mode()
    def forward(self, images: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        w = self.weights
        dtype = w["vision_encoder.patch_conv.weight"].dtype
        outputs: list[torch.Tensor] = []

        for image in images:
            # 1. Patch conv via real F.conv2d (independently validates patch packing).
            x = F.conv2d(
                image.to(dtype).unsqueeze(0),
                w["vision_encoder.patch_conv.weight"],
                stride=self.patch_size,
            )  # [1, D, h, w]
            _, d, rows, cols = x.shape
            x = x.squeeze(0).permute(1, 2, 0).reshape(rows * cols, d)
            x = _ref_rmsnorm(x, w["vision_encoder.ln_pre.weight"], self.vision_norm_eps)

            # 2. 2D complex RoPE frequencies for (rows, cols) grid.
            freqs_cis = self.freqs_table[:rows, :cols].reshape(
                rows * cols, self.head_dim // 2
            )

            # 3. Transformer blocks with independent per-image SDPA.
            for layer_idx in range(self.num_layers):
                prefix = f"vision_encoder.transformer.layers.{layer_idx}"
                h_norm = _ref_rmsnorm(
                    x, w[f"{prefix}.attention_norm.weight"], self.vision_norm_eps
                )
                q = F.linear(h_norm, w[f"{prefix}.attention.wq.weight"]).view(
                    rows * cols, self.num_heads, self.head_dim
                )
                k = F.linear(h_norm, w[f"{prefix}.attention.wk.weight"]).view(
                    rows * cols, self.num_heads, self.head_dim
                )
                v = F.linear(h_norm, w[f"{prefix}.attention.wv.weight"]).view(
                    rows * cols, self.num_heads, self.head_dim
                )
                q, k = _ref_apply_rope_2d(q, k, freqs_cis)
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    is_causal=False,
                )
                attn = attn.squeeze(0).transpose(0, 1).reshape(rows * cols, d)
                x = x + F.linear(attn, w[f"{prefix}.attention.wo.weight"])

                f_norm = _ref_rmsnorm(
                    x, w[f"{prefix}.ffn_norm.weight"], self.vision_norm_eps
                )
                gate = F.linear(f_norm, w[f"{prefix}.feed_forward.w1.weight"])
                up = F.linear(f_norm, w[f"{prefix}.feed_forward.w3.weight"])
                ffn = F.linear(F.silu(gate) * up, w[f"{prefix}.feed_forward.w2.weight"])
                x = x + ffn

            # 4. Pre-projector RMSNorm.
            if self.add_pre_mm_projector_layer_norm:
                x = _ref_rmsnorm(
                    x,
                    w["pre_mm_projector_norm.weight"],
                    self.pre_mm_projector_norm_eps,
                )

            # 5. Patch merger via F.unfold (independently validates index gather).
            if self.spatial_merge_size > 1:
                m = self.spatial_merge_size
                grid = x.view(rows, cols, d).permute(2, 0, 1).unsqueeze(0)
                unfolded = F.unfold(grid, kernel_size=m, stride=m)  # [1, D*m*m, N]
                merged = unfolded.squeeze(0).transpose(0, 1).contiguous()
                x = F.linear(merged, w["patch_merger.merging_layer.weight"])

            # 6. Vision-language adapter.
            x = F.linear(
                x,
                w["vision_language_adapter.w_in.weight"],
                w.get("vision_language_adapter.w_in.bias"),
            )
            x = F.gelu(x, approximate=self.gelu_approx)
            x = F.linear(
                x,
                w["vision_language_adapter.w_out.weight"],
                w.get("vision_language_adapter.w_out.bias"),
            )
            outputs.append(x)

        return tuple(outputs)


def _make_random_weights(
    *,
    hidden_size: int,
    num_channels: int,
    patch_size: int,
    intermediate_size: int,
    num_hidden_layers: int,
    text_hidden_size: int,
    spatial_merge_size: int,
    add_pre_mm_projector_layer_norm: bool,
    adapter_bias: bool,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def randn(shape: tuple[int, ...], std: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(
            device=device, dtype=dtype
        )

    def norm_w(size: int) -> torch.Tensor:
        return (
            1.0 + torch.randn((size,), generator=gen, dtype=torch.float32) * 0.05
        ).to(device=device, dtype=dtype)

    weights: dict[str, torch.Tensor] = {
        "vision_encoder.patch_conv.weight": randn(
            (hidden_size, num_channels, patch_size, patch_size), std=0.05
        ),
        "vision_encoder.ln_pre.weight": norm_w(hidden_size),
        "vision_language_adapter.w_in.weight": randn((text_hidden_size, hidden_size)),
        "vision_language_adapter.w_out.weight": randn(
            (text_hidden_size, text_hidden_size)
        ),
    }
    if adapter_bias:
        weights["vision_language_adapter.w_in.bias"] = randn((text_hidden_size,))
        weights["vision_language_adapter.w_out.bias"] = randn((text_hidden_size,))
    if add_pre_mm_projector_layer_norm:
        weights["pre_mm_projector_norm.weight"] = norm_w(hidden_size)
    if spatial_merge_size > 1:
        weights["patch_merger.merging_layer.weight"] = randn(
            (hidden_size, hidden_size * spatial_merge_size**2)
        )

    for layer_idx in range(num_hidden_layers):
        prefix = f"vision_encoder.transformer.layers.{layer_idx}"
        weights[f"{prefix}.attention_norm.weight"] = norm_w(hidden_size)
        weights[f"{prefix}.attention.wq.weight"] = randn((hidden_size, hidden_size))
        weights[f"{prefix}.attention.wk.weight"] = randn((hidden_size, hidden_size))
        weights[f"{prefix}.attention.wv.weight"] = randn((hidden_size, hidden_size))
        weights[f"{prefix}.attention.wo.weight"] = randn((hidden_size, hidden_size))
        weights[f"{prefix}.ffn_norm.weight"] = norm_w(hidden_size)
        weights[f"{prefix}.feed_forward.w1.weight"] = randn(
            (intermediate_size, hidden_size)
        )
        weights[f"{prefix}.feed_forward.w3.weight"] = randn(
            (intermediate_size, hidden_size)
        )
        weights[f"{prefix}.feed_forward.w2.weight"] = randn(
            (hidden_size, intermediate_size)
        )
    return weights


def _build_vision_path(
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
    mm_attention_backend: str | None,
    device: torch.device,
    dtype: torch.dtype,
) -> PixtralVisionPath:
    mapping = Mapping(rank=0, world_size=1)
    with torch.device(device):
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            return PixtralVisionPath(
                hidden_size=hidden_size,
                num_channels=num_channels,
                image_size=image_size,
                patch_size=patch_size,
                intermediate_size=intermediate_size,
                num_hidden_layers=num_hidden_layers,
                num_attention_heads=num_attention_heads,
                rope_theta=rope_theta,
                vision_norm_eps=vision_norm_eps,
                text_hidden_size=text_hidden_size,
                spatial_merge_size=spatial_merge_size,
                add_pre_mm_projector_layer_norm=add_pre_mm_projector_layer_norm,
                pre_mm_projector_norm_eps=pre_mm_projector_norm_eps,
                adapter_bias=adapter_bias,
                projector_gelu_tanh_approximate=projector_gelu_tanh_approximate,
                mapping=mapping,
                quant_config=None,
                mm_attention_backend=mm_attention_backend,
            )
        finally:
            torch.set_default_dtype(prev_dtype)


def _pixtral_prompt_tokens_and_offsets(
    start_pos: int, rows: int, cols: int
) -> tuple[list[int], list[tuple[int, int]]]:
    """Build SMG/Mistral3 prompt tokens and row-wise [IMG] offsets for one image."""
    tokens: list[int] = []
    offsets: list[tuple[int, int]] = []
    cursor = start_pos
    for r in range(rows):
        offsets.append((cursor, cursor + cols - 1))
        tokens.extend([IMG_TOKEN_ID] * cols)
        cursor += cols
        tokens.append(IMG_END_TOKEN_ID if r == rows - 1 else IMG_BREAK_TOKEN_ID)
        cursor += 1
    return tokens, offsets


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", [None, "triton_attn"])
@pytest.mark.parametrize(
    "image_hw_list",
    [
        [(56, 56)],
        [(224, 224)],
        [(336, 112)],
        [(112, 392)],
        [(56, 28), (112, 168), (84, 84), (28, 140)],
    ],
)
def test_pixtral_random_weights_matches_reference(
    backend: str | None,
    image_hw_list: list[tuple[int, int]],
) -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    cfg = dict(
        hidden_size=512,
        num_channels=3,
        image_size=448,
        patch_size=14,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=8,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=768,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
    )
    weights = _make_random_weights(
        hidden_size=cfg["hidden_size"],
        num_channels=cfg["num_channels"],
        patch_size=cfg["patch_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        text_hidden_size=cfg["text_hidden_size"],
        spatial_merge_size=cfg["spatial_merge_size"],
        add_pre_mm_projector_layer_norm=cfg["add_pre_mm_projector_layer_norm"],
        adapter_bias=cfg["adapter_bias"],
        device=device,
        dtype=dtype,
    )
    module = _build_vision_path(
        **cfg, mm_attention_backend=backend, device=device, dtype=dtype
    )
    loaded = module.load_weights(weights.items())
    assert loaded == set(dict(module.named_parameters()).keys())
    assert module.vision_encoder.rotary_pos_emb.freqs_cis.dtype == torch.complex64
    assert module.vision_encoder.rotary_pos_emb.freqs_cis.device.type == "cuda"

    ref = _PlainPyTorchPixtralReference(
        weights=weights,
        num_layers=cfg["num_hidden_layers"],
        num_heads=cfg["num_attention_heads"],
        patch_size=cfg["patch_size"],
        image_size=cfg["image_size"],
        rope_theta=cfg["rope_theta"],
        vision_norm_eps=cfg["vision_norm_eps"],
        spatial_merge_size=cfg["spatial_merge_size"],
        add_pre_mm_projector_layer_norm=cfg["add_pre_mm_projector_layer_norm"],
        pre_mm_projector_norm_eps=cfg["pre_mm_projector_norm_eps"],
        projector_gelu_tanh_approximate=cfg["projector_gelu_tanh_approximate"],
    )

    gen = torch.Generator(device="cpu").manual_seed(123)
    images = [
        torch.randn((3, h, w), generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        for h, w in image_hw_list
    ]

    with torch.inference_mode():
        actual = module(images)
        expected = ref.forward(images)

    assert len(actual) == len(expected)
    for (h, w), got, want in zip(image_hw_list, actual, expected):
        expected_tokens = (h // 28) * (w // 28)
        assert got.shape == (expected_tokens, cfg["text_hidden_size"])
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "spatial_merge_size,add_pre_norm,adapter_bias,gelu_tanh",
    [
        (1, False, True, False),
        (2, True, False, True),
        (2, False, True, False),
    ],
)
def test_pixtral_config_variants_match_reference(
    spatial_merge_size: int,
    add_pre_norm: bool,
    adapter_bias: bool,
    gelu_tanh: bool,
) -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    cfg = dict(
        hidden_size=256,
        num_channels=3,
        image_size=224,
        patch_size=14,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=384,
        spatial_merge_size=spatial_merge_size,
        add_pre_mm_projector_layer_norm=add_pre_norm,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=adapter_bias,
        projector_gelu_tanh_approximate=gelu_tanh,
    )
    weights = _make_random_weights(
        hidden_size=cfg["hidden_size"],
        num_channels=cfg["num_channels"],
        patch_size=cfg["patch_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        text_hidden_size=cfg["text_hidden_size"],
        spatial_merge_size=spatial_merge_size,
        add_pre_mm_projector_layer_norm=add_pre_norm,
        adapter_bias=adapter_bias,
        device=device,
        dtype=dtype,
        seed=7,
    )
    module = _build_vision_path(
        **cfg, mm_attention_backend=None, device=device, dtype=dtype
    )
    loaded = module.load_weights(weights.items())
    assert loaded == set(dict(module.named_parameters()).keys())

    ref = _PlainPyTorchPixtralReference(
        weights=weights,
        num_layers=cfg["num_hidden_layers"],
        num_heads=cfg["num_attention_heads"],
        patch_size=cfg["patch_size"],
        image_size=cfg["image_size"],
        rope_theta=cfg["rope_theta"],
        vision_norm_eps=cfg["vision_norm_eps"],
        spatial_merge_size=spatial_merge_size,
        add_pre_mm_projector_layer_norm=add_pre_norm,
        pre_mm_projector_norm_eps=cfg["pre_mm_projector_norm_eps"],
        projector_gelu_tanh_approximate=gelu_tanh,
    )
    images = [
        torch.randn((3, 56, 84), device=device, dtype=dtype),
        torch.randn((3, 112, 56), device=device, dtype=dtype),
    ]
    with torch.inference_mode():
        actual = module(images)
        expected = ref.forward(images)

    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pixtral_smg_padded_image_sizes_and_cudagraph_replay() -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    cfg = dict(
        hidden_size=512,
        num_channels=3,
        image_size=448,
        patch_size=14,
        intermediate_size=1024,
        num_hidden_layers=3,
        num_attention_heads=8,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=768,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
    )
    weights = _make_random_weights(
        hidden_size=cfg["hidden_size"],
        num_channels=cfg["num_channels"],
        patch_size=cfg["patch_size"],
        intermediate_size=cfg["intermediate_size"],
        num_hidden_layers=cfg["num_hidden_layers"],
        text_hidden_size=cfg["text_hidden_size"],
        spatial_merge_size=cfg["spatial_merge_size"],
        add_pre_mm_projector_layer_norm=cfg["add_pre_mm_projector_layer_norm"],
        adapter_bias=cfg["adapter_bias"],
        device=device,
        dtype=dtype,
        seed=99,
    )
    module = _build_vision_path(
        **cfg, mm_attention_backend=None, device=device, dtype=dtype
    )
    module.load_weights(weights.items())

    # Build SMG-style padded items: different image sizes padded to (168, 224) with
    # large sentinel values outside [:h, :w] so any cropping bug blows up loudly.
    sizes = [(112, 56), (168, 224), (28, 84), (84, 140)]
    gen = torch.Generator(device="cpu").manual_seed(321)
    raw_images: list[torch.Tensor] = []
    items: list[MultimodalDataItem] = []
    for h, w in sizes:
        img = torch.randn((3, h, w), generator=gen, dtype=torch.float32).to(dtype)
        raw_images.append(img.to(device))
        padded = torch.full((1, 3, 168, 224), 999.0, dtype=dtype)
        padded[0, :, :h, :w] = img
        items.append(
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=padded,
                model_specific_data={
                    "image_sizes": torch.tensor([[h, w]], dtype=torch.int64)
                },
            )
        )

    with torch.inference_mode():
        direct_out = torch.cat(module(raw_images), dim=0)
        eager_items_out = module.embed_media(items)
    torch.testing.assert_close(eager_items_out, direct_out, rtol=0.0, atol=0.0)

    # Capture encoder CUDA graphs with budgets covering single and multi-image batches
    # plus an eager fallback case above max_budget.
    mapping = Mapping(rank=0, world_size=1)
    runner = module.make_encoder_cudagraph_wrapper(mapping, budget_range=(16, 128))
    runner.capture()

    with torch.inference_mode():
        # Fits in one budget graph (total = 8 + 48 + 3 + 15 = 74 <= 128), with
        # smallest-first packing reordering items and restoring original order.
        graph_out = runner(items)
        torch.testing.assert_close(graph_out, direct_out, rtol=1e-2, atol=1e-2)

        # Single small image hitting the smallest budget (8 <= 16).
        single_out = runner([items[0]])
        torch.testing.assert_close(
            single_out, module([raw_images[0]])[0], rtol=1e-2, atol=1e-2
        )

        # Oversized single image (336x336 -> 144 > 128) falling back to eager.
        big_img = torch.randn((3, 336, 336), generator=gen, dtype=torch.float32).to(
            dtype
        )
        big_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=big_img.unsqueeze(0),
            model_specific_data={
                "image_sizes": torch.tensor([[336, 336]], dtype=torch.int64)
            },
        )
        fallback_out = runner([big_item])
        expected_big = module([big_img.to(device)])[0]
        torch.testing.assert_close(fallback_out, expected_big, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pixtral_cudagraph_adapter_shares_real_image_metadata() -> None:
    """The CUDA graph adapter builds real-image metadata through
    PixtralVisionPath.prepare_metadata, so eager encoding and graph replay
    see identical rope frequencies, offsets and merge indices."""
    device = torch.device("cuda")
    module = _build_vision_path(
        hidden_size=512,
        num_channels=3,
        image_size=448,
        patch_size=14,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=8,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=768,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
        mm_attention_backend=None,
        device=device,
        dtype=torch.bfloat16,
    )
    grid_sizes = [(8, 4), (12, 16), (2, 6)]
    adapter = PixtralEncoderCudaGraphAdapter(
        vision_path=module, capture_tp_size=1, capture_tp_group=None
    )
    batch = PixtralEncoderBatch(
        patches=torch.empty(
            (sum(r * c for r, c in grid_sizes), 3 * 14 * 14),
            device=device,
            dtype=torch.bfloat16,
        ),
        grid_sizes=grid_sizes,
        spatial_merge_size=2,
    )
    graph = adapter.prepare_metadata(
        batch, encoder_output_token_budget=None, metadata_sequence_budget=8
    )
    eager = module.prepare_metadata(grid_sizes)
    assert graph.keys() == eager.keys()
    assert graph["max_seqlen"] == eager["max_seqlen"] == 12 * 16
    for key in ("freqs_cis", "cu_seqlens", "merge_indices"):
        assert torch.equal(graph[key], eager[key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pixtral_no_jit_recompile_across_shapes() -> None:
    from tokenspeed_kernel.compile_monitor import (
        compile_stats,
        install_compile_monitor,
        mark_serving,
        reopen_startup,
        uninstall_compile_monitor,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    module = _build_vision_path(
        hidden_size=512,
        num_channels=3,
        image_size=448,
        patch_size=14,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=768,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
        mm_attention_backend=None,
        device=device,
        dtype=dtype,
    )

    install_compile_monitor("error")
    try:
        # Warmup during startup window through the native warmup items.
        with torch.inference_mode():
            _ = module.embed_media(module.make_image_warmup_items())
            torch.cuda.synchronize(device)

        mark_serving()
        with torch.inference_mode():
            for shapes in (
                [(56, 28)],
                [(28, 112)],
                [(112, 168), (56, 56)],
                [(224, 336)],
                [(448, 28)],
            ):
                imgs = [
                    torch.randn((3, h, w), device=device, dtype=dtype)
                    for h, w in shapes
                ]
                _ = module(imgs)
            torch.cuda.synchronize(device)

        stats = compile_stats()
        assert stats is not None
        assert (
            stats.serving_compiles == 0
        ), f"Unexpected JIT recompilation across image shapes: {stats}"
    finally:
        reopen_startup(())
        uninstall_compile_monitor()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_embedding_placement_contract_and_chunked_prefill() -> None:
    """Verify SMG offsets + pad_input_tokens + VisionEmbedder place [IMG] rows and preserve [IMG_BREAK]/[IMG_END]."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    text_dim = 384
    vocab_size = 256

    vision = _build_vision_path(
        hidden_size=256,
        num_channels=3,
        image_size=224,
        patch_size=14,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=text_dim,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
        mm_attention_backend=None,
        device=device,
        dtype=dtype,
    )
    weights = _make_random_weights(
        hidden_size=256,
        num_channels=3,
        patch_size=14,
        intermediate_size=512,
        num_hidden_layers=2,
        text_hidden_size=text_dim,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        adapter_bias=False,
        device=device,
        dtype=dtype,
        seed=55,
    )
    vision.load_weights(weights.items())

    text_embedding = nn.Embedding(vocab_size, text_dim, device=device, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(101)
    with torch.no_grad():
        text_embedding.weight.copy_(
            (
                torch.randn((vocab_size, text_dim), generator=gen, dtype=torch.float32)
                * 0.1
            ).to(device=device, dtype=dtype)
        )

    # Image 1: 84x112 -> 3x4 merged grid (12 [IMG], 2 [IMG_BREAK], 1 [IMG_END])
    # Image 2: 56x28  -> 2x1 merged grid (2 [IMG], 1 [IMG_BREAK], 1 [IMG_END])
    img1 = torch.randn((3, 84, 112), generator=gen, dtype=torch.float32).to(dtype)
    img2 = torch.randn((3, 56, 28), generator=gen, dtype=torch.float32).to(dtype)

    prompt: list[int] = [1, 42, 43]
    img1_tokens, img1_offsets = _pixtral_prompt_tokens_and_offsets(len(prompt), 3, 4)
    prompt.extend(img1_tokens)
    prompt.extend([50, 51])
    img2_tokens, img2_offsets = _pixtral_prompt_tokens_and_offsets(len(prompt), 2, 1)
    prompt.extend(img2_tokens)
    prompt.extend([60])

    item1 = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=img1_offsets,
        feature=img1.unsqueeze(0),
        model_specific_data={
            "image_sizes": torch.tensor([[84, 112]], dtype=torch.int64)
        },
    )
    item2 = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=img2_offsets,
        feature=img2.unsqueeze(0),
        model_specific_data={
            "image_sizes": torch.tensor([[56, 28]], dtype=torch.int64)
        },
    )
    mm_inputs = MultimodalInputs(mm_items=[item1, item2], im_token_id=IMG_TOKEN_ID)
    mm_inputs.ensure_pad_values()

    padded_prompt = pad_input_tokens(prompt, mm_inputs)
    # Only [IMG] positions are rewritten to hash pad_values; [IMG_BREAK]/[IMG_END] stay intact.
    for pos, (orig_tok, padded_tok) in enumerate(zip(prompt, padded_prompt)):
        if orig_tok == IMG_TOKEN_ID:
            assert padded_tok >= 1_000_000, f"position {pos} [IMG] was not padded"
        else:
            assert (
                padded_tok == orig_tok
            ), f"non-[IMG] token {orig_tok} at {pos} was modified to {padded_tok}"

    # Record each real encoder invocation's inputs and output so placement is
    # checked bit-for-bit against the exact rows produced in that pass rather
    # than across two different cuBLAS batch sizes (M=56 vs M=48/M=8).
    recorded_encodes: list[tuple[list[MultimodalDataItem], torch.Tensor]] = []

    def recording_encoder(items: list[MultimodalDataItem]) -> torch.Tensor:
        out = vision.embed_media(items)
        recorded_encodes.append((list(items), out.clone()))
        return out

    embedder = VisionEmbedder(encoder_mapping=Mapping(rank=0, world_size=1).vision)
    encoders = {Modality.IMAGE: vision.make_encoder_spec(recording_encoder)}
    img1_end_pos = img1_offsets[-1][1]

    def _assert_placement_exact(
        assembled: torch.Tensor,
        expected_img1: torch.Tensor,
        expected_img2: torch.Tensor,
    ) -> None:
        img1_cursor = 0
        img2_cursor = 0
        for pos, orig_tok in enumerate(prompt):
            if orig_tok == IMG_TOKEN_ID:
                if pos <= img1_end_pos:
                    torch.testing.assert_close(
                        assembled[pos], expected_img1[img1_cursor], rtol=0.0, atol=0.0
                    )
                    img1_cursor += 1
                else:
                    torch.testing.assert_close(
                        assembled[pos], expected_img2[img2_cursor], rtol=0.0, atol=0.0
                    )
                    img2_cursor += 1
            else:
                expected_text = text_embedding(
                    torch.tensor(orig_tok, dtype=torch.int64, device=device)
                )
                torch.testing.assert_close(
                    assembled[pos], expected_text, rtol=0.0, atol=0.0
                )
        assert img1_cursor == expected_img1.shape[0]
        assert img2_cursor == expected_img2.shape[0]

    with torch.inference_mode():
        ctx_full = MultimodalForwardContext(
            mm_inputs=[mm_inputs],
            extend_prefix_lens=[0],
            extend_seq_lens=[len(padded_prompt)],
            max_encoder_tokens=4096,
        )
        full_embeds, kwargs = embedder.apply(
            input_ids=torch.tensor(padded_prompt, dtype=torch.int64, device=device),
            text_embedding=text_embedding,
            ctx=ctx_full,
            encoders=encoders,
            multimodal_model=vision,
        )
        assert kwargs == {}
        assert full_embeds is not None
        assert full_embeds.shape == (len(padded_prompt), text_dim)
        assert len(recorded_encodes) == 1
        encoded_items, full_encoded = recorded_encodes[0]
        assert encoded_items == [item1, item2]
        expected_img1, expected_img2 = torch.split(full_encoded, [12, 2], dim=0)
        _assert_placement_exact(full_embeds, expected_img1, expected_img2)

    # Now verify chunked prefill splitting image 1 mid-row (split at position 10).
    recorded_encodes.clear()
    item1_c = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=img1_offsets,
        feature=img1.unsqueeze(0),
        model_specific_data={
            "image_sizes": torch.tensor([[84, 112]], dtype=torch.int64)
        },
    )
    item2_c = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=img2_offsets,
        feature=img2.unsqueeze(0),
        model_specific_data={
            "image_sizes": torch.tensor([[56, 28]], dtype=torch.int64)
        },
    )
    mm_inputs_c = MultimodalInputs(
        mm_items=[item1_c, item2_c], im_token_id=IMG_TOKEN_ID
    )
    mm_inputs_c.ensure_pad_values()
    padded_c = pad_input_tokens(prompt, mm_inputs_c)

    split = 10  # inside image 1 row 1 (after first [IMG_BREAK])
    with torch.inference_mode():
        chunk1_embeds, _ = embedder.apply(
            input_ids=torch.tensor(padded_c[:split], dtype=torch.int64, device=device),
            text_embedding=text_embedding,
            ctx=MultimodalForwardContext(
                mm_inputs=[mm_inputs_c],
                extend_prefix_lens=[0],
                extend_seq_lens=[split],
                max_encoder_tokens=4096,
            ),
            encoders=encoders,
            multimodal_model=vision,
        )
        # Item 1 stays encoded across chunks while item 2 has not been touched yet.
        assert item1_c.encoded is not None
        assert item2_c.encoded is None
        assert len(recorded_encodes) == 1
        assert recorded_encodes[0][0] == [item1_c]

        chunk2_embeds, _ = embedder.apply(
            input_ids=torch.tensor(padded_c[split:], dtype=torch.int64, device=device),
            text_embedding=text_embedding,
            ctx=MultimodalForwardContext(
                mm_inputs=[mm_inputs_c],
                extend_prefix_lens=[split],
                extend_seq_lens=[len(padded_c) - split],
                max_encoder_tokens=4096,
            ),
            encoders=encoders,
            multimodal_model=vision,
        )
        assert item1_c.encoded is None
        assert item2_c.encoded is None
        # Chunk 2 reuses item1_c.encoded and encodes only item2_c.
        assert len(recorded_encodes) == 2
        assert recorded_encodes[1][0] == [item2_c]

    reconstructed = torch.cat([chunk1_embeds, chunk2_embeds], dim=0)
    chunk_encoded_img1 = recorded_encodes[0][1]
    chunk_encoded_img2 = recorded_encodes[1][1]
    _assert_placement_exact(reconstructed, chunk_encoded_img1, chunk_encoded_img2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pixtral_rope_dtype_preservation_and_no_lazy_gpu_alloc() -> None:
    device = torch.device("cuda")
    module = _build_vision_path(
        hidden_size=256,
        num_channels=3,
        image_size=224,
        patch_size=14,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=384,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
        mm_attention_backend=None,
        device=device,
        dtype=torch.bfloat16,
    )
    rope_ptr_before = module.vision_encoder.rotary_pos_emb.freqs_cis.data_ptr()
    module.to(dtype=torch.bfloat16)
    assert module.vision_encoder.rotary_pos_emb.freqs_cis.dtype == torch.complex64
    assert module.vision_encoder.rotary_pos_emb.freqs_cis.data_ptr() == rope_ptr_before

    # Run two forwards and ensure no persistent GPU allocation grows on the module.
    img = torch.randn((3, 56, 56), device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        _ = module([img])
    torch.cuda.synchronize(device)
    allocated_after_first = torch.cuda.memory_allocated(device)
    with torch.inference_mode():
        out = module([img])
        del out
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_allocated(device) == allocated_after_first


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pixtral_validation_errors() -> None:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    with pytest.raises(NotImplementedError, match="flashinfer_cudnn"):
        _build_vision_path(
            hidden_size=256,
            num_channels=3,
            image_size=224,
            patch_size=14,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=4,
            rope_theta=10000.0,
            vision_norm_eps=1e-5,
            text_hidden_size=384,
            spatial_merge_size=2,
            add_pre_mm_projector_layer_norm=True,
            pre_mm_projector_norm_eps=1e-5,
            adapter_bias=False,
            projector_gelu_tanh_approximate=True,
            mm_attention_backend="flashinfer_cudnn",
            device=device,
            dtype=dtype,
        )

    module = _build_vision_path(
        hidden_size=256,
        num_channels=3,
        image_size=112,
        patch_size=14,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        rope_theta=10000.0,
        vision_norm_eps=1e-5,
        text_hidden_size=384,
        spatial_merge_size=2,
        add_pre_mm_projector_layer_norm=True,
        pre_mm_projector_norm_eps=1e-5,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
        mm_attention_backend=None,
        device=device,
        dtype=dtype,
    )
    with pytest.raises(ValueError, match="not divisible by patch_size"):
        module([torch.zeros((3, 30, 28), device=device, dtype=dtype)])
    with pytest.raises(ValueError, match="not divisible by spatial_merge_size"):
        module([torch.zeros((3, 42, 28), device=device, dtype=dtype)])
    with pytest.raises(ValueError, match="exceeds max_patches_per_side"):
        module([torch.zeros((3, 140, 28), device=device, dtype=dtype)])
    with pytest.raises(AttributeError):
        module.load_weight(
            "vision_encoder.nonexistent.weight",
            torch.zeros((1,), device=device, dtype=dtype),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(
    not os.environ.get("NEMOCHONK_NANO_CKPT")
    or not (NANO_CHECKPOINT_DIR / "consolidated.safetensors.index.json").exists(),
    reason="set NEMOCHONK_NANO_CKPT to a local Nano checkpoint",
)
def test_pixtral_real_nano_weights_matches_reference() -> None:
    import safetensors

    device = torch.device("cuda")
    dtype = torch.bfloat16
    params = json.loads((NANO_CHECKPOINT_DIR / "params.json").read_text())
    ve = params["vision_encoder"]

    index = json.loads(
        (NANO_CHECKPOINT_DIR / "consolidated.safetensors.index.json").read_text()
    )["weight_map"]
    vision_files: dict[str, list[str]] = {}
    for key, filename in index.items():
        if is_pixtral_vision_weight(key):
            vision_files.setdefault(filename, []).append(key)

    real_weights: dict[str, torch.Tensor] = {}
    for filename, keys in sorted(vision_files.items()):
        shard_path = NANO_CHECKPOINT_DIR / filename
        assert shard_path.exists(), f"Missing shard {shard_path}"
        with safetensors.safe_open(str(shard_path), framework="pt", device="cpu") as st:
            for key in keys:
                real_weights[key] = st.get_tensor(key).to(device=device)

    assert len(real_weights) == 276

    module = _build_vision_path(
        hidden_size=ve["hidden_size"],
        num_channels=ve["num_channels"],
        image_size=ve["image_size"],
        patch_size=ve["patch_size"],
        intermediate_size=ve["intermediate_size"],
        num_hidden_layers=ve["num_hidden_layers"],
        num_attention_heads=ve["num_attention_heads"],
        rope_theta=float(ve["rope_theta"]),
        vision_norm_eps=1e-5,
        text_hidden_size=params["dim"],
        spatial_merge_size=ve["spatial_merge_size"],
        add_pre_mm_projector_layer_norm=ve["add_pre_mm_projector_layer_norm"],
        pre_mm_projector_norm_eps=float(params["norm_eps"]),
        adapter_bias=ve["adapter_bias"],
        projector_gelu_tanh_approximate=ve["projector_gelu_tanh_approximate"],
        mm_attention_backend=None,
        device=device,
        dtype=dtype,
    )
    loaded = module.load_weights(real_weights.items())
    expected_params = set(dict(module.named_parameters()).keys())
    assert loaded == expected_params

    ref = _PlainPyTorchPixtralReference(
        weights=real_weights,
        num_layers=ve["num_hidden_layers"],
        num_heads=ve["num_attention_heads"],
        patch_size=ve["patch_size"],
        image_size=ve["image_size"],
        rope_theta=float(ve["rope_theta"]),
        vision_norm_eps=1e-5,
        spatial_merge_size=ve["spatial_merge_size"],
        add_pre_mm_projector_layer_norm=ve["add_pre_mm_projector_layer_norm"],
        pre_mm_projector_norm_eps=float(params["norm_eps"]),
        projector_gelu_tanh_approximate=ve["projector_gelu_tanh_approximate"],
    )

    gen = torch.Generator(device="cpu").manual_seed(2026)
    test_batches = [
        [(224, 224)],
        [(336, 560), (840, 420)],
        [(1540, 1540)],
    ]
    for hw_list in test_batches:
        images = [
            torch.randn((3, h, w), generator=gen, dtype=torch.float32).to(
                device=device, dtype=dtype
            )
            for h, w in hw_list
        ]
        with torch.inference_mode():
            actual = module(images)
            expected = ref.forward(images)
        for (h, w), got, want in zip(hw_list, actual, expected):
            assert got.shape == ((h // 28) * (w // 28), params["dim"])
            assert torch.isfinite(got).all()
            diff = (got.float() - want.float()).abs()
            cos = F.cosine_similarity(
                got.float().flatten(), want.float().flatten(), dim=0
            ).item()
            assert diff.mean().item() < 5e-3, f"{h}x{w}: mean_abs={diff.mean().item()}"
            assert (
                diff.quantile(0.99).item() < 3e-2
            ), f"{h}x{w}: p99={diff.quantile(0.99).item()}"
            assert cos > 0.994, f"{h}x{w}: cos={cos}"

    # Verify against FP32 ground truth on 224x224 that TokenSpeed BF16 error is no
    # worse than plain-PyTorch BF16 error across the 30 real layers.
    fp32_weights = {k: v.float() for k, v in real_weights.items()}
    ref_fp32 = _PlainPyTorchPixtralReference(
        weights=fp32_weights,
        num_layers=ve["num_hidden_layers"],
        num_heads=ve["num_attention_heads"],
        patch_size=ve["patch_size"],
        image_size=ve["image_size"],
        rope_theta=float(ve["rope_theta"]),
        vision_norm_eps=1e-5,
        spatial_merge_size=ve["spatial_merge_size"],
        add_pre_mm_projector_layer_norm=ve["add_pre_mm_projector_layer_norm"],
        pre_mm_projector_norm_eps=float(params["norm_eps"]),
        projector_gelu_tanh_approximate=ve["projector_gelu_tanh_approximate"],
    )
    img_fp32 = torch.randn((3, 224, 224), generator=gen, dtype=torch.float32).to(device)
    with torch.inference_mode():
        got_bf16 = module([img_fp32.to(dtype)])[0].float()
        ref_bf16_out = ref.forward([img_fp32.to(dtype)])[0].float()
        ref_fp32_out = ref_fp32.forward([img_fp32])[0].float()
    ts_mae = (got_bf16 - ref_fp32_out).abs().mean().item()
    ref_mae = (ref_bf16_out - ref_fp32_out).abs().mean().item()
    assert ts_mae <= ref_mae * 1.25, f"ts_mae={ts_mae:.6f} vs ref_mae={ref_mae:.6f}"
    del fp32_weights, ref_fp32

    # Also verify encoder CUDA graph replay on the real Nano vision weights (including
    # max-resolution 1540x1540 -> 3025 merged tokens / 12100 patches).
    mapping = Mapping(rank=0, world_size=1)
    runner = module.make_encoder_cudagraph_wrapper(mapping, budget_range=(64, 4096))
    runner.capture()
    items = [
        MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.randn((1, 3, h, w), generator=gen, dtype=torch.float32).to(
                dtype
            ),
            model_specific_data={
                "image_sizes": torch.tensor([[h, w]], dtype=torch.int64)
            },
        )
        for h, w in [(224, 224), (336, 560), (1540, 1540)]
    ]
    with torch.inference_mode():
        graph_out = runner(items)
        eager_out = module.embed_media(items)
    torch.testing.assert_close(graph_out, eager_out, rtol=1e-2, atol=1e-2)


def _ordinary_cuda_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _check_pixtral_memory_saver_release_resume() -> None:
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    device = torch.device("cuda")
    dtype = torch.bfloat16

    with saver.region(tag="weights", enable_cpu_backup=True):
        module = _build_vision_path(
            hidden_size=256,
            num_channels=3,
            image_size=224,
            patch_size=14,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            rope_theta=10000.0,
            vision_norm_eps=1e-5,
            text_hidden_size=384,
            spatial_merge_size=2,
            add_pre_mm_projector_layer_norm=True,
            pre_mm_projector_norm_eps=1e-5,
            adapter_bias=False,
            projector_gelu_tanh_approximate=True,
            mm_attention_backend=None,
            device=device,
            dtype=dtype,
        )
        weights = _make_random_weights(
            hidden_size=256,
            num_channels=3,
            patch_size=14,
            intermediate_size=512,
            num_hidden_layers=2,
            text_hidden_size=384,
            spatial_merge_size=2,
            add_pre_mm_projector_layer_norm=True,
            adapter_bias=False,
            device=torch.device("cpu"),
            dtype=dtype,
            seed=17,
        )
        module.load_weights(weights.items())
        del weights

    rope_ptr = module.vision_encoder.rotary_pos_emb.freqs_cis.data_ptr()
    rope_ref = module.vision_encoder.rotary_pos_emb.freqs_cis.cpu().clone()
    conv_ptr = module.vision_encoder.patch_conv.weight.data_ptr()
    img_cpu = torch.randn((3, 112, 84), dtype=dtype)

    @torch.inference_mode()
    def run_once() -> torch.Tensor:
        out = module([img_cpu.to(device)])[0].cpu()
        return out

    baseline = run_once()
    for _ in range(2):
        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        saver.pause()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0, _ordinary_cuda_bytes()
        finally:
            saver.resume()
        assert module.vision_encoder.rotary_pos_emb.freqs_cis.data_ptr() == rope_ptr
        assert module.vision_encoder.patch_conv.weight.data_ptr() == conv_ptr
        torch.testing.assert_close(
            module.vision_encoder.rotary_pos_emb.freqs_cis.cpu(),
            rope_ref,
            rtol=0.0,
            atol=0.0,
        )
        resumed = run_once()
        torch.testing.assert_close(resumed, baseline, rtol=0.0, atol=0.0)

    # The subprocess owns these pools; some Torch builds abort during
    # interpreter shutdown when destroying preload-backed MemPools.
    torch.cuda.synchronize()
    os._exit(0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_pixtral_memory_saver_release_resume() -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.models.test_pixtral_vision import "
                "_check_pixtral_memory_saver_release_resume; "
                "_check_pixtral_memory_saver_release_resume()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            timeout=300,
        )
