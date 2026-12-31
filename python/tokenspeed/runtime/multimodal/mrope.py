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

"""Multimodal RoPE (M-RoPE) position computation.

The SMG gateway ships precomputed multimodal inputs but does not compute the
3-axis M-RoPE position_ids that MRoPE-aware models (the Qwen-VL family) need.
The engine computes them here on the un-padded input_ids, from the model config
plus the image/video ``grid_thw`` carried on the multimodal items. Non-MRoPE
models (e.g. Kimi-K2.5) return ``(None, None)``.

This replaces the former per-model ``BaseMultimodalProcessor`` hierarchy +
``processor_registry``, whose only remaining live use after the SMG migration
was this single computation.
"""

from __future__ import annotations

import torch

from tokenspeed.runtime.configs.qwen4_exp_config import QWEN4_MULTIMODAL_ARCHITECTURES
from tokenspeed.runtime.layers.rotary_embedding import MRotaryEmbedding

# Architectures whose HF configs follow the Qwen-VL M-RoPE layout
# (vision_config.spatial_merge_size, image/video/vision_start token ids, etc.).
_MROPE_ARCHITECTURES = {
    "HYV4FlashForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    *QWEN4_MULTIMODAL_ARCHITECTURES,
    "Qwen3_5MoeForConditionalGeneration",
}

_HY4_FLASH_ARCHITECTURES = {
    "HYV4FlashForConditionalGeneration",
}


def _as_grid_rows(value, key: str) -> torch.Tensor:
    grid = torch.as_tensor(value, dtype=torch.long).reshape(-1, 3).cpu()
    if torch.any(grid <= 0):
        raise ValueError(f"{key} must contain positive [T, H, W] values")
    return grid


def compute_mrope_positions(hf_config, input_ids, mm_items):
    """Compute ``(mrope_positions, mrope_position_delta)`` for MRoPE models.

    ``mm_items`` are the precomputed ``MultimodalDataItem``s (their
    ``model_specific_data`` carries ``image_grid_thw`` / ``video_grid_thw``).
    Returns ``(None, None)`` for non-MRoPE models.
    """
    architectures = getattr(hf_config, "architectures", None) or []
    if not any(arch in _MROPE_ARCHITECTURES for arch in architectures):
        return None, None

    if any(arch in _HY4_FLASH_ARCHITECTURES for arch in architectures):
        return _compute_hy4_flash_mrope_positions(hf_config, input_ids, mm_items)

    model_type = getattr(hf_config, "model_type", None)
    use_qwen35_positions = model_type in (
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "qwen4_moe",
    )
    if use_qwen35_positions:
        fast = _compute_qwen35_mrope_positions_from_offsets(
            hf_config,
            input_ids,
            mm_items,
        )
        if fast is not None:
            return fast

    image_grids = []
    video_grids = []
    for item in mm_items:
        model_specific = item.model_specific_data
        if "image_grid_thw" in model_specific:
            image_grids.append(model_specific["image_grid_thw"])
        if "video_grid_thw" in model_specific:
            video_grids.append(model_specific["video_grid_thw"])
    image_grid_thw = _cat_grids_or_single(image_grids)
    video_grid_thw = _cat_grids_or_single(video_grids)

    # Qwen3.5 models compute M-RoPE with one video segment per temporal grid.
    # The vision encoder still consumes the original grid [T, H, W], but the
    # text prompt contains T separate <|video_pad|> runs. Split only the RoPE
    # grid to match HuggingFace's Qwen3.5 get_rope_index behavior.
    if video_grid_thw is not None and use_qwen35_positions:
        video_grid_thw = torch.repeat_interleave(
            video_grid_thw, video_grid_thw[:, 0].to(torch.long), dim=0
        )
        video_grid_thw[:, 0] = 1

    input_ids_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=hf_config.vision_config.spatial_merge_size,
        image_token_id=hf_config.image_token_id,
        video_token_id=hf_config.video_token_id,
        vision_start_token_id=hf_config.vision_start_token_id,
        model_type=hf_config.model_type,
        tokens_per_second=getattr(hf_config.vision_config, "tokens_per_second", None),
        input_ids=input_ids_tensor,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
    )
    return mrope_positions.squeeze(1), mrope_position_delta


def _compute_qwen35_mrope_positions_from_offsets(hf_config, input_ids, mm_items):
    """Qwen3.5 M-RoPE fast path using SMG placeholder offsets.

    SMG precomputed requests already carry patch-only placeholder offsets per
    item. For Qwen3.5 those offsets are exactly the image/video token spans the
    HF ``get_rope_index`` implementation rediscovers by scanning ``input_ids``.
    Build the same position tensor from offsets, and fall back to HF-style
    scanning whenever the metadata is incomplete or inconsistent.
    """
    try:
        seq_len = len(input_ids)
        spatial_merge_size = int(hf_config.vision_config.spatial_merge_size)
    except (AttributeError, TypeError, ValueError):
        return None
    if seq_len <= 0:
        return None

    segments: list[tuple[int, int, tuple[int, int, int]]] = []
    segments_sorted = True
    last_segment_start = -1
    for item in mm_items:
        model_specific = getattr(item, "model_specific_data", None) or {}
        offsets = getattr(item, "offsets", None)
        if not offsets:
            if "image_grid_thw" in model_specific or "video_grid_thw" in model_specific:
                return None
            continue

        if "image_grid_thw" in model_specific:
            grid_rows = _item_grid_rows(item, "image_grid_thw")
            placeholder_token_id = int(hf_config.image_token_id)
        elif "video_grid_thw" in model_specific:
            grid_rows = _qwen35_video_grid_rows(
                _item_grid_rows(item, "video_grid_thw"),
            )
            placeholder_token_id = int(hf_config.video_token_id)
        else:
            continue

        if len(grid_rows) != len(offsets):
            return None

        for (start, end), (t, h, w) in zip(offsets, grid_rows):
            start = int(start)
            end = int(end)
            if start < 0 or end < start or end >= seq_len:
                return None
            placeholder_tokens = input_ids[start : end + 1]
            if placeholder_tokens.count(placeholder_token_id) != len(
                placeholder_tokens
            ):
                return None
            llm_grid_t = int(t)
            llm_grid_h = int(h) // spatial_merge_size
            llm_grid_w = int(w) // spatial_merge_size
            if llm_grid_t <= 0 or llm_grid_h <= 0 or llm_grid_w <= 0:
                return None
            if end - start + 1 != llm_grid_t * llm_grid_h * llm_grid_w:
                return None
            if start < last_segment_start:
                segments_sorted = False
            last_segment_start = start
            segments.append((start, end, (llm_grid_t, llm_grid_h, llm_grid_w)))

    if not segments:
        return None

    if not segments_sorted:
        segments.sort(key=lambda segment: segment[0])
    prev_end = -1
    for start, end, _ in segments:
        if start <= prev_end:
            return None
        prev_end = end

    normalized_segments = tuple(
        (start, end, grid[0], grid[1], grid[2]) for start, end, grid in segments
    )
    return _build_qwen35_mrope_positions(seq_len, normalized_segments)


def _grid_rows_list(grid) -> list[tuple[int, int, int]]:
    if isinstance(grid, torch.Tensor):
        rows = grid.detach().cpu().tolist()
    elif hasattr(grid, "tolist"):
        rows = grid.tolist()
    else:
        rows = grid

    if not rows:
        return []
    if not isinstance(rows[0], (list, tuple)):
        rows = [rows]
    return [(int(t), int(h), int(w)) for t, h, w in rows]


def _item_grid_rows(item, key: str) -> list[tuple[int, int, int]]:
    return _grid_rows_list(item.model_specific_data[key])


def _qwen35_video_grid_rows(grid) -> list[tuple[int, int, int]]:
    rows: list[tuple[int, int, int]] = []
    for t, h, w in _grid_rows_list(grid):
        rows.extend((1, h, w) for _ in range(int(t)))
    return rows


def _fill_qwen35_text_positions(out: torch.Tensor, start_pos: int) -> int:
    length = out.shape[1]
    if length <= 0:
        return start_pos
    torch.arange(start_pos, start_pos + length, out=out[0])
    out[1].copy_(out[0])
    out[2].copy_(out[0])
    return start_pos + length


def _qwen35_grid_position_indices(
    llm_grid_t: int,
    llm_grid_h: int,
    llm_grid_w: int,
) -> torch.Tensor:
    t_index = (
        torch.arange(llm_grid_t, dtype=torch.long)
        .view(-1, 1)
        .expand(-1, llm_grid_h * llm_grid_w)
        .flatten()
    )
    h_index = (
        torch.arange(llm_grid_h, dtype=torch.long)
        .view(1, -1, 1)
        .expand(llm_grid_t, -1, llm_grid_w)
        .flatten()
    )
    w_index = (
        torch.arange(llm_grid_w, dtype=torch.long)
        .view(1, 1, -1)
        .expand(llm_grid_t, llm_grid_h, -1)
        .flatten()
    )
    return torch.stack([t_index, h_index, w_index])


def _build_qwen35_mrope_positions(
    seq_len: int,
    segments: tuple[tuple[int, int, int, int, int], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build positions after the caller validates normalized segments."""
    positions = torch.empty((3, seq_len), dtype=torch.long)
    grid_positions = {}
    next_pos = 0
    cursor = 0
    for start, end, llm_grid_t, llm_grid_h, llm_grid_w in segments:
        if cursor < start:
            next_pos = _fill_qwen35_text_positions(
                positions[:, cursor:start],
                next_pos,
            )

        grid_shape = (llm_grid_t, llm_grid_h, llm_grid_w)
        grid_position = grid_positions.get(grid_shape)
        if grid_position is None:
            grid_position = _qwen35_grid_position_indices(*grid_shape)
            grid_positions[grid_shape] = grid_position
        torch.add(grid_position, next_pos, out=positions[:, start : end + 1])
        next_pos += max(llm_grid_t, llm_grid_h, llm_grid_w)
        cursor = end + 1

    if cursor < seq_len:
        next_pos = _fill_qwen35_text_positions(
            positions[:, cursor:seq_len],
            next_pos,
        )
    return positions, torch.tensor([[next_pos - seq_len]], dtype=torch.long)


def _cat_grids_or_single(grids):
    if not grids:
        return None
    if len(grids) == 1:
        return grids[0]
    return torch.cat(grids, dim=0)


def _hy4_flash_vision_position_ids(
    start_position: int,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Build 3D M-RoPE positions for one Hy4-flash image or video span.

    Every merged row carries one trailing newline token (``W + 1`` columns) and
    each frame shifts all three axes by ``frame_idx * max(H, W + 1)``.
    """
    if grid_h % spatial_merge_size != 0 or grid_w % spatial_merge_size != 0:
        raise ValueError(
            "HYV4Flash vision grid height/width must be divisible by "
            f"spatial_merge_size={spatial_merge_size}, got {(grid_t, grid_h, grid_w)}"
        )
    llm_grid_t = int(grid_t)
    llm_grid_h = int(grid_h) // spatial_merge_size
    llm_grid_w = int(grid_w) // spatial_merge_size
    frame_stride = max(llm_grid_h, llm_grid_w + 1)
    position_temporal = torch.arange(llm_grid_t, dtype=torch.long) * frame_stride
    position_height = torch.arange(llm_grid_h, dtype=torch.long)
    position_width = torch.arange(llm_grid_w + 1, dtype=torch.long)
    t_grid, h_grid, w_grid = torch.meshgrid(
        position_temporal, position_height, position_width, indexing="ij"
    )
    vision_position_ids = torch.stack(
        [t_grid, h_grid + t_grid, w_grid + t_grid], dim=0
    ).reshape(3, -1)
    return vision_position_ids + start_position


def _compute_hy4_flash_mrope_positions(
    hf_config,
    input_ids,
    mm_items,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Hy4-flash 3D M-RoPE positions matching HYV4FlashModel.get_rope_index."""
    seq_len = len(input_ids)
    spatial_merge_size = int(hf_config.vision_config.spatial_merge_size)
    image_token_id = int(hf_config.image_token_id)
    video_token_id = int(hf_config.video_token_id)
    image_newline_token_id_raw = getattr(hf_config, "image_newline_token_id", None)
    image_newline_token_id = (
        int(image_newline_token_id_raw)
        if image_newline_token_id_raw is not None
        else None
    )

    # Preserve explicit offsets for every item that supplies them, and only
    # fallback-scan input_ids for items without explicit offsets.
    segments: list[tuple[int, int, tuple[int, int, int]]] = []
    image_grids_fallback: list[torch.Tensor] = []
    video_grids_fallback: list[torch.Tensor] = []

    for item in mm_items or ():
        model_specific = getattr(item, "model_specific_data", None) or {}
        if "image_grid_thw" in model_specific:
            grids = _as_grid_rows(model_specific["image_grid_thw"], "image_grid_thw")
            target_fallback = image_grids_fallback
        elif "video_grid_thw" in model_specific:
            grids = _as_grid_rows(model_specific["video_grid_thw"], "video_grid_thw")
            target_fallback = video_grids_fallback
        else:
            continue

        offsets = getattr(item, "offsets", None)
        if not offsets or len(offsets) != len(grids):
            target_fallback.append(grids)
            continue
        for (start, end), row in zip(offsets, grids.tolist(), strict=True):
            start_i, end_i = int(start), int(end)
            if start_i < 0 or end_i < start_i or end_i >= seq_len:
                raise ValueError(
                    f"Invalid HYV4Flash media offset [{start_i}, {end_i}] for "
                    f"input length {seq_len}"
                )
            segments.append((start_i, end_i, (int(row[0]), int(row[1]), int(row[2]))))

    if image_grids_fallback or video_grids_fallback:
        resolved_ranges = sorted((s, e) for s, e, _ in segments)
        image_iter = iter(
            torch.cat(image_grids_fallback, dim=0).tolist()
            if image_grids_fallback
            else ()
        )
        video_iter = iter(
            torch.cat(video_grids_fallback, dim=0).tolist()
            if video_grids_fallback
            else ()
        )
        has_fallback_images = bool(image_grids_fallback)
        has_fallback_videos = bool(video_grids_fallback)
        resolved_idx = 0
        idx = 0
        while idx < seq_len:
            while (
                resolved_idx < len(resolved_ranges)
                and resolved_ranges[resolved_idx][1] < idx
            ):
                resolved_idx += 1
            if (
                resolved_idx < len(resolved_ranges)
                and resolved_ranges[resolved_idx][0]
                <= idx
                <= resolved_ranges[resolved_idx][1]
            ):
                idx = resolved_ranges[resolved_idx][1] + 1
                continue
            token = int(input_ids[idx])
            if (token == image_token_id and has_fallback_images) or (
                token == video_token_id and has_fallback_videos
            ):
                grid_iter = image_iter if token == image_token_id else video_iter
                try:
                    t, h, w = next(grid_iter)
                except StopIteration as exc:
                    raise ValueError(
                        "HYV4Flash input_ids contain more vision placeholder spans "
                        "than grid_thw entries"
                    ) from exc
                t_i, h_i, w_i = int(t), int(h), int(w)
                if h_i % spatial_merge_size != 0 or w_i % spatial_merge_size != 0:
                    raise ValueError(
                        f"HYV4Flash vision grid {(t_i, h_i, w_i)} must be divisible "
                        f"by spatial_merge_size={spatial_merge_size}"
                    )
                expected_len = (
                    t_i * (h_i // spatial_merge_size) * (w_i // spatial_merge_size + 1)
                )
                allowed = (
                    (token, image_newline_token_id)
                    if image_newline_token_id is not None
                    else (token,)
                )
                start_i = idx
                scan_end = min(start_i + expected_len, seq_len)
                if (
                    resolved_idx < len(resolved_ranges)
                    and resolved_ranges[resolved_idx][0] < scan_end
                ):
                    scan_end = resolved_ranges[resolved_idx][0]
                while idx < scan_end and int(input_ids[idx]) in allowed:
                    idx += 1
                end_i = idx - 1
                segments.append((start_i, end_i, (t_i, h_i, w_i)))
            else:
                idx += 1

        if next(image_iter, None) is not None or next(video_iter, None) is not None:
            raise ValueError(
                "HYV4Flash grid_thw contains more entries than vision placeholder spans"
            )

    segments.sort(key=lambda seg: seg[0])

    positions = torch.empty((3, seq_len), dtype=torch.long)
    cursor = 0
    current_pos = 0
    for start_i, end_i, (grid_t, grid_h, grid_w) in segments:
        if start_i < cursor:
            raise ValueError("HYV4Flash vision placeholder spans overlap")
        if start_i > cursor:
            text_len = start_i - cursor
            text_pos = torch.arange(
                current_pos, current_pos + text_len, dtype=torch.long
            )
            positions[:, cursor:start_i] = text_pos.unsqueeze(0).expand(3, -1)
            current_pos += text_len

        vision_pos = _hy4_flash_vision_position_ids(
            current_pos, grid_t, grid_h, grid_w, spatial_merge_size
        )
        span_len = end_i - start_i + 1
        if vision_pos.shape[1] != span_len:
            raise ValueError(
                f"HYV4Flash vision span length {span_len} disagrees with merged "
                f"grid {(grid_t, grid_h, grid_w)} (expected {vision_pos.shape[1]})"
            )
        positions[:, start_i : end_i + 1] = vision_pos
        current_pos = int(vision_pos.max().item()) + 1
        cursor = end_i + 1

    if cursor < seq_len:
        text_len = seq_len - cursor
        text_pos = torch.arange(current_pos, current_pos + text_len, dtype=torch.long)
        positions[:, cursor:seq_len] = text_pos.unsqueeze(0).expand(3, -1)
        current_pos += text_len

    max_pos = int(positions.max().item()) if seq_len > 0 else -1
    delta = torch.tensor([[max_pos + 1 - seq_len]], dtype=torch.long)
    return positions, delta
