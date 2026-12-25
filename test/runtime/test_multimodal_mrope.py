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

import json
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.layers.rotary_embedding import MRotaryEmbedding
from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem
from tokenspeed.runtime.multimodal.mrope import compute_mrope_positions


class _VisionConfig:
    spatial_merge_size = 2


class _Qwen35Config:
    architectures = ["Qwen3_5ForConditionalGeneration"]
    image_token_id = 151655
    video_token_id = 151656
    vision_start_token_id = 151652
    model_type = "qwen3_5"
    vision_config = _VisionConfig()


@pytest.mark.parametrize("num_extends", [0, 1])
def test_text_only_mrope_positions_copy_linear_positions_directly(num_extends):
    """With no multimodal inputs, all three M-RoPE axes are the linear
    positions -- and the override is a view of the graph-stable buffer, so a
    captured forward reads the values this write produced."""
    runtime = pytest.importorskip(
        "tokenspeed.runtime.execution.multimodal_runtime", exc_type=ImportError
    )
    mm_runtime = object.__new__(runtime.MultimodalRuntime)
    mm_runtime.model_is_mrope = True
    mm_runtime.draft_uses_mrope = False
    mm_runtime.input_buffers = SimpleNamespace(
        positions_buf=torch.arange(4, dtype=torch.int64),
        mrope_positions_buf=torch.empty((3, 4), dtype=torch.int64),
    )
    forward_op = SimpleNamespace(num_extends=lambda: num_extends)

    positions = mm_runtime.build_positions_override(
        forward_op=forward_op,
        multimodal_context=None,
        total_tokens=4,
    )

    assert torch.equal(
        positions,
        torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(3, -1),
    )
    assert (
        positions.data_ptr() == mm_runtime.input_buffers.mrope_positions_buf.data_ptr()
    )


def test_qwen35_image_fast_path_matches_generic_positions():
    config = _Qwen35Config()
    input_ids = [
        10,
        config.vision_start_token_id,
        *([config.image_token_id] * 6),
        11,
    ]
    grid = torch.tensor([[1, 4, 6]], dtype=torch.long)
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(2, 7)],
        model_specific_data={"image_grid_thw": grid},
    )

    positions, delta = compute_mrope_positions(config, input_ids, [item])
    expected_positions, expected_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=config.vision_config.spatial_merge_size,
        image_token_id=config.image_token_id,
        video_token_id=config.video_token_id,
        vision_start_token_id=config.vision_start_token_id,
        model_type=config.model_type,
        input_ids=torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
        image_grid_thw=grid,
        video_grid_thw=None,
    )

    assert torch.equal(positions, expected_positions.squeeze(1))
    assert torch.equal(delta, expected_delta)


def test_qwen35_split_video_fast_path_matches_generic_positions():
    config = _Qwen35Config()
    input_ids = [
        10,
        config.vision_start_token_id,
        *([config.video_token_id] * 4),
        11,
        config.vision_start_token_id,
        *([config.video_token_id] * 4),
        12,
    ]
    video_grid = torch.tensor([[2, 4, 4]], dtype=torch.long)
    split_grid = torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=torch.long)
    item = MultimodalDataItem(
        modality=Modality.VIDEO,
        offsets=[(2, 5), (8, 11)],
        model_specific_data={"video_grid_thw": video_grid},
    )

    positions, delta = compute_mrope_positions(config, input_ids, [item])
    expected_positions, expected_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=config.vision_config.spatial_merge_size,
        image_token_id=config.image_token_id,
        video_token_id=config.video_token_id,
        vision_start_token_id=config.vision_start_token_id,
        model_type=config.model_type,
        input_ids=torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
        image_grid_thw=None,
        video_grid_thw=split_grid,
    )

    assert torch.equal(positions, expected_positions.squeeze(1))
    assert torch.equal(delta, expected_delta)


@pytest.mark.parametrize("offsets", [None, [(2, 5), (8, 11)]])
def test_qwen4_moe_split_video_positions(tmp_path, offsets):
    from tokenspeed.runtime.utils.hf_transformers_utils import get_config

    checkpoint_config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "indexer_n_heads": 16,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 256,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        },
        "vision_config": {"model_type": "qwen4_moe_vision", "spatial_merge_size": 2},
    }
    (tmp_path / "config.json").write_text(
        json.dumps(checkpoint_config), encoding="utf-8"
    )
    config = get_config(str(tmp_path), trust_remote_code=False)
    input_ids = [
        10,
        config.vision_start_token_id,
        *([config.video_token_id] * 4),
        11,
        config.vision_start_token_id,
        *([config.video_token_id] * 4),
        12,
    ]
    item = MultimodalDataItem(
        modality=Modality.VIDEO,
        offsets=offsets,
        model_specific_data={"video_grid_thw": torch.tensor([[2, 4, 4]])},
    )

    positions, delta = compute_mrope_positions(config, input_ids, [item])

    assert torch.equal(
        positions,
        torch.tensor(
            [
                [0, 1, 2, 2, 2, 2, 4, 5, 6, 6, 6, 6, 8],
                [0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8],
                [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 6, 7, 8],
            ]
        ),
    )
    assert torch.equal(delta, torch.tensor([[-4]]))


def test_qwen35_timestamped_video_matches_token_type_positions():
    config = _Qwen35Config()
    vision_end_token_id = 151653
    timestamp_token_id = 42
    input_ids = [
        config.vision_start_token_id,
        timestamp_token_id,
        *([config.video_token_id] * 4),
        vision_end_token_id,
        timestamp_token_id,
        config.vision_start_token_id,
        *([config.video_token_id] * 4),
        vision_end_token_id,
    ]
    item = MultimodalDataItem(
        modality=Modality.VIDEO,
        offsets=[(2, 5), (9, 12)],
        model_specific_data={
            "video_grid_thw": torch.tensor([[2, 4, 4]], dtype=torch.long)
        },
    )

    positions, delta = compute_mrope_positions(config, input_ids, [item])

    expected = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 7, 7, 7, 9],
            [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 8, 8, 9],
            [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9],
        ],
        dtype=torch.long,
    )
    assert torch.equal(positions, expected)
    assert torch.equal(delta, torch.tensor([[-4]], dtype=torch.long))


def test_qwen35_mixed_items_fast_path_matches_generic_positions():
    config = _Qwen35Config()
    input_ids = [
        10,
        config.vision_start_token_id,
        *([config.image_token_id] * 4),
        11,
        config.vision_start_token_id,
        *([config.video_token_id] * 4),
        12,
        config.vision_start_token_id,
        *([config.video_token_id] * 4),
        13,
    ]
    image_grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
    video_grid = torch.tensor([[2, 4, 4]], dtype=torch.long)
    split_video_grid = torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=torch.long)
    items = [
        MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(2, 5)],
            model_specific_data={"image_grid_thw": image_grid},
        ),
        MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(8, 11), (14, 17)],
            model_specific_data={"video_grid_thw": video_grid},
        ),
    ]

    positions, delta = compute_mrope_positions(config, input_ids, items)
    expected_positions, expected_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=config.vision_config.spatial_merge_size,
        image_token_id=config.image_token_id,
        video_token_id=config.video_token_id,
        vision_start_token_id=config.vision_start_token_id,
        model_type=config.model_type,
        input_ids=torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
        image_grid_thw=image_grid,
        video_grid_thw=split_video_grid,
    )

    assert torch.equal(positions, expected_positions.squeeze(1))
    assert torch.equal(delta, expected_delta)


def test_qwen35_invalid_offsets_fall_back_to_generic_positions():
    config = _Qwen35Config()
    input_ids = [
        10,
        config.vision_start_token_id,
        *([config.image_token_id] * 6),
        11,
    ]
    grid = torch.tensor([[1, 4, 6]], dtype=torch.long)
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[(3, 8)],
        model_specific_data={"image_grid_thw": grid},
    )

    positions, delta = compute_mrope_positions(config, input_ids, [item])
    expected_positions, expected_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=config.vision_config.spatial_merge_size,
        image_token_id=config.image_token_id,
        video_token_id=config.video_token_id,
        vision_start_token_id=config.vision_start_token_id,
        model_type=config.model_type,
        input_ids=torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
        image_grid_thw=grid,
        video_grid_thw=None,
    )

    assert torch.equal(positions, expected_positions.squeeze(1))
    assert torch.equal(delta, expected_delta)


def test_mrope_facts_read_the_rope_config_and_the_layout():
    from transformers import PretrainedConfig

    from tokenspeed.runtime.multimodal.mrope_facts import mrope_facts

    qwen35 = PretrainedConfig(
        text_config={
            "rope_parameters": {"rope_type": "default", "mrope_section": [11, 11, 10]}
        },
        vision_config={"spatial_merge_size": 2},
        image_token_id=248056,
        video_token_id=248057,
    )
    assert mrope_facts(qwen35) == {
        "mrope_positions": True,
        "spatial_merge_size": 2,
        "image_token_id": 248056,
        "video_token_id": 248057,
    }
    # A plain rope config: the grid only lays out the patches.
    plain = PretrainedConfig(rope_scaling={"rope_type": "default"})
    assert mrope_facts(plain)["mrope_positions"] is False
    # No rope config at all: the facts do not say.
    assert mrope_facts(PretrainedConfig()) == {
        "mrope_positions": None,
        "spatial_merge_size": None,
        "image_token_id": None,
        "video_token_id": None,
    }
