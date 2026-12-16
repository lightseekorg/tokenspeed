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

"""Checkpoint layer schedules must reach the actual hybrid cache plan."""

import pytest

from tokenspeed.runtime.configs.qwen3_5_config import Qwen3_5TextConfig


@pytest.mark.parametrize(
    "schedule",
    [
        ["linear_attention", "full_attention", "linear_attention", "full_attention"],
        ["full_attention", "linear_attention", "linear_attention", "full_attention"],
    ],
)
def test_explicit_checkpoint_schedule_classifies_real_layers(schedule):
    config = Qwen3_5TextConfig(num_hidden_layers=4, layer_types=schedule)
    assert config.layer_types == schedule
    assert config.linear_layer_ids == [
        i for i, label in enumerate(schedule) if label == "linear_attention"
    ]
    assert config.full_attention_layer_ids == [
        i for i, label in enumerate(schedule) if label == "full_attention"
    ]
    restored = Qwen3_5TextConfig.from_dict(config.to_dict())
    assert restored.layer_types == schedule
    assert restored.linear_layer_ids == config.linear_layer_ids


def test_legacy_interval_classification_stays_equivalent():
    config = Qwen3_5TextConfig(num_hidden_layers=4, full_attention_interval=2)
    assert config.linear_layer_ids == [0, 2]
    assert config.full_attention_layer_ids == [1, 3]


def test_explicit_nextn_schedule_replaces_target_layers():
    config = Qwen3_5TextConfig(
        num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2
    )
    config.num_hidden_layers = 1
    config.full_attention_interval = 1
    config.layer_types = ["full_attention"]
    assert config.linear_layer_ids == []
    assert config.full_attention_layer_ids == [0]


@pytest.mark.parametrize(
    "schedule", [["linear_attention"], ["full_attention", "unknown"]]
)
def test_invalid_explicit_schedule_is_refused(schedule):
    with pytest.raises(ValueError, match="layer_types"):
        config = Qwen3_5TextConfig(num_hidden_layers=2, layer_types=schedule)
        _ = config.linear_layer_ids


def test_unspecified_schedule_is_not_replaced_with_an_algorithm_default():
    config = Qwen3_5TextConfig()
    assert config.layer_types is None
    assert config.to_dict()["full_attention_interval"] is None
    with pytest.raises(ValueError, match="layer_types.*full_attention_interval"):
        _ = config.linear_layer_ids
