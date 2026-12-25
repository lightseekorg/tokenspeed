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

"""Config utility behavior kept in-tree without Transformers helpers."""

import logging
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

import pytest
import torch

from tokenspeed.runtime.configs.qwen3_5_config import Qwen3_5TextConfig
from tokenspeed.runtime.configs.qwen3_config import Qwen3Config
from tokenspeed.runtime.configs.utils import rope_config_validation
from tokenspeed.runtime.layers.activation import get_activation


def test_rope_config_validation_standardizes_rope_parameters():
    config = Qwen3Config(rope_scaling={"type": "linear", "factor": 2.0})
    assert config.rope_parameters["rope_type"] == "linear"
    assert config.rope_parameters["factor"] == 2.0
    assert config.rope_parameters["rope_theta"] == 10000.0


def test_rope_config_validation_rejects_missing_required_keys():
    with pytest.raises(KeyError, match="factor"):
        Qwen3Config(rope_scaling={"rope_type": "linear"})


def test_rope_config_validation_applies_and_restores_ignore_keys(caplog, monkeypatch):
    monkeypatch.setattr(logging.getLogger("transformers"), "propagate", True)
    config = Qwen3_5TextConfig()
    config.rope_parameters = {
        "rope_type": "linear",
        "factor": 2.0,
        "rope_theta": 10000.0,
        "mrope_section": [11, 11, 10],
        "custom_extra": True,
    }
    caplog.set_level(logging.WARNING, logger="transformers")

    rope_config_validation(config)
    assert "custom_extra" in caplog.text
    assert "mrope_section" not in caplog.text

    caplog.clear()
    rope_config_validation(config, ignore_keys={"custom_extra"})
    assert "custom_extra" not in caplog.text
    assert "mrope_section" not in caplog.text
    assert "ignore_keys_at_rope_validation" not in config.__dict__
    assert config.ignore_keys_at_rope_validation == {
        "mrope_section",
        "mrope_interleaved",
    }

    config.ignore_keys_at_rope_validation = {"existing_key"}
    config.rope_parameters = {"rope_type": "linear"}
    with pytest.raises(KeyError, match="factor"):
        rope_config_validation(config, ignore_keys={"custom_extra"})
    assert config.ignore_keys_at_rope_validation == {"existing_key"}


def test_get_activation_matches_torch_activations():
    x = torch.linspace(-3.0, 3.0, 17)
    expected = {
        "gelu": torch.nn.functional.gelu(x),
        "gelu_python": x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0))),
        "gelu_pytorch_tanh": torch.nn.functional.gelu(x, approximate="tanh"),
        "gelu_new": 0.5
        * x
        * (
            1.0
            + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0)))
        ),
        "silu": torch.nn.functional.silu(x),
        "relu2": torch.square(torch.nn.functional.relu(x)),
    }
    for name, value in expected.items():
        assert torch.equal(get_activation(name)(x), value), name


def test_get_activation_rejects_unknown_name():
    with pytest.raises(KeyError, match="unknown_activation"):
        get_activation("unknown_activation")
