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

"""The EAGLE-4 draft config check on the keys startup declares on every draft
config (CPU only, so it runs on every runner)."""

from __future__ import annotations

import os
import sys
from test.runtime.models.test_llama_eagle4 import (
    _nemotron_draft_config,
    _qwen38_draft_config,
)
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import LlamaConfig

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.engine import rank_setup
from tokenspeed.runtime.models.llama_eagle4 import validate_draft_config
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def _draft_config_from_startup(draft: LlamaConfig, **server_overrides) -> LlamaConfig:
    """``draft`` after rank_setup.load_model_config declares its startup keys on it."""
    server_args = SimpleNamespace(
        dtype="auto",
        quantization=None,
        speculative_draft_model_quantization=None,
        trust_remote_code=False,
        revision=None,
        draft_model_path_use_base=False,
        speculative_draft_model_revision=None,
        speculative_algorithm="EAGLE4",
        max_model_len=4096,
        hf_overrides="{}",
        decode_monokernel=ServerArgs.decode_monokernel,
        speculative_draft_moe_quantization=ServerArgs.speculative_draft_moe_quantization,
        draft_decode_monokernel=ServerArgs.draft_decode_monokernel,
    )
    vars(server_args).update(server_overrides)
    target = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"]),
    )
    with mock.patch.object(rank_setup, "ModelConfig") as model_config:
        model_config.return_value = SimpleNamespace(
            hf_config=draft, hf_text_config=draft
        )
        return rank_setup.load_model_config(
            server_args, "draft", draft_of=target
        ).hf_text_config


def test_eagle4_accepts_the_draft_moe_quantization_key_startup_sets_on_drafts() -> None:
    # Startup declares draft_moe_quantization on every draft config; EAGLE-4 takes it only "none".
    for draft in (_qwen38_draft_config(), _nemotron_draft_config()):
        config = _draft_config_from_startup(draft)
        assert config.draft_moe_quantization == "none"
        validate_draft_config(config)
    # ServerArgs refuses mxfp4 outside an MTP draft; the check refuses it as well.
    config = _draft_config_from_startup(
        _nemotron_draft_config(), speculative_draft_moe_quantization="mxfp4"
    )
    with pytest.raises(ValueError, match="draft_moe_quantization"):
        validate_draft_config(config)
