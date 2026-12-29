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

"""TokenSpeed's FlashInfer adapters accept the pinned release.

Each adapter checks its own preconditions where it runs, and several then keep
a slower path rather than fail. These tests run every such check at the pinned
release, so a FlashInfer change that breaks one fails here and not in serving.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
import torch

flashinfer = pytest.importorskip("flashinfer")

_REQUIREMENTS = Path(__file__).resolve().parents[3] / "python/requirements/cuda.txt"


def test_audited_gdn_release_is_the_pinned_one():
    from tokenspeed_kernel.thirdparty.flashinfer import gdn_compat

    pin = re.search(r"^flashinfer-python==(\S+)$", _REQUIREMENTS.read_text(), re.M)
    assert pin is not None
    assert gdn_compat._VERSION == pin[1] == flashinfer.__version__


def test_gdn_pdl_sources_are_the_audited_ones():
    from tokenspeed_kernel.thirdparty.flashinfer import gdn_compat

    for name in gdn_compat._AUDITED:
        assert gdn_compat.source_error(importlib.import_module(name)) is None


def test_fp4_moe_entry_points_reach_the_private_runner():
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import _entrypoints

    # Raises where a public entry point no longer builds the private runner.
    _entrypoints()


def test_bf16_moe_adapters_apply():
    from tokenspeed_kernel.thirdparty.flashinfer import trtllm_bf16_moe

    assert (
        trtllm_bf16_moe.gated_ispp_alignment() == trtllm_bf16_moe.GATED_ISPP_ALIGNMENT
    )
    # Raises for a DeepSeekV3 routing source the FP32-bias edit does not recognize.
    trtllm_bf16_moe.stock_routing_keeps_fp32_bias()


def test_sm90_moe_patch_applies():
    from flashinfer.jit import env as jit_env
    from tokenspeed_kernel.thirdparty.flashinfer.sm90_moe import _patched_files

    assert _patched_files(Path(flashinfer.__file__).parent, jit_env.FLASHINFER_CSRC_DIR)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107's fast paths",
)
def test_sm107_fast_paths_are_selected():
    from tokenspeed_kernel.ops.attention.gdn import flashinfer as gdn
    from tokenspeed_kernel.ops.gemm import cute_dsl
    from tokenspeed_kernel.ops.gemm import flashinfer as gemm
    from tokenspeed_kernel.registry import error_fn

    assert gdn.is_available() and gdn.is_rubin_decode_available()
    assert gemm._bf16_splitk is not None
    assert cute_dsl._splitk_project is not error_fn
