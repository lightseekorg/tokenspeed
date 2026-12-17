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

"""Runtime configuration exports."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.beam_config import BeamConfig
    from tokenspeed.runtime.configs.deepseek_v41_config import (
        DeepseekV41Config,
        DeepseekV41TextConfig,
    )
    from tokenspeed.runtime.configs.inkling2 import (
        Inkling2LoopMMConfig,
        Inkling2MMConfig,
        Inkling2ModelConfig,
        Inkling2MTPConfig,
        Inkling2VisionConfig,
    )
    from tokenspeed.runtime.configs.inkling_config import (
        InklingAudioConfig,
        InklingMMConfig,
        InklingModelConfig,
        InklingVisionConfig,
    )
    from tokenspeed.runtime.configs.kimi_k2_config import KimiK2Config
    from tokenspeed.runtime.configs.kimi_k3_config import (
        KimiK3Config,
        KimiK3VisionConfig,
        KimiK31Config,
        KimiLinearConfig,
    )
    from tokenspeed.runtime.configs.kimi_k3_dspark_config import KimiK3DSparkConfig
    from tokenspeed.runtime.configs.kimi_k25_config import KimiK25Config
    from tokenspeed.runtime.configs.minimax_m3_config import MiniMaxM3Config
    from tokenspeed.runtime.configs.muse_spark_config import MuseSparkConfig
    from tokenspeed.runtime.configs.qwen3_5_config import (
        Qwen3_5Config,
        Qwen3_5MoeConfig,
        Qwen3_5MoeTextConfig,
    )
    from tokenspeed.runtime.configs.qwen3_asr_config import (
        Qwen3ASRAudioEncoderConfig,
        Qwen3ASRConfig,
        Qwen3ASRThinkerConfig,
    )
    from tokenspeed.runtime.configs.qwen3_config import Qwen3Config
    from tokenspeed.runtime.configs.qwen3_moe_config import Qwen3MoeConfig
    from tokenspeed.runtime.configs.qwen4_exp_config import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )

# Importing a shared submodule such as checkpoints should not initialize
# every model family in each worker.
_CONFIG_MODULES = {
    "BeamConfig": "beam_config",
    "DeepseekV41Config": "deepseek_v41_config",
    "DeepseekV41TextConfig": "deepseek_v41_config",
    "Qwen3Config": "qwen3_config",
    "Qwen3MoeConfig": "qwen3_moe_config",
    "Qwen3_5Config": "qwen3_5_config",
    "Qwen3_5MoeConfig": "qwen3_5_config",
    "Qwen3_5MoeTextConfig": "qwen3_5_config",
    "Qwen3ASRAudioEncoderConfig": "qwen3_asr_config",
    "Qwen3ASRConfig": "qwen3_asr_config",
    "Qwen3ASRThinkerConfig": "qwen3_asr_config",
    "Qwen4ExpConfig": "qwen4_exp_config",
    "Qwen4ExpTextConfig": "qwen4_exp_config",
    "Qwen4ExpVisionConfig": "qwen4_exp_config",
    "MiniMaxM3Config": "minimax_m3_config",
    "KimiK2Config": "kimi_k2_config",
    "KimiK25Config": "kimi_k25_config",
    "KimiK3Config": "kimi_k3_config",
    "KimiK31Config": "kimi_k3_config",
    "KimiK3DSparkConfig": "kimi_k3_dspark_config",
    "KimiK3VisionConfig": "kimi_k3_config",
    "KimiLinearConfig": "kimi_k3_config",
    "InklingAudioConfig": "inkling_config",
    "Inkling2LoopMMConfig": "inkling2",
    "Inkling2MMConfig": "inkling2",
    "Inkling2ModelConfig": "inkling2",
    "Inkling2MTPConfig": "inkling2",
    "Inkling2VisionConfig": "inkling2",
    "InklingMMConfig": "inkling_config",
    "InklingModelConfig": "inkling_config",
    "InklingVisionConfig": "inkling_config",
    "MuseSparkConfig": "muse_spark_config",
}

__all__ = list(_CONFIG_MODULES)


def __getattr__(name: str):
    if name not in _CONFIG_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"{__name__}.{_CONFIG_MODULES[name]}")
    config = getattr(module, name)
    globals()[name] = config
    return config


def __dir__() -> list[str]:
    return sorted(globals().keys() | _CONFIG_MODULES.keys())
