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

"""Check configuration imports in a clean interpreter, before model selection."""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def test_shared_config_imports_do_not_load_model_families():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

from tokenspeed.runtime.configs import checkpoints, numerics
from tokenspeed.runtime import configs

assert "Qwen3Config" in dir(configs)
assert "tokenspeed.runtime.configs.qwen3_config" not in sys.modules
from tokenspeed.runtime.configs import Qwen3Config
from tokenspeed.runtime.configs.qwen3_config import Qwen3Config as direct

assert Qwen3Config is direct
assert configs.Qwen3Config is direct
assert "tokenspeed.runtime.configs.kimi_k3_config" not in sys.modules
""",
        ],
        check=True,
    )


def test_public_config_exports_resolve_to_their_defining_classes():
    from importlib import import_module

    from tokenspeed.runtime import configs

    for name in configs.__all__:
        config = getattr(configs, name)
        assert config is getattr(import_module(config.__module__), name)
    assert not hasattr(configs, "unknown_config")
