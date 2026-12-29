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

from __future__ import annotations

import pytest

pytest.importorskip("smg")
from smg.launch_router import parse_router_args  # noqa: E402

from tokenspeed.cli.serve_smg import (  # noqa: E402
    _args_with_default_model_parsers,
    _gateway_args_with_defaults,
    _smg_parser_args,
)


def test_smg_accepts_deepseek_parser_names():
    args = ["--model", "DeepSeek-V4.1"]
    engine, gateway = _args_with_default_model_parsers(args, args)
    gateway = _gateway_args_with_defaults(gateway, attn_dp_size=1)
    parsed = parse_router_args(_smg_parser_args(gateway))

    assert "deepseek_v41" in engine
    assert parsed.reasoning_parser == parsed.tool_call_parser == "deepseek_v4.1"
    assert parsed.policy == "passthrough"

    # Existing launches can explicitly name Symphony and the V3.1 format.
    explicit = [
        "--parser",
        "symphony",
        "--reasoning-parser",
        "deepseek_v31",
        "--tool-call-parser",
        "deepseek_v31",
    ]
    parsed = parse_router_args(_smg_parser_args(explicit))
    assert parsed.reasoning_parser == parsed.tool_call_parser == "deepseek_v3.1"
