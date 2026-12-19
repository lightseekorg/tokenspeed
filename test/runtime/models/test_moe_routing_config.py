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

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _routing_configs(relpath: str) -> list[dict[str, ast.AST]]:
    tree = ast.parse((REPO_ROOT / relpath).read_text(), filename=relpath)
    configs: list[dict[str, ast.AST]] = []
    for scope in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
        dict_assignments: dict[str, ast.Dict] = {}
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        dict_assignments[target.id] = node.value
        for node in ast.walk(scope):
            if not isinstance(node, ast.Call):
                continue
            if _call_name(node.func) not in {"MoELayer", "_MoELayer"}:
                continue
            for keyword in node.keywords:
                if keyword.arg != "routing_config":
                    continue
                value = keyword.value
                if isinstance(value, ast.Name):
                    value = dict_assignments.get(value.id)
                if not isinstance(value, ast.Dict):
                    continue
                entries = {
                    key.value: item
                    for key, item in zip(value.keys, value.values)
                    if isinstance(key, ast.Constant) and isinstance(key.value, str)
                }
                configs.append(entries)
    return configs


def _normalize_expr(relpath: str) -> str:
    matches = [
        ast.unparse(config["normalize_topk_weights"])
        for config in _routing_configs(relpath)
        if "normalize_topk_weights" in config
    ]
    assert len(matches) == 1
    return matches[0]


def test_config_driven_moe_models_propagate_topk_normalization_flag() -> None:
    for relpath in (
        "python/tokenspeed/runtime/models/deepseek_v3.py",
        "python/tokenspeed/runtime/models/deepseek_v41_moe.py",
        "python/tokenspeed/runtime/models/longcat_flash.py",
        "python/tokenspeed/runtime/models/qwen3_5_moe.py",
    ):
        assert _normalize_expr(relpath) == "config.norm_topk_prob"
