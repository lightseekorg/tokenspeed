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

import importlib.util
import os
import pathlib
import sys

import pytest
import torch

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

_MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "python"
    / "tokenspeed"
    / "runtime"
    / "layers"
    / "attention"
    / "page_table.py"
)


def _load_page_table_module():
    spec = importlib.util.spec_from_file_location("page_table_under_test", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPageTableConversionTest:
    @classmethod
    def setup_class(cls):
        cls.module = _load_page_table_module()

    def test_build_prefill_slots_with_known_output_size_matches_masked_path(self):
        page_table = torch.tensor([[5, 6], [8, 9]], dtype=torch.int32)
        seq_lens = torch.tensor([3, 2], dtype=torch.int32)
        kwargs = {
            "page_table": page_table,
            "seq_lens": seq_lens,
            "max_seq_len": 3,
            "page_size": 2,
            "device": torch.device("cpu"),
        }

        expected = self.module.build_prefill_kv_workspace_slots(**kwargs)
        actual = self.module.build_prefill_kv_workspace_slots(
            **kwargs,
            num_tokens=5,
        )

        assert (actual.tolist()) == ([10, 11, 12, 16, 17])
        assert torch.equal(actual, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
