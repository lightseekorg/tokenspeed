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

"""Verify decode-table dispatch and the no-provider fallback on Ascend."""

import pytest
import torch


@pytest.mark.parametrize("use_plugin", [False, True], ids=["torch", "registered"])
def test_npu_decode_table_dispatch(monkeypatch, use_plugin):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")

    from dataclasses import replace

    from tokenspeed_kernel.numerics.torch.metadata import torch_prepare_decode_tables
    from tokenspeed_kernel.ops.metadata.decode_tables import prepare_decode_tables
    from tokenspeed_kernel.registry import KernelRegistry, Priority

    builtin = KernelRegistry.get().get_by_name("torch_prepare_decode_tables")
    assert builtin is not None
    registry = KernelRegistry()
    monkeypatch.setattr(KernelRegistry, "_instance", registry)
    registry.register(builtin, torch_prepare_decode_tables)
    dispatched = []
    if use_plugin:

        def prepare(*args):
            dispatched.append(args[1].device.type)
            torch_prepare_decode_tables(*args)

        registry.register(
            replace(
                builtin,
                name="test_npu_decode_tables",
                solution="test_npu",
                priority=Priority.SPECIALIZED,
            ),
            prepare,
        )

    src = torch.tensor([[150_000_000, -1]], dtype=torch.int32, device="npu")
    lens = torch.tensor([2, 1], dtype=torch.int32, device="npu")
    tables = torch.full((1, 2, 2), -1, dtype=torch.int32, device="npu")
    slots = torch.full((1, 5), -1, dtype=torch.int64, device="npu")
    prepare_decode_tables(
        (src,),
        tables,
        slots,
        lens,
        actual_bs=1,
        tokens_per_req=2,
        ratios=(1,),
        atom_pages_per_block=(1,),
        pages=(2,),
        page_sizes=(16,),
        targets=(None,),
    )

    assert tables.cpu().tolist() == [[[150_000_000, 0], [0, 0]]]
    assert slots.cpu().tolist() == [[2_400_000_000, 2_400_000_001, 0, 0, -1]]
    assert dispatched == (["npu"] if use_plugin else [])
