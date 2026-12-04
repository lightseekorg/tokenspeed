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


@pytest.mark.parametrize("native_available", [False, True], ids=["fallback", "native"])
def test_npu_prepare_decode_tables_selection_and_fallback(
    monkeypatch, native_available
):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")

    import tokenspeed_kernel_npu.ops.decode_tables as npu_decode_tables
    from tokenspeed_kernel.numerics.torch.metadata import torch_prepare_decode_tables
    from tokenspeed_kernel.ops.metadata.decode_tables import (
        npu_prepare_decode_tables,
        prepare_decode_tables,
    )
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    builtin = KernelRegistry.get().get_by_name("torch_prepare_decode_tables")
    native_spec = KernelRegistry.get().get_by_name("npu_prepare_decode_tables")
    assert builtin is not None and native_spec is not None

    registry = KernelRegistry()
    monkeypatch.setattr(KernelRegistry, "_instance", registry)
    registry.register(builtin, torch_prepare_decode_tables)
    registry.register(native_spec, npu_prepare_decode_tables)

    calls = []

    def stub_native(
        sources,
        tables,
        locations,
        lengths,
        actual_bs,
        tokens_per_req,
        ratios,
        atom_pages_per_block,
        pages,
        page_sizes,
        leaf_groups,
        leaf_lengths,
        leaf_tables,
        floors,
    ):
        calls.append((leaf_groups, floors))
        targets = [None] * len(sources)
        for group, ll, lt, floor in zip(
            leaf_groups, leaf_lengths, leaf_tables, floors, strict=True
        ):
            targets[group] = (ll, lt, floor)
        torch_prepare_decode_tables(
            sources,
            tables,
            locations,
            lengths,
            actual_bs,
            tokens_per_req,
            ratios,
            atom_pages_per_block,
            pages,
            page_sizes,
            tuple(targets),
        )

    monkeypatch.setattr(
        npu_decode_tables,
        "_native_prepare_decode_tables",
        (lambda: stub_native) if native_available else (lambda: None),
    )

    selected = select_kernel(
        "metadata",
        "prepare_decode_tables",
        format_signature(tables=dense_tensor_format(torch.int32)),
    )
    expected_name = (
        "npu_prepare_decode_tables"
        if native_available
        else "torch_prepare_decode_tables"
    )
    assert selected.name == expected_name

    source = torch.tensor([[150_000_000, -1]], device="npu", dtype=torch.int32)
    lengths = torch.tensor([2, 1], device="npu", dtype=torch.int32)
    tables = torch.full((1, 2, 4), -1, device="npu", dtype=torch.int32)
    slots = torch.full((1, 8), -1, device="npu", dtype=torch.int64)
    leaf = torch.empty((2, 3), dtype=torch.int32, device="npu")
    leaf_len = torch.empty_like(lengths)
    prepare_decode_tables(
        (source,),
        tables,
        slots,
        lengths,
        actual_bs=1,
        tokens_per_req=2,
        ratios=(2,),
        atom_pages_per_block=(4,),
        pages=(3,),
        page_sizes=(16,),
        targets=((leaf_len, leaf, 4),),
    )
    assert slots.cpu().tolist() == [
        [9_600_000_000, 9_600_000_001, 0, 0, -1, -1, -1, -1]
    ]
    assert tables.cpu().tolist() == [[[600_000_000, 600_000_001, 0, 0], [0, 0, 0, 0]]]
    assert leaf.cpu().tolist() == [[600_000_000, 600_000_001, 0], [0, 0, 0]]
    assert leaf_len.cpu().tolist() == [4, 4]
    assert calls == ([([0], [4])] if native_available else [])


def test_npu_prepare_decode_tables_native_matches_torch_and_replays():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")

    import tokenspeed_kernel_npu.ops.decode_tables as npu_decode_tables
    from tokenspeed_kernel.numerics.torch.metadata import torch_prepare_decode_tables
    from tokenspeed_kernel.ops.metadata.decode_tables import prepare_decode_tables
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    if not npu_decode_tables.prepare_decode_tables_available():
        pytest.skip(
            "installed flash_ops does not provide custom::npu_prepare_decode_tables"
        )

    assert (
        select_kernel(
            "metadata",
            "prepare_decode_tables",
            format_signature(tables=dense_tensor_format(torch.int32)),
        ).name
        == "npu_prepare_decode_tables"
    )

    source = torch.tensor([[150_000_000, -1]], device="npu", dtype=torch.int32)
    lengths = torch.tensor([2, 1], device="npu", dtype=torch.int32)
    tables = torch.full((1, 2, 4), -1, device="npu", dtype=torch.int32)
    slots = torch.full((1, 8), -1, device="npu", dtype=torch.int64)
    leaf = torch.empty((2, 3), dtype=torch.int32, device="npu")
    leaf_len = torch.empty_like(lengths)

    ref_tables = tables.clone()
    ref_slots = slots.clone()
    ref_leaf = leaf.clone()
    ref_leaf_len = leaf_len.clone()

    def run_native():
        prepare_decode_tables(
            (source,),
            tables,
            slots,
            lengths,
            actual_bs=1,
            tokens_per_req=2,
            ratios=(2,),
            atom_pages_per_block=(4,),
            pages=(3,),
            page_sizes=(16,),
            targets=((leaf_len, leaf, 4),),
        )

    def run_ref():
        torch_prepare_decode_tables(
            (source,),
            ref_tables,
            ref_slots,
            lengths,
            1,
            2,
            (2,),
            (4,),
            (3,),
            (16,),
            ((ref_leaf_len, ref_leaf, 4),),
        )

    run_native()
    run_ref()
    assert tables.cpu().tolist() == ref_tables.cpu().tolist()
    assert slots.cpu().tolist() == ref_slots.cpu().tolist()
    assert leaf.cpu().tolist() == ref_leaf.cpu().tolist()
    assert leaf_len.cpu().tolist() == ref_leaf_len.cpu().tolist()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run_native()
    source.copy_(torch.tensor([[200_000_000, 3]], device="npu", dtype=torch.int32))
    lengths.copy_(torch.tensor([18, 1], device="npu", dtype=torch.int32))
    graph.replay()
    run_ref()
    assert tables.cpu().tolist() == ref_tables.cpu().tolist()
    assert slots.cpu().tolist() == ref_slots.cpu().tolist()
    assert leaf.cpu().tolist() == ref_leaf.cpu().tolist()
    assert leaf_len.cpu().tolist() == ref_leaf_len.cpu().tolist()
