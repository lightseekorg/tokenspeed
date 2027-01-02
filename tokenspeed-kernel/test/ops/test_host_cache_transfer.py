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

import ctypes
import importlib
import inspect
import sys
import types
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call, patch

import numpy as np
import pytest
import torch


@lru_cache(maxsize=1)
def _load_host_transfer_contract_module():
    module_name = "tokenspeed_kernel.ops.kvcache.host_transfer"
    module = sys.modules.get(module_name)
    if module is not None and hasattr(module, "HostTransferGeometry"):
        return module

    try:
        return importlib.import_module(module_name)
    except (ModuleNotFoundError, RuntimeError) as error:
        if isinstance(error, ModuleNotFoundError):
            if error.name != "tokenspeed_kernel" and not (error.name or "").startswith(
                "tokenspeed_triton"
            ):
                raise
        elif "requires an NVIDIA CUDA, AMD ROCm, or Ascend NPU device" not in str(
            error
        ):
            raise
        root = Path(__file__).resolve().parents[2] / "python" / "tokenspeed_kernel"
        packages = (
            ("tokenspeed_kernel", root),
            ("tokenspeed_kernel.ops", root / "ops"),
            ("tokenspeed_kernel.ops.kvcache", root / "ops" / "kvcache"),
        )
        stubs = {}
        for name, path in packages:
            if name not in sys.modules:
                pkg = types.ModuleType(name)
                pkg.__path__ = [str(path)]
                stubs[name] = pkg
        triton_stub = MagicMock(name="kvcache_triton_stub")
        triton_stub.HOST_CACHE_TRANSFER_CHUNK_BYTES = 4096
        triton_stub.STAGED_TRANSFER_WORD_CHUNK_BYTES = 16384
        triton_stub.STAGED_TRANSFER_BYTE_CHUNK_BYTES = 4096
        stubs["tokenspeed_kernel.ops.kvcache.triton"] = triton_stub
        spec = importlib.util.spec_from_file_location(
            "_isolated_host_transfer_contract",
            root / "ops" / "kvcache" / "host_transfer.py",
        )
        module = importlib.util.module_from_spec(spec)
        stubs[spec.name] = module
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
        return module


@pytest.fixture
def host_transfer_contract():
    module = _load_host_transfer_contract_module()
    return SimpleNamespace(
        BlockTransferBatch=module.BlockTransferBatch,
        HostTransferGeometry=module.HostTransferGeometry,
        HostTransferMode=module.HostTransferMode,
        HostTransferWorkspace=module.HostTransferWorkspace,
        StagingBuffer=module.StagingBuffer,
        build_host_transfer_geometry=module.build_host_transfer_geometry,
        _triton_is_unavailable=module._triton_is_unavailable,
        _transfer_cache_ranges=module._transfer_cache_ranges,
        transfer_cache_blocks=module.transfer_cache_blocks,
        wait_layer_ready=module.wait_layer_ready,
    )


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


@requires_cuda
def test_address_binding_and_rebinding_are_asynchronous():
    module = _load_host_transfer_contract_module()
    workspace = module.HostTransferWorkspace()
    buffers = tuple(
        tuple(torch.empty(8, dtype=torch.uint8, device="cuda") for _ in range(2))
        for _ in range(2)
    )
    hosts = tuple(torch.empty(8, dtype=torch.uint8, pin_memory=True) for _ in range(2))
    bindings = (
        (buffers[0], hosts[0]),
        (buffers[0], hosts[0]),
        (buffers[0], hosts[1]),
        (buffers[1], hosts[1]),
        (buffers[0], hosts[0]),
    )
    expected = [
        [buffer.data_ptr() for buffer in device_buffers]
        + [int(module.current_platform().device_visible_data_ptr(host))]
        for device_buffers, host in bindings
    ]
    tables = []
    stream = torch.cuda.Stream()
    previous_debug_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.cuda.stream(stream):
            for device_buffers, host in bindings:
                tables.append(workspace.bind_addresses(device_buffers, host))
    finally:
        torch.cuda.set_sync_debug_mode(previous_debug_mode)
    stream.synchronize()

    # Earlier tables must retain their own binding after subsequent rebinds.
    assert tables[0].data_ptr() == tables[1].data_ptr()
    assert [table.cpu().tolist() for table in tables] == expected


def _sample_geometry(
    contract,
    *,
    num_host_lcm_blocks: int = 2,
    num_device_lcm_blocks: int = 16,
):
    return contract.build_host_transfer_geometry(
        rows=(
            (0, 0, 100, 96, 80, 0, 4, 40),
            (0, 0, 100, 96, 80, 40, 4, 40),
            (1, 1, 200, 2048, 1200, 0, 1, 1000),
        ),
        layer_slices=((0, 2), (2, 0), (2, 1)),
        group_packing=(4, 1),
        host_group_packing=(4, 1),
        host_lcm_block_bytes=1280,
        num_host_lcm_blocks=num_host_lcm_blocks,
        num_device_lcm_blocks=num_device_lcm_blocks,
        num_device_buffers=2,
    )


def _committed_block_workspace(host_transfer, geometry, transfers):
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(transfers, geometry=geometry)
    workspace.commit_block_transfers(
        num_blocks, torch.device("cpu"), non_blocking=False
    )
    return workspace, num_blocks


def _mock_triton_block_path(monkeypatch, host_transfer, workspace):
    triton_transfer = MagicMock()
    range_factory = MagicMock(side_effect=AssertionError("ranges must stay lazy"))
    monkeypatch.setattr(host_transfer, "_transfer_cache_blocks_triton", triton_transfer)
    monkeypatch.setattr(host_transfer, "_make_block_ranges", range_factory)
    workspace.bind_addresses = MagicMock(return_value="addresses")
    return triton_transfer, range_factory


def test_geometry_layer_slices_preserve_empty_layers(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)

    assert geometry.layer_slices == ((0, 2), (2, 0), (2, 1))
    assert geometry.num_field_rows == 3


def test_transfer_bounds_follow_the_packing_of_each_tier():
    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=((0, 0, 0, 16, 8, 0, 3, 8), (1, 0, 0, 24, 24, 0, 1, 24)),
        layer_slices=((0, 2),),
        group_packing=(2, 4),
        host_group_packing=(3, 1),
        host_lcm_block_bytes=24,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=1,
    )
    workspace = module.HostTransferWorkspace()
    count, _ = workspace.load_block_transfers([(0, 4, 6), (1, 8, 2)], geometry=geometry)
    assert count == 2
    with pytest.raises(IndexError, match="device_block_id"):
        workspace.load_block_transfers([(0, 5, 6)], geometry=geometry)
    with pytest.raises(IndexError, match="host_block_id"):
        workspace.load_block_transfers([(1, 8, 3)], geometry=geometry)


def test_geometry_bind_uploads_device_rows_once(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    device = torch.device("cpu")

    first = geometry.bind(device, non_blocking=False)
    second = first.bind(device, non_blocking=False)

    assert first.device_rows is not None
    assert first.device_layer_slices is not None
    assert second.device_rows.data_ptr() == first.device_rows.data_ptr()
    assert second.device_layer_slices.data_ptr() == first.device_layer_slices.data_ptr()
    assert torch.equal(first.device_rows, geometry.host_rows)
    assert torch.equal(
        first.device_layer_slices,
        torch.tensor(((0, 2), (2, 0), (2, 1)), dtype=torch.int64),
    )


def test_build_geometry_validates_row_shape_and_fields(host_transfer_contract):
    build = host_transfer_contract.build_host_transfer_geometry
    base = dict(
        rows=((0, 0, 100, 96, 80, 0, 4, 40),),
        layer_slices=((0, 1),),
        group_packing=(4,),
        host_group_packing=(4,),
        host_lcm_block_bytes=320,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=16,
        num_device_buffers=1,
    )

    with pytest.raises(ValueError, match="8 columns"):
        build(**{**base, "rows": ((0, 0, 100, 96, 80, 0, 4),)})

    with pytest.raises(IndexError, match="device_buffer_index"):
        build(**{**base, "rows": ((0, 1, 100, 96, 80, 0, 4, 40),)})

    with pytest.raises(ValueError, match="payload_bytes cannot exceed"):
        build(**{**base, "rows": ((0, 0, 100, 96, 80, 0, 4, 128),)})

    with pytest.raises(ValueError, match="group packing"):
        build(**{**base, "rows": ((0, 0, 100, 96, 80, 0, 8, 40),)})

    with pytest.raises(ValueError, match="outside host cache block"):
        build(**{**base, "rows": ((0, 0, 100, 96, 80, 60, 4, 40),)})

    with pytest.raises(ValueError, match="outside host LCM block"):
        build(**{**base, "rows": ((0, 0, 100, 96, 81, 0, 4, 40),)})


def test_load_block_transfers_buckets_by_group(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    transfers = (
        (1, 3, 2),
        (0, 5, 4),
        (0, 2, 1),
        (1, 7, 1),
    )

    num_blocks, group_offsets = workspace.load_block_transfers(
        transfers,
        geometry=geometry,
    )

    assert num_blocks == 4
    assert group_offsets == (0, 2, 4)
    assert torch.equal(
        workspace._block_host[:num_blocks],
        torch.tensor(
            ((5, 4), (2, 1), (3, 2), (7, 1)),
            dtype=torch.int64,
            device="cpu",
        ),
    )


def test_per_group_device_block_id_bounds_with_unequal_packing(host_transfer_contract):
    geometry = host_transfer_contract.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, 64, 32, 0, 4, 32),
            (1, 0, 0, 128, 64, 0, 8, 64),
        ),
        layer_slices=((0, 2),),
        group_packing=(4, 8),
        host_group_packing=(4, 8),
        host_lcm_block_bytes=512,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=8,
        num_device_buffers=1,
    )
    workspace = host_transfer_contract.HostTransferWorkspace()

    workspace.load_block_transfers(((0, 32, 1),), geometry=geometry)
    workspace.load_block_transfers(((1, 64, 1),), geometry=geometry)

    with pytest.raises(IndexError, match="device_block_id 33"):
        workspace.load_block_transfers(((0, 33, 1),), geometry=geometry)

    with pytest.raises(IndexError, match="device_block_id 65"):
        workspace.load_block_transfers(((1, 65, 1),), geometry=geometry)


def test_workspace_prepare_layer_ready_zeros_and_reuses(host_transfer_contract):
    workspace = host_transfer_contract.HostTransferWorkspace()
    device = torch.device("cpu")

    first = workspace.prepare_layer_ready(3, device)
    first[:] = 7
    workspace.layer_cta_counts()[:] = 4
    reused = workspace.prepare_layer_ready(3, device)

    assert reused.data_ptr() == first.data_ptr()
    assert reused.tolist() == [0, 0, 0]
    assert workspace.layer_cta_counts().tolist() == [0, 0, 0]


def test_workspace_reuses_block_mapping_storage(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    first = ((0, 2, 1), (1, 3, 2))
    workspace.load_block_transfers(first, geometry=geometry)
    host_ptr = workspace._block_host.data_ptr()
    offsets_ptr = workspace._block_group_offsets_host.data_ptr()

    workspace.load_block_transfers(((0, 4, 3),), geometry=geometry)

    assert workspace._block_host.data_ptr() == host_ptr
    assert workspace._block_group_offsets_host.data_ptr() == offsets_ptr


def test_group_offsets_use_valid_length_after_capacity_growth(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    device = torch.device("cpu")

    num_blocks, _ = workspace.load_block_transfers(((0, 2, 1),), geometry=geometry)
    workspace.commit_block_transfers(num_blocks, device, non_blocking=False)
    valid_count = geometry.num_groups + 1
    expanded = torch.zeros(valid_count + 4, dtype=torch.int64, device=device)
    expanded[:valid_count] = workspace._block_group_offsets_device[:valid_count]
    expanded[valid_count:] = 999
    workspace._block_group_offsets_device = expanded

    offsets = workspace.block_group_offsets_device()
    assert offsets.numel() == valid_count
    assert offsets.numel() < workspace._block_group_offsets_device.shape[0]
    assert 999 not in offsets.tolist()
    assert tuple(int(value) for value in offsets.tolist()) == (0, 1, 1)


@pytest.mark.parametrize(
    "transfers",
    [
        ((0, 0, 1),),
        ((0, 1, 0),),
        ((0, 2, 0),),
    ],
)
def test_load_block_transfers_rejects_zero_ids(host_transfer_contract, transfers):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()

    with pytest.raises(ValueError, match="1-based"):
        workspace.load_block_transfers(transfers, geometry=geometry)


@pytest.mark.parametrize(
    "transfers,match",
    [
        (((2, 1, 1),), "group"),
        (((0, 65, 1),), "device_block_id 65"),
        (((1, 17, 1),), "device_block_id 17"),
        (((0, 1, 9),), "host_block_id"),
        (((1, 1, 3),), "host_block_id"),
    ],
)
def test_load_block_transfers_rejects_out_of_range_ids(
    host_transfer_contract, transfers, match
):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()

    with pytest.raises(IndexError, match=match):
        workspace.load_block_transfers(transfers, geometry=geometry)


def test_empty_load_invalidates_committed_block_state(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    device = torch.device("cpu")

    num_blocks, _ = workspace.load_block_transfers(((0, 2, 1),), geometry=geometry)
    workspace.commit_block_transfers(num_blocks, device, non_blocking=False)

    workspace.load_block_transfers((), geometry=geometry)

    with pytest.raises(ValueError, match="not committed"):
        workspace.committed_block_tables(1)
    with pytest.raises(ValueError, match="not committed"):
        workspace.block_group_offsets_device()


def test_accessor_rejects_uncommitted_load(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()

    workspace.load_block_transfers(((0, 2, 1), (1, 3, 2)), geometry=geometry)

    with pytest.raises(ValueError, match="not committed"):
        workspace.committed_block_tables(2)
    with pytest.raises(ValueError, match="not committed"):
        workspace.block_group_offsets_device()


def test_new_load_invalidates_previous_commit(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    device = torch.device("cpu")

    first_count, _ = workspace.load_block_transfers(((0, 2, 1),), geometry=geometry)
    workspace.commit_block_transfers(first_count, device, non_blocking=False)

    workspace.load_block_transfers(((0, 4, 3),), geometry=geometry)

    with pytest.raises(ValueError, match="not committed"):
        workspace.committed_block_tables(first_count)


def test_commit_rejects_wrong_num_blocks(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    device = torch.device("cpu")

    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1), (1, 3, 2)),
        geometry=geometry,
    )

    with pytest.raises(ValueError, match="must equal"):
        workspace.commit_block_transfers(num_blocks - 1, device, non_blocking=False)


def test_commit_rejects_duplicate_upload(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    device = torch.device("cpu")

    num_blocks, _ = workspace.load_block_transfers(((0, 2, 1),), geometry=geometry)
    workspace.commit_block_transfers(num_blocks, device, non_blocking=False)

    with pytest.raises(ValueError, match="already committed"):
        workspace.commit_block_transfers(num_blocks, device, non_blocking=False)


def test_committed_tables_are_shared_without_reupload(host_transfer_contract):
    geometry = _sample_geometry(host_transfer_contract)
    workspace = host_transfer_contract.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1), (0, 5, 4), (1, 3, 2)),
        geometry=geometry,
    )
    device = torch.device("cpu")
    block_table, returned_offsets = workspace.commit_block_transfers(
        num_blocks, device, non_blocking=False
    )
    block_ptr = workspace._block_device.data_ptr()
    offset_ptr = workspace._block_group_offsets_device.data_ptr()

    committed_blocks, offsets = workspace.committed_block_tables(num_blocks)

    assert committed_blocks.data_ptr() == block_table.data_ptr()
    assert offsets.data_ptr() == returned_offsets.data_ptr()
    assert workspace._block_device.data_ptr() == block_ptr
    assert workspace._block_group_offsets_device.data_ptr() == offset_ptr


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("requested kernel specialization is not available"),
        AttributeError("workspace has no attribute misspelled"),
    ],
)
def test_unrelated_errors_are_not_capability_failures(host_transfer_contract, error):
    assert not host_transfer_contract._triton_is_unavailable(error)


@pytest.mark.parametrize(
    "direction,offset,count", [("d2h", 0, 3), ("h2d", 1, 2), ("h2d", 0, 2)]
)
@pytest.mark.parametrize("backend", ["dma", "auto", "triton"])
def test_flags_require_full_h2d_geometry(
    host_transfer_contract, direction, offset, count, backend
):
    geometry = _sample_geometry(host_transfer_contract)
    with pytest.raises(ValueError, match="full-geometry H2D"):
        host_transfer_contract.transfer_cache_blocks(
            direction,
            (),
            torch.empty(0),
            geometry,
            host_transfer_contract.HostTransferWorkspace(),
            None,
            num_blocks=1,
            geometry_offset=offset,
            num_geometry_rows=count,
            backend=backend,
            layer_ready_flags=torch.zeros(3, dtype=torch.int32),
            grid_cap=None,
        )


@pytest.mark.parametrize(
    "error",
    [
        AttributeError("missing field"),
        RuntimeError("kernel launch failed"),
        RuntimeError("mapped host access is not available"),
    ],
)
def test_kernel_errors_never_trigger_dma(monkeypatch, error):
    module = _load_host_transfer_contract_module()
    geometry = _sample_geometry(module).bind(torch.device("cpu"), non_blocking=False)
    workspace, count = _committed_block_workspace(module, geometry, ((0, 2, 1),))
    kernel, ranges = _mock_triton_block_path(monkeypatch, module, workspace)
    kernel.side_effect = error
    with pytest.raises(type(error)) as raised:
        module.transfer_cache_blocks(
            "h2d",
            (torch.empty(1),),
            torch.empty(1),
            geometry,
            workspace,
            None,
            num_blocks=count,
            geometry_offset=0,
            num_geometry_rows=3,
            backend="auto",
            grid_cap=None,
            layer_ready_flags=None,
        )
    assert raised.value is error
    ranges.assert_not_called()


def test_mapping_fallback_is_scoped_to_buffer_binding(monkeypatch):
    module = _load_host_transfer_contract_module()
    buffers, host = (torch.empty(8),), torch.empty(8)
    platform = SimpleNamespace(
        device_visible_data_ptr=MagicMock(
            side_effect=RuntimeError("hipHostGetDevicePointer failed")
        )
    )
    monkeypatch.setattr(module, "current_platform", lambda: platform)
    failed = module.HostTransferWorkspace()
    with pytest.warns(RuntimeWarning, match="falling back"):
        assert failed.prepare_backend(buffers, host, backend="auto").backend == "dma"
    assert failed.prepare_backend(buffers, host, backend="auto").backend == "dma"
    platform.device_visible_data_ptr.assert_called_once()
    with pytest.raises(RuntimeError, match="mapped Host"):
        failed.prepare_backend(buffers, host, backend="triton")

    platform.device_visible_data_ptr.side_effect = None
    platform.device_visible_data_ptr.return_value = host.data_ptr()
    other = module.HostTransferWorkspace()
    assert other.prepare_backend(buffers, host, backend="auto").backend == "triton"
    assert (
        failed.prepare_backend(buffers, torch.empty(16), backend="auto").backend
        == "triton"
    )


def test_mapping_attribute_bug_is_not_silently_downgraded(monkeypatch):
    module = _load_host_transfer_contract_module()
    monkeypatch.setattr(module, "current_platform", lambda: SimpleNamespace())
    with pytest.raises(AttributeError, match="device_visible_data_ptr"):
        module.HostTransferWorkspace().prepare_backend(
            (torch.empty(1),), torch.empty(1), backend="auto"
        )


def test_work_sizing_does_not_read_static_tensor_again(monkeypatch):
    module = _load_host_transfer_contract_module()
    geometry = _sample_geometry(module)
    workspace = module.HostTransferWorkspace()
    workspace.load_block_transfers(((0, 2, 1), (0, 3, 2), (1, 3, 1)), geometry=geometry)
    workspace.block_group_offsets_host = lambda: SimpleNamespace(
        tolist=lambda: [0, 2, 3]
    )
    with patch.object(
        torch.Tensor, "tolist", side_effect=AssertionError("static tensor read")
    ):
        assert (
            module._block_work_items(
                geometry, workspace, geometry_offset=0, num_geometry_rows=3
            )
            == 2
        )


def test_block_transfer_rejects_unknown_direction():
    host_transfer = _load_host_transfer_contract_module()

    with pytest.raises(ValueError, match="direction"):
        host_transfer.transfer_cache_blocks(
            "sideways",
            (torch.empty(1, dtype=torch.uint8),),
            torch.empty(1, dtype=torch.uint8),
            _sample_geometry(host_transfer),
            host_transfer.HostTransferWorkspace(),
            stream=None,
            num_blocks=0,
            geometry_offset=0,
            num_geometry_rows=0,
            backend="auto",
            grid_cap=None,
            layer_ready_flags=None,
        )


def test_block_h2d_triton_uses_committed_tables_without_expanding_ranges(monkeypatch):
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer).bind(
        torch.device("cpu"), non_blocking=False
    )
    workspace, num_blocks = _committed_block_workspace(
        host_transfer,
        geometry,
        (
            (0, 2, 1),
            (0, 3, 2),
            (0, 4, 3),
            (0, 5, 4),
            (1, 3, 2),
            (1, 4, 1),
        ),
    )
    triton_transfer, range_factory = _mock_triton_block_path(
        monkeypatch, host_transfer, workspace
    )
    device_buffer = torch.empty(1, dtype=torch.uint8)

    host_transfer.transfer_cache_blocks(
        "h2d",
        (device_buffer,),
        torch.empty(1, dtype=torch.uint8),
        geometry,
        workspace,
        stream=None,
        num_blocks=num_blocks,
        geometry_offset=2,
        num_geometry_rows=1,
        backend="triton",
        grid_cap=7,
        layer_ready_flags=None,
    )

    workspace.bind_addresses.assert_called_once()
    range_factory.assert_not_called()
    triton_transfer.assert_called_once()
    args, kwargs = triton_transfer.call_args
    assert args[0] == "addresses"
    assert args[1].data_ptr() == geometry.device_rows.data_ptr()
    assert args[2].data_ptr() == workspace._block_device.data_ptr()
    assert args[3].numel() == geometry.num_groups + 1
    assert args[4] == 1
    assert kwargs == {
        "geometry_offset": 2,
        "num_geometry_rows": 1,
        "host_lcm_block_bytes": geometry.host_lcm_block_bytes,
        "work_items": 2,
        "num_device_buffers": 1,
        "grid_cap": 7,
        "layer_ready_flags": None,
        "layer_slices": None,
        "layer_cta_counts": None,
    }


def test_block_h2d_triton_layered_flags_launch_full_geometry_once(monkeypatch):
    host_transfer = _load_host_transfer_contract_module()
    monkeypatch.setattr(host_transfer, "layer_ready_ptx_supported", lambda: True)
    geometry = _sample_geometry(host_transfer).bind(
        torch.device("cpu"), non_blocking=False
    )
    workspace, num_blocks = _committed_block_workspace(
        host_transfer,
        geometry,
        ((0, 2, 1), (1, 3, 2)),
    )
    flags = workspace.prepare_layer_ready(
        len(geometry.layer_slices), torch.device("cpu")
    )
    triton_transfer, range_factory = _mock_triton_block_path(
        monkeypatch, host_transfer, workspace
    )

    host_transfer.transfer_cache_blocks(
        "h2d",
        (torch.empty(1, dtype=torch.uint8),),
        torch.empty(1, dtype=torch.uint8),
        geometry,
        workspace,
        stream=None,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=geometry.num_field_rows,
        backend="triton",
        layer_ready_flags=flags,
        grid_cap=None,
    )

    range_factory.assert_not_called()
    triton_transfer.assert_called_once()
    args, kwargs = triton_transfer.call_args
    assert args[4] == 1
    assert kwargs["geometry_offset"] == 0
    assert kwargs["num_geometry_rows"] == geometry.num_field_rows
    assert kwargs["layer_ready_flags"].data_ptr() == flags.data_ptr()
    assert kwargs["layer_slices"].data_ptr() == geometry.device_layer_slices.data_ptr()
    assert (
        kwargs["layer_cta_counts"].data_ptr() == workspace.layer_cta_counts().data_ptr()
    )


def test_block_d2h_triton_reuses_geometry_without_expanding_ranges(monkeypatch):
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer).bind(
        torch.device("cpu"), non_blocking=False
    )
    workspace, num_blocks = _committed_block_workspace(
        host_transfer,
        geometry,
        ((0, 2, 1), (1, 3, 2)),
    )
    triton_transfer, range_factory = _mock_triton_block_path(
        monkeypatch, host_transfer, workspace
    )
    device_buffers = (
        torch.empty(1, dtype=torch.uint8),
        torch.empty(1, dtype=torch.uint8),
    )

    host_transfer.transfer_cache_blocks(
        "d2h",
        device_buffers,
        torch.empty(1, dtype=torch.uint8),
        geometry,
        workspace,
        stream=None,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=geometry.num_field_rows,
        backend="triton",
        grid_cap=None,
        layer_ready_flags=None,
    )

    range_factory.assert_not_called()
    args = triton_transfer.call_args.args
    assert args[0] == "addresses"
    assert args[1].data_ptr() == geometry.device_rows.data_ptr()
    assert args[4] == 0


def test_block_h2d_triton_uses_max_real_work_across_layer_groups(monkeypatch):
    host_transfer = _load_host_transfer_contract_module()
    geometry = host_transfer.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, 8192, 6000, 0, 1, 5003),
            (1, 0, 0, 64, 32, 0, 1, 32),
        ),
        layer_slices=((0, 2),),
        group_packing=(1, 1),
        host_group_packing=(1, 1),
        host_lcm_block_bytes=6000,
        num_host_lcm_blocks=8,
        num_device_lcm_blocks=8,
        num_device_buffers=1,
    ).bind(torch.device("cpu"), non_blocking=False)
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 1, 1), (0, 2, 2), (1, 1, 1), (1, 2, 2), (1, 3, 3)),
        geometry=geometry,
    )
    workspace.commit_block_transfers(
        num_blocks, torch.device("cpu"), non_blocking=False
    )
    workspace.bind_addresses = MagicMock(return_value=object())
    triton_transfer = MagicMock()
    monkeypatch.setattr(host_transfer, "_transfer_cache_blocks_triton", triton_transfer)

    host_transfer.transfer_cache_blocks(
        "h2d",
        (torch.empty(1, dtype=torch.uint8),),
        torch.empty(1, dtype=torch.uint8),
        geometry,
        workspace,
        stream=None,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=2,
        backend="triton",
        grid_cap=None,
        layer_ready_flags=None,
    )

    # Group 0: 2 blocks * 2 chunks = 4. Group 1: 3 blocks * 1 chunk = 3.
    assert triton_transfer.call_args.kwargs["work_items"] == 4


@pytest.mark.parametrize("backend", ["auto", "triton"])
@pytest.mark.parametrize("direction", ["h2d", "d2h"])
def test_block_transfer_skips_empty_layer_before_mapping(
    monkeypatch, backend, direction
):
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer).bind(
        torch.device("cpu"), non_blocking=False
    )
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1),),
        geometry=geometry,
    )
    workspace.commit_block_transfers(
        num_blocks, torch.device("cpu"), non_blocking=False
    )
    triton_transfer = MagicMock()
    monkeypatch.setattr(host_transfer, "_transfer_cache_blocks_triton", triton_transfer)

    mapper = MagicMock(
        side_effect=AssertionError("empty layer must not map Host memory")
    )
    monkeypatch.setattr(workspace, "bind_addresses", mapper)

    host_transfer.transfer_cache_blocks(
        direction,
        (torch.empty(1, dtype=torch.uint8),),
        torch.empty(1, dtype=torch.uint8),
        geometry,
        workspace,
        stream=None,
        num_blocks=num_blocks,
        geometry_offset=2,
        num_geometry_rows=1,
        backend=backend,
        grid_cap=None,
        layer_ready_flags=None,
    )

    triton_transfer.assert_not_called()
    mapper.assert_not_called()


def test_public_transfer_arguments_are_explicit():
    module = _load_host_transfer_contract_module()
    for function in (
        module.HostTransferMode,
        module.HostTransferGeometry.bind,
        module.HostTransferWorkspace.prepare_backend,
        module.HostTransferWorkspace.commit_block_transfers,
        module.transfer_cache_blocks,
    ):
        assert all(
            p.default is inspect.Parameter.empty
            for p in inspect.signature(function).parameters.values()
        ), function.__qualname__


@pytest.mark.parametrize("requested_num_blocks", [1, 3])
def test_block_h2d_triton_requires_exact_committed_block_count(
    monkeypatch,
    requested_num_blocks,
):
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer).bind(
        torch.device("cpu"), non_blocking=False
    )
    workspace = host_transfer.HostTransferWorkspace()
    committed_count, _ = workspace.load_block_transfers(
        ((0, 2, 1), (1, 3, 2)),
        geometry=geometry,
    )
    workspace.commit_block_transfers(
        committed_count, torch.device("cpu"), non_blocking=False
    )
    workspace.bind_addresses = MagicMock(return_value=object())
    monkeypatch.setattr(
        host_transfer,
        "_transfer_cache_blocks_triton",
        MagicMock(),
    )

    with pytest.raises(ValueError, match="committed block count"):
        host_transfer.transfer_cache_blocks(
            "h2d",
            (torch.empty(1, dtype=torch.uint8),),
            torch.empty(1, dtype=torch.uint8),
            geometry,
            workspace,
            stream=None,
            num_blocks=requested_num_blocks,
            geometry_offset=0,
            num_geometry_rows=2,
            backend="triton",
            grid_cap=None,
            layer_ready_flags=None,
        )
    host_transfer._transfer_cache_blocks_triton.assert_not_called()


@pytest.mark.parametrize("direction", ["d2h", "h2d"])
def test_block_dma_expands_ranges_without_binding_device_metadata(
    monkeypatch, direction
):
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer)
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1), (1, 3, 2)),
        geometry=geometry,
    )
    ranges = ((1, 6344, 1280, 1000),)
    range_factory = MagicMock(return_value=ranges)
    range_transfer = MagicMock()
    monkeypatch.setattr(host_transfer, "_make_block_ranges", range_factory)
    monkeypatch.setattr(host_transfer, "_transfer_cache_ranges", range_transfer)
    workspace.bind_addresses = MagicMock(
        side_effect=AssertionError("DMA must not bind addresses")
    )
    workspace.commit_block_transfers = MagicMock(
        side_effect=AssertionError("DMA must not commit blocks")
    )

    host_transfer.transfer_cache_blocks(
        direction,
        (torch.empty(1, dtype=torch.uint8),),
        torch.empty(1, dtype=torch.uint8),
        geometry,
        workspace,
        stream=None,
        num_blocks=num_blocks,
        geometry_offset=2,
        num_geometry_rows=1,
        backend="dma",
        grid_cap=None,
        layer_ready_flags=None,
    )

    range_factory.assert_called_once_with(
        geometry,
        workspace,
        num_blocks=num_blocks,
        geometry_offset=2,
        num_geometry_rows=1,
    )
    range_transfer.assert_called_once_with(
        direction,
        (ANY,),
        ANY,
        ranges,
        None,
    )
    workspace.bind_addresses.assert_not_called()
    workspace.commit_block_transfers.assert_not_called()


def test_block_h2d_range_factory_expands_only_requested_geometry_slice():
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer)
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1), (0, 5, 4), (1, 3, 2)),
        geometry=geometry,
    )

    ranges = host_transfer._make_block_ranges(
        geometry,
        workspace,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=2,
    )

    assert ranges == (
        (0, 292, 0, 40),
        (0, 580, 240, 40),
        (0, 292, 40, 40),
        (0, 580, 280, 40),
    )


def test_block_h2d_range_factory_reads_only_referenced_group_rows():
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer)
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1), (0, 5, 4), (1, 3, 2)),
        geometry=geometry,
    )
    block_rows = workspace.host_block_rows(num_blocks)
    accesses = []

    class SliceOnlyRows:
        def __getitem__(self, key):
            accesses.append(key)
            return block_rows[key]

        def tolist(self):
            raise AssertionError("must not materialize the complete block table")

    workspace.host_block_rows = MagicMock(return_value=SliceOnlyRows())

    ranges = host_transfer._make_block_ranges(
        geometry,
        workspace,
        num_blocks=num_blocks,
        geometry_offset=2,
        num_geometry_rows=1,
    )

    assert ranges == ((1, 6344, 1280, 1000),)
    assert accesses == [slice(2, 3)]


def test_block_h2d_auto_only_expands_after_capability_failure(monkeypatch):
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer).bind(
        torch.device("cpu"), non_blocking=False
    )
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1),),
        geometry=geometry,
    )
    workspace.commit_block_transfers(
        num_blocks, torch.device("cpu"), non_blocking=False
    )
    workspace.bind_addresses = MagicMock(
        side_effect=host_transfer._MappedHostUnavailable(
            "mapped host access is not available"
        )
    )
    ranges = ((0, 292, 0, 40), (0, 332, 40, 40))
    range_factory = MagicMock(return_value=ranges)
    range_transfer = MagicMock()
    monkeypatch.setattr(host_transfer, "_make_block_ranges", range_factory)
    monkeypatch.setattr(host_transfer, "_transfer_cache_ranges", range_transfer)
    monkeypatch.setattr(
        host_transfer,
        "_transfer_cache_blocks_triton",
        MagicMock(
            side_effect=AssertionError("kernel must not launch on capability failure")
        ),
    )

    with pytest.warns(RuntimeWarning, match="falling back"):
        host_transfer.transfer_cache_blocks(
            "h2d",
            (torch.empty(1, dtype=torch.uint8),),
            torch.empty(1, dtype=torch.uint8),
            geometry,
            workspace,
            stream=None,
            num_blocks=num_blocks,
            geometry_offset=0,
            num_geometry_rows=2,
            backend="auto",
            grid_cap=None,
            layer_ready_flags=None,
        )

    range_factory.assert_called_once()
    range_transfer.assert_called_once()

    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(((0, 2, 1),), geometry=geometry)
    workspace.commit_block_transfers(
        num_blocks, torch.device("cpu"), non_blocking=False
    )
    workspace.bind_addresses = MagicMock(return_value=object())
    monkeypatch.setattr(
        host_transfer,
        "_transfer_cache_blocks_triton",
        MagicMock(side_effect=RuntimeError("kernel launch failed")),
    )
    range_factory.reset_mock()
    range_transfer.reset_mock()
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        host_transfer.transfer_cache_blocks(
            "h2d",
            (torch.empty(1, dtype=torch.uint8),),
            torch.empty(1, dtype=torch.uint8),
            geometry,
            workspace,
            stream=None,
            num_blocks=num_blocks,
            geometry_offset=0,
            num_geometry_rows=2,
            backend="auto",
            grid_cap=None,
            layer_ready_flags=None,
        )
    range_factory.assert_not_called()
    range_transfer.assert_not_called()


def test_block_h2d_auto_capability_fallback_persists_across_layers(monkeypatch):
    host_transfer = _load_host_transfer_contract_module()
    geometry = _sample_geometry(host_transfer).bind(
        torch.device("cpu"), non_blocking=False
    )
    workspace = host_transfer.HostTransferWorkspace()
    num_blocks, _ = workspace.load_block_transfers(
        ((0, 2, 1), (1, 3, 2)),
        geometry=geometry,
    )
    workspace.commit_block_transfers(
        num_blocks, torch.device("cpu"), non_blocking=False
    )
    workspace.bind_addresses = MagicMock(
        side_effect=host_transfer._MappedHostUnavailable(
            "mapped host access is not available"
        )
    )
    triton_transfer = MagicMock()
    buffers = (torch.empty(1, dtype=torch.uint8),)
    host = torch.empty(1, dtype=torch.uint8)
    range_factory = MagicMock(
        side_effect=(
            ((0, 292, 0, 40),),
            ((0, 6344, 1280, 1000),),
        )
    )
    range_transfer = MagicMock()
    monkeypatch.setattr(host_transfer, "_transfer_cache_blocks_triton", triton_transfer)
    monkeypatch.setattr(host_transfer, "_make_block_ranges", range_factory)
    monkeypatch.setattr(host_transfer, "_transfer_cache_ranges", range_transfer)

    with pytest.warns(RuntimeWarning, match="falling back"):
        host_transfer.transfer_cache_blocks(
            "h2d",
            buffers,
            host,
            geometry,
            workspace,
            stream=None,
            num_blocks=num_blocks,
            geometry_offset=0,
            num_geometry_rows=2,
            backend="auto",
            grid_cap=None,
            layer_ready_flags=None,
        )
    host_transfer.transfer_cache_blocks(
        "h2d",
        buffers,
        host,
        geometry,
        workspace,
        stream=None,
        num_blocks=num_blocks,
        geometry_offset=2,
        num_geometry_rows=1,
        backend="auto",
        grid_cap=None,
        layer_ready_flags=None,
    )

    assert workspace.prepare_backend(buffers, host, backend="auto").backend == "dma"
    workspace.bind_addresses.assert_called_once()
    triton_transfer.assert_not_called()
    assert range_factory.call_args_list == [
        call(
            geometry,
            workspace,
            num_blocks=num_blocks,
            geometry_offset=0,
            num_geometry_rows=2,
        ),
        call(
            geometry,
            workspace,
            num_blocks=num_blocks,
            geometry_offset=2,
            num_geometry_rows=1,
        ),
    ]
    assert range_transfer.call_count == 2


@requires_cuda
def test_cache_ranges_dma_round_trip_across_multiple_device_buffers():
    transfer_cache_ranges = _load_host_transfer_contract_module()._transfer_cache_ranges

    first = torch.arange(64, dtype=torch.uint8, device="cuda")
    second = torch.arange(48, dtype=torch.bfloat16, device="cuda")
    second_bytes = second.view(torch.uint8)
    host = torch.zeros(96, dtype=torch.uint8, pin_memory=True)
    ranges = ((0, 8, 0, 24), (1, 16, 48, 32))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    transfer_cache_ranges("d2h", (first, second), host, ranges, stream)
    stream.synchronize()
    assert torch.equal(host[0:24], first[8:32].cpu())
    assert torch.equal(host[48:80], second_bytes[16:48].cpu())

    host[0:24].fill_(7)
    host[48:80].fill_(9)
    transfer_cache_ranges("h2d", (first, second), host, ranges, stream)
    stream.synchronize()
    assert torch.equal(first[8:32].cpu(), torch.full((24,), 7, dtype=torch.uint8))
    assert torch.equal(
        second_bytes[16:48].cpu(), torch.full((32,), 9, dtype=torch.uint8)
    )


@requires_cuda
@pytest.mark.parametrize("backend", ["dma", "triton"])
def test_round_trip_with_distinct_device_and_shared_host_packing(backend):
    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, 40, 32, 0, 2, 32),
            (1, 1, 0, 96, 80, 0, 1, 80),
        ),
        layer_slices=((0, 2),),
        group_packing=(4, 1),
        host_group_packing=(2, 1),
        host_lcm_block_bytes=80,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=2,
    )
    # History occupies parent 1 and State parent 2 in one shared Host buffer.
    # The last history Device ID exceeds the Host ID bound for that group.
    transfers = ((0, 1, 1), (0, 8, 2), (1, 2, 2))
    initial = tuple(
        torch.arange(size, dtype=torch.int64).remainder(251).to(torch.uint8)
        for size in (360, 288)
    )
    buffers = tuple(value.cuda() for value in initial)
    host = torch.zeros(160, dtype=torch.uint8, pin_memory=True)
    workspace = module.HostTransferWorkspace()
    count, _ = workspace.load_block_transfers(transfers, geometry=geometry)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        bound = geometry.bind(buffers[0].device, non_blocking=True)
        workspace.commit_block_transfers(count, buffers[0].device, non_blocking=True)
    for direction in ("d2h", "h2d"):
        module.transfer_cache_blocks(
            direction,
            buffers,
            host,
            bound,
            workspace,
            stream,
            num_blocks=count,
            geometry_offset=0,
            num_geometry_rows=2,
            backend=backend,
            grid_cap=2,
            layer_ready_flags=None,
        )
        stream.synchronize()
        if direction == "d2h":
            expected_host = torch.zeros(160, dtype=torch.uint8)
            expected_host[:32] = initial[0][40:72]
            expected_host[32:64] = initial[0][320:352]
            expected_host[80:160] = initial[1][192:272]
            assert torch.equal(host, expected_host)
            with torch.cuda.stream(stream):
                for buffer in buffers:
                    buffer.zero_()
    expected = tuple(torch.zeros_like(value) for value in initial)
    expected[0][40:72] = initial[0][40:72]
    expected[0][320:352] = initial[0][320:352]
    expected[1][192:272] = initial[1][192:272]
    for actual, wanted in zip(buffers, expected, strict=True):
        assert torch.equal(actual.cpu(), wanted)


@requires_cuda
def test_geometry_block_transfer_is_byte_exact_for_packed_multigroup_fields():
    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=(
            (0, 0, 13, 6001, 5014, 0, 2, 5003),
            (0, 1, 5, 41, 5014, 5003, 2, 11),
            (1, 1, 17, 53, 19, 0, 3, 13),
            (1, 0, 29, 47, 19, 13, 3, 5),
        ),
        layer_slices=((0, 4),),
        group_packing=(2, 3),
        host_group_packing=(2, 3),
        host_lcm_block_bytes=10028,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=4,
        num_device_buffers=2,
    )
    host = (
        torch.arange(20056, dtype=torch.int64)
        .remainder(251)
        .to(torch.uint8)
        .pin_memory()
    )
    first = torch.full((32768,), 0xA5, dtype=torch.uint8, device="cuda")
    second = torch.full((32768,), 0x5A, dtype=torch.uint8, device="cuda")
    workspace = module.HostTransferWorkspace()
    transfers = ((0, 1, 1), (0, 4, 4), (1, 2, 3), (1, 4, 6))
    num_blocks, _ = workspace.load_block_transfers(transfers, geometry=geometry)
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        bound_geometry = geometry.bind(first.device, non_blocking=True)
        workspace.commit_block_transfers(
            num_blocks,
            first.device,
            non_blocking=True,
        )
    try:
        module.transfer_cache_blocks(
            "h2d",
            (first, second),
            host,
            bound_geometry,
            workspace,
            stream,
            num_blocks=num_blocks,
            geometry_offset=0,
            num_geometry_rows=4,
            backend="triton",
            grid_cap=2,
            layer_ready_flags=None,
        )
    except RuntimeError as error:
        if (
            module._triton_is_unavailable(error)
            or "not device-mapped" in str(error).lower()
        ):
            pytest.skip(str(error))
        raise
    stream.synchronize()

    expected = (
        torch.full((32768,), 0xA5, dtype=torch.uint8),
        torch.full((32768,), 0x5A, dtype=torch.uint8),
    )
    rows = geometry.host_rows.tolist()
    grouped = (((1, 1), (4, 4)), ((2, 3), (4, 6)))
    for row in rows:
        (
            group,
            buffer,
            device_zero,
            stride,
            host_block_bytes,
            field_offset,
            packing,
            payload,
        ) = row
        for device_id, host_id in grouped[group]:
            parent, child = divmod(host_id - 1, packing)
            host_offset = (
                parent * geometry.host_lcm_block_bytes
                + child * host_block_bytes
                + field_offset
            )
            device_offset = device_zero + device_id * stride
            expected[buffer][device_offset : device_offset + payload] = host[
                host_offset : host_offset + payload
            ]
    assert torch.equal(first.cpu(), expected[0])
    assert torch.equal(second.cpu(), expected[1])

    host.zero_()
    module.transfer_cache_blocks(
        "d2h",
        (first, second),
        host,
        bound_geometry,
        workspace,
        stream,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=4,
        backend="triton",
        grid_cap=2,
        layer_ready_flags=None,
    )
    stream.synchronize()

    expected_host = torch.zeros_like(host)
    for row in rows:
        (
            group,
            buffer,
            device_zero,
            stride,
            host_block_bytes,
            field_offset,
            packing,
            payload,
        ) = row
        for device_id, host_id in grouped[group]:
            parent, child = divmod(host_id - 1, packing)
            host_offset = (
                parent * geometry.host_lcm_block_bytes
                + child * host_block_bytes
                + field_offset
            )
            device_offset = device_zero + device_id * stride
            expected_host[host_offset : host_offset + payload] = expected[buffer][
                device_offset : device_offset + payload
            ]
    assert torch.equal(host, expected_host)


@requires_cuda
def test_layered_h2d_reuses_workspaces_after_delayed_flag_reset():
    module = _load_host_transfer_contract_module()
    if not module.layer_ready_ptx_supported():
        pytest.skip("flagged Triton transfers require NVIDIA PTX")
    geometry = module.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, 16, 16, 0, 1, 8),
            (0, 0, 8, 16, 16, 8, 1, 8),
        ),
        layer_slices=((0, 1), (1, 0), (1, 1)),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=16,
        num_host_lcm_blocks=8,
        num_device_lcm_blocks=4,
        num_device_buffers=1,
    )
    host = torch.arange(128, dtype=torch.uint8).pin_memory()
    device = torch.full((64,), 0xA5, dtype=torch.uint8, device="cuda")
    workspaces = [module.HostTransferWorkspace() for _ in range(3)]
    initialized = [torch.cuda.Event() for _ in workspaces]
    finished = [torch.cuda.Event() for _ in workspaces]
    stream = torch.cuda.Stream()
    compute = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        bound = geometry.bind(device.device, non_blocking=True)
    snapshots = []
    try:
        for generation in range(7):
            slot = generation % len(workspaces)
            workspace = workspaces[slot]
            if generation >= len(workspaces):
                finished[slot].synchronize()
            num_blocks, _ = workspace.load_block_transfers(
                ((0, 1, generation + 1),), geometry=geometry
            )
            # Reusing the destination also waits for the prior consumer reads.
            stream.wait_stream(compute)
            with torch.cuda.stream(stream):
                torch.cuda._sleep(5_000_000)
                workspace.commit_block_transfers(
                    num_blocks, device.device, non_blocking=True
                )
                flags = workspace.prepare_layer_ready(3, device.device)
                initialized[slot].record(stream)
                module.transfer_cache_blocks(
                    "h2d",
                    (device,),
                    host,
                    bound,
                    workspace,
                    stream,
                    num_blocks=num_blocks,
                    geometry_offset=0,
                    num_geometry_rows=2,
                    backend="triton",
                    layer_ready_flags=flags,
                    grid_cap=2,
                )
                finished[slot].record(stream)
            with torch.cuda.stream(compute):
                compute.wait_event(initialized[slot])
                module.wait_layer_ready(flags, 0)
                first = device[16:24].clone()
                module.wait_layer_ready(flags, 1)
                module.wait_layer_ready(flags, 2)
                second = device[24:32].clone()
                snapshots.append((first, second))
    except RuntimeError as error:
        if (
            module._triton_is_unavailable(error)
            or "not device-mapped" in str(error).lower()
        ):
            pytest.skip(str(error))
        raise
    compute.synchronize()
    stream.synchronize()
    for generation, (first, second) in enumerate(snapshots):
        offset = generation * 16
        assert torch.equal(first.cpu(), host[offset : offset + 8])
        assert torch.equal(second.cpu(), host[offset + 8 : offset + 16])


def test_staged_group_slices_merge_contiguous_fields_and_preserve_gaps(
    host_transfer_contract,
):
    geometry = host_transfer_contract.build_host_transfer_geometry(
        rows=(
            # Group 0 layer 0: two contiguous fields [0, 40) and [40, 52)
            (0, 0, 0, 128, 128, 0, 2, 40),
            (0, 1, 0, 32, 128, 40, 2, 12),
            # Group 0 layer 1: gap at [52, 80), then [80, 112)
            (0, 0, 64, 128, 128, 80, 2, 32),
            # Group 1 layer 1: [0, 64)
            (1, 1, 0, 64, 64, 0, 1, 64),
        ),
        layer_slices=((0, 2), (2, 2)),
        group_packing=(2, 1),
        host_group_packing=(2, 1),
        host_lcm_block_bytes=256,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=4,
        num_device_buffers=2,
    )

    full = geometry.staged_group_slices(0, 4)
    assert len(full) == 2
    assert full[0].group_index == 0
    assert full[0].span_base == 0
    assert full[0].staged_block_bytes == 112
    assert full[0].spans == ((0, 52), (80, 32))
    assert full[0].word_aligned_geometry is True
    assert full[0].buffer_indices == (0, 1)
    assert full[1].group_index == 1
    assert full[1].span_base == 0
    assert full[1].staged_block_bytes == 64
    assert full[1].spans == ((0, 64),)
    assert full[1].word_aligned_geometry is True
    assert full[1].buffer_indices == (1,)

    layer0 = geometry.staged_group_slices(0, 2)
    assert len(layer0) == 1
    assert layer0[0].spans == ((0, 52),)
    assert layer0[0].staged_block_bytes == 52

    layer1 = geometry.staged_group_slices(2, 2)
    assert len(layer1) == 2
    assert layer1[0].span_base == 80
    assert layer1[0].staged_block_bytes == 32
    assert layer1[0].spans == ((80, 32),)


def test_staging_buffer_reuses_and_grows_through_custom_allocator(
    host_transfer_contract,
):
    alloc_calls = []

    def allocator(nbytes: int, device: torch.device) -> torch.Tensor:
        alloc_calls.append((nbytes, device))
        return torch.empty(nbytes, dtype=torch.uint8, device=device)

    staging = host_transfer_contract.StagingBuffer(
        allocator=allocator, default_bytes=64
    )
    first = staging.acquire(16, torch.device("cpu"))
    second = staging.acquire(64, torch.device("cpu"))
    assert first.data_ptr() == second.data_ptr()
    assert first.numel() == 64
    assert alloc_calls == [(64, torch.device("cpu"))]

    grown = staging.acquire(100, torch.device("cpu"))
    assert grown.numel() == 100
    assert alloc_calls == [(64, torch.device("cpu")), (100, torch.device("cpu"))]


def test_staged_dma_round_trip_chunks_multi_group_and_preserves_gaps(monkeypatch):
    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=(
            # Group 0: contiguous [0, 20) + [20, 29), then gap [29, 40), then [40, 53)
            (0, 0, 7, 64, 64, 0, 2, 20),
            (0, 1, 3, 32, 64, 20, 2, 9),
            (0, 0, 32, 64, 64, 40, 2, 13),
            # Group 1: [0, 37)
            (1, 1, 5, 48, 48, 0, 1, 37),
        ),
        layer_slices=((0, 2), (2, 2)),
        group_packing=(2, 1),
        host_group_packing=(2, 1),
        host_lcm_block_bytes=128,
        num_host_lcm_blocks=3,
        num_device_lcm_blocks=4,
        num_device_buffers=2,
    ).bind(torch.device("cpu"), non_blocking=False)

    device_buffers = (
        torch.arange(64 * 9, dtype=torch.int64).remainder(251).to(torch.uint8),
        torch.arange(48 * 6, dtype=torch.int64).add(73).remainder(251).to(torch.uint8),
    )
    expected_device = tuple(buf.clone() for buf in device_buffers)
    host = torch.full((128 * 3,), 0xCC, dtype=torch.uint8)

    recorded_use_words: list[bool] = []

    def fake_stage_kernel(
        address_table,
        geometry_table,
        block_pairs,
        staging_buffer,
        direction,
        *,
        geometry_offset,
        num_geometry_rows,
        target_group,
        chunk_start,
        chunk_blocks,
        span_base,
        staged_block_bytes,
        work_items,
        use_words,
        grid_cap,
    ):
        del address_table, work_items, grid_cap
        recorded_use_words.append(use_words)
        rows = geometry_table[
            geometry_offset : geometry_offset + num_geometry_rows
        ].tolist()
        pairs = block_pairs[chunk_start : chunk_start + chunk_blocks].tolist()
        for row in rows:
            if int(row[0]) != target_group:
                continue
            buf_idx, dev_zero, dev_stride = int(row[1]), int(row[2]), int(row[3])
            field_off, payload = int(row[5]), int(row[7])
            dev_buf = device_buffers[buf_idx]
            for local_idx, (dev_id, _host_id) in enumerate(pairs):
                dev_off = dev_zero + int(dev_id) * dev_stride
                stg_off = local_idx * staged_block_bytes + (field_off - span_base)
                if direction == 0:
                    staging_buffer[stg_off : stg_off + payload].copy_(
                        dev_buf[dev_off : dev_off + payload]
                    )
                else:
                    dev_buf[dev_off : dev_off + payload].copy_(
                        staging_buffer[stg_off : stg_off + payload]
                    )

    monkeypatch.setattr(module, "_stage_cache_blocks_triton", fake_stage_kernel)

    # Small staging floor (64B) forces multi-chunk iteration for 3 blocks of group 0.
    workspace = module.HostTransferWorkspace()
    workspace.bind_staging_buffer(module.StagingBuffer(default_bytes=64))
    transfers = ((0, 1, 1), (0, 3, 2), (0, 6, 4), (1, 2, 3), (1, 4, 1))
    num_blocks, _ = workspace.load_block_transfers(transfers, geometry=geometry)
    block_rows, _ = workspace.commit_block_transfers(
        num_blocks, torch.device("cpu"), non_blocking=False
    )
    workspace._address_table = torch.tensor(
        [buf.data_ptr() for buf in device_buffers], dtype=torch.uint64
    )

    # Full-geometry D2H
    module._transfer_staged_dma(
        "d2h",
        device_buffers,
        host,
        geometry,
        workspace,
        block_rows,
        None,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=4,
        grid_cap=4,
    )

    expected_host = torch.full_like(host, 0xCC)
    for buf_idx, dev_off, host_off, payload in module._make_block_ranges(
        geometry,
        workspace,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=4,
    ):
        expected_host[host_off : host_off + payload] = expected_device[buf_idx][
            dev_off : dev_off + payload
        ]
    assert torch.equal(host, expected_host)

    # Layer-by-layer H2D restore into zeroed device buffers
    for buf in device_buffers:
        buf.fill_(0x5A)
    for slice_offset, slice_rows in geometry.layer_slices:
        module._transfer_staged_dma(
            "h2d",
            device_buffers,
            host,
            geometry,
            workspace,
            block_rows,
            None,
            num_blocks=num_blocks,
            geometry_offset=slice_offset,
            num_geometry_rows=slice_rows,
            grid_cap=4,
        )

    expected_restored = tuple(torch.full_like(buf, 0x5A) for buf in expected_device)
    for buf_idx, dev_off, host_off, payload in module._make_block_ranges(
        geometry,
        workspace,
        num_blocks=num_blocks,
        geometry_offset=0,
        num_geometry_rows=4,
    ):
        expected_restored[buf_idx][dev_off : dev_off + payload] = expected_host[
            host_off : host_off + payload
        ]
    for actual, wanted in zip(device_buffers, expected_restored, strict=True):
        assert torch.equal(actual, wanted)
    assert recorded_use_words
    assert all(flag is False for flag in recorded_use_words)


def test_host_transfer_mode_accepts_staged_dma_and_rejects_layer_ready(
    host_transfer_contract,
):
    mode = host_transfer_contract.HostTransferMode("staged_dma", layer_ready=False)
    assert mode.uses_device_tables is True
    with pytest.raises(ValueError, match="layer_ready=True"):
        host_transfer_contract.HostTransferMode("staged_dma", layer_ready=True)


def test_workspace_staging_buffer_requires_explicit_binding(host_transfer_contract):
    workspace = host_transfer_contract.HostTransferWorkspace()
    with pytest.raises(RuntimeError, match="bind_staging_buffer"):
        workspace.staging_buffer()


def test_load_block_transfers_columnar_matches_legacy_and_validates(
    host_transfer_contract,
):
    """Verify columnar load_block_transfers matches legacy rows and validates.

    Checks BlockTransferBatch equality and unhashability, row/offset parity
    with legacy tuple input, error handling for invalid batches, empty batch
    clearing, and staging counts/offsets on a 12,000-block batch.
    """
    geometry = _sample_geometry(host_transfer_contract)
    BlockTransferBatch = host_transfer_contract.BlockTransferBatch
    workspace_col = host_transfer_contract.HostTransferWorkspace()
    workspace_ref = host_transfer_contract.HostTransferWorkspace()

    legacy = [(1, 2, 1), (0, 3, 2), (0, 64, 8), (1, 16, 2), (0, 5, 4)]
    batch = BlockTransferBatch.from_group_pairs(
        (np.array([3, 64, 5], dtype=np.int64), np.array([2, 16], dtype=np.int64)),
        (np.array([2, 8, 4], dtype=np.int64), np.array([1, 2], dtype=np.int64)),
    )
    assert len(batch) == 5
    assert bool(batch)
    assert batch == [(0, 3, 2), (0, 64, 8), (0, 5, 4), (1, 2, 1), (1, 16, 2)]
    with pytest.raises(TypeError, match="unhashable"):
        hash(batch)

    n_col, off_col = workspace_col.load_block_transfers(batch, geometry=geometry)
    n_ref, off_ref = workspace_ref.load_block_transfers(legacy, geometry=geometry)
    assert (n_col, off_col) == (n_ref, off_ref)
    assert torch.equal(
        workspace_col.host_block_rows(n_col), workspace_ref.host_block_rows(n_ref)
    )
    assert torch.equal(
        workspace_col.block_group_offsets_host(),
        workspace_ref.block_group_offsets_host(),
    )

    # Reject wrong group count, null IDs, and out-of-range IDs.
    with pytest.raises(ValueError, match="transfer batch groups"):
        workspace_col.load_block_transfers(
            BlockTransferBatch.from_group_pairs(
                (np.array([1], dtype=np.int64),), (np.array([1], dtype=np.int64),)
            ),
            geometry=geometry,
        )
    with pytest.raises(ValueError, match="1-based"):
        workspace_col.load_block_transfers(
            BlockTransferBatch.from_group_pairs(
                (np.array([0], dtype=np.int64), np.empty(0, dtype=np.int64)),
                (np.array([1], dtype=np.int64), np.empty(0, dtype=np.int64)),
            ),
            geometry=geometry,
        )
    with pytest.raises(IndexError, match="device_block_id 65"):
        workspace_col.load_block_transfers(
            BlockTransferBatch.from_group_pairs(
                (np.array([65], dtype=np.int64), np.empty(0, dtype=np.int64)),
                (np.array([1], dtype=np.int64), np.empty(0, dtype=np.int64)),
            ),
            geometry=geometry,
        )

    # Empty batch clears state identically to ().
    empty_batch = BlockTransferBatch.from_group_pairs(
        (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
        (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
    )
    assert not bool(empty_batch)
    assert workspace_col.load_block_transfers(empty_batch, geometry=geometry) == (
        0,
        (0, 0, 0),
    )

    # Verify count and group offsets on a 12,000-block batch.
    n = 12_000
    g0 = np.full(n // 2, 1, dtype=np.int64)
    g1 = np.full(n // 2, 2, dtype=np.int64)
    large_batch = BlockTransferBatch.from_group_pairs((g0, g1), (g0, g1))
    count, offsets = workspace_col.load_block_transfers(large_batch, geometry=geometry)
    assert (count, offsets) == (n, (0, n // 2, n))


def test_staged_dma_coalesces_contiguous_extents_and_drains_per_chunk(monkeypatch):
    from tokenspeed_kernel.thirdparty.ascend import memcpy

    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=((0, 0, 0, 32, 32, 0, 2, 32),),
        layer_slices=((0, 1),),
        group_packing=(2,),
        host_group_packing=(2,),
        host_lcm_block_bytes=64,
        num_host_lcm_blocks=3,
        num_device_lcm_blocks=2,
        num_device_buffers=1,
    ).bind(torch.device("cpu"), non_blocking=False)
    workspace = module.HostTransferWorkspace()
    staging = torch.empty(64, dtype=torch.uint8)
    workspace.bind_staging_buffer(SimpleNamespace(acquire=lambda size, device: staging))
    # Blocks 1->host 2 (offset 32..64) and 2->host 3 (offset 64..96) share chunk 1
    # and are contiguous in both staging and host; block 3->host 5 (offset 128..160)
    # runs in chunk 2.
    count, _ = workspace.load_block_transfers(
        ((0, 1, 2), (0, 2, 3), (0, 3, 5)), geometry=geometry
    )
    block_rows, _ = workspace.commit_block_transfers(
        count, torch.device("cpu"), non_blocking=False
    )
    device = torch.arange(128, dtype=torch.uint8)
    host = torch.full((192,), 0xEE, dtype=torch.uint8)
    native_batches = []
    stream_drains = []
    npu = SimpleNamespace(type="npu", index=3)

    def stage(addresses, rows, pairs, staging, direction, **chunk):
        start = chunk["chunk_start"]
        for index, (block, _) in enumerate(
            pairs[start : start + chunk["chunk_blocks"]]
        ):
            staged = staging[index * 32 : (index + 1) * 32]
            cached = device[(block - 1) * 32 : block * 32]
            if direction == 0:
                staged.copy_(cached)
            else:
                cached.copy_(staged)

    def batch(*, dst_addrs, src_addrs, sizes, direction, device_id, stream_ptr):
        native_batches.append(
            (direction, tuple(int(size) for size in sizes), device_id, stream_ptr)
        )
        for dst, src, size in zip(dst_addrs, src_addrs, sizes, strict=True):
            ctypes.memmove(int(dst), int(src), int(size))

    def drain(device, stream):
        stream_drains.append((device, stream))
        return 3, 71

    monkeypatch.setattr(module, "_stage_cache_blocks_triton", stage)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(module, "_ascend_stream_and_device", drain)
    monkeypatch.setattr(memcpy, "ascend_memcpy_batch_async", batch)
    workspace._address_table = torch.tensor([device.data_ptr()], dtype=torch.uint64)
    buffers = [
        SimpleNamespace(
            device=npu, data_ptr=device.data_ptr, is_contiguous=lambda: True
        )
    ]
    expected_host = host.clone()
    expected_host[32:96] = device[:64]
    expected_host[128:160] = device[64:96]
    expected_device = device.clone()
    expected_device[96:] = 0xCC

    def transfer(direction, num_blocks):
        module._transfer_staged_dma(
            direction,
            buffers,
            host,
            geometry,
            workspace,
            block_rows,
            "stream",
            num_blocks=num_blocks,
            geometry_offset=0,
            num_geometry_rows=1,
            grid_cap=4,
        )

    transfer("d2h", count)
    assert torch.equal(host, expected_host)
    device.fill_(0xCC)
    transfer("h2d", count)
    assert torch.equal(device, expected_device)
    assert stream_drains == [(npu, "stream")] * 4
    assert native_batches == [
        ("d2h", (64,), 3, 71),
        ("d2h", (32,), 3, 71),
        ("h2d", (64,), 3, 71),
        ("h2d", (32,), 3, 71),
    ]

    # Non-contiguous host targets in the same staging chunk must NOT coalesce.
    native_batches.clear()
    stream_drains.clear()
    host.fill_(0xEE)
    device.copy_(torch.arange(128, dtype=torch.uint8))
    count_gap, _ = workspace.load_block_transfers(
        ((0, 1, 1), (0, 2, 4)), geometry=geometry
    )
    block_rows, _ = workspace.commit_block_transfers(
        count_gap, torch.device("cpu"), non_blocking=False
    )
    transfer("d2h", count_gap)
    expected_gap_host = torch.full((192,), 0xEE, dtype=torch.uint8)
    expected_gap_host[0:32] = device[0:32]
    expected_gap_host[96:128] = device[32:64]
    assert torch.equal(host, expected_gap_host)
    device.fill_(0xAA)
    transfer("h2d", count_gap)
    expected_gap_device = torch.full((128,), 0xAA, dtype=torch.uint8)
    expected_gap_device[0:64] = torch.arange(64, dtype=torch.uint8)
    assert torch.equal(device, expected_gap_device)
    assert stream_drains == [(npu, "stream"), (npu, "stream")]
    assert native_batches == [
        ("d2h", (32, 32), 3, 71),
        ("h2d", (32, 32), 3, 71),
    ]


def test_staged_dma_vectorized_multi_span_coalescing_and_u64_batch(monkeypatch):
    from tokenspeed_kernel.thirdparty.ascend import memcpy

    module = _load_host_transfer_contract_module()
    # Two disjoint spans per block: [0, 16) and [32, 48) inside a 48B host block.
    # For consecutive host blocks (1, 2), span 1 of block 1 ([32, 48)) is
    # contiguous with span 0 of block 2 ([48, 64)) in both staging and Host!
    geometry = module.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, 48, 48, 0, 1, 16),
            (0, 0, 16, 48, 48, 32, 1, 16),
        ),
        layer_slices=((0, 2),),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=48,
        num_host_lcm_blocks=4,
        num_device_lcm_blocks=4,
        num_device_buffers=1,
    ).bind(torch.device("cpu"), non_blocking=False)

    device = torch.arange(192, dtype=torch.uint8)
    host = torch.full((192,), 0xEE, dtype=torch.uint8)
    workspace = module.HostTransferWorkspace()
    staging = torch.zeros(192, dtype=torch.uint8)
    workspace.bind_staging_buffer(SimpleNamespace(acquire=lambda nbytes, dev: staging))
    count, _ = workspace.load_block_transfers(((0, 1, 1), (0, 2, 2)), geometry=geometry)
    block_rows, _ = workspace.commit_block_transfers(
        count, torch.device("cpu"), non_blocking=False
    )

    observed = []

    def native_u64_batch(
        *, dst_addrs, src_addrs, sizes, direction, device_id, stream_ptr
    ):
        assert isinstance(dst_addrs, np.ndarray) and dst_addrs.dtype == np.uint64
        assert isinstance(src_addrs, np.ndarray) and src_addrs.dtype == np.uint64
        assert isinstance(sizes, np.ndarray) and sizes.dtype == np.uint64
        observed.append((direction, sizes.tolist(), device_id, stream_ptr))

    monkeypatch.setattr(module, "_stage_cache_blocks_triton", lambda *a, **k: None)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(
        module, "_ascend_stream_and_device", lambda dev, stream: (0, 99)
    )
    monkeypatch.setattr(memcpy, "ascend_memcpy_batch_async", native_u64_batch)
    workspace._address_table = torch.tensor([device.data_ptr()], dtype=torch.uint64)
    npu = SimpleNamespace(type="npu", index=0)
    buffers = [
        SimpleNamespace(
            device=npu, data_ptr=device.data_ptr, is_contiguous=lambda: True
        )
    ]

    module._transfer_staged_dma(
        "d2h",
        buffers,
        host,
        geometry,
        workspace,
        block_rows,
        "stream",
        num_blocks=count,
        geometry_offset=0,
        num_geometry_rows=2,
        grid_cap=2,
    )
    # 4 raw spans ([0,16), [32,48), [48,64), [80,96)) coalesce into 3: [16, 32, 16].
    assert observed == [("d2h", [16, 32, 16], 0, 99)]


def test_coalesce_range_columns_merges_only_contiguous_same_buffer_runs():
    module = _load_host_transfer_contract_module()
    ranges = (
        (0, 0, 100, 16),
        (0, 16, 116, 32),  # merges with previous -> (0, 0, 100, 48)
        (0, 48, 200, 16),  # host gap -> separate
        (1, 64, 216, 16),  # different buffer -> separate
        (1, 80, 232, 8),  # merges with previous -> (1, 64, 216, 24)
    )
    coalesced = module._coalesce_range_columns(
        module._range_columns_from_tuples(ranges)
    )
    assert isinstance(coalesced, module._BlockRangeColumns)
    assert list(coalesced) == [
        (0, 0, 100, 48),
        (0, 48, 200, 16),
        (1, 64, 216, 24),
    ]
    empty = module._coalesce_range_columns(module._range_columns_from_tuples(()))
    assert list(empty) == []
    with pytest.raises(ValueError, match="non-negative and non-empty"):
        module._range_columns_from_tuples(((0, -1, 0, 16),))
    with pytest.raises(ValueError, match="non-negative and non-empty"):
        module._range_columns_from_tuples(((0, 0, 0, 0),))
    with pytest.raises(IndexError, match="outside its device buffer"):
        module._range_columns_from_tuples(((0, (1 << 64) - 8, 0, 16),))
    with pytest.raises(IndexError, match="outside Host buffer"):
        module._range_columns_from_tuples(((0, 0, (1 << 64) - 8, 16),))
    # Direct _transfer_dma tuple arm also rejects negative device buffer indices.
    with pytest.raises(IndexError, match="unknown device buffer -1"):
        module._transfer_dma(
            "d2h",
            (torch.zeros(64, dtype=torch.uint8),),
            torch.zeros(64, dtype=torch.uint8),
            ((-1, 0, 0, 16),),
        )


def test_non_npu_dma_keeps_per_field_ranges_uncoalesced_for_chunked_registrations():
    """CUDA chunked host registration forbids DMA spanning adjacent LCM blocks."""
    module = _load_host_transfer_contract_module()
    block_bytes = 6 * 1024
    device_buf = (
        torch.arange(4 * block_bytes, dtype=torch.int64).remainder(251).to(torch.uint8)
    )
    host_buf = torch.zeros(4 * block_bytes, dtype=torch.uint8)
    recorded_copies: list[tuple[int, int]] = []

    class RecordingByteTensor:
        def __init__(self, backing: torch.Tensor):
            self._backing = backing

        def view(self, dtype):
            return self

        def reshape(self, *shape):
            return self

        def __getitem__(self, slc):
            recorded_copies.append((slc.start, slc.stop - slc.start))
            return self._backing[slc]

    class FakeDeviceBuffer:
        device = torch.device("cpu")

        def view(self, dtype):
            return RecordingByteTensor(device_buf)

    # 4 contiguous 6 KiB blocks (e.g. spanning 12 KiB CUDA registration chunks):
    # non-NPU _transfer_dma must issue 4 separate 6 KiB copies, never 1 x 24 KiB.
    ranges = tuple((0, i * block_bytes, i * block_bytes, block_bytes) for i in range(4))
    module._transfer_dma("d2h", (FakeDeviceBuffer(),), host_buf, ranges)
    assert recorded_copies == [(i * block_bytes, block_bytes) for i in range(4)]
    assert torch.equal(host_buf, device_buf)


def test_dma_batch_cache_works_under_inference_mode_and_invalidates_across_reloads():
    """Workspace allocation/growth in torch.inference_mode() must stay safe and
    invalidate cached per-batch group offsets on subsequent reloads."""
    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, 64, 64, 0, 1, 32),
            (0, 0, 32, 64, 64, 32, 1, 32),
        ),
        layer_slices=((0, 1), (1, 1)),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=64,
        num_host_lcm_blocks=16,
        num_device_lcm_blocks=16,
        num_device_buffers=1,
    )
    ws = module.HostTransferWorkspace()

    # 1. First allocation and subsequent table growth inside torch.inference_mode().
    with torch.inference_mode():
        nb1, _ = ws.load_block_transfers(((0, 1, 1),), geometry=geometry)
        assert list(
            module._make_block_ranges(
                geometry, ws, num_blocks=nb1, geometry_offset=0, num_geometry_rows=1
            )
        ) == [(0, 64, 0, 32)]

        # Grow table from 1 -> 4 blocks inside inference_mode; layer 0 populates
        # _dma_batch_cache and layer 1 reuses the cached group offsets.
        batch_a = ((0, 1, 1), (0, 2, 2), (0, 3, 3), (0, 4, 4))
        nb_a, _ = ws.load_block_transfers(batch_a, geometry=geometry)
        layer0_a = module._make_block_ranges(
            geometry, ws, num_blocks=nb_a, geometry_offset=0, num_geometry_rows=1
        )
        cached_entry = ws._dma_batch_cache[(0, 1, 64, 64)]
        layer1_a = module._make_block_ranges(
            geometry, ws, num_blocks=nb_a, geometry_offset=1, num_geometry_rows=1
        )
        assert ws._dma_batch_cache[(0, 1, 64, 64)] is cached_entry
        assert list(layer0_a) == [(0, 64 * i, 64 * (i - 1), 32) for i in range(1, 5)]
        assert list(layer1_a) == [
            (0, 32 + 64 * i, 32 + 64 * (i - 1), 32) for i in range(1, 5)
        ]

    # 2. Outside inference_mode, reload same block count with different block IDs:
    # must neither fail on inference-tensor .copy_() nor return stale batch A offsets.
    batch_b = ((0, 5, 8), (0, 6, 7), (0, 7, 6), (0, 8, 5))
    nb_b, _ = ws.load_block_transfers(batch_b, geometry=geometry)
    layer0_b = module._make_block_ranges(
        geometry, ws, num_blocks=nb_b, geometry_offset=0, num_geometry_rows=1
    )
    assert list(layer0_b) == [(0, 64 * d, 64 * (h - 1), 32) for _g, d, h in batch_b]


def test_dma_columnar_path_guards_distinct_buffers_and_device_sizes(monkeypatch):
    from contextlib import nullcontext

    from tokenspeed_kernel.thirdparty.ascend import memcpy

    module = _load_host_transfer_contract_module()
    # Two distinct buffers whose block-1 windows abut in BOTH buffer-relative
    # offsets ([64, 128) then [128, 192)) AND virtual addresses, with contiguous
    # host offsets ([0, 64) then [64, 128)), so buf_ids[0] != buf_ids[1] is the
    # sole coalescing break.
    backing = torch.arange(192, dtype=torch.int64).remainder(251).to(torch.uint8)
    buf0 = backing[0:128]
    buf1 = backing[0:192]
    assert buf0.data_ptr() + 128 == buf1.data_ptr() + 128
    geometry = module.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, 64, 128, 0, 1, 64),
            (0, 1, 64, 64, 128, 64, 1, 64),
        ),
        layer_slices=((0, 2),),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=128,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=2,
    )
    calls: list[list[int]] = []

    def rec_batch(*, dst_addrs, src_addrs, sizes, direction, device_id, stream_ptr):
        calls.append([int(x) for x in sizes.tolist()])

    from collections import namedtuple

    npu = namedtuple("_FakeDevice", ("type", "index"))("npu", 0)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda dev: SimpleNamespace(stream=lambda s: nullcontext()),
    )
    monkeypatch.setattr(
        module, "_ascend_stream_and_device", lambda dev, stream: (0, 77)
    )
    monkeypatch.setattr(memcpy, "ascend_memcpy_batch_async", rec_batch)

    host = torch.zeros(256, dtype=torch.uint8)
    ws = module.HostTransferWorkspace()
    cnt, _ = ws.load_block_transfers(((0, 1, 1),), geometry=geometry)

    w0 = SimpleNamespace(
        device=npu,
        data_ptr=buf0.data_ptr,
        numel=lambda: 128,
        element_size=lambda: 1,
        is_contiguous=lambda: True,
    )
    w1 = SimpleNamespace(
        device=npu,
        data_ptr=buf1.data_ptr,
        numel=lambda: 192,
        element_size=lambda: 1,
        is_contiguous=lambda: True,
    )
    module.transfer_cache_blocks(
        "d2h",
        [w0, w1],
        host,
        geometry,
        ws,
        "s",
        num_blocks=cnt,
        geometry_offset=0,
        num_geometry_rows=2,
        backend="dma",
        grid_cap=None,
        layer_ready_flags=None,
    )
    # Adjacent VAs across distinct buffers must NOT coalesce into [128].
    assert calls == [[64, 64]]

    # Smaller device buffer at the exact same data_ptr must fail bounds checks.
    w0_small = SimpleNamespace(
        device=npu,
        data_ptr=buf0.data_ptr,
        numel=lambda: 64,
        element_size=lambda: 1,
        is_contiguous=lambda: True,
    )
    with pytest.raises(IndexError, match="outside its device buffer"):
        module.transfer_cache_blocks(
            "d2h",
            [w0_small, w1],
            host,
            geometry,
            ws,
            "s",
            num_blocks=cnt,
            geometry_offset=0,
            num_geometry_rows=2,
            backend="dma",
            grid_cap=None,
            layer_ready_flags=None,
        )


def test_staged_dma_rejects_nonpositive_host_block_id():
    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=((0, 0, 0, 64, 64, 0, 1, 16),),
        layer_slices=((0, 1),),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=64,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=1,
    ).bind(torch.device("cpu"), non_blocking=False)
    ws = module.HostTransferWorkspace()
    ws.bind_staging_buffer(module.StagingBuffer(default_bytes=256))
    count, _ = ws.load_block_transfers(((0, 1, 1),), geometry=geometry)
    block_rows, _ = ws.commit_block_transfers(
        count, torch.device("cpu"), non_blocking=False
    )
    ws.host_block_rows(count)[0, 1] = 0
    ws._address_table = torch.zeros(1, dtype=torch.uint64)
    with pytest.raises(ValueError, match="host_block_id"):
        module._transfer_staged_dma(
            "d2h",
            [torch.zeros(128, dtype=torch.uint8)],
            torch.zeros(256, dtype=torch.uint8),
            geometry,
            ws,
            block_rows,
            stream=None,
            num_blocks=count,
            geometry_offset=0,
            num_geometry_rows=1,
            grid_cap=None,
        )


def test_dma_group_cache_is_bounded():
    module = _load_host_transfer_contract_module()
    cap = module._MAX_DMA_GROUP_CACHE_ENTRIES
    num_rows = cap + 25
    geometry = module.build_host_transfer_geometry(
        rows=tuple((0, 0, 0, 64, 64, 0, 1, 64) for _ in range(num_rows)),
        layer_slices=((0, num_rows),),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=64,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=1,
    )
    for row_idx in range(num_rows):
        module._get_dma_group_tables(geometry, row_idx, 1)
    assert len(geometry._dma_group_cache) == cap


def test_geometry_rejects_mixed_host_cache_block_bytes_within_group():
    module = _load_host_transfer_contract_module()
    with pytest.raises(ValueError, match="host_cache_block_bytes"):
        module.build_host_transfer_geometry(
            rows=(
                (0, 0, 0, 64, 64, 0, 2, 32),
                (0, 0, 32, 64, 128, 32, 2, 32),
            ),
            layer_slices=((0, 2),),
            group_packing=(2,),
            host_group_packing=(2,),
            host_lcm_block_bytes=256,
            num_host_lcm_blocks=2,
            num_device_lcm_blocks=2,
            num_device_buffers=1,
        )


def test_dma_columnar_path_rejects_negative_and_uint64_wrap_and_scales_deep_cache(
    monkeypatch,
):
    from contextlib import nullcontext

    from tokenspeed_kernel.thirdparty.ascend import memcpy

    module = _load_host_transfer_contract_module()
    geometry = module.build_host_transfer_geometry(
        rows=((0, 0, 0, 64, 64, 0, 1, 64),),
        layer_slices=((0, 1),),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=256,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=1,
    )
    from collections import namedtuple

    npu = namedtuple("_FakeDevice", ("type", "index"))("npu", 0)
    dev_buf = torch.zeros(256, dtype=torch.uint8)
    host_buf = torch.zeros(512, dtype=torch.uint8)
    dev_wrap = SimpleNamespace(
        device=npu,
        data_ptr=dev_buf.data_ptr,
        numel=dev_buf.numel,
        element_size=dev_buf.element_size,
        is_contiguous=lambda: True,
    )
    ws = module.HostTransferWorkspace()
    count, _ = ws.load_block_transfers(((0, 1, 1),), geometry=geometry)

    # 1. Negative device_block_id raises ValueError (matching _validate_ranges).
    ws.host_block_rows(count)[0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        module._make_block_ranges(
            geometry,
            ws,
            num_blocks=count,
            geometry_offset=0,
            num_geometry_rows=1,
        )

    # 2. Huge host_id that would wrap modulo 2**64 when multiplied by host_lcm=256
    # must raise IndexError instead of bypassing bounds validation.
    ws.host_block_rows(count)[0, 0] = 1
    ws.host_block_rows(count)[0, 1] = (1 << 56) + 1

    def fail_batch(**kwargs):
        raise AssertionError("overflowed host_id must never reach ACL memcpy")

    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda dev: SimpleNamespace(stream=lambda s: nullcontext()),
    )
    monkeypatch.setattr(memcpy, "ascend_memcpy_batch_async", fail_batch)

    with pytest.raises(IndexError, match="outside Host buffer"):
        module.transfer_cache_blocks(
            "d2h",
            [dev_wrap],
            host_buf,
            geometry,
            ws,
            "s",
            num_blocks=count,
            geometry_offset=0,
            num_geometry_rows=1,
            backend="dma",
            grid_cap=None,
            layer_ready_flags=None,
        )

    # 3. Deep 160-layer real geometry scales _dma_group_cache past 128 without thrashing.
    deep_layers = 160
    deep_geo = module.build_host_transfer_geometry(
        rows=tuple((0, 0, 0, 64, 64, 0, 1, 64) for _ in range(deep_layers)),
        layer_slices=tuple((i, 1) for i in range(deep_layers)),
        group_packing=(1,),
        host_group_packing=(1,),
        host_lcm_block_bytes=64,
        num_host_lcm_blocks=2,
        num_device_lcm_blocks=2,
        num_device_buffers=1,
    )
    for layer_idx in range(deep_layers):
        module._get_dma_group_tables(deep_geo, layer_idx, 1)
    assert len(deep_geo._dma_group_cache) == deep_layers
