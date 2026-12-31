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

"""The registration-charge probe predicts what the transfer engine's own
registration of a cache-sized buffer costs, NIC by NIC, and buffers from the
registrable pool are charged once and take RDMA writes."""

from __future__ import annotations

import os
import socket

import pytest
import torch
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.rdma import (
    device_registration_charges_memory,
    registrable_device_pool,
)


def _rdma_devices() -> list[str]:
    root = "/sys/class/infiniband"
    return sorted(os.listdir(root)) if os.path.isdir(root) else []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_the_probe_predicts_the_transfer_engines_registration_charge() -> None:
    devices = _rdma_devices()
    if not current_platform().is_amd:
        # Only amdgpu pins are charged; no NIC is consulted.
        assert device_registration_charges_memory(0, devices) is False
        return
    if not devices:
        pytest.skip("requires an RDMA device")
    engine_module = pytest.importorskip("mooncake.engine")
    index = torch.cuda.current_device()
    buffer = torch.empty(256 << 20, dtype=torch.uint8, device=f"cuda:{index}")
    for nic in devices:
        free_before = torch.cuda.mem_get_info(index)[0]
        charged = device_registration_charges_memory(index, [nic])
        # The probe leaves nothing allocated or registered behind.
        assert torch.cuda.mem_get_info(index)[0] == free_before
        assert torch.cuda.current_device() == index
        engine = engine_module.TransferEngine()
        if engine.initialize(socket.gethostname(), "P2PHANDSHAKE", "rdma", nic) != 0:
            continue
        before = torch.cuda.mem_get_info(index)[0]
        assert engine.register_memory(buffer.data_ptr(), buffer.nbytes) == 0
        cost = before - torch.cuda.mem_get_info(index)[0]
        assert engine.unregister_memory(buffer.data_ptr()) == 0
        assert charged == (cost >= buffer.nbytes // 2), (nic, cost)
    with pytest.raises(RuntimeError, match="not present"):
        device_registration_charges_memory(index, ["no_such_nic"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_registrable_pool_buffers_are_charged_once_and_take_rdma_writes() -> None:
    devices = _rdma_devices()
    current = torch.cuda.current_device()
    if not current_platform().is_amd:
        assert registrable_device_pool(current, devices) is None
        return
    if not devices:
        pytest.skip("requires an RDMA device")
    engine_module = pytest.importorskip("mooncake.engine")
    nic = devices[0]
    # Create and use the pool on a non-current device when another is visible.
    index = next(
        (
            candidate
            for candidate in range(torch.cuda.device_count())
            if candidate != current
        ),
        current,
    )
    if not device_registration_charges_memory(index, [nic]):
        # Ordinary allocations register at a single charge: no pool needed.
        assert registrable_device_pool(index, [nic]) is None
        return
    size = 1 << 30
    free_before = torch.cuda.mem_get_info(index)[0]
    pool = registrable_device_pool(index, [nic])
    assert pool is not None
    assert pool.allocator_device == index
    with torch.cuda.use_mem_pool(pool, index):
        destination = torch.zeros(size, dtype=torch.uint8, device=f"cuda:{index}")
        source = torch.randint(
            0, 256, (64 << 20,), dtype=torch.uint8, device=f"cuda:{index}"
        )
    engine = engine_module.TransferEngine()
    host = socket.gethostname()
    assert engine.initialize(host, "P2PHANDSHAKE", "rdma", nic) == 0
    for buffer in (destination, source):
        assert engine.register_memory(buffer.data_ptr(), buffer.nbytes) == 0
    # Allocation and registration together cost the buffers' size once; an
    # ordinary allocation's registration would cost it again.
    charged = free_before - torch.cuda.mem_get_info(index)[0]
    allocated = destination.nbytes + source.nbytes
    assert allocated // 2 <= charged <= allocated + allocated // 2, charged
    # Past the first 512 MiB, so the write lands at an offset within the
    # registered buffer.
    offset = size // 2 + 4096
    session = f"{host}:{engine.get_rpc_port()}"
    assert (
        engine.transfer_sync_write(
            session, source.data_ptr(), destination.data_ptr() + offset, source.nbytes
        )
        == 0
    )
    torch.cuda.synchronize(index)
    assert torch.equal(destination[offset : offset + source.nbytes], source)
    assert not destination[:offset].any()
    for buffer in (destination, source):
        assert engine.unregister_memory(buffer.data_ptr()) == 0
    del engine
    torch.cuda.synchronize(index)
    free_held = torch.cuda.mem_get_info(index)[0]
    del destination, source, pool
    # Dropping the pool returns its buffers to the device.
    returned = torch.cuda.mem_get_info(index)[0] - free_held
    assert returned >= allocated - (64 << 20), returned
