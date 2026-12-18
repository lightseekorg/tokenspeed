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


"""HugeTLB ownership and real Ascend copies, also on unreserved hosts."""

import argparse
import gc
import mmap
import weakref

import pytest
import torch
from tokenspeed_kernel.host_memory import is_pinned_host_buffer

from tokenspeed.runtime.cache.host_allocation import allocate_host_buffer

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend"
)


def _ordinary_mapping(monkeypatch, *, verify=False):
    from tokenspeed_kernel_npu import hugetlb

    class OrdinaryMapping(hugetlb._PinnedMapping):
        def __new__(cls, length):
            return mmap.mmap.__new__(
                cls, -1, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            )

    # No reserved pages on this test host. Keep real mmap, Tensor views,
    # prefaulting and ACL registration, replacing only HugeTLB backing checks.
    monkeypatch.setattr(hugetlb, "_PinnedMapping", OrdinaryMapping)
    if not verify:
        monkeypatch.setattr(hugetlb, "_verify_placement", lambda *args: None)
    return hugetlb, OrdinaryMapping


@pytest.mark.parametrize("node", [None, 0])
def test_host_buffer_real_async_copy(node):
    from tokenspeed_kernel.ops.kvcache.host_transfer import _transfer_cache_ranges

    if node is not None:
        from tokenspeed_kernel_npu import hugetlb

        if hugetlb.free_pages(node) < 2:
            pytest.skip("needs two free 2 MiB HugeTLB pages on node 0")
    host = allocate_host_buffer(
        (2 << 20) + 17,
        align=False,
        register_chunk_bytes=0,
        serialize=False,
        numa_node=None,
        ascend_hugetlb_numa_node=node,
    )
    assert host.numel() == (2 << 20) + 17
    assert host.is_pinned() if node is None else is_pinned_host_buffer(host)
    host.fill_(37)
    device = torch.empty_like(host, device="npu")
    stream = torch.npu.Stream()
    ranges = [(0, 0, 0, host.numel())]
    _transfer_cache_ranges("h2d", (device,), host, ranges, stream)
    with torch.npu.stream(stream):
        device.add_(5)
    _transfer_cache_ranges("d2h", (device,), host, ranges, stream)
    event = torch.npu.Event()
    event.record(stream)
    event.synchronize()
    assert torch.all(host == 42)


def test_hugetlb_cli():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    argv = [
        "--model",
        "x",
        "--device",
        "npu",
        "--kvstore-size",
        "1",
        "--enable-prefix-caching",
        "--disable-prefill-graph",
        "--disable-pdl",
    ]
    assert parser.parse_args(argv).kvstore_ascend_hugetlb_numa_node is None
    argv += ["--kvstore-ascend-hugetlb-numa-node", "0"]
    args = ServerArgs.from_cli_args(parser.parse_args(argv))
    assert args.kvstore_ascend_hugetlb_numa_node == 0
    args.enable_kvstore = False
    with pytest.raises(ValueError, match="kvstore-ascend-hugetlb-numa-node"):
        args.validate_cache_options()


def test_partial_final_page_counts_against_capacity(monkeypatch):
    from tokenspeed_kernel_npu import hugetlb

    monkeypatch.setattr(hugetlb, "free_pages", lambda node: 1)
    with pytest.raises(MemoryError, match="need 2"):
        hugetlb.allocate(hugetlb.PAGE_BYTES + 1, 0)


def test_no_hugetlb_pages_is_explicit_failure():
    from tokenspeed_kernel_npu import hugetlb

    node = 0
    if hugetlb.free_pages(node) != 0:
        pytest.skip("needs an unreserved NUMA node")
    with pytest.raises(MemoryError, match="0 free 2 MiB HugeTLB pages"):
        allocate_host_buffer(
            17,
            align=False,
            register_chunk_bytes=0,
            serialize=False,
            numa_node=None,
            ascend_hugetlb_numa_node=node,
        )


def test_acl_pinned_storage_views_real_async_copy_and_release(monkeypatch):
    from tokenspeed_kernel.ops.kvcache.host_transfer import _transfer_cache_ranges

    hugetlb, Mapping = _ordinary_mapping(monkeypatch)
    owner = Mapping(2 * hugetlb.PAGE_BYTES)
    owner.pin(hugetlb.PAGE_BYTES + 17, 0)
    ptr = owner._address
    ref = weakref.ref(owner)
    host = torch.frombuffer(owner, dtype=torch.uint8, count=hugetlb.PAGE_BYTES + 17)
    host.fill_(71)
    tail = host[hugetlb.PAGE_BYTES :]
    assert is_pinned_host_buffer(tail)
    assert host.numel() == hugetlb.PAGE_BYTES + 17
    device = torch.empty_like(host, device="npu")
    stream = torch.npu.Stream()
    ranges = [(0, 0, 0, host.numel())]
    _transfer_cache_ranges("h2d", (device,), host, ranges, stream)
    with torch.npu.stream(stream):
        device.add_(7)
    _transfer_cache_ranges("d2h", (device,), host, ranges, stream)
    event = torch.npu.Event()
    event.record(stream)
    event.synchronize()
    assert torch.all(host == 78)
    assert torch.all(tail == 78)
    del owner, host
    gc.collect()
    assert ref() is not None
    assert ptr in hugetlb._pinned
    del tail
    gc.collect()
    assert ref() is None
    assert ptr not in hugetlb._pinned


def test_register_error_never_publishes_pinned_storage(monkeypatch):
    hugetlb, Mapping = _ordinary_mapping(monkeypatch)
    mapping = Mapping(hugetlb.PAGE_BYTES)
    monkeypatch.setattr(hugetlb.acl.rt, "host_register_v2", lambda *args: 507003)
    with pytest.raises(RuntimeError, match="507003"):
        mapping.pin(17, 0)
    assert mapping._address == 0
    mapping.close()
    assert mapping.closed


def test_acl_unregister_error_retains_mapping_and_retries(monkeypatch):
    hugetlb, Mapping = _ordinary_mapping(monkeypatch)
    owner = Mapping(hugetlb.PAGE_BYTES)
    owner.pin(17, 0)
    address = owner._address
    with monkeypatch.context() as fault:
        fault.setattr(hugetlb.acl.rt, "host_unregister", lambda address: 507911)
        with pytest.raises(RuntimeError, match="507911"):
            owner.close()
        assert not owner.closed
        assert owner._address == address
        assert hugetlb._pinned[address] == 17
        assert owner[0] == 0
    owner.close()
    owner.close()
    assert owner.closed
    assert address not in hugetlb._pinned


def test_invalid_placement_prevents_acl_registration(monkeypatch):
    hugetlb, Mapping = _ordinary_mapping(monkeypatch, verify=True)
    mapping = Mapping(hugetlb.PAGE_BYTES)
    # Use the actual verifier to reject ordinary backing.
    with pytest.raises(RuntimeError, match="Expected"):
        mapping.pin(17, 0)
    assert mapping._address == 0
    mapping.close()


@pytest.mark.parametrize(("nbytes", "node"), [(0, 0), (-1, 0), (17, -1)])
def test_bad_hugetlb_request(nbytes, node):
    from tokenspeed_kernel_npu import hugetlb

    with pytest.raises(ValueError):
        hugetlb.allocate(nbytes, node)
