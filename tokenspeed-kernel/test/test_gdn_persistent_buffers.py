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

"""Real CPU tensor ownership; the same policy is exercised with live CUDA pools."""

import contextlib
import gc
import weakref

import pytest
import tokenspeed_kernel.persistent as persistent
import torch
from tokenspeed_kernel.thirdparty.flashinfer.gdn_buffers import (
    decode_auxiliary_shape,
    persistent_cache_buffer_factory,
    prepare_decode_auxiliary,
    prepared_decode_factory,
)


@pytest.fixture(autouse=True)
def isolated_regions(monkeypatch):
    monkeypatch.setattr(persistent, "_regions", {})
    monkeypatch.setattr(persistent, "_buffers", weakref.WeakValueDictionary())


def test_auxiliary_cache_reuses_buffers_and_grows_without_replacing_live_addresses():
    device = torch.device("cpu")
    cache = {"compiled": object()}
    pairs = {}
    for size in [1, 2, 4, 3]:
        pair = prepare_decode_auxiliary(cache, batch_size=size, device=device)
        assert tuple(t.numel() for t in pair) == (size, size + 1)
        assert all(t.dtype == torch.int32 and torch.count_nonzero(t) == 0 for t in pair)
        pairs[size] = pair
    for size, expected in pairs.items():
        actual = prepare_decode_auxiliary(cache, batch_size=size, device=device)
        assert all(a is b for a, b in zip(actual, expected, strict=True))
    assert len(persistent.persistent_buffer_tensors(device)) == 8


@pytest.mark.parametrize("batch_size", [0, -1, 2**31 - 1, 2**31])
def test_invalid_batch_is_rejected_before_cache_allocation(batch_size):
    cache = {}
    with pytest.raises(ValueError, match="sentinel"):
        prepare_decode_auxiliary(
            cache, batch_size=batch_size, device=torch.device("cpu")
        )
    assert cache == {}


def test_region_error_propagates_without_unmanaged_allocation():
    @contextlib.contextmanager
    def unavailable_region():
        raise RuntimeError("persistent pool unavailable")
        yield

    persistent.register_persistent_buffer_region("cpu", unavailable_region)
    cache = {}
    with pytest.raises(RuntimeError, match="persistent pool unavailable"):
        prepare_decode_auxiliary(cache, batch_size=2, device=torch.device("cpu"))
    assert cache == {"aux": {}}
    assert persistent.persistent_buffer_tensors("cpu") == ()


def test_observation_does_not_extend_provider_buffer_lifetime():
    tensor = torch.arange(8)
    view = tensor[2:]
    reference = weakref.ref(tensor)
    assert persistent.observe_persistent_buffer(view) is view
    (observed,) = persistent.persistent_buffer_tensors("cpu")
    assert observed is tensor
    del observed, tensor, view
    gc.collect()
    assert reference() is None
    assert persistent.persistent_buffer_tensors("cpu") == ()


def test_dynamic_launch_shape_is_not_part_of_compile_cache_and_unwinds_on_error():
    caches = {}

    def compiled(kind, *, scale):
        return caches.setdefault((kind, scale), {})

    prepared = prepared_decode_factory(compiled)
    with pytest.raises(LookupError):
        prepared("ordinary", scale=0.5)
    assert caches == {}
    with decode_auxiliary_shape(2, torch.device("cpu")):
        cache = prepared("ordinary", scale=0.5)
        with pytest.raises(RuntimeError):
            with decode_auxiliary_shape(4, torch.device("cpu")):
                assert prepared("ordinary", scale=0.5) is cache
                raise RuntimeError("nested launch failed")
        assert prepared("ordinary", scale=0.5) is cache
    assert set(cache["aux"]) == {(2, torch.device("cpu")), (4, torch.device("cpu"))}
    assert len(caches) == 1
    with pytest.raises(LookupError):
        prepared("ordinary", scale=0.5)


def test_cached_workspace_preserves_requested_zeroing_and_growth_arguments():
    buffers = {}

    def original(name, num_bytes, device, zero_init=False):
        old = buffers.get((name, device))
        if old is None or old.numel() < num_bytes:
            old = (torch.zeros if zero_init else torch.empty)(
                num_bytes, dtype=torch.uint8, device=device
            )
            buffers[name, device] = old
        return old[:num_bytes]

    allocate = persistent_cache_buffer_factory(original, buffers)
    first = allocate("tensormap", 12, torch.device("cpu"), zero_init=True)
    assert torch.equal(first, torch.zeros(12, dtype=torch.uint8))
    same = allocate("tensormap", 8, torch.device("cpu"), zero_init=False)
    assert same.data_ptr() == first.data_ptr()
    larger = allocate("tensormap", 20, torch.device("cpu"), zero_init=True)
    assert larger.numel() == 20 and torch.count_nonzero(larger) == 0
    assert larger.data_ptr() != first.data_ptr()
    assert len(persistent.persistent_buffer_tensors("cpu")) == 2


def test_retained_workspace_hit_needs_no_allocator_context():
    buffers = {}

    def original(name, num_bytes, device, zero_init=False):
        key = (name, device)
        if key not in buffers or buffers[key].numel() < num_bytes:
            buffers[key] = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
        return buffers[key][:num_bytes]

    allocate = persistent_cache_buffer_factory(original, buffers)
    first = allocate("workspace", 16, torch.device("cpu"))

    @contextlib.contextmanager
    def unavailable():
        raise RuntimeError("allocation context should be needed only on growth")
        yield

    persistent.register_persistent_buffer_region("cpu", unavailable)
    hit = allocate("workspace", 8, torch.device("cpu"))
    assert hit.data_ptr() == first.data_ptr()
    with pytest.raises(RuntimeError, match="only on growth"):
        allocate("workspace", 32, torch.device("cpu"))


def test_explicit_standalone_policy_removes_runtime_region():
    @contextlib.contextmanager
    def unavailable():
        raise RuntimeError("old runtime is gone")
        yield

    persistent.register_persistent_buffer_region("cpu", unavailable)
    persistent.register_persistent_buffer_region("cpu", None)
    pair = prepare_decode_auxiliary({}, batch_size=3, device=torch.device("cpu"))
    assert tuple(t.numel() for t in pair) == (3, 4)
    assert all(torch.count_nonzero(t) == 0 for t in pair)
