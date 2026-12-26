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

"""Contract tests for the Ascend libascendcl SDMA ctypes wrapper."""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path

import pytest


def _load_ascend_memcpy_module():
    path = (
        Path(__file__).resolve().parents[2]
        / "python"
        / "tokenspeed_kernel"
        / "thirdparty"
        / "ascend"
        / "memcpy.py"
    )
    spec = importlib.util.spec_from_file_location("_test_ascend_memcpy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batch_async_chunks_over_4096_and_sets_locations(monkeypatch):
    mod = _load_ascend_memcpy_module()
    calls = []

    def fake_batch(
        dsts,
        dest_maxs,
        srcs,
        sizes,
        num_batches,
        attrs,
        attrs_indexes,
        num_attrs,
        fail_index,
        stream,
    ):
        attr = attrs[0]
        calls.append(
            {
                "dsts": [dsts[i] for i in range(num_batches)],
                "dest_maxs": [dest_maxs[i] for i in range(num_batches)],
                "srcs": [srcs[i] for i in range(num_batches)],
                "sizes": [sizes[i] for i in range(num_batches)],
                "dst_loc": (attr.dstLoc.id, attr.dstLoc.type),
                "src_loc": (attr.srcLoc.id, attr.srcLoc.type),
                "attrs_indexes": [attrs_indexes[i] for i in range(num_attrs)],
                "stream": stream.value,
            }
        )
        return 0

    monkeypatch.setattr(mod, "_load_ascendcl", lambda: (object(), fake_batch, None))

    total = mod.ACL_MEMCPY_BATCH_MAX_COUNT * 2 + 17
    dsts = [0x100000 + i * 64 for i in range(total)]
    srcs = [0x200000 + i * 64 for i in range(total)]
    sizes = [64 + (i % 16) for i in range(total)]

    mod.ascend_memcpy_batch_async(
        dst_addrs=dsts,
        src_addrs=srcs,
        sizes=sizes,
        direction="d2h",
        device_id=3,
        stream_ptr=0xDEAD,
    )

    assert [len(c["sizes"]) for c in calls] == [
        mod.ACL_MEMCPY_BATCH_MAX_COUNT,
        mod.ACL_MEMCPY_BATCH_MAX_COUNT,
        17,
    ]
    assert [addr for c in calls for addr in c["dsts"]] == dsts
    assert [addr for c in calls for addr in c["srcs"]] == srcs
    assert [size for c in calls for size in c["sizes"]] == sizes
    assert [size for c in calls for size in c["dest_maxs"]] == sizes
    for c in calls:
        assert c["src_loc"] == (3, mod.ACL_MEM_LOCATION_TYPE_DEVICE)
        assert c["dst_loc"] == (0, mod.ACL_MEM_LOCATION_TYPE_HOST)
        assert c["attrs_indexes"] == [0]
        assert c["stream"] == 0xDEAD

    calls.clear()
    mod.ascend_memcpy_batch_async(
        dst_addrs=dsts[:5],
        src_addrs=srcs[:5],
        sizes=sizes[:5],
        direction="h2d",
        device_id=2,
        stream_ptr=0xBEEF,
    )
    assert len(calls) == 1
    assert calls[0]["src_loc"] == (0, mod.ACL_MEM_LOCATION_TYPE_HOST)
    assert calls[0]["dst_loc"] == (2, mod.ACL_MEM_LOCATION_TYPE_DEVICE)
    assert calls[0]["stream"] == 0xBEEF


def test_batch_async_propagates_error_with_fail_index(monkeypatch):
    mod = _load_ascend_memcpy_module()

    def failing_batch(
        dsts,
        dest_maxs,
        srcs,
        sizes,
        num_batches,
        attrs,
        attrs_indexes,
        num_attrs,
        fail_index,
        stream,
    ):
        del dsts, dest_maxs, srcs, sizes, num_batches, attrs, attrs_indexes
        del num_attrs, stream
        ctypes.cast(fail_index, ctypes.POINTER(ctypes.c_size_t))[0] = 7
        return 100000

    monkeypatch.setattr(mod, "_load_ascendcl", lambda: (object(), failing_batch, None))

    with pytest.raises(
        RuntimeError, match=r"aclrtMemcpyBatchAsync failed.*100000.*fail_index=7"
    ):
        mod.ascend_memcpy_batch_async(
            dst_addrs=[0x10] * 10,
            src_addrs=[0x20] * 10,
            sizes=[16] * 10,
            direction="d2h",
            device_id=0,
            stream_ptr=0x1,
        )


def test_falls_back_to_aclrt_memcpy_async_when_batch_symbol_missing(monkeypatch):
    mod = _load_ascend_memcpy_module()
    calls = []

    def fake_single(dst, dest_max, src, count, kind, stream):
        calls.append((dst.value, dest_max, src.value, count, kind, stream.value))
        return 0

    monkeypatch.setattr(mod, "_load_ascendcl", lambda: (object(), None, fake_single))

    mod.ascend_memcpy_batch_async(
        dst_addrs=[0x100, 0x200],
        src_addrs=[0x300, 0x400],
        sizes=[32, 64],
        direction="d2h",
        device_id=0,
        stream_ptr=0x55,
    )
    mod.ascend_memcpy_batch_async(
        dst_addrs=[0x500],
        src_addrs=[0x600],
        sizes=[128],
        direction="h2d",
        device_id=0,
        stream_ptr=0x66,
    )

    assert calls == [
        (0x100, 32, 0x300, 32, mod.ACL_MEMCPY_DEVICE_TO_HOST, 0x55),
        (0x200, 64, 0x400, 64, mod.ACL_MEMCPY_DEVICE_TO_HOST, 0x55),
        (0x500, 128, 0x600, 128, mod.ACL_MEMCPY_HOST_TO_DEVICE, 0x66),
    ]


def test_ascend_memcpy_validates_inputs(monkeypatch):
    mod = _load_ascend_memcpy_module()
    monkeypatch.setattr(
        mod,
        "_load_ascendcl",
        lambda: (_ for _ in ()).throw(AssertionError("empty copy must not load acl")),
    )
    mod.ascend_memcpy_batch_async(
        dst_addrs=(),
        src_addrs=(),
        sizes=(),
        direction="d2h",
        device_id=0,
        stream_ptr=0,
    )

    with pytest.raises(ValueError, match="equal length"):
        mod.ascend_memcpy_batch_async(
            dst_addrs=[1],
            src_addrs=[1, 2],
            sizes=[4],
            direction="d2h",
            device_id=0,
            stream_ptr=0,
        )
    with pytest.raises(ValueError, match="direction"):
        mod.ascend_memcpy_batch_async(
            dst_addrs=[1],
            src_addrs=[2],
            sizes=[4],
            direction="d2d",
            device_id=0,
            stream_ptr=0,
        )
    with pytest.raises(ValueError, match="device_id"):
        mod.ascend_memcpy_batch_async(
            dst_addrs=[1],
            src_addrs=[2],
            sizes=[4],
            direction="h2d",
            device_id=-1,
            stream_ptr=0,
        )


def test_batch_async_reuses_thread_local_scratch_and_resets_fail_index(monkeypatch):
    import threading

    mod = _load_ascend_memcpy_module()
    observed = []

    def fake_batch(
        dsts,
        dest_maxs,
        srcs,
        sizes,
        num_batches,
        attrs,
        attrs_indexes,
        num_attrs,
        fail_index,
        stream,
    ):
        del dest_maxs, attrs_indexes, num_attrs, stream
        observed.append(
            (
                threading.get_ident(),
                ctypes.addressof(dsts),
                ctypes.addressof(srcs),
                ctypes.addressof(sizes),
                ctypes.addressof(attrs),
                [dsts[i] for i in range(num_batches)],
                [srcs[i] for i in range(num_batches)],
                [sizes[i] for i in range(num_batches)],
            )
        )
        return 0

    monkeypatch.setattr(mod, "_load_ascendcl", lambda: (object(), fake_batch, None))

    mod.ascend_memcpy_batch_async(
        dst_addrs=[0x100, 0x200, 0x300],
        src_addrs=[0x400, 0x500, 0x600],
        sizes=[16, 32, 48],
        direction="d2h",
        device_id=0,
        stream_ptr=0x1,
    )
    mod.ascend_memcpy_batch_async(
        dst_addrs=(0x700,),
        src_addrs=(0x800,),
        sizes=(64,),
        direction="h2d",
        device_id=1,
        stream_ptr=0x2,
    )
    assert len(observed) == 2
    assert observed[0][1:5] == observed[1][1:5]
    assert observed[0][5:] == (
        [0x100, 0x200, 0x300],
        [0x400, 0x500, 0x600],
        [16, 32, 48],
    )
    assert observed[1][5:] == ([0x700], [0x800], [64])

    # A separate thread gets its own scratch buffers without aliasing.
    worker_errors = []

    def run_in_worker():
        try:
            mod.ascend_memcpy_batch_async(
                dst_addrs=[0x900],
                src_addrs=[0xA00],
                sizes=[8],
                direction="d2h",
                device_id=0,
                stream_ptr=0x3,
            )
        except Exception as exc:  # noqa: BLE001
            worker_errors.append(exc)

    thread = threading.Thread(target=run_in_worker)
    thread.start()
    thread.join()
    assert not worker_errors
    assert len(observed) == 3
    assert observed[2][1] != observed[0][1]
    assert observed[2][2] != observed[0][2]
    assert observed[2][3] != observed[0][3]

    # A stale fail_index from an earlier failure must not leak into later failures.
    call_count = 0

    def failing_batch(
        dsts,
        dest_maxs,
        srcs,
        sizes,
        num_batches,
        attrs,
        attrs_indexes,
        num_attrs,
        fail_index,
        stream,
    ):
        nonlocal call_count
        del dsts, dest_maxs, srcs, sizes, num_batches, attrs, attrs_indexes
        del num_attrs, stream
        call_count += 1
        if call_count == 1:
            ctypes.cast(fail_index, ctypes.POINTER(ctypes.c_size_t))[0] = 3
        return 42

    monkeypatch.setattr(mod, "_load_ascendcl", lambda: (object(), failing_batch, None))
    with pytest.raises(RuntimeError, match=r"fail_index=3"):
        mod.ascend_memcpy_batch_async(
            dst_addrs=[0x10] * 4,
            src_addrs=[0x20] * 4,
            sizes=[8] * 4,
            direction="d2h",
            device_id=0,
            stream_ptr=0x1,
        )
    with pytest.raises(RuntimeError, match=rf"fail_index={mod._SIZE_MAX}"):
        mod.ascend_memcpy_batch_async(
            dst_addrs=[0x10] * 4,
            src_addrs=[0x20] * 4,
            sizes=[8] * 4,
            direction="d2h",
            device_id=0,
            stream_ptr=0x1,
        )


def test_batch_async_zero_copy_numpy_u64_fast_path_and_chunking(monkeypatch):
    import numpy as np

    mod = _load_ascend_memcpy_module()
    calls = []

    def fake_batch(
        dsts,
        dest_maxs,
        srcs,
        sizes,
        num_batches,
        attrs,
        attrs_indexes,
        num_attrs,
        fail_index,
        stream,
    ):
        del dest_maxs, attrs_indexes, num_attrs, fail_index
        calls.append(
            {
                "dst_ptr": ctypes.cast(dsts, ctypes.c_void_p).value,
                "src_ptr": ctypes.cast(srcs, ctypes.c_void_p).value,
                "size_ptr": ctypes.cast(sizes, ctypes.c_void_p).value,
                "count": num_batches,
                "first_dst": dsts[0],
                "last_dst": dsts[num_batches - 1],
                "first_src": srcs[0],
                "last_size": sizes[num_batches - 1],
                "src_loc": (attrs[0].srcLoc.id, attrs[0].srcLoc.type),
                "dst_loc": (attrs[0].dstLoc.id, attrs[0].dstLoc.type),
                "stream": stream.value,
            }
        )
        return 0

    monkeypatch.setattr(mod, "_load_ascendcl", lambda: (object(), fake_batch, None))

    total = mod.ACL_MEMCPY_BATCH_MAX_COUNT + 9
    dst_np = np.arange(total, dtype=np.uint64) * np.uint64(64) + np.uint64(0x100000)
    src_np = np.arange(total, dtype=np.uint64) * np.uint64(64) + np.uint64(0x200000)
    size_np = np.full(total, 64, dtype=np.uint64)
    size_np[-1] = 128

    mod.ascend_memcpy_batch_async(
        dst_addrs=dst_np,
        src_addrs=src_np,
        sizes=size_np,
        direction="d2h",
        device_id=1,
        stream_ptr=0xABCD,
    )

    assert len(calls) == 2
    assert calls[0]["count"] == mod.ACL_MEMCPY_BATCH_MAX_COUNT
    assert calls[1]["count"] == 9
    # Verify true zero-copy pointer pass directly from NumPy backing buffers.
    assert calls[0]["dst_ptr"] == dst_np.ctypes.data
    assert calls[0]["src_ptr"] == src_np.ctypes.data
    assert calls[0]["size_ptr"] == size_np.ctypes.data
    assert (
        calls[1]["dst_ptr"] == dst_np.ctypes.data + mod.ACL_MEMCPY_BATCH_MAX_COUNT * 8
    )
    assert (
        calls[1]["src_ptr"] == src_np.ctypes.data + mod.ACL_MEMCPY_BATCH_MAX_COUNT * 8
    )
    assert (
        calls[1]["size_ptr"] == size_np.ctypes.data + mod.ACL_MEMCPY_BATCH_MAX_COUNT * 8
    )
    assert calls[0]["first_dst"] == int(dst_np[0])
    assert calls[1]["last_dst"] == int(dst_np[-1])
    assert calls[1]["last_size"] == 128
    assert calls[0]["src_loc"] == (1, mod.ACL_MEM_LOCATION_TYPE_DEVICE)
    assert calls[0]["dst_loc"] == (0, mod.ACL_MEM_LOCATION_TYPE_HOST)
    assert calls[0]["stream"] == 0xABCD


def test_batch_async_noncontiguous_and_int64_numpy_fallback(monkeypatch):
    import numpy as np

    mod = _load_ascend_memcpy_module()
    observed = []

    def fake_batch(
        dsts,
        dest_maxs,
        srcs,
        sizes,
        num_batches,
        attrs,
        attrs_indexes,
        num_attrs,
        fail_index,
        stream,
    ):
        del dest_maxs, attrs, attrs_indexes, num_attrs, fail_index, stream
        observed.append(
            (
                [dsts[i] for i in range(num_batches)],
                [srcs[i] for i in range(num_batches)],
                [sizes[i] for i in range(num_batches)],
            )
        )
        return 0

    monkeypatch.setattr(mod, "_load_ascendcl", lambda: (object(), fake_batch, None))

    # Sliced non-contiguous uint64 arrays & int64 arrays must fall back cleanly
    # to the ctypes scratch loop without raising TypeError.
    dst_nc = np.array([0x1000, 0x2000, 0x3000, 0x4000], dtype=np.uint64)[::2]
    src_i64 = np.array([0x5000, 0x6000], dtype=np.int64)
    size_i64 = np.array([64, 128], dtype=np.int64)
    assert not dst_nc.flags.c_contiguous

    mod.ascend_memcpy_batch_async(
        dst_addrs=dst_nc,
        src_addrs=src_i64,
        sizes=size_i64,
        direction="d2h",
        device_id=0,
        stream_ptr=0x1,
    )
    assert observed == [([0x1000, 0x3000], [0x5000, 0x6000], [64, 128])]


def test_load_ascendcl_is_thread_safe_and_loads_once(monkeypatch):
    import threading
    import time
    from types import SimpleNamespace

    mod = _load_ascend_memcpy_module()
    load_calls = []

    def fake_cdll(name):
        load_calls.append(name)
        time.sleep(0.01)
        return SimpleNamespace(
            aclrtMemcpyAsync=SimpleNamespace(),
            aclrtMemcpyBatchAsync=SimpleNamespace(),
        )

    monkeypatch.setattr(mod.ctypes, "CDLL", fake_cdll)
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    results = [None] * num_threads

    def worker(idx: int) -> None:
        barrier.wait()
        results[idx] = mod._load_ascendcl()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert load_calls == ["libascendcl.so"]
    assert all(res == results[0] for res in results)
    assert (
        results[0][0] is not None
        and results[0][1] is not None
        and results[0][2] is not None
    )
