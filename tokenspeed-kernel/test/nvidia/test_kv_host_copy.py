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

"""Mapped-host copying preserves byte boundaries, vectorization, and stream order."""

import pytest
import torch
from utils import assert_no_cute_compile, is_nvidia

if not is_nvidia():
    pytest.skip("NVIDIA GPU required", allow_module_level=True)

from tokenspeed_kernel.ops.kvcache import (  # noqa: E402
    copy_byte_ranges,
    supports_host_byte_ops,
)


def _make_pattern(size: int, seed: int = 17) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (size,), dtype=torch.uint8, generator=gen).pin_memory()


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("extra_ranges", [0, 60])
def test_host_copy_preserves_neighbors_and_storage_offset(aligned, extra_ranges):
    if aligned:
        base = _make_pattern(2 * 1024 * 1024, seed=101)
        assert base.data_ptr() % 16 == 0
        view, view_offset = base, 0
        ranges = [
            (0, 524288, 16),
            (64, 524352, 27648),
            (32768, 600000, 73728),
            (131072, 1048576, 262144),
            *((400000 + i * 32, 1600000 + i * 32, 16) for i in range(extra_ranges)),
        ]
    else:
        base = _make_pattern(2_000_000, seed=202)
        view, view_offset = base[5:-13], 5
        ranges = [
            (3, 500003, 7),
            (31, 500101, 27649),
            (30003, 600007, 73729),
            (110001, 1100003, 262145),
            *((400001 + i * 16, 1500001 + i * 16, 3) for i in range(extra_ranges)),
        ]

    expected = base.clone()
    for src, dst, size in ranges:
        expected[view_offset + dst : view_offset + dst + size] = base[
            view_offset + src : view_offset + src + size
        ]
    copy_byte_ranges(view, ranges, device="cuda")
    torch.cuda.synchronize()
    assert torch.equal(base, expected)


def test_host_copy_orders_write_copy_and_read_on_side_stream_without_recompile():
    host = torch.empty(8192, dtype=torch.uint8, pin_memory=True)
    source = torch.arange(8192, dtype=torch.int64).remainder(251).to(torch.uint8).cuda()
    seen = torch.empty_like(source)
    # Warm both Uint128 (aligned) and Uint8 (unaligned) variants before asserting no recompile.
    copy_byte_ranges(host, [(0, 4096, 16)], device=source.device)
    copy_byte_ranges(host, [(1, 4097, 3)], device=source.device)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    prev_mode = torch.cuda.get_sync_debug_mode()
    cases = (
        [(0, 4096, 16)],
        [(16, 4112, 512), (1024, 5120, 2048)],
        [(3, 4099, 1)],
        [(7, 4103, 3), (16, 5121, 33)],
        [(0, 4096, 4096)],
        [],
    )
    with assert_no_cute_compile():
        for idx, ranges in enumerate(cases):
            torch.cuda.set_sync_debug_mode("error")
            try:
                with torch.cuda.stream(stream):
                    if idx == 0:
                        torch.cuda._sleep(10_000_000)
                    host.copy_(source, non_blocking=True)
                    copy_byte_ranges(host, ranges, device=source.device)
                    seen.copy_(host, non_blocking=True)
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
            stream.synchronize()
            expected = source.cpu()
            for src, dst, size in ranges:
                expected[dst : dst + size] = expected[src : src + size].clone()
            assert torch.equal(seen.cpu(), expected)
            assert torch.equal(host, expected)


def test_copy_range_placement_and_validation():
    assert not supports_host_byte_ops("cpu")
    assert supports_host_byte_ops("cuda")

    cpu = torch.arange(32, dtype=torch.uint8)
    copy_byte_ranges(cpu, [(0, 16, 8)], device="cpu")
    assert cpu[16:24].tolist() == list(range(8))

    with pytest.raises(ValueError, match="pinned host"):
        copy_byte_ranges(cpu, [(0, 16, 8)], device="cuda")

    pinned = torch.arange(32, dtype=torch.uint8).pin_memory()
    for bad in ([(-1, 8, 4)], [(0, -1, 4)], [(0, 8, 0)], [(28, 0, 8)], [(0, 28, 8)]):
        with pytest.raises(ValueError, match="within backing"):
            copy_byte_ranges(pinned, bad, device="cuda")

    with pytest.raises(ValueError, match="contiguous uint8"):
        copy_byte_ranges(pinned[::2], [(0, 8, 4)], device="cuda")

    with pytest.raises(ValueError, match="non-overlapping destinations"):
        copy_byte_ranges(pinned, [(0, 16, 8), (8, 20, 8)], device="cuda")

    with pytest.raises(ValueError, match="overlap sources and destinations"):
        copy_byte_ranges(pinned, [(0, 16, 8), (16, 24, 8)], device="cuda")

    with pytest.raises(ValueError, match="overlap sources and destinations"):
        copy_byte_ranges(pinned, [(4, 8, 8)], device="cuda")

    device = torch.arange(32, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="host storage"):
        copy_byte_ranges(device, [(0, 16, 8)], device=device.device)


def test_host_copy_metadata_is_not_captured_as_temporary_cpu_storage():
    host = torch.arange(64, dtype=torch.uint8).pin_memory()
    copy_byte_ranges(host, [(0, 32, 16)], device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        with pytest.raises(RuntimeError, match="outside CUDA graph capture"):
            copy_byte_ranges(host, [(0, 32, 16)], device="cuda")


def test_host_copy_large_and_multi_wave_shared_source():
    # Multi-wave chain + shared source within one wave.
    multi = _make_pattern(1024, seed=303)
    orig = multi.clone()
    copy_byte_ranges(multi, [(256, 512, 256)], device="cuda")
    copy_byte_ranges(multi, [(0, 256, 256), (0, 768, 256)], device="cuda")
    torch.cuda.synchronize()
    assert torch.equal(multi[512:768], orig[256:512])
    assert torch.equal(multi[256:512], orig[0:256])
    assert torch.equal(multi[768:1024], orig[0:256])

    # Large wave exceeding 1024 ranges exercises bounded CTA tiling.
    chunk, n = 4096, 1024
    host = _make_pattern((n + 1) * chunk, seed=404)
    ranges = [(0, (i + 1) * chunk, chunk) for i in range(n)]
    copy_byte_ranges(host, ranges, device="cuda")
    torch.cuda.synchronize()
    assert torch.equal(host[chunk : 2 * chunk], host[:chunk])
    assert torch.equal(host[n * chunk : (n + 1) * chunk], host[:chunk])


def test_host_copy_int64_offsets_past_int32_for_vec16_and_byte():
    """64-bit byte addressing must hold past 2**31 for both Uint128 and Uint8."""
    far = 1 << 31
    backing = torch.empty(far + 4096, dtype=torch.uint8, pin_memory=True)
    assert backing.data_ptr() % 16 == 0
    try:
        backing[0:2048].fill_(0xA5)
        backing[far - 256 : far + 4096].fill_(0x5A)
        src_vec = torch.arange(1, 513, dtype=torch.int64).remainder(251).to(torch.uint8)
        src_byte = (
            torch.arange(17, 154, dtype=torch.int64).remainder(251).to(torch.uint8)
        )
        backing[64:576].copy_(src_vec)
        backing[far + 1024 : far + 1536].copy_(src_vec.flip(0))
        backing[1027:1164].copy_(src_byte)
        backing[far + 2051 : far + 2188].copy_(src_byte.flip(0))
        copy_byte_ranges(
            backing, [(64, far + 128, 512), (far + 1024, 1280, 512)], device="cuda"
        )
        copy_byte_ranges(
            backing, [(1027, far + 3003, 137), (far + 2051, 1803, 137)], device="cuda"
        )
        torch.cuda.synchronize()
        assert torch.equal(backing[far + 128 : far + 640], src_vec)
        assert torch.equal(backing[1280:1792], src_vec.flip(0))
        assert torch.equal(backing[far + 3003 : far + 3140], src_byte)
        assert torch.equal(backing[1803:1940], src_byte.flip(0))
        for sentinel in (far + 127, far + 640, far + 3002, far + 3140):
            assert backing[sentinel].item() == 0x5A
    finally:
        del backing
