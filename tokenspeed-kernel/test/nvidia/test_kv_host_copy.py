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

from unittest.mock import patch

import pytest
import torch
from utils import is_nvidia

if not is_nvidia():
    pytest.skip("NVIDIA GPU required", allow_module_level=True)

from cutlass import cute  # noqa: E402
from tokenspeed_kernel.ops.kvcache import copy_byte_ranges  # noqa: E402


def _make_pattern(size: int, seed: int = 17) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (size,), dtype=torch.uint8, generator=gen).pin_memory()


@pytest.mark.parametrize("extra_ranges", [0, 60])
def test_host_copy_vec16_aligned_preserves_neighbors(extra_ranges):
    total = 2 * 1024 * 1024
    base = _make_pattern(total, seed=101)
    assert base.data_ptr() % 16 == 0
    # 16-byte aligned src, dst, and size -> Uint128 vectorized kernel path.
    ranges = [
        (0, 524288, 16),
        (64, 524352, 27648),
        (32768, 600000, 73728),
        (131072, 1048576, 262144),
    ]
    ranges.extend((400000 + i * 32, 1600000 + i * 32, 16) for i in range(extra_ranges))
    expected = base.clone()
    for src, dst, size in ranges:
        expected[dst : dst + size] = base[src : src + size]

    copy_byte_ranges(base, ranges, device="cuda")
    torch.cuda.synchronize()
    assert torch.equal(base, expected)


@pytest.mark.parametrize("extra_ranges", [0, 60])
def test_host_copy_unaligned_byte_fallback_preserves_neighbors_and_storage_offset(
    extra_ranges,
):
    base = _make_pattern(2_000_000, seed=202)
    view = base[5:-13]
    ranges = [
        (3, 500003, 7),
        (31, 500101, 27649),
        (30003, 600007, 73729),
        (110001, 1100003, 262145),
    ]
    ranges.extend((400001 + i * 16, 1500001 + i * 16, 3) for i in range(extra_ranges))
    expected = base.clone()
    for src, dst, size in ranges:
        expected[5 + dst : 5 + dst + size] = base[5 + src : 5 + src + size]

    copy_byte_ranges(view, ranges, device="cuda")
    torch.cuda.synchronize()
    assert torch.equal(base, expected)


def test_host_copy_orders_write_copy_and_read_on_side_stream_without_recompile():
    host = torch.empty(8192, dtype=torch.uint8, pin_memory=True)
    source = torch.arange(8192, dtype=torch.int64).remainder(251).to(torch.uint8).cuda()
    seen = torch.empty_like(source)
    # Warm both Uint128 (aligned) and Uint8 (unaligned) variants before patching compile.
    copy_byte_ranges(host, [(0, 4096, 16)], device=source.device)
    copy_byte_ranges(host, [(1, 4097, 3)], device=source.device)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    prev_mode = torch.cuda.get_sync_debug_mode()
    with patch.object(cute, "compile", wraps=cute.compile) as compile_call:
        for ranges in (
            [(0, 4096, 16)],
            [(16, 4112, 512), (1024, 5120, 2048)],
            [(3, 4099, 1)],
            [(7, 4103, 3), (16, 5121, 33)],
            [(0, 4096, 4096)],
            [],
        ):
            torch.cuda.set_sync_debug_mode("error")
            try:
                with torch.cuda.stream(stream):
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
    assert compile_call.call_count == 0


def test_host_copy_multi_wave_and_shared_source():
    host = _make_pattern(4096, seed=303)
    orig = host.clone()

    # Wave 1: block 1 (256..512) -> block 2 (512..768)
    # Wave 2: block 0 (0..256)   -> block 1 (256..512) and block 3 (768..1024) (shared src)
    copy_byte_ranges(host, [(256, 512, 256)], device="cuda")
    copy_byte_ranges(host, [(0, 256, 256), (0, 768, 256)], device="cuda")
    torch.cuda.synchronize()

    assert torch.equal(host[512:768], orig[256:512])
    assert torch.equal(host[256:512], orig[0:256])
    assert torch.equal(host[768:1024], orig[0:256])
    assert torch.equal(host[0:256], orig[0:256])


def test_copy_range_placement_and_validation():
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
    copy_byte_ranges(device, [(0, 16, 8)], device=device.device)
    assert device[16:24].cpu().tolist() == list(range(8))


def test_host_copy_metadata_is_not_captured_as_temporary_cpu_storage():
    host = torch.arange(64, dtype=torch.uint8).pin_memory()
    copy_byte_ranges(host, [(0, 32, 16)], device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        with pytest.raises(RuntimeError, match="outside CUDA graph capture"):
            copy_byte_ranges(host, [(0, 32, 16)], device="cuda")


def test_host_copy_large_wave_bounds_cta_tiles():
    from tokenspeed_kernel.ops.kvcache import cute_dsl as cute_dsl_module

    # 1024 disjoint 4 KiB copies -> tiles == max(1, cdiv(1024, 1024)) == 1, not 32.
    chunk = 4096
    n = 1024
    host = _make_pattern((n + 1) * chunk, seed=404)
    ranges = [(0, (i + 1) * chunk, chunk) for i in range(n)]
    captured_tiles: list[int] = []
    orig_launch = cute_dsl_module._launch

    def _spy_launch(key, factory, args, device):
        captured_tiles.append(int(args[3]))
        return orig_launch(key, factory, args, device)

    with patch.object(cute_dsl_module, "_launch", side_effect=_spy_launch):
        copy_byte_ranges(host, ranges, device="cuda")
    torch.cuda.synchronize()
    assert captured_tiles == [1]
    assert torch.equal(host[chunk : 2 * chunk], host[:chunk])
    assert torch.equal(host[n * chunk : (n + 1) * chunk], host[:chunk])
