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

"""NVFP4 load conversion against independent dequantization and MXFP8 quantization."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.quantization import nvfp4_to_mxfp8, quantize_mxfp8
from tokenspeed_kernel.ops.quantization.triton import _nvfp4_to_mxfp8_kernel
from utils import assert_no_triton_compile


def _inputs(experts: int, rows: int, columns: int, shards: int, device: str):
    generator = torch.Generator(device=device).manual_seed(9182)
    packed = torch.randint(
        0,
        256,
        (experts, rows, columns // 2),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    scales = (
        torch.rand(experts, rows, columns // 16, device=device, generator=generator) * 2
    ).to(torch.float8_e4m3fn)
    global_scales = (
        torch.arange(
            1, experts * shards + 1, device=device, dtype=torch.float32
        ).reshape(experts, shards)
        * 0.03125
    )
    return packed, scales, global_scales


def _dequantize(packed, scales, global_scales):
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float32,
    )
    low = values[(packed & 15).long()]
    high = values[(packed >> 4).long()]
    decoded = torch.stack((low, high), dim=-1).flatten(-2)
    globals_by_row = global_scales.repeat_interleave(
        packed.shape[1] // global_scales.shape[1], dim=1
    )
    scale = scales.float() * globals_by_row[..., None]
    return (decoded * scale.repeat_interleave(16, dim=-1)).bfloat16()


@pytest.mark.parametrize(
    "experts,rows,columns,shards",
    [
        (1, 6, 32, 2),
        (3, 14, 96, 2),
        (5, 9, 64, 1),
        (2, 1536, 6144, 2),
        (2, 6144, 768, 1),
        (2, 768, 6144, 2),
        (2, 6144, 384, 1),
    ],
)
def test_matches_staged_conversion(device, experts, rows, columns, shards):
    inputs = _inputs(experts, rows, columns, shards, device)
    expected, expected_scales = quantize_mxfp8(_dequantize(*inputs), solution="triton")
    output, scales = nvfp4_to_mxfp8(*inputs, solution="triton")
    torch.testing.assert_close(output.float(), expected.float(), atol=0, rtol=0)
    torch.testing.assert_close(
        scales, expected_scales.view(torch.uint8), atol=0, rtol=0
    )


def test_zero_blocks_and_distinct_gate_up_scales(device):
    packed, scales, globals_ = _inputs(2, 8, 64, 2, device)
    # Identical payloads and block scales must still retain different global scales.
    packed.fill_(0x71)
    scales.fill_(1)
    scales[:, 0].zero_()
    globals_.copy_(torch.tensor([[0.125, 4.0], [2.0, 0.0625]], device=device))
    output, output_scales = nvfp4_to_mxfp8(packed, scales, globals_, solution="triton")
    expected, expected_scales = quantize_mxfp8(
        _dequantize(packed, scales, globals_), solution="triton"
    )
    torch.testing.assert_close(output.float(), expected.float(), atol=0, rtol=0)
    torch.testing.assert_close(
        output_scales, expected_scales.view(torch.uint8), atol=0, rtol=0
    )
    assert torch.count_nonzero(output_scales[:, 0]) == 0
    assert torch.count_nonzero(output[:, 0].float()) == 0
    assert not torch.equal(output_scales[:, 1], output_scales[:, 5])


def test_row_count_does_not_recompile(device):
    # Shape-derived scalar parameters must stay runtime values.
    first = _inputs(2, 8, 64, 2, device)
    second = _inputs(3, 18, 64, 2, device)
    nvfp4_to_mxfp8(*first, solution="triton")
    with assert_no_triton_compile(_nvfp4_to_mxfp8_kernel):
        nvfp4_to_mxfp8(*second, solution="triton")


@pytest.mark.parametrize("invalid", ["columns", "global_dtype", "shards", "strided"])
def test_invalid_storage_rejected(device, invalid):
    packed, scales, globals_ = _inputs(2, 6, 64, 2, device)
    if invalid == "columns":
        packed = packed[..., :24].contiguous()
    elif invalid == "global_dtype":
        globals_ = globals_.half()
    elif invalid == "shards":
        globals_ = torch.ones(2, 4, device=device)
    else:
        packed = packed[:, ::2]
    with pytest.raises(ValueError, match="canonical NVFP4"):
        nvfp4_to_mxfp8(packed, scales, globals_, solution="triton")


def test_output_offset_above_int32(device):
    # Allocate a large address range but only initialize and touch its last row.
    columns = 2048
    rows = (2**31 // columns) + 1
    packed = torch.empty((1, rows, columns // 2), device=device, dtype=torch.uint8)
    block_scales = torch.empty(
        (1, rows, columns // 16), device=device, dtype=torch.float8_e4m3fn
    )
    globals_ = torch.ones((1, 1), device=device)
    output = torch.empty((1, rows, columns), device=device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((1, rows, columns // 32), device=device, dtype=torch.uint8)
    packed[:, -1].fill_(0x22)
    block_scales[:, -1].fill_(1.0)
    _nvfp4_to_mxfp8_kernel[(1, columns // 32)](
        packed,
        block_scales,
        globals_,
        output,
        scales,
        rows,
        row_start=rows - 1,
        K=columns,
        SHARDS=1,
        num_warps=1,
        enable_fp_fusion=False,
    )
    torch.testing.assert_close(
        output[:, -1].float(),
        torch.full((1, columns), 256.0, device=device),
        rtol=0,
        atol=0,
    )
    assert torch.all(scales[:, -1] == 119)


def _check_release_resume(warmup):
    import gc
    from pathlib import Path

    from torch_memory_saver import TorchMemorySaver

    torch.cuda.init()
    print(
        "Loaded HIP libraries:",
        sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "libamdhip64" in line or "libhsa-runtime64" in line
            }
        ),
        flush=True,
    )
    if warmup:
        temporary = _inputs(3, 18, 64, 2, "cuda")
        nvfp4_to_mxfp8(*temporary, solution="triton")
        torch.cuda.synchronize()
        del temporary
        torch.cuda.empty_cache()
    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        inputs = _inputs(3, 18, 64, 2, "cuda")
        output, scales = nvfp4_to_mxfp8(*inputs, solution="triton")
    tensors = (*inputs, output, scales)
    pointers = [tensor.data_ptr() for tensor in tensors]
    snapshots = [tensor.cpu() for tensor in tensors]
    for _ in range(3):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume(tag="weights")
        for tensor, pointer, snapshot in zip(tensors, pointers, snapshots):
            assert tensor.data_ptr() == pointer
            torch.testing.assert_close(
                tensor.cpu().float(), snapshot.float(), atol=0, rtol=0
            )
        actual, actual_scales = nvfp4_to_mxfp8(*inputs, solution="triton")
        torch.testing.assert_close(actual.float(), output.float(), atol=0, rtol=0)
        torch.testing.assert_close(actual_scales, scales, atol=0, rtol=0)
        del actual, actual_scales


@pytest.mark.parametrize("warmup", [False, True])
def test_release_resume(warmup):
    import subprocess
    import sys
    from pathlib import Path

    torch_memory_saver = pytest.importorskip("torch_memory_saver")

    source = (
        "import sys, runpy; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
        f"runpy.run_path({__file__!r})['_check_release_resume']({warmup!r})"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=180)
