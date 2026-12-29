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

"""Check peak allocation and release/resume for Petit's packed expert weights."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("requires an AMD CDNA4 GPU", allow_module_level=True)


def _pack_and_check_peak(parts: int) -> tuple[torch.Tensor, torch.Tensor]:
    from tokenspeed_kernel.ops.moe.gluon import _import_petit_kernel

    petit = _import_petit_kernel()
    # Gate and up need separate row padding. Down needs column padding.
    n, k = (2304, 5120) if parts == 2 else (5120, 2304)
    weight = torch.randint(
        256, (2, parts * n, k // 2), device="cuda", dtype=torch.uint8
    )
    scales = torch.randint(
        256, (2, parts * n, k // 32), device="cuda", dtype=torch.uint8
    )
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    packed = petit.repack_padded_native_mxfp4(
        weight, scales, rows=max(n, 2560), columns=max(k, 2560), parts=parts
    )
    # Allow the scale temporary but never a full second padded weight.
    assert torch.cuda.max_memory_allocated() - before < 2 * packed[0].nbytes
    return packed


@pytest.mark.parametrize("parts", [1, 2])
def test_petit_pack_peak_allocation(parts: int) -> None:
    _pack_and_check_peak(parts)


def _check_weight_pool() -> None:
    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        packed = (*_pack_and_check_peak(2), *_pack_and_check_peak(1))

    saved = [(t.data_ptr(), t.cpu()) for t in packed]
    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        for tensor, (_, contents) in zip(packed, saved, strict=True):
            backup = saver.get_cpu_backup(tensor)
            assert backup is not None and torch.equal(backup, contents)
        saver.resume(tag="weights")
        for tensor, (address, contents) in zip(packed, saved, strict=True):
            assert tensor.data_ptr() == address
            torch.testing.assert_close(tensor.cpu(), contents, rtol=0, atol=0)


def test_petit_pack_stays_in_weights_region() -> None:
    torch_memory_saver = pytest.importorskip("torch_memory_saver")
    # Install the allocator hook before torch loads in a clean process.
    source = (
        "import sys, runpy; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[4])!r}); "
        f"runpy.run_path({__file__!r})['_check_weight_pool']()"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=120)
