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

"""Persistent decode buffers must not pin ordinary CUDA allocator segments."""

import gc
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import torch


def _decode(batch, *, enable_pdl):
    from tokenspeed_kernel.ops.attention.gdn._flashinfer.adapter import (
        gated_delta_rule_decode_pretranspose,
    )

    torch.manual_seed(123)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(batch, 1, 16, 128, **options)
    k = torch.randn_like(q)
    v = torch.randn(batch, 1, 32, 128, **options)
    state = torch.zeros(batch, 32, 128, 128, device="cuda", dtype=torch.float32)
    indices = torch.arange(batch, device="cuda", dtype=torch.int32)
    out, _ = gated_delta_rule_decode_pretranspose(
        # Auto dispatch may skip FlashInfer's cached pretranspose indices.
        backend="flashinfer",
        enable_pdl=enable_pdl,
        q=q,
        k=k,
        v=v,
        state=None,
        A_log=torch.zeros(32, device="cuda"),
        dt_bias=torch.zeros(32, device="cuda"),
        a=torch.randn(batch, 1, 32, **options),
        b=torch.randn(batch, 1, 32, **options),
        scale=128**-0.5,
        use_qk_l2norm=True,
        initial_state=state,
        initial_state_indices=indices,
        output_state_indices=indices,
    )
    return out.cpu(), state.cpu()


def _check_release():
    from tokenspeed_kernel.ops.attention.mha.flashinfer import (
        _kv_counter_buffer,
        _mha_workspace,
    )
    from tokenspeed_kernel.thirdparty.cuda.cublaslt_fp4_gemm import _device_buffers
    from tokenspeed_kernel.workspace import register_workspace_region
    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    register_workspace_region(
        partial(saver.region, tag="weights", enable_cpu_backup=True)
    )
    device = torch.device("cuda", torch.cuda.current_device())
    counter = _kv_counter_buffer(device, 4, 32)
    assert counter is not None
    buffers = [_mha_workspace(device), counter, *_device_buffers(device)]
    # Exercise restoration of nonzero data in addition to zeroed semaphores.
    for i, tensor in enumerate(buffers):
        tensor.fill_(i + 1)
    pointers = [tensor.data_ptr() for tensor in buffers]
    for batch in (1, 4):
        references = [_decode(batch, enable_pdl=mode) for mode in (False, True)]
        gc.collect()
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == device.index
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        assert [tensor.data_ptr() for tensor in buffers] == pointers
        for i, tensor in enumerate(buffers):
            assert torch.all(tensor == i + 1)
        for mode, expected in zip((False, True), references, strict=True):
            torch.testing.assert_close(
                _decode(batch, enable_pdl=mode), expected, rtol=0, atol=0
            )


def test_persistent_decode_workspace():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA GPU required")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Blackwell GDN and NVFP4")
    memory_saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"import runpy; runpy.run_path({str(path)!r})['_check_release']()",
            ],
            check=True,
            timeout=600,
        )
