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

"""Contract and parity tests for Ascend DFlash KV scatter, SwiGLU, and SHMEM helpers."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def _dflash_ops():
    return pytest.importorskip("tokenspeed_kernel_npu.ops.dflash")


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_npu_dflash_kv_scatter_parity() -> None:
    ops = _dflash_ops()
    if not ops.is_dflash_op_available_npu("npu_dflash_kv_scatter"):
        pytest.skip("custom::npu_dflash_kv_scatter not available in flash_ops")
    from tokenspeed.runtime.execution.drafter._dflash_fused_kv import (
        _get_kv_buffer_ptrs,
        forget_kv_buffer_ptrs,
    )

    device = torch.device("npu", 0)
    torch.manual_seed(123)
    total_ctx, n_layers, num_kv_heads, head_dim, pages, page_size = (
        32,
        6,
        4,
        128,
        16,
        128,
    )
    kv_size = num_kv_heads * head_dim
    proj = torch.randn(
        total_ctx, n_layers, 2 * kv_size, dtype=torch.bfloat16, device=device
    )
    w = torch.randn(n_layers, head_dim, dtype=torch.bfloat16, device=device)
    eps = torch.full((n_layers,), 1e-6, dtype=torch.float32, device=device)
    cos_sin = torch.randn(512, head_dim, dtype=torch.float32, device=device)
    pos = torch.randint(0, 512, (total_ctx,), dtype=torch.int64, device=device)
    locs = torch.randperm(pages * page_size, dtype=torch.int64, device=device)[
        :total_ctx
    ]

    k_buf = [
        torch.zeros(
            (pages, page_size, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in range(n_layers)
    ]
    v_buf = [torch.zeros_like(t) for t in k_buf]
    forget_kv_buffer_ptrs()
    kp, vp, geom = _get_kv_buffer_ptrs(k_buf, v_buf)
    ops.dflash_kv_scatter_npu(
        proj,
        w,
        eps,
        cos_sin,
        pos,
        locs,
        kp,
        vp,
        geom,
        num_kv_heads,
        head_dim,
        head_dim,
        k_buf[0].dtype,
    )
    torch.npu.synchronize()

    proj_c, w_c, cs_c = proj.cpu(), w.cpu().float(), cos_sin.cpu().float()
    total_1ulp = 0
    for i in range(total_ctx):
        slot, p = int(locs[i]), int(pos[i])
        pg, row = slot // page_size, slot % page_size
        cos, sin = cs_c[p, :64].unsqueeze(0), cs_c[p, 64:128].unsqueeze(0)
        for lid in range(n_layers):
            k_raw = proj_c[i, lid, :kv_size].view(num_kv_heads, head_dim).float()
            v_raw = proj_c[i, lid, kv_size : 2 * kv_size].view(num_kv_heads, head_dim)
            assert torch.equal(v_buf[lid][pg, row].cpu(), v_raw)
            s = k_raw * k_raw
            for step in (64, 32, 16, 8, 4, 2, 1):
                s = s[:, :step] + s[:, step : 2 * step]
            inv_rms = 1.0 / torch.sqrt(s * (1.0 / head_dim) + 1e-6)
            kn = (k_raw * inv_rms) * w_c[lid].unsqueeze(0)
            k0, k1 = kn[:, :64].clone(), kn[:, 64:].clone()
            kn[:, :64], kn[:, 64:] = k0 * cos - k1 * sin, k1 * cos + k0 * sin
            got_k = k_buf[lid][pg, row].cpu()
            exp_k = kn.to(torch.bfloat16)
            ulp_diff = (
                got_k.view(torch.uint16).to(torch.int32)
                - exp_k.view(torch.uint16).to(torch.int32)
            ).abs()
            assert int(ulp_diff.max().item()) <= 1
            total_1ulp += int((ulp_diff == 1).sum().item())
    # Allow at most rare 1-BF16-ULP flips when FP32 Div(1, Sqrt) lands on an exact 0x8000 tie.
    assert total_1ulp <= 4


def test_dflash_swiglu_npu_parity() -> None:
    ops = _dflash_ops()
    use_npu = _HAS_NPU and ops.is_dflash_op_available_npu("npu_dflash_swiglu")
    device = "npu" if use_npu else "cpu"
    torch.manual_seed(7)
    gate_up = torch.randn(16, 256, dtype=torch.bfloat16, device=device)
    out = torch.empty(16, 128, dtype=torch.bfloat16, device=device)
    got = ops.dflash_swiglu_npu(gate_up, out=out)
    assert got.data_ptr() == out.data_ptr()
    g, u = gate_up.cpu().float().chunk(2, dim=-1)
    expected = (F.silu(g) * u).to(torch.bfloat16)
    torch.testing.assert_close(got.cpu(), expected, atol=2e-2, rtol=2e-2)


def test_supports_dflash_kv_scatter_npu_contract(monkeypatch) -> None:
    ops = _dflash_ops()
    assert ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=128,
    )
    assert ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.float16,
        cache_dtype=torch.float16,
        head_dim=512,
        rotary_dim=0,
    )
    monkeypatch.setattr(ops, "_resolve_custom_op", lambda _name: None)
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=128,
        require_op=True,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.float16,
        head_dim=128,
        rotary_dim=128,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.float32,
        cache_dtype=torch.float32,
        head_dim=128,
        rotary_dim=128,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=514,
        rotary_dim=128,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=130,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=-2,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=63,
    )


def test_try_create_dflash_shmem_tp_owner_returns_none_when_unavailable(
    monkeypatch,
) -> None:
    ops = _dflash_ops()
    monkeypatch.setattr(ops, "_resolve_custom_op", lambda _name: None)
    assert (
        ops.try_create_dflash_shmem_tp_owner(
            tp_rank=0,
            tp_size=8,
            group=None,
            max_tokens=128,
            hidden_size=4096,
        )
        is None
    )
