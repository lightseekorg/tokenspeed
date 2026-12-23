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

"""Tests for MLA projection layout and capability dispatch."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.mla import (
    torch_mla_value_projection,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")

BATCH, HEADS, LATENT, VALUE = 1, 16, 512, 128


def _ref(attention, weight, gate=None):
    return torch_mla_value_projection(attention, weight, gate)


def _inputs(dev="cuda"):
    torch.manual_seed(0)
    attention = torch.randn(BATCH, HEADS, LATENT, device=dev, dtype=torch.bfloat16)
    weight = torch.randn(HEADS, LATENT, VALUE, device=dev, dtype=torch.bfloat16)
    return attention, weight


def test_strided_weight_gives_the_same_answer_as_contiguous():
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    attention, weight = _inputs()
    strided = weight.transpose(1, 2).contiguous().transpose(1, 2)
    assert not strided.is_contiguous(), "test needs a genuinely strided weight"

    out_c = torch.empty(BATCH, HEADS * VALUE, device="cuda", dtype=torch.bfloat16)
    out_s = torch.empty_like(out_c)
    mla_project_value(attention, weight.contiguous(), out=out_c)
    mla_project_value(attention, strided, out=out_s)

    torch.testing.assert_close(out_s.float(), out_c.float(), rtol=2e-2, atol=2e-2)


def test_matches_reference_math():
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    attention, weight = _inputs()
    out = torch.empty(BATCH, HEADS * VALUE, device="cuda", dtype=torch.bfloat16)
    mla_project_value(attention, weight, out=out)
    torch.testing.assert_close(
        out.float(), _ref(attention, weight), rtol=3e-2, atol=3e-2
    )


def test_gate_is_applied_with_a_strided_weight():
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    attention, weight = _inputs()
    strided = weight.transpose(1, 2).contiguous().transpose(1, 2)
    gate = torch.randn(BATCH, HEADS * VALUE, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(BATCH, HEADS * VALUE, device="cuda", dtype=torch.bfloat16)
    mla_project_value(attention, strided, gate=gate, out=out)
    torch.testing.assert_close(
        out.float(), _ref(attention, weight, gate), rtol=3e-2, atol=3e-2
    )


def test_caller_does_not_need_a_vendor_branch():
    import inspect

    from tokenspeed.runtime.models import deepseek_v3

    src = inspect.getsource(deepseek_v3.DeepseekV3AttentionMLA)
    assert (
        "w_vc.contiguous() if _is_amd" not in src
    ), "the vendor-specific layout fix-up is back in the model; dispatch owns it"


def test_fused_mla_kv_write_is_not_amd_only():
    from tokenspeed_kernel.registry import KernelRegistry

    spec = KernelRegistry.get().get_by_name("triton_mla_prologue")
    assert {"amd", "nvidia"} <= spec.capability.vendors


def test_model_no_longer_vendor_gates_the_fused_kv_write():
    import inspect

    from tokenspeed.runtime.models import deepseek_v3

    src = inspect.getsource(deepseek_v3.DeepseekV3AttentionMLA)
    assert (
        "_is_amd and self.attention_backend" not in src
    ), "the fused KV write is gated on vendor again; the registry decides this"


def test_weight_layout_matches_what_the_kernel_wants():
    import torch
    from tokenspeed_kernel.ops.attention.mla import (
        mla_project_value_prefers_contiguous_weight,
    )

    from tokenspeed.runtime.models.deepseek_v3 import _prepare_mla_kv_b_proj_weights

    class _Attn:
        qk_nope_head_dim = 128
        v_head_dim = 128
        # First build: nothing to copy into (see bind_or_copy).
        w_kc = None
        w_vc = None

    heads, latent = 16, 512
    w = torch.randn(
        heads * (_Attn.qk_nope_head_dim + _Attn.v_head_dim),
        latent,
        device="cuda",
        dtype=torch.bfloat16,
    )
    w_kc, w_vc = _prepare_mla_kv_b_proj_weights(w, _Attn())

    assert w_vc.shape == (heads, latent, _Attn.v_head_dim)
    wants_contiguous = mla_project_value_prefers_contiguous_weight(
        dtype=torch.bfloat16, heads=heads, latent_dim=latent, value_dim=_Attn.v_head_dim
    )
    assert w_vc.is_contiguous() == wants_contiguous, (
        f"prepared layout disagrees with the kernel's stated preference "
        f"(contiguous={w_vc.is_contiguous()}, wanted={wants_contiguous})"
    )


@pytest.mark.parametrize("heads", [12, 16])
def test_k_major_absorbed_weights_keep_values(heads):
    from tokenspeed.runtime.models.deepseek_v3 import _prepare_mla_kv_b_proj_weights

    class _Attn:
        qk_nope_head_dim = 128
        v_head_dim = 128
        w_kc = None
        w_vc = None

    class _KMajorAttn(_Attn):
        absorbed_weights_k_major = True

    w = torch.randn(heads * 256, LATENT, device="cuda", dtype=torch.bfloat16)
    w_kc, w_vc = _prepare_mla_kv_b_proj_weights(w, _Attn())
    k_major_kc, k_major_vc = _prepare_mla_kv_b_proj_weights(w, _KMajorAttn())

    # Both bmm operands (w_kc and w_vc transposed) keep the reduction dim innermost.
    assert k_major_kc.transpose(1, 2).is_contiguous()
    assert k_major_vc.transpose(1, 2).is_contiguous()
    assert torch.equal(k_major_kc, w_kc)
    assert torch.equal(k_major_vc, w_vc)


def test_model_has_no_vendor_branches_left():
    import pathlib

    import tokenspeed.runtime.models.deepseek_v3 as m

    src = pathlib.Path(m.__file__).read_text()
    assert "_is_amd" not in src, "a vendor branch came back into deepseek_v3"
