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

"""Decode graph replay must read fresh inputs on every invocation."""

import pytest
import torch
from tokenspeed_kernel.numerics.torch.layernorm import torch_rmsnorm
from tokenspeed_kernel.ops.attention.gdn import gdn_chain_verify, gdn_decode_mtp
from tokenspeed_kernel.ops.attention.qsa import qsa_sparse_attention
from tokenspeed_kernel.ops.layernorm import rmsnorm
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA graph support"
)


@pytest.mark.parametrize("with_residual", [False, True])
def test_public_rmsnorm_cuda_graph_replays(with_residual: bool, device: str) -> None:
    platform = current_platform()
    if not (platform.is_nvidia or platform.is_amd or platform.is_ppu):
        pytest.skip("requires NVIDIA, AMD or PPU")
    x = torch.randn(7, 2560, device=device, dtype=torch.bfloat16)
    weight = torch.randn(2560, device=device, dtype=torch.bfloat16)
    residual = torch.randn_like(x) if with_residual else None
    rmsnorm(x, weight, 1e-6, residual=residual)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = rmsnorm(x, weight, 1e-6, residual=residual)

    for _ in range(2):
        x.copy_(torch.randn_like(x))
        if residual is not None:
            residual.copy_(torch.randn_like(residual))
        expected = torch_rmsnorm(x, weight, 1e-6, residual)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_triton_qsa_sparse_attention_graph_refreshes_queries_and_slots(cache_dtype):
    from ops.attention import test_qsa_sparse_attention_triton as qsa

    q, k_cache, v_cache, selected = qsa._inputs(3, 12, 1, cache_dtype)

    def forward():
        return qsa_sparse_attention(
            q,
            k_cache,
            v_cache,
            selected,
            scale=256**-0.5,
            max_seqlen_q=1,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
            override=None,
            solution="triton",
            sparse_metadata=None,
        )

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward()
    for all_padding in (False, True, False):
        q.normal_()
        selected.random_(2, qsa._SLOTS)
        selected[:, 7] = 0
        selected[-1] = -1
        if all_padding:
            selected.fill_(-1)
        graph.replay()
        expected = qsa._reference(q, k_cache, v_cache, selected, 256**-0.5)
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("T", [3, 13])
@pytest.mark.parametrize("run", [gdn_chain_verify, gdn_decode_mtp])
def test_gdn_graph_refreshes_strided_queries_and_state_indices(device, T, run, require):
    from ops.test_attention_gdn import _make_decode_inputs

    require("attention", "gdn_chain_verify", "triton", torch.bfloat16, "q")
    q, k, v, a, b, A_log, dt_bias, pool = _make_decode_inputs(
        device=device, dtype=torch.bfloat16, T=T, batch=5, num_v_heads=12, pool_size=5
    )
    a, b = a.bfloat16(), b.bfloat16()
    indices = torch.arange(5, device=device, dtype=torch.int32)
    dense = dict(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=pool,
        initial_state_indices=indices,
        scale=None,
        use_qk_l2norm=True,
        num_householder=1,
        decay_lower_bound=None,
    )
    # Pad projection rows and state pages, and put gates at an odd column offset.
    rows = [tensor.flatten(2) for tensor in (q, k, v)]
    packed = torch.nn.functional.pad(torch.cat(rows, -1), (0, 64))
    q_view, k_view, v_view, _ = packed.split([row.size(-1) for row in rows] + [64], -1)
    gates = torch.nn.functional.pad(torch.cat((a, b), -1), (3, 0))
    pages = torch.nn.functional.pad(pool.flatten(1), (0, 128), value=123.0)
    a_view, b_view = gates[..., 3:].chunk(2, -1)
    strided = dict(
        dense,
        q=q_view.view_as(q),
        k=k_view.view_as(k),
        v=v_view.view_as(v),
        a=a_view,
        b=b_view,
        initial_state=pages[:, :-128].view_as(pool),
    )
    options = {}
    if run is gdn_decode_mtp:
        options = dict(tree_ancestors=None, pending_replay=None, solution="triton")
    run(**strided, **options)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(**strided, **options)
    strided["q"].neg_()
    q.neg_()
    indices.copy_(indices.roll(1))
    expected = run(**dense, **options)
    graph.replay()
    assert torch.equal(actual, expected)
    if run is gdn_chain_verify:
        # A solution-wide override must keep accepting ordinary chains.
        overridden = gdn_decode_mtp(
            **dense, tree_ancestors=None, pending_replay=None, override="triton"
        )
        assert torch.equal(overridden, expected)
    assert torch.equal(strided["initial_state"], pool)
    assert torch.all(pages[:, -128:] == 123.0)
