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

"""Correctness, compilation-guard, and int64-offset tests for GDP linear attention."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention.gdn import (
    GdnStateCheckpoints,
    gdn_chunk_prefill,
    gdn_decode_mtp,
    gdn_decode_step,
    gdn_replay_commit,
    gdn_replay_commit_supported,
    validate_replay_commit_setup,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_o import (
    chunk_fwd_kernel_o_gdp,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd_kernel,
)
from tokenspeed_kernel.ops.attention.gdn._triton.cumsum import (
    chunk_local_cumsum_scalar_kernel,
)
from tokenspeed_kernel.ops.attention.gdn._triton.index import (
    clear_chunk_plan_cache,
    prepare_chunk_indices,
    prepare_scaled_cu_seqlens,
)
from tokenspeed_kernel.ops.attention.gdn._triton.l2norm import l2norm_fwd_kernel
from tokenspeed_kernel.ops.attention.gdn._triton.solve_tril import (
    merge_16x16_to_64x64_inverse_kernel,
    solve_tril_16x16_kernel,
)
from tokenspeed_kernel.ops.attention.gdn._triton.wy_fast import (
    recompute_w_u_fwd_kernel,
)
from tokenspeed_kernel.ops.attention.gdn.triton import (
    _fused_gdn_decode_update_kernel,
    _gdn_replay_commit_kernel,
    set_total_chunks_hint,
    set_total_chunks_hint_uniform,
)
from tokenspeed_kernel.ops.conv import causal_conv1d_update
from utils import assert_no_triton_compile


def _ref_gdp_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    decay_lower_bound: float | None,
    use_qk_l2norm: bool = True,
    scale: float | None = None,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain-PyTorch reference for Gated DeltaProduct (GDP).

    Per real token t:
        g_t = max(-exp(A_log) * softplus(a_t + dt_bias), decay_lower_bound)
        S = S * exp(g_t)
        for j in 0..n-1:
            k_hat = k_{t,j} / sqrt(||k_{t,j}||^2 + 1e-6)
            beta = sigmoid(b_{t,j})
            S = S + beta * (v_{t,j} - S k_hat) k_hat^T
        q_hat = q_t / sqrt(||q_t||^2 + 1e-6)
        o_t = scale * S q_hat

    Args:
        q: ``[B, T, H, K]``.
        k: ``[B, T, H, n, K]``.
        v: ``[B, T, HV, n, V]``.
        A_log, dt_bias: ``[HV]``.
        a: ``[B, T, HV]``.
        b: ``[B, T, HV, n]``.
        initial_state: K-last ``[B, HV, V, K]``.

    Returns:
        ``(out [B, T, HV, V], states [B, T, HV, V, K])`` in ``compute_dtype``.
    """
    B, T, H, K = q.shape
    HV, n, V = v.shape[2], v.shape[3], v.shape[4]
    if scale is None:
        scale = K**-0.5

    q_f = q.to(compute_dtype)
    k_f = k.to(compute_dtype)
    v_f = v.to(compute_dtype)
    if use_qk_l2norm:
        q_f = q_f / torch.sqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
        k_f = k_f / torch.sqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)
    q_f = q_f.repeat_interleave(HV // H, dim=2)
    k_f = k_f.repeat_interleave(HV // H, dim=2)

    a_f = a.to(compute_dtype)
    b_f = b.to(compute_dtype)
    A_log_f = A_log.to(compute_dtype)
    dt_bias_f = dt_bias.to(compute_dtype)

    x = a_f + dt_bias_f.view(1, 1, HV)
    g = -torch.exp(A_log_f).view(1, 1, HV) * F.softplus(x)
    if decay_lower_bound is not None:
        g = g.clamp_min(decay_lower_bound)
    beta = torch.sigmoid(b_f)

    out = torch.empty(B, T, HV, V, dtype=compute_dtype, device=q.device)
    states = torch.empty(B, T, HV, V, K, dtype=compute_dtype, device=q.device)
    for bi in range(B):
        S = initial_state[bi].to(compute_dtype).clone()
        for t in range(T):
            S = S * torch.exp(g[bi, t])[:, None, None]
            for j in range(n):
                kj = k_f[bi, t, :, j]  # [HV, K]
                vj = v_f[bi, t, :, j]  # [HV, V]
                bj = beta[bi, t, :, j]  # [HV]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                delta = bj[:, None] * (vj - pred)
                S = S + delta[:, :, None] * kj[:, None, :]
            states[bi, t] = S
            out[bi, t] = scale * torch.einsum("hvk,hk->hv", S, q_f[bi, t])
    return out, states


def _make_gdp_decode_inputs(
    device: str,
    *,
    B: int,
    T: int,
    H: int,
    K: int = 128,
    V: int = 64,
    n: int = 3,
    seed: int = 0,
    extreme_decay: bool = False,
):
    gen = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)

    q = randn(B, T, H, K)
    k = randn(B, T, H, n, K)
    v = randn(B, T, H, n, V)
    A_log = torch.empty(H, device=device, dtype=torch.float32).uniform_(
        -1.0, 2.0, generator=gen
    )
    dt_bias = randn(H, dtype=torch.float32) * 0.5
    if extreme_decay:
        # Drive half the entries well below -20 so decay_lower_bound is actively
        # exercised; at -20 the clamp changes the state by ~exp(-20), so tests
        # also run a weak -0.5 floor whose effect is far above tolerance.
        a = randn(B, T, H) * 8.0 + 4.0
    else:
        a = randn(B, T, H) * 0.5
    # Include large logits (>6) so FP32 sigmoid vs BF16 rounding is exercised.
    b = randn(B, T, H, n) * 4.0
    return q, k, v, A_log, a, dt_bias, b


@pytest.mark.parametrize("H", [5, 24, 40])
@pytest.mark.parametrize("decay_lower_bound", [None, -20.0, -0.5])
def test_gdp_decode_step_matches_reference(
    device: str, H: int, decay_lower_bound: float | None
):
    """GDP T=1 decode matches the FP64 reference across H={5, 24, 40} and lower bounds."""
    B, K, V, n = 4, 128, 64, 3
    q, k, v, A_log, a, dt_bias, b = _make_gdp_decode_inputs(
        device, B=B, T=1, H=H, K=K, V=V, n=n, seed=10 + H, extreme_decay=True
    )
    pool_size = 8
    gen = torch.Generator(device=device).manual_seed(20 + H)
    pool = (
        torch.randn(
            pool_size, H, V, K, device=device, dtype=torch.float32, generator=gen
        )
        * 0.25
    )
    read_idx = torch.tensor([1, 3, -1, 6], device=device, dtype=torch.int32)
    write_idx = torch.tensor([2, 4, -1, 7], device=device, dtype=torch.int32)
    pool_before = pool.clone()

    out = gdn_decode_step(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=pool,
        initial_state_indices=read_idx,
        output_state_indices=write_idx,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        use_qk_l2norm=True,
    )

    live = [0, 1, 3]
    init_live = pool_before[read_idx[live]]
    ref_out, ref_states = _ref_gdp_recurrence(
        q[live],
        k[live],
        v[live],
        A_log,
        a[live],
        dt_bias,
        b[live],
        init_live,
        decay_lower_bound=decay_lower_bound,
        use_qk_l2norm=True,
    )
    torch.testing.assert_close(out[live].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        pool[write_idx[live]], ref_states[:, -1].float(), atol=1e-4, rtol=1e-4
    )
    # Padding slot (-1) and untouched pool rows (including null page 0) must stay untouched.
    untouched = [0, 1, 3, 5, 6]
    assert torch.equal(pool[untouched], pool_before[untouched])


@pytest.mark.parametrize("with_node_states", [False, True])
def test_gdp_replay_tree_verify_is_rejected(device: str, with_node_states: bool):
    """A GDP draft tree without output_state_indices (a ReplaySSM tree verify)
    is rejected up front instead of reaching a step kernel with no branch states."""
    B, T, H, K, V, n = 2, 4, 5, 128, 64, 3
    q, k, v, A_log, a, dt_bias, b = _make_gdp_decode_inputs(
        device, B=B, T=T, H=H, K=K, V=V, n=n, seed=7
    )
    pool = torch.zeros(4, H, V, K, device=device, dtype=torch.float32)
    # Step 2 branches from the root: rows are ancestor-or-self bitmasks.
    tree = torch.tensor([[1, 3, 5, 13]] * B, device=device, dtype=torch.int64)
    with pytest.raises(ValueError, match="num_householder > 1"):
        gdn_decode_mtp(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=pool,
            initial_state_indices=torch.tensor(
                [1, 2], device=device, dtype=torch.int32
            ),
            num_householder=n,
            decay_lower_bound=None,
            disable_state_update=True,
            use_qk_l2norm=True,
            intermediate_states_buffer=(
                torch.zeros(B, T, H, V, K, device=device, dtype=torch.float32)
                if with_node_states
                else None
            ),
            tree_ancestors=tree,
            pending_replay=None,
        )


@pytest.mark.parametrize("n", [1, 3])
def test_replay_verify_requires_qk_l2norm(device: str, n: int):
    """gdn_replay_commit always L2-normalizes the payload's raw keys, so a
    replay_payload verify that skips normalization is refused instead of
    committing a state different from the one verified."""
    B, T, H, K, V = 2, 4, 5, 128, 64
    q, k, v, A_log, a, dt_bias, b = _make_gdp_decode_inputs(
        device, B=B, T=T, H=H, K=K, V=V, n=n, seed=11
    )
    width = H * n * K + H * n * V + (1 + n) * H
    with pytest.raises(
        ValueError, match="replay_payload verify requires use_qk_l2norm"
    ):
        gdn_decode_mtp(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=torch.zeros(4, H, V, K, device=device),
            initial_state_indices=torch.tensor(
                [1, 2], device=device, dtype=torch.int32
            ),
            num_householder=n,
            decay_lower_bound=None,
            disable_state_update=True,
            use_qk_l2norm=False,
            replay_payload=torch.zeros(B * T, width, device=device, dtype=q.dtype),
            tree_ancestors=None,
            pending_replay=None,
        )


@pytest.mark.parametrize("H", [5, 24, 40])
@pytest.mark.parametrize("decay_lower_bound", [None, -20.0, -0.5])
@pytest.mark.parametrize("mode", ["output_only", "per_token_scatter", "separate_pool"])
def test_gdp_decode_mtp_matches_reference(
    device: str, H: int, decay_lower_bound: float | None, mode: str
):
    """GDP MTP verify matches the FP64 reference across modes, head counts, and lower bounds."""
    B, T, K, V, n = 4, 4, 128, 64, 3
    q, k, v, A_log, a, dt_bias, b = _make_gdp_decode_inputs(
        device, B=B, T=T, H=H, K=K, V=V, n=n, seed=100 + H, extreme_decay=True
    )
    gen = torch.Generator(device=device).manual_seed(200 + H)
    pool = (
        torch.randn(24, H, V, K, device=device, dtype=torch.float32, generator=gen)
        * 0.25
    )
    read_idx = torch.tensor([1, 2, -1, 3], device=device, dtype=torch.int32)
    pool_before = pool.clone()

    output_state = None
    output_state_indices = None
    disable_state_update = mode == "output_only"
    if mode in ("per_token_scatter", "separate_pool"):
        output_state_indices = torch.tensor(
            [
                [4, 5, 6, 7],
                [8, 9, 10, 11],
                [-1, -1, -1, -1],
                [12, 13, 14, 15],
            ],
            device=device,
            dtype=torch.int32,
        )
        if mode == "separate_pool":
            output_state = torch.full_like(pool, 7.5)
            output_state_before = output_state.clone()

    out = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=pool,
        initial_state_indices=read_idx,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        disable_state_update=disable_state_update,
        use_qk_l2norm=True,
        output_state_indices=output_state_indices,
        output_state=output_state,
        tree_ancestors=None,
        pending_replay=None,
    )

    live = [0, 1, 3]
    ref_out, ref_states = _ref_gdp_recurrence(
        q[live],
        k[live],
        v[live],
        A_log,
        a[live],
        dt_bias,
        b[live],
        pool_before[read_idx[live]],
        decay_lower_bound=decay_lower_bound,
        use_qk_l2norm=True,
    )
    torch.testing.assert_close(out[live].float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    if mode == "output_only":
        assert torch.equal(pool, pool_before)
    else:
        dest = pool if output_state is None else output_state
        for li, bi in enumerate(live):
            for step in range(T):
                slot = int(output_state_indices[bi, step].item())
                torch.testing.assert_close(
                    dest[slot], ref_states[li, step].float(), atol=1e-4, rtol=1e-4
                )
        if output_state is not None:
            assert torch.equal(pool, pool_before)
            assert torch.equal(output_state[0], output_state_before[0])
        else:
            assert torch.equal(pool[0], pool_before[0])
            assert torch.equal(pool[16:], pool_before[16:])


def test_gdp_decode_strided_projection_views(device: str):
    """GDP decode/MTP consume strided views of a fused [q|k|v|gate] projection without copies."""
    B, T, H, K, V, n = 3, 4, 24, 128, 64, 3
    q_dim, k_dim, v_dim, g_dim = H * K, H * n * K, H * n * V, H * V
    gen = torch.Generator(device=device).manual_seed(77)
    proj = torch.randn(
        B * T,
        q_dim + k_dim + v_dim + g_dim,
        device=device,
        dtype=torch.bfloat16,
        generator=gen,
    )
    ab_proj = torch.randn(
        B * T, H + H * n, device=device, dtype=torch.bfloat16, generator=gen
    )
    q = proj[:, :q_dim].view(B, T, H, K)
    k = proj[:, q_dim : q_dim + k_dim].view(B, T, H, n, K)
    v = proj[:, q_dim + k_dim : q_dim + k_dim + v_dim].view(B, T, H, n, V)
    a = ab_proj[:, :H].view(B, T, H)
    b = ab_proj[:, H:].view(B, T, H, n)
    A_log = torch.randn(H, device=device, dtype=torch.float32, generator=gen)
    dt_bias = torch.randn(H, device=device, dtype=torch.float32, generator=gen)
    pool = (
        torch.randn(4, H, V, K, device=device, dtype=torch.float32, generator=gen) * 0.2
    )
    idx = torch.tensor([1, 2, 3], device=device, dtype=torch.int32)

    out_strided = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=pool.clone(),
        initial_state_indices=idx,
        num_householder=n,
        decay_lower_bound=-20.0,
        disable_state_update=True,
        tree_ancestors=None,
        pending_replay=None,
    )
    out_contig = gdn_decode_mtp(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        A_log=A_log,
        a=a.contiguous(),
        dt_bias=dt_bias,
        b=b.contiguous(),
        initial_state=pool.clone(),
        initial_state_indices=idx,
        num_householder=n,
        decay_lower_bound=-20.0,
        disable_state_update=True,
        tree_ancestors=None,
        pending_replay=None,
    )
    assert torch.equal(out_strided, out_contig)


def test_gdp_decode_and_mtp_no_recompile(device: str):
    """Varying B, T, strides, and decay_lower_bound triggers zero Triton recompiles."""
    H, K, V, n = 24, 128, 64, 3
    pool = torch.zeros(16, H, V, K, device=device, dtype=torch.float32)

    def run(B: int, T: int, lower_bound: float | None, extra_cols: int = 0):
        q_dim, k_dim, v_dim = H * K, H * n * K, H * n * V
        proj = torch.randn(
            B * T,
            q_dim + k_dim + v_dim + extra_cols,
            device=device,
            dtype=torch.bfloat16,
        )
        ab = torch.randn(
            B * T, H + H * n + extra_cols, device=device, dtype=torch.bfloat16
        )
        q = proj[:, :q_dim].view(B, T, H, K)
        k = proj[:, q_dim : q_dim + k_dim].view(B, T, H, n, K)
        v = proj[:, q_dim + k_dim : q_dim + k_dim + v_dim].view(B, T, H, n, V)
        a = ab[:, :H].view(B, T, H)
        b = ab[:, H : H + H * n].view(B, T, H, n)
        A_log = torch.zeros(H, device=device, dtype=torch.float32)
        dt_bias = torch.zeros(H, device=device, dtype=torch.float32)
        idx = torch.arange(1, B + 1, device=device, dtype=torch.int32)
        if T == 1:
            gdn_decode_step(
                q,
                k,
                v,
                A_log=A_log,
                a=a,
                dt_bias=dt_bias,
                b=b,
                initial_state=pool,
                initial_state_indices=idx,
                num_householder=n,
                decay_lower_bound=lower_bound,
            )
        else:
            gdn_decode_mtp(
                q,
                k,
                v,
                A_log=A_log,
                a=a,
                dt_bias=dt_bias,
                b=b,
                initial_state=pool,
                initial_state_indices=idx,
                num_householder=n,
                decay_lower_bound=lower_bound,
                disable_state_update=True,
                tree_ancestors=None,
                pending_replay=None,
            )

    # Warm both decode (T=1, writes state) and MTP (T>1, output-only) for lower_bound set.
    run(2, 1, -20.0, extra_cols=0)
    run(2, 4, -20.0, extra_cols=0)
    with assert_no_triton_compile(_fused_gdn_decode_update_kernel):
        for B in (1, 3, 7, 13):
            run(B, 1, -20.0, extra_cols=64)
            run(B, 1, -15.0, extra_cols=0)
        for B, T, lb, pad in (
            (1, 2, -20.0, 0),
            (3, 3, -20.0, 128),
            (5, 4, -10.0, 32),
            (7, 8, -20.0, 0),
        ):
            run(B, T, lb, extra_cols=pad)


@pytest.mark.parametrize("H", [5, 24])
@pytest.mark.parametrize("decay_lower_bound", [None, -20.0, -0.5])
def test_gdp_conv_replay_payload_and_replay_commit(
    device: str, H: int, decay_lower_bound: float | None
):
    """End-to-end GDP ReplaySSM conv payload write + gdn_replay_commit matches reference."""
    L, B, T, K, V, n, W = 2, 3, 4, 128, 64, 3, 4
    q_dim, k_dim, v_dim = H * K, H * n * K, H * n * V
    conv_dim = q_dim + k_dim + v_dim
    payload_width = k_dim + v_dim + H * (1 + n)
    gen = torch.Generator(device=device).manual_seed(300 + H)

    payload = torch.empty(L, B * T, payload_width, device=device, dtype=torch.bfloat16)
    parameters = torch.empty(L, 2, H, device=device, dtype=torch.float32)
    pools = []
    pools_before = []
    read_indices = torch.tensor(
        [[1, 2, -1], [2, 1, -1]], device=device, dtype=torch.int32
    )
    write_indices = torch.tensor(
        [[3, 4, -1], [4, 3, -1]], device=device, dtype=torch.int32
    )
    accepted = torch.tensor([3, 1, 0], device=device, dtype=torch.int32)

    expected_states = []
    for layer in range(L):
        mixed_qkv = torch.randn(
            B, conv_dim, T, device=device, dtype=torch.bfloat16, generator=gen
        )
        conv_state = torch.randn(
            8, conv_dim, W - 1, device=device, dtype=torch.bfloat16, generator=gen
        )
        conv_weight = torch.randn(
            conv_dim, W, device=device, dtype=torch.bfloat16, generator=gen
        )
        a = (
            torch.randn(B * T, H, device=device, dtype=torch.bfloat16, generator=gen)
            * 6.0
            + 3.0
        )
        b = (
            torch.randn(
                B * T, H * n, device=device, dtype=torch.bfloat16, generator=gen
            )
            * 3.0
        )
        A_log = torch.empty(H, device=device, dtype=torch.float32).uniform_(
            -0.5, 1.5, generator=gen
        )
        dt_bias = (
            torch.randn(H, device=device, dtype=torch.float32, generator=gen) * 0.5
        )
        parameters[layer, 0].copy_(A_log)
        parameters[layer, 1].copy_(dt_bias)

        conv_indices = torch.tensor([1, 2, -1], device=device, dtype=torch.int32)
        conv_out = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weight,
            bias=None,
            activation="silu",
            conv_state_indices=conv_indices,
            output_state_indices=torch.tensor(
                [[3, 4, 5, 6], [3, 4, 5, 6], [-1, -1, -1, -1]],
                device=device,
                dtype=torch.int32,
            ),
            parent_indices=None,
            ready_history_row_step=None,
            out=torch.empty_like(mixed_qkv),
            replay_payload=(payload[layer], a, b),
        )
        conv_rows = conv_out.transpose(1, 2).contiguous()  # [B, T, conv_dim]
        q_l = conv_rows[..., :q_dim].view(B, T, H, K)
        k_l = conv_rows[..., q_dim : q_dim + k_dim].view(B, T, H, n, K)
        v_l = conv_rows[..., q_dim + k_dim :].view(B, T, H, n, V)

        pool = (
            torch.randn(6, H, V, K, device=device, dtype=torch.float32, generator=gen)
            * 0.25
        )
        pools.append(pool)
        pools_before.append(pool.clone())

        # Compute expected states for live requests (0 and 1).
        live = [0, 1]
        _, ref_states = _ref_gdp_recurrence(
            q_l[live],
            k_l[live],
            v_l[live],
            A_log,
            a.view(B, T, H)[live],
            dt_bias,
            b.view(B, T, H, n)[live],
            pool[read_indices[layer, live]],
            decay_lower_bound=decay_lower_bound,
            use_qk_l2norm=True,
        )
        expected_states.append(ref_states)

    validate_replay_commit_setup(
        payload,
        parameters,
        geometry=(H, H, K, V),
        state_dtype=torch.float32,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
    )
    state_addresses = torch.tensor(
        [p.data_ptr() for p in pools], device=device, dtype=torch.uint64
    )
    state_row_strides = torch.tensor(
        [p.stride(0) for p in pools], device=device, dtype=torch.int64
    )
    gdn_replay_commit(
        payload,
        parameters,
        state_addresses=state_addresses,
        state_row_strides=state_row_strides,
        read_indices=read_indices,
        write_indices=write_indices,
        accepted_length=accepted,
        request_mask=None,
        selected_requests=None,
        draft_token_num=T,
        geometry=(H, H, K, V),
        state_dtype=torch.float32,
        rows_aligned=True,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
    )

    for layer in range(L):
        for li, bi in enumerate((0, 1)):
            step = int(accepted[bi].item()) - 1
            dst = int(write_indices[layer, bi].item())
            torch.testing.assert_close(
                pools[layer][dst],
                expected_states[layer][li, step].float(),
                atol=1e-4,
                rtol=1e-4,
            )
        # Null page 0 and read-only source pages untouched.
        assert torch.equal(pools[layer][0], pools_before[layer][0])
        assert torch.equal(pools[layer][5], pools_before[layer][5])

    # Replay commit must not recompile across different batch sizes / lower bounds.
    with assert_no_triton_compile(_gdn_replay_commit_kernel):
        gdn_replay_commit(
            payload[:, : 2 * T].contiguous(),
            parameters,
            state_addresses=state_addresses,
            state_row_strides=state_row_strides,
            read_indices=read_indices[:, :2].contiguous(),
            write_indices=write_indices[:, :2].contiguous(),
            accepted_length=accepted[:2].contiguous(),
            request_mask=None,
            selected_requests=None,
            draft_token_num=T,
            geometry=(H, H, K, V),
            state_dtype=torch.float32,
            rows_aligned=True,
            num_householder=n,
            decay_lower_bound=decay_lower_bound,
        )


def test_gdp_decode_far_page_offset_above_int32(device: str):
    """GDP decode and MTP handle pool offsets exceeding 2^31 elements."""
    H, K, V, n = 5, 128, 64, 3
    row_elems = H * V * K
    # Allocate a pool whose last row starts beyond 2^31 elements (~8.6 GiB FP32).
    far_page = (1 << 31) // row_elems + 2
    pool = torch.empty((far_page + 2, H, V, K), device=device, dtype=torch.float32)
    gen = torch.Generator(device=device).manual_seed(909)
    init_row = (
        torch.randn(H, V, K, device=device, dtype=torch.float32, generator=gen) * 0.2
    )
    pool[far_page].copy_(init_row)
    pool[far_page + 1].zero_()

    q, k, v, A_log, a, dt_bias, b = _make_gdp_decode_inputs(
        device, B=1, T=1, H=H, K=K, V=V, n=n, seed=910, extreme_decay=True
    )
    out = gdn_decode_step(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=pool,
        initial_state_indices=torch.tensor(
            [far_page], device=device, dtype=torch.int32
        ),
        output_state_indices=torch.tensor(
            [far_page + 1], device=device, dtype=torch.int32
        ),
        num_householder=n,
        decay_lower_bound=-20.0,
    )
    ref_out, ref_states = _ref_gdp_recurrence(
        q, k, v, A_log, a, dt_bias, b, init_row.unsqueeze(0), decay_lower_bound=-20.0
    )
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        pool[far_page + 1], ref_states[0, 0].float(), atol=1e-4, rtol=1e-4
    )


def _ref_gdp_varlen_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    decay_lower_bound: float | None,
    qk_l2norm: bool = True,
    scale: float | None = None,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Plain-PyTorch FP64 reference for varlen GDP chunk prefill.

    Returns ``(out [1, T, HV, V], final_state [N, HV, V, K], per_seq_states)``
    where ``per_seq_states[i]`` has shape ``[L_i, HV, V, K]``.
    """
    _, T_tok, H, K = q.shape
    HV, n, V = v.shape[2], v.shape[3], v.shape[4]
    if scale is None:
        scale = K**-0.5

    q_f = q.to(compute_dtype)
    k_f = k.to(compute_dtype)
    v_f = v.to(compute_dtype)
    if qk_l2norm:
        q_f = q_f / torch.sqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
        k_f = k_f / torch.sqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)
    q_f = q_f.repeat_interleave(HV // H, dim=2)
    k_f = k_f.repeat_interleave(HV // H, dim=2)
    g_f = g.to(compute_dtype)
    if decay_lower_bound is not None:
        g_f = g_f.clamp_min(decay_lower_bound)
    beta_f = beta.to(compute_dtype)

    out = torch.empty(1, T_tok, HV, V, dtype=compute_dtype, device=q.device)
    N = cu_seqlens.numel() - 1
    final_states = torch.empty(N, HV, V, K, dtype=compute_dtype, device=q.device)
    per_seq_states: list[torch.Tensor] = []
    bounds = cu_seqlens.tolist()
    for si in range(N):
        bos, eos = bounds[si], bounds[si + 1]
        S = initial_state[si].to(compute_dtype).clone()
        seq_states = torch.empty(
            eos - bos, HV, V, K, dtype=compute_dtype, device=q.device
        )
        for local_t, t in enumerate(range(bos, eos)):
            S = S * torch.exp(g_f[0, t])[:, None, None]
            for j in range(n):
                kj = k_f[0, t, :, j]
                vj = v_f[0, t, :, j]
                bj = beta_f[0, t, :, j]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                delta = bj[:, None] * (vj - pred)
                S = S + delta[:, :, None] * kj[:, None, :]
            seq_states[local_t] = S
            out[0, t] = scale * torch.einsum("hvk,hk->hv", S, q_f[0, t])
        final_states[si] = S
        per_seq_states.append(seq_states)
    return out, final_states, per_seq_states


def _make_gdp_prefill_inputs(
    device: str,
    *,
    lengths: list[int],
    H: int,
    K: int = 128,
    V: int = 64,
    n: int = 3,
    seed: int = 0,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    T_tok = sum(lengths)
    N = len(lengths)
    q = torch.randn(1, T_tok, H, K, device=device, dtype=torch.bfloat16, generator=gen)
    k = torch.randn(
        1, T_tok, H, n, K, device=device, dtype=torch.bfloat16, generator=gen
    )
    v = torch.randn(
        1, T_tok, H, n, V, device=device, dtype=torch.bfloat16, generator=gen
    )
    # Mix moderate decays and strong decays below -20 to exercise lower bound clamping.
    g = (
        -torch.rand(1, T_tok, H, device=device, dtype=torch.float32, generator=gen)
        * 30.0
    )
    g[:, ::2] *= 0.05
    b_logits = (
        torch.randn(1, T_tok, H, n, device=device, dtype=torch.bfloat16, generator=gen)
        * 4.0
    )
    beta = b_logits.float().sigmoid()
    h0 = (
        torch.randn(N, H, V, K, device=device, dtype=torch.float32, generator=gen)
        * 0.25
    )
    cu = torch.tensor(
        [0] + list(torch.tensor(lengths).cumsum(0).tolist()),
        device=device,
        dtype=torch.int32,
    )
    return q, k, v, g, beta, h0, cu


@pytest.mark.parametrize("H", [5, 24, 40])
@pytest.mark.parametrize("decay_lower_bound", [None, -20.0, -0.5])
def test_gdp_chunk_prefill_varlen_matches_reference(
    device: str, H: int, decay_lower_bound: float | None
):
    """Varlen GDP chunk prefill matches the FP64 reference across H={5, 24, 40} and empty slots."""
    lengths = [1, 21, 0, 22, 64, 130]
    q, k, v, g, beta, h0, cu = _make_gdp_prefill_inputs(
        device, lengths=lengths, H=H, seed=400 + H
    )
    result = gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=h0,
        cu_seqlens=cu,
        num_householder=3,
        decay_lower_bound=decay_lower_bound,
        qk_l2norm=True,
        output_final_state=True,
    )
    ref_out, ref_final, _ = _ref_gdp_varlen_prefill(
        q,
        k,
        v,
        g,
        beta,
        h0,
        cu,
        decay_lower_bound=decay_lower_bound,
        qk_l2norm=True,
    )
    torch.testing.assert_close(
        result.out.float(), ref_out.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        result.final_state.float(), ref_final.float(), atol=2e-2, rtol=2e-2
    )


@pytest.mark.parametrize("every_n_tokens", [64, 128])
@pytest.mark.parametrize("decay_lower_bound", [None, -20.0, -0.5])
def test_gdp_chunk_prefill_state_checkpoints(
    device: str, every_n_tokens: int, decay_lower_bound: float | None
):
    """In-forward checkpoints land on exact 64/128 real-token boundaries (3/6 chunks of 64 sub-steps)."""
    lengths = [63, 64, 128, 195]
    H, K, V, n = 24, 128, 64, 3
    q, k, v, g, beta, h0, cu = _make_gdp_prefill_inputs(
        device, lengths=lengths, H=H, K=K, V=V, n=n, seed=500 + every_n_tokens
    )
    counts = [L // every_n_tokens for L in lengths]
    cu_starts = torch.tensor(
        [0] + list(torch.tensor(counts).cumsum(0).tolist()),
        device=device,
        dtype=torch.int32,
    )
    ckpt_states = torch.empty(sum(counts), H, V, K, device=device, dtype=torch.float32)
    checkpoints = GdnStateCheckpoints(
        every_n_tokens=every_n_tokens, states=ckpt_states, cu_starts=cu_starts
    )

    result = gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=h0,
        cu_seqlens=cu,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        qk_l2norm=True,
        output_final_state=True,
        state_checkpoints=checkpoints,
    )
    ref_out, ref_final, per_seq_states = _ref_gdp_varlen_prefill(
        q,
        k,
        v,
        g,
        beta,
        h0,
        cu,
        decay_lower_bound=decay_lower_bound,
        qk_l2norm=True,
    )
    torch.testing.assert_close(
        result.out.float(), ref_out.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        result.final_state.float(), ref_final.float(), atol=2e-2, rtol=2e-2
    )
    row = 0
    for si, L in enumerate(lengths):
        for k_idx in range(L // every_n_tokens):
            tok_after = (k_idx + 1) * every_n_tokens - 1
            torch.testing.assert_close(
                ckpt_states[row],
                per_seq_states[si][tok_after].float(),
                atol=2e-2,
                rtol=2e-2,
            )
            row += 1
    assert row == ckpt_states.shape[0]


@pytest.mark.parametrize("decay_lower_bound", [0.5, float("inf"), True])
def test_gdp_rejects_positive_or_invalid_decay_lower_bound(decay_lower_bound):
    """A positive log-decay floor would let decode and chunked prefill disagree."""
    with pytest.raises(ValueError, match="finite nonpositive"):
        gdn_replay_commit_supported(
            torch.bfloat16, num_householder=3, decay_lower_bound=decay_lower_bound
        )


def test_gdp_accepts_zero_decay_lower_bound():
    gdn_replay_commit_supported(
        torch.bfloat16, num_householder=3, decay_lower_bound=0.0
    )


def test_gdp_chunk_prefill_layers_share_one_chunk_plan(device: str):
    """Every GDP layer of a forward reuses the sub-step offsets and chunk plan
    built for its ``cu_seqlens``; clearing the cache drops them."""
    q, k, v, g, beta, h0, cu = _make_gdp_prefill_inputs(
        device, lengths=[17, 64, 91], H=24, seed=602
    )
    clear_chunk_plan_cache()

    def layer():
        return gdn_chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=None,
            initial_state=h0.clone(),
            cu_seqlens=cu,
            num_householder=3,
            decay_lower_bound=-20.0,
            qk_l2norm=True,
        ).out

    first = layer()
    scaled = prepare_scaled_cu_seqlens(cu, 3)
    plan = prepare_chunk_indices(scaled, 64)
    second = layer()
    assert prepare_scaled_cu_seqlens(cu, 3) is scaled
    assert prepare_chunk_indices(scaled, 64) is plan
    torch.testing.assert_close(second, first, rtol=0, atol=0)
    torch.testing.assert_close(
        scaled.cpu(), cu.cpu().to(torch.int64) * 3, rtol=0, atol=0
    )
    clear_chunk_plan_cache()
    assert prepare_scaled_cu_seqlens(cu, 3) is not scaled


def test_gdp_chunk_prefill_replans_offsets_rewritten_in_place(device: str):
    """A forward that rewrites the previous forward's offsets tensor in place
    gets the same result as one with a fresh tensor once the per-forward
    clear (MambaAttnBackend.init_forward_metadata) drops the old plans."""
    q, k, v, g, beta, h0, cu = _make_gdp_prefill_inputs(
        device, lengths=[20, 44], H=24, seed=603
    )

    def prefill(offsets):
        result = gdn_chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=None,
            initial_state=h0.clone(),
            cu_seqlens=offsets,
            num_householder=3,
            decay_lower_bound=-20.0,
            qk_l2norm=True,
            output_final_state=True,
        )
        return result.out.clone(), result.final_state.clone()

    clear_chunk_plan_cache()
    prefill(cu)
    cu.copy_(torch.tensor([0, 44, 64], device=device, dtype=cu.dtype))
    clear_chunk_plan_cache()
    rewritten = prefill(cu)
    clear_chunk_plan_cache()
    fresh = prefill(cu.clone())
    for actual, expected in zip(rewritten, fresh, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_chunk_indices_pin_surplus_hinted_chunks_to_the_last_row(device: str):
    """A plan sized by a full-batch hint over offsets whose trailing rows are
    padded (zero tokens) maps the surplus chunks to the last row, never one
    row past the end."""
    cu = torch.tensor([0, 4, 8, 8, 8], device=device, dtype=torch.int32)
    clear_chunk_plan_cache()
    set_total_chunks_hint_uniform(4, 4, cu)
    try:
        plan = prepare_chunk_indices(cu, 16).cpu()
    finally:
        clear_chunk_plan_cache()
    assert plan.shape == (4, 2)
    assert plan[:, 0].tolist() == [0, 1, 3, 3]
    assert plan[:2, 1].tolist() == [0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdp_chunk_prefill_graph_replays_padded_offsets(device: str):
    """A chunked scan captured at full batch with a host hint records its plan
    build in the graph; replaying after the offsets are rewritten for fewer
    real rows (padded rows span zero tokens) matches the eager scan."""
    width, bs, real_bs = 4, 3, 2
    q, k, v, g, beta, h0, cu = _make_gdp_prefill_inputs(
        device, lengths=[width] * bs, H=24, seed=604
    )

    def scan(offsets):
        result = gdn_chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=None,
            initial_state=h0.clone(),
            cu_seqlens=offsets,
            num_householder=3,
            decay_lower_bound=-20.0,
            qk_l2norm=True,
            output_final_state=True,
        )
        return result.out, result.final_state

    clear_chunk_plan_cache()
    set_total_chunks_hint_uniform(bs, width, cu)
    scan(cu)  # compile outside the capture
    torch.cuda.synchronize()
    clear_chunk_plan_cache()
    set_total_chunks_hint_uniform(bs, width, cu)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out, state = scan(cu)
    torch.cuda.current_stream().wait_stream(stream)
    # The live round drops every cached plan, as refresh_decode_metadata does.
    clear_chunk_plan_cache()
    padded = torch.tensor(
        [0] + [width * min(i, real_bs) for i in range(1, bs + 1)],
        device=device,
        dtype=cu.dtype,
    )
    cu.copy_(padded)
    graph.replay()
    torch.cuda.synchronize()
    tokens = real_bs * width
    expected_out, expected_state = scan(padded.clone())
    clear_chunk_plan_cache()
    torch.testing.assert_close(out[:, :tokens], expected_out[:, :tokens])
    torch.testing.assert_close(state[:real_bs], expected_state[:real_bs])


def test_gdp_chunk_prefill_with_length_hint_never_syncs(device: str):
    """Host chunk hints propagate to scaled sub-step offsets without device syncs."""
    lengths = [17, 64, 91]
    q, k, v, g, beta, h0, cu = _make_gdp_prefill_inputs(
        device, lengths=lengths, H=24, seed=601
    )
    # Warmup first.
    gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=h0,
        cu_seqlens=cu,
        num_householder=3,
        decay_lower_bound=-20.0,
        qk_l2norm=True,
    )
    torch.cuda.synchronize()
    # A new forward plans afresh (MambaAttnBackend clears the plans per forward).
    clear_chunk_plan_cache()
    set_total_chunks_hint(lengths, cu)
    try:
        torch.cuda.set_sync_debug_mode("error")
        gdn_chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=None,
            initial_state=h0,
            cu_seqlens=cu,
            num_householder=3,
            decay_lower_bound=-20.0,
            qk_l2norm=True,
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_gdp_chunk_prefill_no_recompile(device: str):
    """Sweeping sequence counts, token lengths, and decay_lower_bound triggers zero Triton recompiles."""
    H = 24

    def run(lengths: list[int], lb: float):
        q, k, v, g, beta, h0, cu = _make_gdp_prefill_inputs(
            device, lengths=lengths, H=H, seed=sum(lengths)
        )
        gdn_chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=None,
            initial_state=h0,
            cu_seqlens=cu,
            num_householder=3,
            decay_lower_bound=lb,
            qk_l2norm=True,
        )

    run([17, 70], -20.0)
    with assert_no_triton_compile(
        chunk_local_cumsum_scalar_kernel.fn,
        chunk_scaled_dot_kkt_fwd_kernel.fn,
        solve_tril_16x16_kernel.fn,
        merge_16x16_to_64x64_inverse_kernel.fn,
        recompute_w_u_fwd_kernel.fn,
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn,
        chunk_fwd_kernel_o_gdp.fn,
        l2norm_fwd_kernel,
    ):
        for lengths, lb in (
            ([1], -20.0),
            ([5, 13, 29], -15.0),
            ([64, 128], -20.0),
            ([3, 19, 65, 131], -10.0),
        ):
            run(lengths, lb)


def test_gdp_chunk_prefill_more_chunks_than_grid_axis_y(device: str):
    """A GDP prefill whose sub-step chunk count exceeds 65,535 (grid axis Y)."""
    H, K, V, n, BT = 1, 128, 64, 3, 64
    first_tok = 65_536 * BT // n + 64
    tail_tok = 70
    total_tok = first_tok + tail_tok
    assert total_tok * n // BT > 65_535

    gen = torch.Generator(device=device).manual_seed(778)
    q = torch.zeros(1, total_tok, H, K, device=device, dtype=torch.bfloat16)
    k = torch.zeros(1, total_tok, H, n, K, device=device, dtype=torch.bfloat16)
    v = torch.zeros(1, total_tok, H, n, V, device=device, dtype=torch.bfloat16)
    g = torch.zeros(1, total_tok, H, device=device, dtype=torch.float32)
    beta = torch.zeros(1, total_tok, H, n, device=device, dtype=torch.float32)
    q[:, first_tok:] = torch.randn(
        1, tail_tok, H, K, device=device, dtype=torch.bfloat16, generator=gen
    )
    k[:, first_tok:] = torch.randn(
        1, tail_tok, H, n, K, device=device, dtype=torch.bfloat16, generator=gen
    )
    v[:, first_tok:] = torch.randn(
        1, tail_tok, H, n, V, device=device, dtype=torch.bfloat16, generator=gen
    )
    g[:, first_tok:] = (
        -torch.rand(1, tail_tok, H, device=device, dtype=torch.float32, generator=gen)
        * 25.0
    )
    beta[:, first_tok:] = (
        torch.randn(
            1, tail_tok, H, n, device=device, dtype=torch.float32, generator=gen
        )
        * 3.0
    ).sigmoid()
    h0 = (
        torch.randn(2, H, V, K, device=device, dtype=torch.float32, generator=gen) * 0.2
    )
    cu = torch.tensor([0, first_tok, total_tok], device=device, dtype=torch.int32)

    result = gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=h0,
        cu_seqlens=cu,
        num_householder=n,
        decay_lower_bound=-20.0,
        qk_l2norm=True,
        output_final_state=True,
    )
    # The trailing sequence sits in chunks past axis Y's limit.
    tail_cu = torch.tensor([0, tail_tok], device=device, dtype=torch.int32)
    ref_out, ref_final, _ = _ref_gdp_varlen_prefill(
        q[:, first_tok:],
        k[:, first_tok:],
        v[:, first_tok:],
        g[:, first_tok:],
        beta[:, first_tok:],
        h0[1:2],
        tail_cu,
        decay_lower_bound=-20.0,
        qk_l2norm=True,
    )
    torch.testing.assert_close(
        result.out[:, first_tok:].float(), ref_out.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        result.final_state[1:2].float(), ref_final.float(), atol=2e-2, rtol=2e-2
    )


def test_gdp_chunk_prefill_offset_above_int32(device: str):
    """End-to-end GDP prefill with bos_sub * H * BT > 2^31 (H=40, n=3, BT=64)."""
    H, K, V, n, BT = 40, 128, 64, 3, 64
    # bos_sub = first_tok * 3; bos_sub * 40 * 64 > 2^31 => first_tok >= 279,621.
    first_tok = (1 << 31) // (n * H * BT) + 64
    tail_tok = 70
    assert first_tok * n * H * BT > (1 << 31) - 1
    total_tok = first_tok + tail_tok

    gen = torch.Generator(device=device).manual_seed(777)
    q = torch.zeros(1, total_tok, H, K, device=device, dtype=torch.bfloat16)
    k = torch.zeros(1, total_tok, H, n, K, device=device, dtype=torch.bfloat16)
    v = torch.zeros(1, total_tok, H, n, V, device=device, dtype=torch.bfloat16)
    g = torch.zeros(1, total_tok, H, device=device, dtype=torch.float32)
    beta = torch.zeros(1, total_tok, H, n, device=device, dtype=torch.float32)

    q[:, first_tok:] = torch.randn(
        1, tail_tok, H, K, device=device, dtype=torch.bfloat16, generator=gen
    )
    k[:, first_tok:] = torch.randn(
        1, tail_tok, H, n, K, device=device, dtype=torch.bfloat16, generator=gen
    )
    v[:, first_tok:] = torch.randn(
        1, tail_tok, H, n, V, device=device, dtype=torch.bfloat16, generator=gen
    )
    g[:, first_tok:] = (
        -torch.rand(1, tail_tok, H, device=device, dtype=torch.float32, generator=gen)
        * 25.0
    )
    beta[:, first_tok:] = (
        torch.randn(
            1, tail_tok, H, n, device=device, dtype=torch.float32, generator=gen
        )
        * 3.0
    ).sigmoid()
    h0 = (
        torch.randn(2, H, V, K, device=device, dtype=torch.float32, generator=gen) * 0.2
    )
    cu = torch.tensor([0, first_tok, total_tok], device=device, dtype=torch.int32)

    result = gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=h0,
        cu_seqlens=cu,
        num_householder=n,
        decay_lower_bound=-20.0,
        qk_l2norm=True,
        output_final_state=True,
    )
    # Validate the trailing sequence whose bos_sub * H * BT exceeds 2^31.
    tail_cu = torch.tensor([0, tail_tok], device=device, dtype=torch.int32)
    ref_out, ref_final, _ = _ref_gdp_varlen_prefill(
        q[:, first_tok:],
        k[:, first_tok:],
        v[:, first_tok:],
        g[:, first_tok:],
        beta[:, first_tok:],
        h0[1:2],
        tail_cu,
        decay_lower_bound=-20.0,
        qk_l2norm=True,
    )
    torch.testing.assert_close(
        result.out[:, first_tok:].float(), ref_out.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        result.final_state[1:2].float(), ref_final.float(), atol=2e-2, rtol=2e-2
    )
