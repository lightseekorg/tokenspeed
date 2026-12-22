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

"""Runtime tests for LinearAttnConfig GDP fields, fused_gdn_gating, GdnAttnBackend,
and the MistralGDPAttention mixer module."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention.gdn._triton.index import (
    prepare_scaled_cu_seqlens,
)

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.state.gdn import GdnAttnBackend
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.linear.gdn import fused_gdn_gating
from tokenspeed.runtime.layers.attention.linear.gdp import MistralGDPAttention
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
)

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, suite="runtime-1gpu")


class _StatePool:
    """Minimal cache pool exposing conv_state and recurrent_state slabs."""

    def __init__(
        self,
        *,
        num_pages: int,
        conv_dim: int,
        conv_kernel: int,
        num_v_heads: int,
        head_v_dim: int,
        head_k_dim: int,
        device: str,
        dtype: torch.dtype = torch.bfloat16,
        state_dtype: torch.dtype = torch.float32,
        layer_id: int = 0,
        group_id: str = "linear_attention",
    ) -> None:
        self.conv_state = torch.zeros(
            (num_pages, conv_dim, conv_kernel - 1), device=device, dtype=dtype
        )
        self.recurrent_state = torch.zeros(
            (num_pages, num_v_heads, head_v_dim, head_k_dim),
            device=device,
            dtype=state_dtype,
        )
        contract = SimpleNamespace(
            prefix_granularity=64,
            group_specs=(SimpleNamespace(group_id=group_id, attn_kind="state"),),
        )
        self.arena = SimpleNamespace(
            runtime_contract=contract,
            memory_saver_adapter=TorchMemorySaverAdapter.create(
                enable=False, device=device
            ),
        )
        self.state_group_by_layer = {layer_id: group_id}

    def get_component(self, layer_id: int, name: str) -> torch.Tensor:
        del layer_id
        return self.conv_state if name == "conv_state" else self.recurrent_state


def _make_gdp_backend(
    *,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_householder: int,
    decay_lower_bound: float | None,
    conv_kernel_size: int = 4,
    tp_size: int = 1,
    spec_tokens: int = 1,
    replay_ssm: bool = False,
    is_draft: bool = False,
    max_bs: int = 8,
    num_pages: int = 32,
    device: str = "cuda",
) -> tuple[GdnAttnBackend, _StatePool]:
    spec = MHAConfig(
        num_attention_heads=num_heads,
        num_kv_heads=1,
        head_dim=256,
        attn_tp_size=tp_size,
    )
    linear = LinearAttnConfig(
        num_k_heads=num_heads,
        num_v_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=conv_kernel_size,
        num_householder=num_householder,
        decay_lower_bound=decay_lower_bound,
        layer_ids=(0,),
        tp_size=tp_size,
        replay_ssm=replay_ssm,
    )
    config = AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=4096,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        speculative_num_draft_tokens=spec_tokens,
        is_draft=is_draft,
        components=(spec, linear),
    )
    pool = _StatePool(
        num_pages=num_pages,
        conv_dim=linear.conv_state_shape[0],
        conv_kernel=conv_kernel_size,
        num_v_heads=linear.temporal_state_shape[0],
        head_v_dim=head_v_dim,
        head_k_dim=head_k_dim,
        device=device,
    )
    backend = GdnAttnBackend(
        config,
        spec,
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=False,
    )
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(max_bs)
    hybrid = HybridLinearAttnBackend(
        full_attn_backend=backend,
        linear_attn_backend=backend,
        full_attn_layers=[],
    )
    return hybrid, pool


def _ref_gdp_mixer_sequences(
    sequences: list[torch.Tensor],
    weights: dict[str, torch.Tensor],
    *,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_householder: int,
    decay_lower_bound: float | None,
    rms_norm_eps: float,
) -> list[torch.Tensor]:
    """Plain-PyTorch FP64/FP32 reference for MistralGDPAttention per sequence."""
    q_dim = num_heads * head_k_dim
    k_dim = num_heads * num_householder * head_k_dim
    v_dim = num_heads * num_householder * head_v_dim
    conv_w = torch.cat(
        [weights["q_conv1d"], weights["k_conv1d"], weights["v_conv1d"]], dim=0
    ).double()  # [conv_dim, W]
    kernel = conv_w.shape[1]
    wq = weights["wq"].double()
    wk = weights["wk"].double()
    wv = weights["wv"].double()
    wo_gate = weights["wo_gate"].double()
    w_decay = weights["w_decay"].double()
    w_beta = weights["w_beta"].double()
    A_log = weights["A_log"].double()
    dt_bias = weights["dt_bias"].double()
    o_norm_w = weights["o_norm"].double()
    wo = weights["wo"].double()
    scale = head_k_dim**-0.5

    outputs = []
    for x in sequences:
        T = x.shape[0]
        xf = x.double()
        q_raw = xf @ wq.T
        k_raw = xf @ wk.T
        v_raw = xf @ wv.T
        gate = xf @ wo_gate.T
        a = xf @ w_decay.T  # [T, H]
        b = (xf @ w_beta.T).view(T, num_heads, num_householder)  # [T, H, n]

        mixed = torch.cat([q_raw, k_raw, v_raw], dim=-1)  # [T, conv_dim]
        # Causal depthwise conv1d + SiLU (tap 0 oldest, tap W-1 current).
        padded = F.pad(mixed.T.unsqueeze(0), (kernel - 1, 0))  # [1, C, T + W - 1]
        conv_out = F.conv1d(padded, conv_w.unsqueeze(1), groups=conv_w.shape[0])
        conv_out = F.silu(conv_out[0].T)  # [T, C]

        q_c, k_c, v_c = conv_out.split([q_dim, k_dim, v_dim], dim=-1)
        q_c = q_c.view(T, num_heads, head_k_dim)
        k_c = k_c.view(T, num_heads, num_householder, head_k_dim)
        v_c = v_c.view(T, num_heads, num_householder, head_v_dim)

        q_c = q_c / torch.sqrt(q_c.square().sum(dim=-1, keepdim=True) + 1e-6)
        k_c = k_c / torch.sqrt(k_c.square().sum(dim=-1, keepdim=True) + 1e-6)

        g = -torch.exp(A_log).unsqueeze(0) * F.softplus(a + dt_bias.unsqueeze(0))
        if decay_lower_bound is not None:
            g = g.clamp_min(decay_lower_bound)
        beta = torch.sigmoid(b)

        S = torch.zeros(
            num_heads, head_v_dim, head_k_dim, dtype=torch.float64, device=x.device
        )
        core = torch.empty(
            T, num_heads, head_v_dim, dtype=torch.float64, device=x.device
        )
        for t in range(T):
            S = S * torch.exp(g[t])[:, None, None]
            for j in range(num_householder):
                kj = k_c[t, :, j]
                vj = v_c[t, :, j]
                bj = beta[t, :, j]
                pred = torch.einsum("hvk,hk->hv", S, kj)
                delta = bj[:, None] * (vj - pred)
                S = S + delta[:, :, None] * kj[:, None, :]
            core[t] = scale * torch.einsum("hvk,hk->hv", S, q_c[t])

        # RMSNormGated(norm_before_gate=False, group_size=head_v_dim, per-channel weight)
        gated = core.reshape(T, num_heads * head_v_dim) * F.silu(gate)
        grouped = gated.view(T, num_heads, head_v_dim)
        rstd = torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
        normed = (grouped * rstd).reshape(T, num_heads * head_v_dim) * o_norm_w
        out = normed @ wo.T
        outputs.append(out)
    return outputs


def _load_gdp_weights(
    module: MistralGDPAttention, weights: dict[str, torch.Tensor]
) -> None:
    """Load full checkpoint-shaped tensors into ``MistralGDPAttention`` via its loaders."""
    for shard_id, key in enumerate(("wq", "wk", "wv", "wo_gate")):
        module.wqkv_gate.weight.weight_loader(
            module.wqkv_gate.weight, weights[key], shard_id
        )
    for shard_id, key in enumerate(("w_decay", "w_beta")):
        module.w_decay_beta.weight.weight_loader(
            module.w_decay_beta.weight, weights[key], shard_id
        )
    for shard_id, key in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
        module.conv1d.weight.weight_loader(module.conv1d.weight, weights[key], shard_id)
    module.A_log.weight_loader(module.A_log, weights["A_log"])
    module.dt_bias.weight_loader(module.dt_bias, weights["dt_bias"])
    module.o_norm.weight.weight_loader(module.o_norm.weight, weights["o_norm"])
    module.wo.weight.weight_loader(module.wo.weight, weights["wo"])


def _make_gdp_weights(
    *,
    hidden_size: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_householder: int,
    conv_kernel_size: int,
    device: str,
    seed: int,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    q_dim = num_heads * head_k_dim
    k_dim = num_heads * num_householder * head_k_dim
    v_dim = num_heads * num_householder * head_v_dim
    out_dim = num_heads * head_v_dim
    s = hidden_size**-0.5

    def r(*shape, scale=s, dtype=torch.bfloat16):
        return (
            torch.randn(shape, device=device, dtype=torch.float32, generator=gen)
            * scale
        ).to(dtype)

    return {
        "wq": r(q_dim, hidden_size),
        "wk": r(k_dim, hidden_size),
        "wv": r(v_dim, hidden_size),
        "wo_gate": r(out_dim, hidden_size),
        # Larger scale on w_decay so decay_lower_bound=-20 is actively hit.
        "w_decay": r(num_heads, hidden_size, scale=s * 6.0),
        "w_beta": r(num_heads * num_householder, hidden_size, scale=s * 4.0),
        "q_conv1d": r(q_dim, conv_kernel_size, scale=0.5),
        "k_conv1d": r(k_dim, conv_kernel_size, scale=0.5),
        "v_conv1d": r(v_dim, conv_kernel_size, scale=0.5),
        "A_log": torch.empty(num_heads, device=device, dtype=torch.float32).uniform_(
            0.0, 2.0, generator=gen
        ),
        "dt_bias": r(num_heads, scale=0.5, dtype=torch.float32),
        "o_norm": (
            1.0
            + torch.randn(out_dim, device=device, dtype=torch.float32, generator=gen)
            * 0.1
        ).to(torch.bfloat16),
        "wo": r(hidden_size, out_dim, scale=out_dim**-0.5),
    }


def test_linear_attn_config_gdp_geometry():
    """LinearAttnConfig computes GDP conv_dim and state shapes for Flash and Nano."""
    flash_tp8 = LinearAttnConfig(
        num_k_heads=40,
        num_v_heads=40,
        head_k_dim=128,
        head_v_dim=64,
        conv_kernel_size=4,
        num_householder=3,
        decay_lower_bound=-20.0,
        layer_ids=(0, 1),
        tp_size=8,
    )
    assert flash_tp8.conv_dim == 704 * 40
    assert flash_tp8.conv_state_shape == (704 * 5, 3)
    assert flash_tp8.temporal_state_shape == (5, 64, 128)
    assert flash_tp8.decay_lower_bound == -20.0

    nano_tp1 = LinearAttnConfig(
        num_k_heads=24,
        num_v_heads=24,
        head_k_dim=128,
        head_v_dim=64,
        conv_kernel_size=4,
        num_householder=3,
        decay_lower_bound=None,
        layer_ids=(0,),
        tp_size=1,
    )
    assert nano_tp1.conv_dim == 704 * 24
    assert nano_tp1.conv_state_shape == (704 * 24, 3)
    assert nano_tp1.temporal_state_shape == (24, 64, 128)

    with pytest.raises(ValueError, match="num_householder"):
        LinearAttnConfig(
            num_k_heads=24,
            num_v_heads=24,
            head_k_dim=128,
            head_v_dim=64,
            conv_kernel_size=4,
            num_householder=0,
            decay_lower_bound=None,
            layer_ids=(0,),
            tp_size=1,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdp_mixer_hands_fp16_gates_in_the_qkv_dtype():
    """FP16 activations: the BF16 decay/beta projection's gates reach the backend
    in the q/k/v dtype, as the ReplaySSM payload and conv update require."""
    hidden_size, heads, head_k_dim, head_v_dim, n, tokens = 64, 2, 128, 64, 3, 5
    mixer = MistralGDPAttention(
        hidden_size=hidden_size,
        num_k_heads=heads,
        num_v_heads=heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=4,
        num_householder=n,
        decay_lower_bound=None,
        rms_norm_eps=1e-5,
        layer_id=0,
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        reduce_results=False,
        params_dtype=torch.float16,
    ).to("cuda")
    assert mixer.w_decay_beta.weight.dtype == torch.bfloat16
    with torch.no_grad():
        for param in mixer.parameters():
            param.normal_(0.0, 0.05)
    seen = {}

    def forward(**kwargs):
        seen.update(kwargs)
        return torch.zeros(
            tokens, heads * head_v_dim, device="cuda", dtype=torch.float16
        )

    ctx = SimpleNamespace(
        attn_backend=SimpleNamespace(forward=forward),
        token_to_kv_pool=None,
        forward_mode=ForwardMode.DECODE,
        bs=1,
    )
    x = torch.randn(tokens, hidden_size, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        mixer(x, ctx)
    assert seen["mixed_qkv"].dtype == torch.float16
    assert seen["a"].dtype == seen["b"].dtype == torch.float16
    with torch.no_grad():
        expected, _ = mixer.w_decay_beta(x.bfloat16())
    torch.testing.assert_close(
        torch.cat([seen["a"], seen["b"]], dim=-1), expected.half(), rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("lower_bound", [None, -20.0])
def test_fused_gdn_gating_lower_bound(lower_bound: float | None):
    """fused_gdn_gating clamps log decays to lower_bound in FP32."""
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(11)
    T, H = 97, 40
    A_log = torch.empty(H, device=device, dtype=torch.float32).uniform_(
        0.5, 2.5, generator=gen
    )
    dt_bias = torch.randn(H, device=device, dtype=torch.float32, generator=gen)
    a = (
        torch.randn(T, H, device=device, dtype=torch.bfloat16, generator=gen) * 8.0
        + 4.0
    )
    actual = fused_gdn_gating(A_log, a, dt_bias, lower_bound=lower_bound)
    ref = -torch.exp(A_log.double()) * F.softplus(a.double() + dt_bias.double())
    if lower_bound is not None:
        ref = ref.clamp_min(lower_bound)
        assert float(actual.min().item()) >= lower_bound
    torch.testing.assert_close(actual.double(), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("num_heads", "decay_lower_bound"),
    [(5, -20.0), (24, None), (40, -20.0)],
)
def test_gdp_mixer_prefill_then_decode_matches_reference(
    num_heads: int, decay_lower_bound: float | None
):
    """MistralGDPAttention prefill + multi-step decode matches plain-PyTorch reference."""
    device = "cuda"
    hidden_size, head_k_dim, head_v_dim, n, kernel = 256, 128, 64, 3, 4
    eps = 1e-5
    weights = _make_gdp_weights(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        conv_kernel_size=kernel,
        device=device,
        seed=1000 + num_heads,
    )
    mixer = MistralGDPAttention(
        hidden_size=hidden_size,
        num_k_heads=num_heads,
        num_v_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=kernel,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        rms_norm_eps=eps,
        layer_id=0,
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        reduce_results=False,
        quant_config=None,
        params_dtype=torch.bfloat16,
        prefix="layers.0.attention",
    ).to(device)
    _load_gdp_weights(mixer, weights)

    backend, pool = _make_gdp_backend(
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        conv_kernel_size=kernel,
        device=device,
    )

    gen = torch.Generator(device=device).manual_seed(2000 + num_heads)
    prompt_lens = [19, 70]
    decode_steps = 4
    full_seqs = [
        torch.randn(
            L + decode_steps,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        for L in prompt_lens
    ]
    refs = _ref_gdp_mixer_sequences(
        full_seqs,
        weights,
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        rms_norm_eps=eps,
    )

    # --- Prefill ---
    prefill_x = torch.cat([s[:L] for s, L in zip(full_seqs, prompt_lens)], dim=0)
    extend_lens_cpu = torch.tensor(prompt_lens, dtype=torch.int32)
    prefix_lens_cpu = torch.zeros(len(prompt_lens), dtype=torch.int32)
    seq_lens = extend_lens_cpu.to(device)
    block_tables = {
        "linear_attention": torch.tensor(
            [[0, 1], [0, 2]], device=device, dtype=torch.int32
        )
    }
    backend.linear_attn_backend.init_forward_metadata(
        bs=2,
        num_extends=2,
        req_pool_indices=torch.tensor([0, 1], device=device, dtype=torch.int64),
        seq_lens=seq_lens,
        forward_mode=ForwardMode.EXTEND,
        block_tables=block_tables,
        extend_seq_lens=seq_lens,
        extend_seq_lens_cpu=extend_lens_cpu,
        extend_prefix_lens=prefix_lens_cpu.to(device),
        extend_prefix_lens_cpu=prefix_lens_cpu,
        extend_replay_lens_cpu=torch.zeros_like(prefix_lens_cpu),
        extend_prompt_lens_cpu=extend_lens_cpu,
        extend_with_prefix=False,
        query_shard=None,
    )
    ctx_prefill = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=2,
        num_extends=2,
        input_num_tokens=prefill_x.shape[0],
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(0, 0, 0, 1),
    )
    with torch.no_grad():
        prefill_out = mixer(prefill_x, ctx_prefill)

    offset = 0
    for seq_idx, L in enumerate(prompt_lens):
        torch.testing.assert_close(
            prefill_out[offset : offset + L].float(),
            refs[seq_idx][:L].float(),
            atol=3e-2,
            rtol=3e-2,
        )
        offset += L

    # --- Multi-step T=1 decode (with a padded trailing slot) ---
    for step in range(decode_steps):
        decode_x = torch.cat(
            [
                full_seqs[0][prompt_lens[0] + step : prompt_lens[0] + step + 1],
                full_seqs[1][prompt_lens[1] + step : prompt_lens[1] + step + 1],
                torch.zeros(1, hidden_size, device=device, dtype=torch.bfloat16),
            ],
            dim=0,
        )
        decode_seq_lens = torch.tensor(
            [prompt_lens[0] + step + 1, prompt_lens[1] + step + 1, 1],
            device=device,
            dtype=torch.int32,
        )
        decode_tables = {
            "linear_attention": torch.tensor(
                [[0, 1], [0, 2], [-1, -1]], device=device, dtype=torch.int32
            )
        }
        backend.linear_attn_backend.refresh_decode_metadata(
            bs=3,
            actual_bs=2,
            req_pool_indices=torch.tensor([0, 1, 2], device=device, dtype=torch.int64),
            seq_lens=decode_seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=decode_tables,
        )
        ctx_decode = ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=pool,
            bs=3,
            num_extends=0,
            input_num_tokens=3,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, 0, 1),
        )
        with torch.no_grad():
            decode_out = mixer(decode_x, ctx_decode)
        for seq_idx, L in enumerate(prompt_lens):
            torch.testing.assert_close(
                decode_out[seq_idx].float(),
                refs[seq_idx][L + step].float(),
                atol=3e-2,
                rtol=3e-2,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("replay_ssm", [False, True])
def test_gdp_mixer_mtp_verify_and_commit_matches_reference(replay_ssm: bool):
    """MistralGDPAttention MTP verify + commit matches reference for staged and ReplaySSM modes."""
    device = "cuda"
    hidden_size, num_heads, head_k_dim, head_v_dim, n, kernel = 256, 24, 128, 64, 3, 4
    decay_lower_bound = -20.0
    eps = 1e-5
    verify_width = 4

    weights = _make_gdp_weights(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        conv_kernel_size=kernel,
        device=device,
        seed=3000 + int(replay_ssm),
    )
    mixer = MistralGDPAttention(
        hidden_size=hidden_size,
        num_k_heads=num_heads,
        num_v_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=kernel,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        rms_norm_eps=eps,
        layer_id=0,
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        reduce_results=False,
        quant_config=None,
        params_dtype=torch.bfloat16,
        prefix="layers.0.attention",
    ).to(device)
    _load_gdp_weights(mixer, weights)

    backend, pool = _make_gdp_backend(
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        conv_kernel_size=kernel,
        spec_tokens=verify_width,
        replay_ssm=replay_ssm,
        device=device,
    )

    gen = torch.Generator(device=device).manual_seed(4000)
    L0 = 15
    accepted_round1 = [3, 2]
    seq_a = torch.randn(
        L0 + verify_width + verify_width,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
        generator=gen,
    )
    seq_b = torch.randn(
        L0 + verify_width + verify_width,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
        generator=gen,
    )

    # Prefill first L0 tokens. Planning a forward drops the previous
    # forward's chunk plans, which key on the offsets tensor's identity.
    stale_offsets = torch.tensor([0, 4, 8], device=device, dtype=torch.int32)
    stale_plan = prepare_scaled_cu_seqlens(stale_offsets, n)
    prefill_x = torch.cat([seq_a[:L0], seq_b[:L0]], dim=0)
    extend_lens_cpu = torch.tensor([L0, L0], dtype=torch.int32)
    prefix_lens_cpu = torch.zeros(2, dtype=torch.int32)
    backend.linear_attn_backend.init_forward_metadata(
        bs=2,
        num_extends=2,
        req_pool_indices=torch.tensor([0, 1], device=device, dtype=torch.int64),
        seq_lens=extend_lens_cpu.to(device),
        forward_mode=ForwardMode.EXTEND,
        block_tables={
            "linear_attention": torch.tensor(
                [[0, 1], [0, 2]], device=device, dtype=torch.int32
            )
        },
        extend_seq_lens=extend_lens_cpu.to(device),
        extend_seq_lens_cpu=extend_lens_cpu,
        extend_prefix_lens=prefix_lens_cpu.to(device),
        extend_prefix_lens_cpu=prefix_lens_cpu,
        extend_replay_lens_cpu=torch.zeros_like(prefix_lens_cpu),
        extend_prompt_lens_cpu=extend_lens_cpu,
        extend_with_prefix=False,
        query_shard=None,
    )
    ctx_prefill = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=2,
        num_extends=2,
        input_num_tokens=2 * L0,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(0, 0, 0, 1),
    )
    assert prepare_scaled_cu_seqlens(stale_offsets, n) is not stale_plan
    with torch.no_grad():
        mixer(prefill_x, ctx_prefill)

    # Round 1 verify (4 tokens per req), accept [3, 2], commit.
    stale_plan = prepare_scaled_cu_seqlens(stale_offsets, n)
    r1_x = torch.cat(
        [seq_a[L0 : L0 + verify_width], seq_b[L0 : L0 + verify_width]], dim=0
    )
    backend.linear_attn_backend.refresh_decode_metadata(
        bs=2,
        actual_bs=2,
        req_pool_indices=torch.tensor([0, 1], device=device, dtype=torch.int64),
        seq_lens=torch.tensor(
            [L0 + verify_width, L0 + verify_width], device=device, dtype=torch.int32
        ),
        forward_mode=ForwardMode.DECODE,
        block_tables={
            "linear_attention": torch.tensor(
                [[0, 1], [0, 2]], device=device, dtype=torch.int32
            )
        },
    )
    # Refreshing decode metadata (where a draft extend rewrites its offsets
    # in place) drops them too.
    assert prepare_scaled_cu_seqlens(stale_offsets, n) is not stale_plan
    ctx_v1 = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=2,
        num_extends=0,
        input_num_tokens=2 * verify_width,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 0, 1),
    )
    with torch.no_grad():
        r1_out = mixer(r1_x, ctx_v1)
    backend.commit_state_after_acceptance(
        torch.tensor(accepted_round1, device=device, dtype=torch.int32),
        num_extends=0,
        accepted_path=None,
    )

    # Round 2 verify continues from the accepted prefixes [L0+3, L0+2].
    a_off = L0 + accepted_round1[0]
    b_off = L0 + accepted_round1[1]
    r2_x = torch.cat(
        [seq_a[a_off : a_off + verify_width], seq_b[b_off : b_off + verify_width]],
        dim=0,
    )
    backend.linear_attn_backend.refresh_decode_metadata(
        bs=2,
        actual_bs=2,
        req_pool_indices=torch.tensor([0, 1], device=device, dtype=torch.int64),
        seq_lens=torch.tensor(
            [a_off + verify_width, b_off + verify_width],
            device=device,
            dtype=torch.int32,
        ),
        forward_mode=ForwardMode.DECODE,
        block_tables={
            "linear_attention": torch.tensor(
                [[0, 1], [0, 2]], device=device, dtype=torch.int32
            )
        },
    )
    ctx_v2 = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=2,
        num_extends=0,
        input_num_tokens=2 * verify_width,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 0, 1),
    )
    with torch.no_grad():
        r2_out = mixer(r2_x, ctx_v2)

    refs = _ref_gdp_mixer_sequences(
        [seq_a[: a_off + verify_width], seq_b[: b_off + verify_width]],
        weights,
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        rms_norm_eps=eps,
    )
    torch.testing.assert_close(
        r1_out[:verify_width].float(),
        refs[0][L0 : L0 + verify_width].float(),
        atol=3e-2,
        rtol=3e-2,
    )
    torch.testing.assert_close(
        r1_out[verify_width:].float(),
        refs[1][L0 : L0 + verify_width].float(),
        atol=3e-2,
        rtol=3e-2,
    )
    torch.testing.assert_close(
        r2_out[:verify_width].float(),
        refs[0][a_off : a_off + verify_width].float(),
        atol=3e-2,
        rtol=3e-2,
    )
    torch.testing.assert_close(
        r2_out[verify_width:].float(),
        refs[1][b_off : b_off + verify_width].float(),
        atol=3e-2,
        rtol=3e-2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdp_mixer_tp2_sharding_matches_tp1():
    """Two TP=2 MistralGDPAttention shards loaded via weight loaders sum to TP=1."""
    device = "cuda"
    hidden_size, num_heads, head_k_dim, head_v_dim, n, kernel = 256, 10, 128, 64, 3, 4
    decay_lower_bound = -20.0
    eps = 1e-5
    weights = _make_gdp_weights(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        conv_kernel_size=kernel,
        device=device,
        seed=5050,
    )
    gen = torch.Generator(device=device).manual_seed(5051)
    x = torch.randn(37, hidden_size, device=device, dtype=torch.bfloat16, generator=gen)

    def run_rank(tp_size: int, tp_rank: int) -> torch.Tensor:
        mixer = MistralGDPAttention(
            hidden_size=hidden_size,
            num_k_heads=num_heads,
            num_v_heads=num_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_kernel_size=kernel,
            num_householder=n,
            decay_lower_bound=decay_lower_bound,
            rms_norm_eps=eps,
            layer_id=0,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=None if tp_size == 1 else tuple(range(tp_size)),
            reduce_results=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
            prefix="layers.0.attention",
        ).to(device)
        _load_gdp_weights(mixer, weights)
        backend, pool = _make_gdp_backend(
            num_heads=num_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            num_householder=n,
            decay_lower_bound=decay_lower_bound,
            conv_kernel_size=kernel,
            tp_size=tp_size,
            device=device,
        )
        L = x.shape[0]
        extend_lens_cpu = torch.tensor([L], dtype=torch.int32)
        prefix_lens_cpu = torch.zeros(1, dtype=torch.int32)
        backend.linear_attn_backend.init_forward_metadata(
            bs=1,
            num_extends=1,
            req_pool_indices=torch.tensor([0], device=device, dtype=torch.int64),
            seq_lens=extend_lens_cpu.to(device),
            forward_mode=ForwardMode.EXTEND,
            block_tables={
                "linear_attention": torch.tensor(
                    [[0, 1]], device=device, dtype=torch.int32
                )
            },
            extend_seq_lens=extend_lens_cpu.to(device),
            extend_seq_lens_cpu=extend_lens_cpu,
            extend_prefix_lens=prefix_lens_cpu.to(device),
            extend_prefix_lens_cpu=prefix_lens_cpu,
            extend_replay_lens_cpu=torch.zeros_like(prefix_lens_cpu),
            extend_prompt_lens_cpu=extend_lens_cpu,
            extend_with_prefix=False,
            query_shard=None,
        )
        ctx = ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=pool,
            bs=1,
            num_extends=1,
            input_num_tokens=L,
            forward_mode=ForwardMode.EXTEND,
            output_layout=ForwardOutputLayout(0, 0, 0, 1),
        )
        with torch.no_grad():
            return mixer(x, ctx)

    tp1_out = run_rank(tp_size=1, tp_rank=0)
    tp2_sum = run_rank(tp_size=2, tp_rank=0) + run_rank(tp_size=2, tp_rank=1)
    torch.testing.assert_close(tp2_sum.float(), tp1_out.float(), atol=2e-2, rtol=2e-2)


def _make_gdp_mixer(*, decay_lower_bound, device, seed, num_householder=3):
    hidden_size, num_heads, head_k_dim, head_v_dim, kernel = 256, 24, 128, 64, 4
    n = num_householder
    weights = _make_gdp_weights(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        num_householder=n,
        conv_kernel_size=kernel,
        device=device,
        seed=seed,
    )
    mixer = MistralGDPAttention(
        hidden_size=hidden_size,
        num_k_heads=num_heads,
        num_v_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=kernel,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        rms_norm_eps=1e-5,
        layer_id=0,
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        reduce_results=False,
        quant_config=None,
        params_dtype=torch.bfloat16,
        prefix="layers.0.attention",
    ).to(device)
    _load_gdp_weights(mixer, weights)
    return mixer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdp_draft_decode_scan_binds_its_own_chunk_hint(monkeypatch):
    """Each backend's decode metadata drops every cached plan and hint; a
    multi-token draft decode scan planned after another backend refreshed
    still plans from a host count bound to its own offsets."""
    from tokenspeed_kernel.ops.attention.gdn._triton import index

    device, width, bs = "cuda", 4, 2
    mixer = _make_gdp_mixer(decay_lower_bound=-20.0, device=device, seed=5000)

    def backend(is_draft):
        return _make_gdp_backend(
            num_heads=24,
            head_k_dim=128,
            head_v_dim=64,
            num_householder=3,
            decay_lower_bound=-20.0,
            spec_tokens=width,
            is_draft=is_draft,
            device=device,
        )

    def refresh(hybrid):
        hybrid.linear_attn_backend.refresh_decode_metadata(
            bs=bs,
            actual_bs=bs,
            req_pool_indices=torch.arange(bs, device=device, dtype=torch.int64),
            seq_lens=torch.full((bs,), 16, device=device, dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={
                "linear_attention": torch.tensor(
                    [[0, 1], [0, 2]], device=device, dtype=torch.int32
                )
            },
        )

    from tokenspeed_kernel.ops.attention.gdn.triton import (
        CAUSAL_CONV1D_BLOCK_M,
        build_causal_conv1d_prefill_metadata,
    )

    (draft, pool), (target, _) = backend(True), backend(False)
    refresh(draft)
    # The convolution needs prefill metadata that a decode refresh does not
    # build (as on main); supply it, as a capacity replay would, and keep
    # extend_seq_lens_cpu unset so the scan takes the uniform decode hint.
    metadata = draft.linear_attn_backend.forward_metadata
    metadata.conv_prefill_metadata = build_causal_conv1d_prefill_metadata(
        metadata.query_start_loc,
        torch.full((bs,), width, dtype=torch.int32),
        CAUSAL_CONV1D_BLOCK_M,
    )
    refresh(target)
    hinted = []
    lookup = index._hinted_total_chunks

    def spy(cu_seqlens, chunk_size):
        hinted.append(lookup(cu_seqlens, chunk_size))
        return hinted[-1]

    monkeypatch.setattr(index, "_hinted_total_chunks", spy)
    ctx = ForwardContext(
        attn_backend=draft,
        token_to_kv_pool=pool,
        bs=bs,
        num_extends=0,
        input_num_tokens=bs * width,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 0, 1),
    )
    x = torch.randn(bs * width, 256, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        mixer(x, ctx)
    assert hinted and all(count is not None for count in hinted)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_householder", [1, 3])
def test_gdp_backend_refuses_a_layer_decay_floor_it_does_not_commit_with(
    num_householder,
):
    """ReplaySSM commits recompute decay with the backend's floor, so a
    GDN or GDP layer passing another floor is refused before the scan."""
    device = "cuda"
    mixer = _make_gdp_mixer(
        decay_lower_bound=-1.0,
        device=device,
        seed=5001,
        num_householder=num_householder,
    )
    backend, pool = _make_gdp_backend(
        num_heads=24,
        head_k_dim=128,
        head_v_dim=64,
        num_householder=num_householder,
        decay_lower_bound=None,
        device=device,
    )
    lens_cpu = torch.tensor([8], dtype=torch.int32)
    backend.linear_attn_backend.init_forward_metadata(
        bs=1,
        num_extends=1,
        req_pool_indices=torch.tensor([0], device=device, dtype=torch.int64),
        seq_lens=lens_cpu.to(device),
        forward_mode=ForwardMode.EXTEND,
        block_tables={
            "linear_attention": torch.tensor([[0, 1]], device=device, dtype=torch.int32)
        },
        extend_seq_lens=lens_cpu.to(device),
        extend_seq_lens_cpu=lens_cpu,
        extend_prefix_lens=torch.zeros(1, device=device, dtype=torch.int32),
        extend_prefix_lens_cpu=torch.zeros(1, dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros(1, dtype=torch.int32),
        extend_prompt_lens_cpu=lens_cpu,
        extend_with_prefix=False,
        query_shard=None,
    )
    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=1,
        input_num_tokens=8,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(0, 0, 0, 1),
    )
    x = torch.randn(8, 256, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="disagrees with backend decay_lower_bound"):
        with torch.no_grad():
            mixer(x, ctx)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "num_householder, decay_lower_bound, gate_dtype",
    [(1, None, torch.bfloat16), (1, -20.0, torch.float32), (3, None, torch.float32)],
)
def test_gdp_prefill_gate_matches_decode_precision(
    monkeypatch, num_householder, decay_lower_bound, gate_dtype
):
    """Decode and replay compute the GDP update gate in FP32, so prefill does
    too, for one Householder update with a decay floor as for several; classic
    GDN keeps its BF16 gate."""
    from tokenspeed.runtime.layers.attention.backends.state import mamba

    device, n, heads, dim, tokens = "cuda", num_householder, 24, 128, 3
    backend, _ = _make_gdp_backend(
        num_heads=heads,
        head_k_dim=dim,
        head_v_dim=64,
        num_householder=n,
        decay_lower_bound=decay_lower_bound,
        device=device,
    )
    captured = {}

    class _Captured(Exception):
        pass

    def capture(*args, **kwargs):
        captured["beta"] = args[4]
        raise _Captured

    monkeypatch.setattr(mamba, "gdn_chunk_prefill", capture)
    bf16 = dict(device=device, dtype=torch.bfloat16)
    with pytest.raises(_Captured):
        backend.linear_attn_backend._prefill_scan(
            torch.randn(1, tokens, heads, dim, **bf16),
            torch.randn(1, tokens, heads, n, dim, **bf16),
            torch.randn(1, tokens, heads, n, 64, **bf16),
            torch.zeros(1, heads, 64, dim, device=device),
            torch.tensor([0, tokens], device=device, dtype=torch.int32),
            layer_id=0,
            A_log=torch.zeros(heads, device=device),
            dt_bias=torch.zeros(heads, device=device),
            D=None,
            a=torch.randn(tokens, heads, **bf16),
            b=torch.randn(tokens, heads * n, **bf16),
            g_raw=None,
            f_a_out=None,
            f_b_weight=None,
            beta_raw=None,
            seq_len=tokens,
            num_real_tokens=tokens,
            lower_bound=decay_lower_bound,
            qk_l2norm=True,
        )
    assert captured["beta"].dtype == gate_dtype
