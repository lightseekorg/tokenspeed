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

"""Whole Qwen4-Exp layers as one monokernel launch each, at the
Qwen3.8-Flash-Next and Qwen4-35B-A3B dimensions."""

from __future__ import annotations

import dataclasses
import functools

import pytest
import torch
import utils
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import qwen4_exp_reference as qref  # noqa: E402
from monokernel_testing import (  # noqa: E402
    random_mxfp4,
    round_mxfp4,
    softplus,
)
from qwen4_exp_reference import bf  # noqa: E402
from qwen4_exp_reference import fp8_rows  # noqa: E402
from qwen4_exp_reference import cos_sin as _cos_sin  # noqa: E402
from qwen4_exp_reference import gemma, index_norm, rotate  # noqa: E402
from tokenspeed_kernel.ops.attention.gdn import gdn_replay_commit  # noqa: E402
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (  # noqa: E402
    prepare_qwen4_exp_delta_layer,
    prepare_qwen4_exp_qsa_layer,
    qwen4_exp_delta_layer_decode,
    qwen4_exp_qsa_layer_decode,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (  # noqa: E402
    preprocess_n16_mxfp4_weights,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import (  # noqa: E402
    dims as qwen4_dims,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import (  # noqa: E402
    layer as layer_kernels,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import (  # noqa: E402
    moe_bf16,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import (  # noqa: E402
    weights as qwen4_weights,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import (  # noqa: E402
    dequantize_mxfp4,
)

HEAD = 128  # Gated DeltaNet head


def _cases(flash_next: list, qwen4: list) -> list:
    """pytest parameters for each case at its geometry, ``geo`` first."""
    params = []
    for geo, cases in ((qref.FLASH_NEXT, flash_next), (qref.QWEN4_35B, qwen4)):
        for case in cases:
            values = case if isinstance(case, tuple) else (case,)
            params.append(
                pytest.param(geo, *values, id="-".join([geo.name, *map(str, values)]))
            )
    return params


def _bf16_weight(rows: int, cols: int, g, scale: float = 0.02) -> torch.Tensor:
    return (torch.randn(rows, cols, generator=g) * scale).bfloat16().cuda()


def _dense(weight: torch.Tensor, weights_format: str):
    """``(prepare tensor, reference weight)`` of a BF16 projection weight:
    the weight itself, or for ``"fp8"`` its weight-only FP8 form (E4M3 rows
    and FP32 row scales, the AttnFP8 checkpoint's) and the FP32 values that
    form stands for."""
    if weights_format == "bf16":
        return weight, weight
    codes, scale = fp8_rows(weight)
    return (codes, scale), codes.float() * scale[:, None]


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``a`` and ``b`` hold the same bits (FP8 caches compare as
    bytes)."""
    if a.dtype == torch.float8_e4m3fn:
        a, b = a.view(torch.uint8), b.view(torch.uint8)
    return torch.equal(a, b)


class _Mixer:
    """A random ``GatedResidualSimple`` and TokenSpeed's two-launch mix."""

    def __init__(self, g, geo: qref.Geometry):
        hidden, width, lowrank = geo.hidden, geo.width, geo.lowrank
        self.hidden = hidden
        self.norm_w = (torch.randn(width, generator=g) * 0.1).bfloat16().cuda()
        self.down = _bf16_weight(lowrank, width, g, 0.01)
        self.inject = _bf16_weight(4, width, g, 0.01)
        self.up = _bf16_weight(width, lowrank, g, 0.05)
        # As TokenSpeed's GatedResidualSimple holds them (storage padded to
        # whole 8-row groups).
        pad = torch.zeros_like(self.inject)
        self.raw = (self.norm_w, torch.cat([self.down, self.inject, pad]), self.up)

    def __call__(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(mixed row, per-stream output gates)`` of streams ``h``."""
        hidden = self.hidden
        width = 4 * hidden
        streams = h.float().view(4, hidden)
        inv = torch.rsqrt(streams.square().mean(-1) + 1e-6)
        scale = 1.0 + self.norm_w.float().view(4, hidden)
        y = bf(streams * inv[:, None] * scale).flatten()
        halves = (slice(0, 2 * hidden), slice(2 * hidden, width))
        inj = sum(self.inject.float()[:, c] @ y[c] for c in halves)
        value = bf(self.down.float() @ y)
        lowrank = bf(value * torch.sigmoid(value))
        gate = torch.sigmoid(bf(self.up.float() @ lowrank)).view(4, hidden)
        mixed = bf((gate * y.view(4, hidden)).mean(0))
        return mixed, 2 * torch.sigmoid(bf(inj))


class _Moe:
    """A random sparse MoE block, TokenSpeed's banks of it and its math."""

    def __init__(self, g, geo: qref.Geometry):
        hidden, experts, inter = geo.hidden, geo.experts, geo.inter
        self.inter, self.top_k = inter, geo.top_k
        self.router_w = (
            (torch.randn(experts, hidden, generator=g) * 0.02).bfloat16().cuda()
        )
        self.gate_w = (torch.randn(hidden, generator=g) * 0.02).bfloat16().cuda()
        self.w13, self.s13 = random_mxfp4((experts, 2 * inter, hidden), g)
        self.w2, self.s2 = random_mxfp4((experts, hidden, inter), g)
        self.gu, self.gu_s = random_mxfp4((2 * inter, hidden), g)
        self.dn, self.dn_s = random_mxfp4((hidden, inter), g)
        bank = torch.nn.Module()
        for name, value in (
            ("w13_weight", self.w13),
            ("w13_weight_scale", self.s13),
            ("w2_weight", self.w2),
            ("w2_weight_scale", self.s2),
        ):
            bank.register_parameter(
                name, torch.nn.Parameter(value.clone(), requires_grad=False)
            )
        preprocess_n16_mxfp4_weights(bank)
        self.tensors = {
            "router_w": self.router_w,
            "shared_gate_w": self.gate_w[None, :],
            "experts": "mxfp4",
            "top_k": geo.top_k,
            "banks": (
                bank.w13_weight,
                bank.w13_weight_scale,
                bank.w2_weight,
                bank.w2_weight_scale,
            ),
            "shared_gu": (self.gu, self.gu_s),
            "shared_dn": (self.dn, self.dn_s),
        }

    def __call__(self, mixed: torch.Tensor) -> torch.Tensor:
        inter = self.inter
        logits = bf(self.router_w.float() @ mixed)
        top_w, top_e = torch.topk(torch.softmax(logits, 0), self.top_k)
        top_w = top_w / top_w.sum()

        def expert(wgu, sgu, wdn, sdn, routed):
            x = bf(dequantize_mxfp4(wgu, sgu) @ round_mxfp4(mixed[None])[0])
            silu = torch.nn.functional.silu(x[:inter])
            # The routed epilogue rounds silu(gate); the shared expert's not.
            x = bf((bf(silu) if routed else silu) * x[inter:])
            return bf(dequantize_mxfp4(wdn, sdn) @ round_mxfp4(x[None])[0])

        routed = bf(
            sum(
                top_w[i]
                * expert(self.w13[e], self.s13[e], self.w2[e], self.s2[e], True)
                for i, e in enumerate(top_e.tolist())
            )
        )
        gate = torch.sigmoid(self.gate_w.float() @ mixed)
        shared = expert(self.gu, self.gu_s, self.dn, self.dn_s, False)
        return bf(routed + gate * shared)


@functools.cache
def _bf16_experts(geo: qref.Geometry) -> dict:
    """Random BF16 experts (about 6.7 GB at the Qwen3.8-Flash-Next
    dimensions), as the MTP draft layer of the Quark checkpoint holds them:
    the prepare ops' ``"bf16"`` MoE tensors."""
    hidden, experts, inter = geo.hidden, geo.experts, geo.inter
    g = torch.Generator(device="cuda").manual_seed(5)

    def weight(*shape, scale):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).bfloat16()

    return {
        "router_w": weight(experts, hidden, scale=0.02),
        "shared_gate_w": weight(1, hidden, scale=0.02),
        "experts": "bf16",
        "top_k": geo.top_k,
        "w13": weight(experts, 2 * inter, hidden, scale=0.02),
        "w2": weight(experts, hidden, inter, scale=0.04),
        "shared_gu": weight(2 * inter, hidden, scale=0.02),
        "shared_dn": weight(hidden, inter, scale=0.04),
    }


def _mlp_half(w, mlp_mixer, moe):
    """The output streams from the attention half's streams ``w``."""
    mixed, gate = mlp_mixer(w.flatten())
    return bf(w + moe(mixed)[None, :] * gate[:, None])


class _Ple:
    """A random PLE block (one step of it) and TokenSpeed's fused-kernel math."""

    EOS = 9

    def __init__(self, g, token: int, context: tuple[int, int], geo: qref.Geometry):
        hidden, width = geo.hidden, geo.width
        self.hidden = hidden
        self.sizes = torch.tensor([97 + 2 * i for i in range(16)], dtype=torch.int64)
        self.offsets = torch.cumsum(self.sizes, 0) - self.sizes
        self.multipliers = torch.tensor([1000003, 999983, 1000033], dtype=torch.int64)
        rows = int(self.sizes.sum())
        self.table = (
            (torch.randn(rows, hidden // 16, generator=g) * 0.5).bfloat16().cuda()
        )
        self.kv = _bf16_weight(5 * hidden, hidden, g)
        self.gk, self.gq, self.gc = (
            (1 + 0.1 * torch.randn(width, generator=g)).bfloat16().cuda()
            for _ in range(3)
        )
        self.conv_w = (torch.randn(width, 1, 4, generator=g) * 0.5).bfloat16().cuda()
        self.state = torch.randn(4, width, 9, generator=g).bfloat16().cuda()
        self.context = torch.zeros(4, 2, dtype=torch.int64).cuda()
        self.context[1] = torch.tensor(context)
        self.token = torch.tensor([token], dtype=torch.int64).cuda()
        self.page_in = torch.tensor([1], dtype=torch.int32).cuda()
        self.page_out = torch.tensor([2], dtype=torch.int32).cuda()
        self.tensors = {
            "kv": self.kv,
            "norm_key": self.gk,
            "norm_query": self.gq,
            "norm_conv": self.gc,
            "conv_w": self.conv_w,
            "table": self.table,
            "table_scale": None,
            "multipliers": self.multipliers.cuda(),
            "sizes": self.sizes.cuda(),
            "offsets": self.offsets.cuda(),
            "eos": self.EOS,
        }
        self.initial = self.state[1].clone()
        self.ctx = context

    def step(self):
        return {
            "token": self.token,
            "context": self.context,
            "conv_state": self.state,
            "page_in": self.page_in,
            "page_out": self.page_out,
            "context_out": self.context,
            "conv_out": self.state,
        }

    def embedding(self) -> torch.Tensor:
        """TokenSpeed's n-gram ids and table gather, in Python integers."""
        t = int(self.token[0])
        older, newer = self.ctx
        if newer == self.EOS:
            older = self.EOS
        m0, m1, m2 = (int(m) for m in self.multipliers)
        rows = []
        for h in range(16):
            mixed = (t * m0) ^ (newer * m1)
            if h >= 8:
                mixed ^= older * m2
            rows.append(mixed % int(self.sizes[h]) + int(self.offsets[h]))
        return self.table[torch.tensor(rows).cuda()].flatten().float()

    def __call__(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(new streams, next conv state)`` of streams ``h``."""
        hidden = self.hidden
        width = 4 * hidden
        kv = bf(self.kv.float() @ self.embedding())
        value = kv[width:]
        streams, nrms = [], []
        for b in range(4):
            sl = slice(b * hidden, (b + 1) * hidden)

            def norm(x, gamma):
                return x * torch.rsqrt(x.square().mean() + 1e-6) * gamma[sl].float()

            kn = bf(norm(kv[sl], self.gk))
            qn = bf(norm(h[sl].float(), self.gq))
            gg = (kn * qn).sum() * (1.0 / hidden**0.5)
            gg = torch.sign(gg) * torch.sqrt(torch.clamp(gg.abs(), min=1e-6))
            gated = bf(torch.sigmoid(gg) * value)
            nrm = bf(norm(gated, self.gc))
            st = self.initial[sl].float()
            w = self.conv_w[sl, 0].float()
            acc = (
                w[:, 0] * st[:, 0]
                + w[:, 1] * st[:, 3]
                + w[:, 2] * st[:, 6]
                + w[:, 3] * nrm
            )
            act = bf(bf(torch.nn.functional.silu(acc)) + gated)
            streams.append(bf(act + h[sl].float()))
            nrms.append(nrm)
        next_state = torch.cat(
            [self.initial[:, 1:].float(), torch.cat(nrms)[:, None]], 1
        )
        return torch.cat(streams), next_state


# The PLE context is (t-2, t-1). An EOS t-1 blocks t-2 in the trigram heads.
# "fp8": weight-only FP8 in_proj_qkvzba and out_proj (the AttnFP8 checkpoint).
@pytest.mark.parametrize(
    ("geo", "ple_context", "weights_format"),
    _cases(
        [
            (None, "bf16"),
            ((1717, 3131), "bf16"),
            ((1717, _Ple.EOS), "bf16"),
            ((1717, 3131), "fp8"),
        ],
        [
            (None, "bf16"),
            ((1717, 3131), "bf16"),
            ((1717, _Ple.EOS), "bf16"),
            ((1717, 3131), "fp8"),
        ],
    ),
)
def test_delta_layer_matches_tokenspeed_math(geo, ple_context, weights_format):
    hidden, width, qkv, value = geo.hidden, geo.width, geo.qkv, geo.value
    value_heads, key = geo.value_heads, geo.key_heads * HEAD
    with_ple = ple_context is not None
    g = torch.Generator().manual_seed(0)
    dev = "cuda"
    h = (torch.randn(width, generator=g) * 3).bfloat16().cuda()
    attn_mixer, mlp_mixer = _Mixer(g, geo), _Mixer(g, geo)
    qkvzba = _bf16_weight(qkv + value + 2 * value_heads, hidden, g)
    conv_w = (torch.randn(qkv, 4, generator=g) * 0.5).bfloat16().cuda()
    conv_state = torch.randn(3, qkv, 3, generator=g).bfloat16().cuda()
    a_log = (torch.randn(value_heads, generator=g) * 0.5).cuda()
    dt_bias = (torch.randn(value_heads, generator=g) * 0.5).cuda()
    gdn_norm = (1 + 0.1 * torch.randn(HEAD, generator=g)).bfloat16().cuda()
    ssm = (torch.randn(3, value_heads, HEAD, HEAD, generator=g) * 0.1).cuda()
    slots = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    out_w = _bf16_weight(hidden, value, g)
    moe = _Moe(g, geo)
    ple_block = _Ple(g, 4242, ple_context, geo) if with_ple else None
    conv_before, ssm_before = conv_state.clone(), ssm.clone()

    qkvzba_in, qkvzba = _dense(qkvzba, weights_format)
    out_in, out_w = _dense(out_w, weights_format)
    tensors = {
        "attn_mixer": attn_mixer.raw,
        "qkvzba": qkvzba_in,
        "conv_w": conv_w,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "norm_w": gdn_norm,
        "out": out_in,
        "mlp_mixer": mlp_mixer.raw,
        **moe.tensors,
    }
    if with_ple:
        tensors["ple"] = ple_block.tensors
    assert (
        prepare_qwen4_exp_delta_layer(max_rows=9, tensors=tensors, dense_tiled=False)
        is None
    )
    fused = prepare_qwen4_exp_delta_layer(
        max_rows=1, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h_out = torch.empty_like(h)
    qwen4_exp_delta_layer_decode(
        fused,
        h[None, :],
        h_out[None, :],
        chain=1,
        conv_state=conv_state,
        ssm_state=ssm,
        state_in=slots[:1],
        state_out=slots[1:],
        conv_out=conv_state,
        conv_out_rows=slots[1:],
        replay=None,
        scratch=scratch,
        step=torch.full((1,), 3, dtype=torch.int32, device=dev),
        warm=None,
        layer_index=0,
        ple=ple_block.step() if with_ple else None,
    )
    torch.cuda.synchronize()
    h_in = h
    if with_ple:
        h, next_state = ple_block(h_in)
        torch.testing.assert_close(
            ple_block.state[2].float(), next_state, rtol=2e-2, atol=2e-2
        )
        assert ple_block.context[2].tolist() == [ple_context[1], 4242]

    # Attention half: mixer, Gated DeltaNet, output projection.
    mixed, attn_gate = attn_mixer(h)
    proj = bf(qkvzba.float() @ mixed)
    window = torch.cat([conv_before[1].float(), proj[:qkv, None]], 1)
    conv = (window * conv_w.float()).sum(1)
    q, k, v = bf(conv * torch.sigmoid(conv)).split([key, key, value])
    z = proj[qkv : qkv + value]
    b, a = proj[qkv + value :].split(value_heads)
    state = ssm_before[1].clone()
    outputs = []
    for vh in range(value_heads):
        kh = vh // (value_heads // geo.key_heads)
        qn = q[kh * HEAD : (kh + 1) * HEAD]
        kn = k[kh * HEAD : (kh + 1) * HEAD]
        qn = qn / torch.sqrt((qn * qn).sum() + 1e-6)
        kn = kn / torch.sqrt((kn * kn).sum() + 1e-6)
        decay = torch.exp(-torch.exp(a_log[vh]) * softplus(a[vh] + dt_bias[vh]))
        st = state[vh] * decay
        delta = torch.sigmoid(b[vh]) * (v[vh * HEAD : (vh + 1) * HEAD] - st @ kn)
        state[vh] = st + delta[:, None] * kn[None, :]
        o = bf((state[vh] @ qn) * HEAD**-0.5)
        o = o * torch.rsqrt(o.square().mean() + 1e-6)
        zz = z[vh * HEAD : (vh + 1) * HEAD]
        outputs.append(bf(o * torch.sigmoid(zz) * gdn_norm.float()))
    attn = bf(out_w.float() @ torch.cat(outputs))
    w = bf(h.float().view(4, hidden) + attn[None, :] * attn_gate[:, None])

    ref = _mlp_half(w, mlp_mixer, moe)

    # With PLE the recurrence starts from streams that already carry BF16
    # rounding differences of the PLE block.
    atol = 1e-2 if with_ple else 1e-4
    torch.testing.assert_close(ssm[2], state, rtol=1e-3, atol=atol)
    assert torch.equal(ssm[1], ssm_before[1])
    assert torch.equal(conv_state[1], conv_before[1])
    # MXFP4 codes may round apart on a few elements. Compare streams in bulk.
    got = h_out.float().view(4, hidden)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=5e-2)


# L = 999 completes compressed block 249. 250 blocks need no top-k. L = 2998
# has 749 complete blocks, all with score 0 (the compressed cache is zero).
# Thus the top-k keeps blocks 0 .. 511 (ties go to the lower block). With
# ``final``, the layer also runs the model's final mixer (the last layer).
# An FP8 E4M3 KV cache (unit scale) holds the token's k and v rounded once.
@pytest.mark.parametrize(
    ("geo", "L", "final", "kv_dtype", "fp8_proj"),
    _cases(
        [
            (999, False, torch.bfloat16, False),
            (2998, False, torch.bfloat16, False),
            (999, True, torch.bfloat16, False),
            (999, False, torch.float8_e4m3fn, False),
            (2998, True, torch.float8_e4m3fn, False),
            # Weight-only FP8 projections: the AttnFP8 checkpoint's QSA layer.
            (2998, True, torch.float8_e4m3fn, True),
        ],
        [
            (999, False, torch.bfloat16, False),
            (2998, True, torch.bfloat16, False),
            (2998, True, torch.float8_e4m3fn, False),
            (2998, True, torch.float8_e4m3fn, True),
        ],
    ),
)
def test_qsa_layer_matches_tokenspeed_math(geo, L, final, kv_dtype, fp8_proj):
    hidden, width, lowrank, heads = geo.hidden, geo.width, geo.lowrank, geo.heads
    k_off, v_off, qkv_n = 2 * heads * 256, (2 * heads + 2) * 256, geo.qkv_n
    page, max_pos = 256, 4096
    g = torch.Generator().manual_seed(1)
    dev = "cuda"
    h = (torch.randn(width, generator=g) * 3).bfloat16().cuda()
    attn_mixer, mlp_mixer = _Mixer(g, geo), _Mixer(g, geo)
    qkv = _bf16_weight(qkv_n, hidden, g)
    idx = _bf16_weight(640, hidden, g)
    out_w = _bf16_weight(hidden, heads * 256, g)
    q_norm_w = (torch.randn(256, generator=g) * 0.1).bfloat16().cuda()
    k_norm_w = (torch.randn(256, generator=g) * 0.1).bfloat16().cuda()
    iq_w = (torch.randn(128, generator=g) * 0.1).bfloat16().cuda()
    ik_w = (torch.randn(128, generator=g) * 0.1).bfloat16().cuda()
    moe = _Moe(g, geo)
    table = _cos_sin(max_pos)
    n_pages = max_pos // page
    full_table = (torch.randperm(n_pages, generator=g) + 1).int().cuda()
    k_cache = torch.randn((n_pages + 1) * page, 2, 256, generator=g).to(kv_dtype)
    v_cache = torch.randn((n_pages + 1) * page, 2, 256, generator=g).to(kv_dtype)
    k_cache, v_cache = k_cache.cuda(), v_cache.cuda()
    qsa_table = (torch.randperm(max_pos // 256, generator=g) + 1).int().cuda()
    compressed = torch.zeros(
        max_pos // 256 + 1, 64, 1, 128, dtype=torch.bfloat16
    ).cuda()
    recent_table = (torch.randperm(max_pos // 64, generator=g) + 1).int().cuda()
    raw_key = torch.randn(max_pos // 64 + 1, 4, 1, 128, generator=g).bfloat16().cuda()
    rope_position = torch.zeros(max_pos // 64 + 1, 3, dtype=torch.int64, device=dev)
    ring = int(recent_table[L // 64])
    rope_position[ring] = (L // 4) * 4
    raw_before = raw_key.clone()
    slot = lambda t: int(full_table[t // page]) * page + t % page  # noqa: E731
    complete = (L + 1) // 4
    if complete <= 512:
        attended = range(L)
    else:
        attended = [*range(512 * 4), *range(complete * 4, L)]
    kt = torch.stack([k_cache[slot(t)].float() for t in attended])
    vt = torch.stack([v_cache[slot(t)].float() for t in attended])

    weights_format = "fp8" if fp8_proj else "bf16"
    qkv_in, qkv = _dense(qkv, weights_format)
    idx_in, idx = _dense(idx, weights_format)
    out_in, out_w = _dense(out_w, weights_format)
    tensors = {
        "attn_mixer": attn_mixer.raw,
        "qkv": qkv_in,
        "index_qk": idx_in,
        "q_norm_w": q_norm_w,
        "k_norm_w": k_norm_w,
        "iq_norm_w": iq_w,
        "ik_norm_w": ik_w,
        "index_compress": 4,
        "index_topk_blocks": 512,
        "index_max_positions": 262144,
        "out": out_in,
        "mlp_mixer": mlp_mixer.raw,
        **moe.tensors,
    }
    final_mixer = _Mixer(g, geo) if final else None
    if final:
        # Like the model's final mixer: no inject rows in the projection.
        norm_w, projection, up = final_mixer.raw
        tensors["final_mixer"] = (norm_w, projection[:lowrank], up)
    fused = prepare_qwen4_exp_qsa_layer(max_rows=1, tensors=tensors, dense_tiled=False)
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h_out = torch.empty_like(h)
    mixed_out = torch.empty(1, hidden, dtype=torch.bfloat16, device=dev)
    step = torch.tensor([5, 0], dtype=torch.int32, device=dev)
    qwen4_exp_qsa_layer_decode(
        fused,
        h[None, :],
        h_out[None, :],
        chain=1,
        cos_sin=table,
        positions=torch.full((3, 1), L, dtype=torch.int64, device=dev),
        seq_len=torch.tensor([L + 1], dtype=torch.int32, device=dev),
        full_table=full_table[None],
        page_size=page,
        k_cache=k_cache,
        v_cache=v_cache,
        qsa_table=qsa_table[None],
        recent_table=recent_table[None],
        compressed=compressed,
        raw_key=raw_key,
        rope_position=rope_position,
        staging=None,
        draft=None,
        accepted=None,
        scratch=scratch,
        step=step,
        layer_index=3,
        mixed_out=mixed_out if final else None,
        advance_step=final,
    )
    torch.cuda.synchronize()
    # The final layer's launch (a forward's last) moves the step on as it
    # ends; the count of its finished CTAs is 0 again.
    assert step.tolist() == ([6, 0] if final else [5, 0])

    # Attention half: mixer, projections, prologue, attention, output gate.
    mixed, attn_gate = attn_mixer(h)
    proj = bf(qkv.float() @ mixed)
    idx_proj = bf(idx.float() @ mixed)
    q = [
        bf(rotate(gemma(proj[i * 512 : i * 512 + 256], q_norm_w), table, L))
        for i in range(heads)
    ]
    # The cache rounds the FP32 k once, and the BF16 v, to its dtype.
    k_new = torch.stack(
        [
            rotate(
                gemma(proj[k_off + i * 256 : k_off + 256 + i * 256], k_norm_w),
                table,
                L,
            )
            .to(kv_dtype)
            .float()
            for i in range(2)
        ]
    )
    v_new = proj[v_off:qkv_n].view(2, 256).to(kv_dtype).float()
    keys = torch.cat([kt, k_new[None]])
    values = torch.cat([vt, v_new[None]])
    outs = []
    for i in range(heads):
        p = torch.softmax(keys[:, i // geo.group] @ q[i] / 16.0, 0)
        a = bf(p @ values[:, i // geo.group])
        outs.append(bf(a * torch.sigmoid(proj[i * 512 + 256 : i * 512 + 512])))
    attn = bf(out_w.float() @ torch.cat(outs))
    w = bf(h.float().view(4, hidden) + attn[None, :] * attn_gate[:, None])
    ref = _mlp_half(w, mlp_mixer, moe)

    # Caches: the token's KV, its raw index key, the block it completes. The
    # kernel's projections may differ from the reference's in the last BF16
    # bit, which can move an FP8 value by one E4M3 step (3 mantissa bits).
    kv_tol = (
        {"rtol": 2e-2, "atol": 2e-2}
        if kv_dtype == torch.bfloat16
        else {"rtol": 2**-3 + 1e-3, "atol": 2**-8}
    )
    torch.testing.assert_close(k_cache[slot(L)].float(), k_new, **kv_tol)
    torch.testing.assert_close(v_cache[slot(L)].float(), v_new, **kv_tol)
    k_raw = idx_proj[512:]
    torch.testing.assert_close(
        raw_key[ring, L % 4, 0].float(), k_raw, rtol=2e-2, atol=2e-2
    )
    if (L + 1) % 4 == 0:
        members = [raw_before[ring, (L - o) % 4, 0].float() for o in (3, 2, 1)]
        pooled = (
            ((members[0] + members[1]) + members[2]) + raw_key[ring, L % 4, 0].float()
        ) / 4
        ck = bf(
            rotate(index_norm(pooled, (ik_w + 1.0).bfloat16()), table, (L // 4) * 4)
        )
        loc = int(qsa_table[L // 256]) * 256 + L % 256
        row = (loc // 256) * 64 + (loc % 256) // 4
        torch.testing.assert_close(
            compressed[row // 64, row % 64, 0].float(), ck, rtol=2e-2, atol=2e-2
        )
    got = h_out.float().view(4, hidden)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=5e-2)
    if final:
        # The final mixer on the layer's own output streams.
        ref_mixed, _ = final_mixer(h_out)
        torch.testing.assert_close(
            mixed_out[0].float(), ref_mixed.float(), rtol=1e-2, atol=1e-2
        )


def _delta_tensors(g, with_ple: bool, geo: qref.Geometry) -> dict:
    """A random Gated DeltaNet layer's ``prepare`` tensors."""
    hidden, qkv, value, value_heads = geo.hidden, geo.qkv, geo.value, geo.value_heads
    attn_mixer, mlp_mixer, moe = _Mixer(g, geo), _Mixer(g, geo), _Moe(g, geo)
    tensors = {
        "attn_mixer": attn_mixer.raw,
        "qkvzba": _bf16_weight(qkv + value + 2 * value_heads, hidden, g),
        "conv_w": (torch.randn(qkv, 4, generator=g) * 0.5).bfloat16().cuda(),
        "a_log": (torch.randn(value_heads, generator=g) * 0.5).cuda(),
        "dt_bias": (torch.randn(value_heads, generator=g) * 0.5).cuda(),
        "norm_w": (1 + 0.1 * torch.randn(HEAD, generator=g)).bfloat16().cuda(),
        "out": _bf16_weight(hidden, value, g),
        "mlp_mixer": mlp_mixer.raw,
        **moe.tensors,
    }
    if with_ple:
        tensors["ple"] = _Ple(g, 4242, (1717, 3131), geo).tensors
    return tensors


@pytest.mark.parametrize("geo, rows", _cases([1, 4], [1, 8]))
def test_fp8_ple_table_equals_its_dequantized_bf16_table(geo, rows):
    """A layer whose PLE table is FP8 E4M3 with a scalar scale computes and
    writes exactly what it does with the BF16 table of the values that
    TokenSpeed's device lookup dequantizes, ``bf16(float(fp8) * scale)``."""
    width, qkv, value_heads = geo.width, geo.qkv, geo.value_heads
    g = torch.Generator().manual_seed(31)
    dev = "cuda"
    tensors = _delta_tensors(g, True, geo)
    scale = 0.0234375
    fp8 = (tensors["ple"]["table"].float() / scale).to(torch.float8_e4m3fn)
    dequantized = (fp8.float() * scale).bfloat16()
    page_in = torch.arange(rows, dtype=torch.int32, device=dev) * 2 + 1
    page_out = page_in + 1
    pages = 2 * rows + 1
    h = (torch.randn(rows, width, generator=g) * 3).bfloat16().cuda()
    initial = {
        "conv": torch.randn(pages, qkv, 3, generator=g).bfloat16().cuda(),
        "ssm": (torch.randn(pages, value_heads, HEAD, HEAD, generator=g) * 0.1).cuda(),
        "ple_state": torch.randn(pages, width, 9, generator=g).bfloat16().cuda(),
        "context": torch.randint(10, 9000, (pages, 2), generator=g).cuda(),
    }
    tokens = torch.randint(10, 9000, (rows,), generator=g).cuda()

    def run(table, table_scale, step):
        ple = {**tensors["ple"], "table": table, "table_scale": table_scale}
        fused = prepare_qwen4_exp_delta_layer(
            max_rows=rows, tensors={**tensors, "ple": ple}, dense_tiled=False
        )
        scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
        state = {k: v.clone() for k, v in initial.items()}
        state["h_out"] = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
        qwen4_exp_delta_layer_decode(
            fused,
            h,
            state["h_out"],
            chain=1,
            conv_state=state["conv"],
            ssm_state=state["ssm"],
            state_in=page_in,
            state_out=page_out,
            conv_out=state["conv"],
            conv_out_rows=page_out,
            replay=None,
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            warm=None,
            layer_index=0,
            ple={
                "token": tokens,
                "context": state["context"],
                "conv_state": state["ple_state"],
                "page_in": page_in,
                "page_out": page_out,
                "context_out": state["context"],
                "conv_out": state["ple_state"],
            },
        )
        torch.cuda.synchronize()
        return state

    quantized = run(fp8, scale, 3)
    reference = run(dequantized, None, 4)
    for name in reference:
        assert torch.equal(quantized[name], reference[name]), name


@pytest.mark.parametrize("geo, with_ple", _cases([False, True], [False, True]))
def test_one_row_input_equals_repeated_streams(geo, with_ple):
    """A layer given one row (stream stride 0, the first layer's embedding)
    computes exactly what it computes from the row repeated as four streams."""
    hidden, width, qkv, value_heads = geo.hidden, geo.width, geo.qkv, geo.value_heads
    g = torch.Generator().manual_seed(2)
    dev = "cuda"
    tensors = _delta_tensors(g, with_ple, geo)
    ple_block = _Ple(g, 4242, (1717, 3131), geo) if with_ple else None
    if with_ple:
        tensors["ple"] = ple_block.tensors
    fused = prepare_qwen4_exp_delta_layer(
        max_rows=1, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    conv0 = torch.randn(3, qkv, 3, generator=g).bfloat16().cuda()
    ssm0 = (torch.randn(3, value_heads, HEAD, HEAD, generator=g) * 0.1).cuda()
    row = (torch.randn(1, hidden, generator=g) * 3).bfloat16().cuda()
    slots = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    results = []
    for step, streams in enumerate((row, row.repeat(1, 4))):
        conv, ssm = conv0.clone(), ssm0.clone()
        # Both runs read the same input pages (they write page 2 only).
        ple_step = ple_block.step() if with_ple else None
        h_out = torch.empty(1, width, dtype=torch.bfloat16, device=dev)
        qwen4_exp_delta_layer_decode(
            fused,
            streams,
            h_out,
            chain=1,
            conv_state=conv,
            ssm_state=ssm,
            state_in=slots[:1],
            state_out=slots[1:],
            conv_out=conv,
            conv_out_rows=slots[1:],
            replay=None,
            scratch=scratch,
            step=torch.full((1,), 7 + step, dtype=torch.int32, device=dev),
            warm=None,
            layer_index=0,
            ple=ple_step,
        )
        torch.cuda.synchronize()
        results.append((h_out, ssm[2], conv[2]))
    for one_row, repeated in zip(*results):
        assert torch.equal(one_row, repeated)


# Up to 2 rows B1 also runs the recurrence (layer._delta_stages): a block of
# 2. Past them, a block of 4 (MTP's, each conv tap reaching back into the
# block) with and without the PLE block, two requests' blocks of 2, and two
# requests' blocks of 4 (8 rows) with and without the PLE block.
@pytest.mark.parametrize(
    "geo, requests, chain, with_ple",
    _cases(
        [
            (1, 2, False),
            (1, 4, True),
            (2, 2, True),
            # An MTP verify of 2 requests (8 rows).
            (2, 4, False),
            (2, 4, True),
        ],
        [(1, 2, False), (1, 4, True), (2, 4, False), (2, 4, True)],
    ),
)
def test_delta_layer_verify_equals_decode_steps(geo, requests, chain, with_ple):
    """A verify launch of ``chain`` tokens per request computes what as many
    one-token decode steps do. It gives:

    * the same output streams,
    * GDN conv windows and PLE context in scratch, plus compact PLE conv inputs
      that commit the same state for every accepted prefix,
    * a replay payload from which TokenSpeed's replay commit rebuilds the
      state after the last token.

    It writes no state page."""
    width, qkv, value_heads = geo.width, geo.qkv, geo.value_heads
    key = geo.key_heads * HEAD
    g = torch.Generator().manual_seed(40 + requests * chain)
    dev = "cuda"
    rows = requests * chain
    tensors = _delta_tensors(g, with_ple, geo)
    fused = prepare_qwen4_exp_delta_layer(
        max_rows=rows, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    # Request r reads page base[r]. Decode step t writes page base[r] + 1 + t.
    base = torch.arange(requests, dtype=torch.int32, device=dev) * (chain + 1) + 1
    pages = requests * (chain + 1) + 1
    conv0 = torch.randn(pages, qkv, 3, generator=g).bfloat16().cuda()
    ssm0 = (torch.randn(pages, value_heads, HEAD, HEAD, generator=g) * 0.1).cuda()
    h = (torch.randn(rows, width, generator=g) * 3).bfloat16().cuda()
    t = torch.arange(chain, dtype=torch.int32, device=dev)
    scratch_rows = ((base - 1)[:, None] + 1 + t[None, :]).flatten()
    tokens = torch.randint(10, 9000, (rows,), generator=g).cuda()
    context0 = torch.randint(10, 9000, (pages, 2), generator=g).cuda()
    ple0 = torch.randn(pages, width, 9, generator=g).bfloat16().cuda()
    context, ple_state = context0.clone(), ple0.clone()
    context_windows = torch.zeros(
        requests * (chain + 1), 2, dtype=torch.int64, device=dev
    )
    ple_windows = torch.zeros(
        requests * (chain + 1), width, 9, dtype=torch.bfloat16, device=dev
    )

    conv, ssm = conv0.clone(), ssm0.clone()
    windows = torch.zeros(
        requests * (chain + 1), qkv, 3, dtype=torch.bfloat16, device=dev
    )
    payload = torch.zeros(
        rows, qkv - key + 2 * value_heads, dtype=torch.bfloat16, device=dev
    )
    h_verify = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
    qwen4_exp_delta_layer_decode(
        fused,
        h,
        h_verify,
        chain=chain,
        conv_state=conv,
        ssm_state=ssm,
        state_in=base,
        state_out=torch.full((requests,), -1, dtype=torch.int32, device=dev),
        conv_out=windows,
        conv_out_rows=scratch_rows,
        replay=payload,
        scratch=scratch,
        step=torch.full((1,), 3, dtype=torch.int32, device=dev),
        warm=fused.late_weights,
        layer_index=0,
        ple=(
            {
                "token": tokens,
                "context": context,
                "conv_state": ple_state,
                "page_in": base,
                "page_out": scratch_rows,
                "context_out": context_windows,
                "conv_out": ple_windows,
            }
            if with_ple
            else None
        ),
    )
    torch.cuda.synchronize()
    assert torch.equal(conv, conv0) and torch.equal(ssm, ssm0)
    assert torch.equal(context, context0) and torch.equal(ple_state, ple0)

    h_steps = torch.empty_like(h_verify)
    for step in range(chain):
        token = torch.arange(requests, device=dev) * chain + step
        h_out = torch.empty(requests, width, dtype=torch.bfloat16, device=dev)
        qwen4_exp_delta_layer_decode(
            fused,
            h[token],
            h_out,
            chain=1,
            conv_state=conv,
            ssm_state=ssm,
            state_in=base + step,
            state_out=base + step + 1,
            conv_out=conv,
            conv_out_rows=base + step + 1,
            replay=None,
            scratch=scratch,
            step=torch.full((1,), 100 + step, dtype=torch.int32, device=dev),
            warm=None,
            layer_index=0,
            ple=(
                {
                    "token": tokens[token],
                    "context": context,
                    "conv_state": ple_state,
                    "page_in": base + step,
                    "page_out": base + step + 1,
                    "context_out": context,
                    "conv_out": ple_state,
                }
                if with_ple
                else None
            ),
        )
        h_steps[token] = h_out
    torch.cuda.synchronize()
    assert torch.equal(h_verify, h_steps)
    for r in range(requests):
        first = int(base[r])
        for step in range(chain):
            row = (first - 1) + 1 + step
            assert torch.equal(windows[row], conv[first + 1 + step])
            if with_ple:
                assert torch.equal(context_windows[row], context[first + 1 + step])

    if with_ple:
        from tokenspeed_kernel.ops.kvcache.triton import copy_state_rows_compact

        restored = torch.empty(requests, width, 9, dtype=torch.bfloat16, device=dev)
        request_ids = torch.arange(requests, device=dev, dtype=torch.int64)
        source_base = request_ids * (chain + 1)
        source_addresses = torch.tensor(
            [ple_windows.data_ptr()], device=dev, dtype=torch.uint64
        )
        destination_addresses = torch.tensor(
            [restored.data_ptr()], device=dev, dtype=torch.uint64
        )
        strides = torch.tensor([restored.stride(0)], device=dev, dtype=torch.int64)
        for accepted in range(chain + 1):
            accepted_counts = (request_ids + accepted) % (chain + 1)
            copy_state_rows_compact(
                source_addresses,
                destination_addresses,
                source_base + accepted_counts,
                request_ids,
                row_bytes=restored[0].numel() * restored.element_size(),
                dst_row_strides=strides,
                scratch=ple_windows,
                verify_width=chain,
            )
            assert torch.equal(restored, ple_state[base + accepted_counts])

    replayed = ssm0.clone()
    gdn_replay_commit(
        payload[None],
        torch.stack((tensors["a_log"], tensors["dt_bias"]))[None].float(),
        state_addresses=torch.tensor(
            [replayed.data_ptr()], dtype=torch.uint64, device=dev
        ),
        state_row_strides=torch.tensor(
            [replayed.stride(0)], dtype=torch.int64, device=dev
        ),
        read_indices=base[None],
        write_indices=(base + chain)[None],
        accepted_length=torch.full((requests,), chain, dtype=torch.int32, device=dev),
        draft_token_num=chain,
        geometry=(geo.key_heads, value_heads, HEAD, HEAD),
        state_dtype=torch.float32,
        # The pool is one fresh allocation, and its row stride is a multiple of
        # 16 bytes.
        rows_aligned=True,
        request_mask=None,
        selected_requests=None,
    )
    final = (base + chain).long()
    torch.testing.assert_close(replayed[final], ssm[final], rtol=1e-4, atol=1e-5)


# 2 rows (B1 also runs the recurrence), 3 and 4 past them, and 6 and 8 in
# blocks of 8 (layer.MAX_ROWS); the PLE block's rows at 4 and 8.
@pytest.mark.parametrize(
    "geo, rows, with_ple",
    _cases(
        [(2, False), (3, False), (4, False), (4, True), (8, False), (8, True)],
        [(2, False), (3, True), (5, False), (8, False), (8, True)],
    ),
)
def test_delta_layer_rows_equal_one_row_launches(geo, rows, with_ple):
    """Each request row of a multi-row launch computes and writes exactly
    what a launch of that row alone does."""
    width, qkv, value_heads = geo.width, geo.qkv, geo.value_heads
    g = torch.Generator().manual_seed(10 + rows)
    dev = "cuda"
    tensors = _delta_tensors(g, with_ple, geo)
    fused = prepare_qwen4_exp_delta_layer(
        max_rows=rows, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    pages = 2 * rows + 1
    # Row r reads page 1 + 2 r and writes page 2 + 2 r.
    page_in = torch.arange(rows, dtype=torch.int32, device=dev) * 2 + 1
    page_out = page_in + 1
    h = (torch.randn(rows, width, generator=g) * 3).bfloat16().cuda()
    initial = {
        "conv": torch.randn(pages, qkv, 3, generator=g).bfloat16().cuda(),
        "ssm": (torch.randn(pages, value_heads, HEAD, HEAD, generator=g) * 0.1).cuda(),
        "ple_state": torch.randn(pages, width, 9, generator=g).bfloat16().cuda(),
        "context": torch.randint(10, 9000, (pages, 2), generator=g).cuda(),
    }
    tokens = torch.randint(10, 9000, (rows,), generator=g).cuda()

    def run(state, rows_of_launch, step):
        for first in range(0, rows, rows_of_launch):
            r = slice(first, first + rows_of_launch)
            h_out = state["h_out"][r]
            ple = (
                {
                    "token": tokens[r],
                    "context": state["context"],
                    "conv_state": state["ple_state"],
                    "page_in": page_in[r],
                    "page_out": page_out[r],
                    "context_out": state["context"],
                    "conv_out": state["ple_state"],
                }
                if with_ple
                else None
            )
            qwen4_exp_delta_layer_decode(
                fused,
                h[r],
                h_out,
                chain=1,
                conv_state=state["conv"],
                ssm_state=state["ssm"],
                state_in=page_in[r],
                state_out=page_out[r],
                conv_out=state["conv"],
                conv_out_rows=page_out[r],
                replay=None,
                scratch=scratch,
                step=torch.full((1,), step + first, dtype=torch.int32, device=dev),
                warm=None,
                layer_index=0,
                ple=ple,
            )
        torch.cuda.synchronize()

    together = {k: v.clone() for k, v in initial.items()}
    alone = {k: v.clone() for k, v in initial.items()}
    together["h_out"] = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
    alone["h_out"] = torch.empty_like(together["h_out"])
    run(together, rows, 3)
    run(alone, 1, 100)
    for name in together:
        assert torch.equal(together[name], alone[name]), name


@pytest.mark.parametrize("geo", _cases([()], [()]))
def test_warming_the_next_layer_changes_no_result(geo):
    """A 4-row launch that warms the next layer's weights computes and
    writes exactly what it does without warming, and leaves the warm words
    unchanged (here a count that is not a multiple of a CTA's load step)."""
    width, qkv, value_heads = geo.width, geo.qkv, geo.value_heads
    g = torch.Generator().manual_seed(21)
    dev = "cuda"
    rows = 4
    fused = prepare_qwen4_exp_delta_layer(
        max_rows=rows, tensors=_delta_tensors(g, False, geo), dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    page_in = torch.arange(rows, dtype=torch.int32, device=dev) * 2 + 1
    page_out = page_in + 1
    h = (torch.randn(rows, width, generator=g) * 3).bfloat16().cuda()
    initial = {
        "conv": torch.randn(2 * rows + 1, qkv, 3, generator=g).bfloat16().cuda(),
        "ssm": (
            torch.randn(2 * rows + 1, value_heads, HEAD, HEAD, generator=g) * 0.1
        ).cuda(),
    }
    warm = torch.randint(-(2**31), 2**31 - 1, (1_000_004,), dtype=torch.int32).cuda()
    warm0 = warm.clone()

    def run(warm_words):
        state = {k: v.clone() for k, v in initial.items()}
        h_out = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
        qwen4_exp_delta_layer_decode(
            fused,
            h,
            h_out,
            chain=1,
            conv_state=state["conv"],
            ssm_state=state["ssm"],
            state_in=page_in,
            state_out=page_out,
            conv_out=state["conv"],
            conv_out_rows=page_out,
            replay=None,
            scratch=scratch,
            step=torch.full(
                (1,), 40 if warm_words is None else 41, dtype=torch.int32, device=dev
            ),
            layer_index=0,
            ple=None,
            warm=warm_words,
        )
        torch.cuda.synchronize()
        return h_out, state

    cold_out, cold_state = run(None)
    warm_out, warm_state = run(warm)
    assert torch.equal(cold_out, warm_out)
    for name in cold_state:
        assert torch.equal(cold_state[name], warm_state[name]), name
    assert torch.equal(warm, warm0)


def _qsa_tensors(g, final: bool, experts: str, geo: qref.Geometry) -> dict:
    """A random QSA layer's ``prepare`` tensors, with MXFP4 or BF16
    (``experts``) experts."""
    hidden = geo.hidden
    attn_mixer, mlp_mixer = _Mixer(g, geo), _Mixer(g, geo)
    moe = _Moe(g, geo).tensors if experts == "mxfp4" else _bf16_experts(geo)
    tensors = {
        "attn_mixer": attn_mixer.raw,
        "qkv": _bf16_weight(geo.qkv_n, hidden, g),
        "index_qk": _bf16_weight(640, hidden, g),
        "q_norm_w": (torch.randn(256, generator=g) * 0.1).bfloat16().cuda(),
        "k_norm_w": (torch.randn(256, generator=g) * 0.1).bfloat16().cuda(),
        "iq_norm_w": (torch.randn(128, generator=g) * 0.1).bfloat16().cuda(),
        "ik_norm_w": (torch.randn(128, generator=g) * 0.1).bfloat16().cuda(),
        "index_compress": 4,
        "index_topk_blocks": 512,
        "index_max_positions": 262144,
        "out": _bf16_weight(hidden, geo.heads * 256, g),
        "mlp_mixer": mlp_mixer.raw,
        **moe,
    }
    if final:
        norm_w, projection, up = _Mixer(g, geo).raw
        tensors["final_mixer"] = (norm_w, projection[: geo.lowrank], up)
    return tensors


# Rows at different positions. 2998 needs the top-k (749 complete blocks).
# Q6 merges at most 4 rows of tasks at once (qsa.merge_rows): 2 rows, and 4
# and 8 rows with either experts' format, and with an FP8 KV cache.
@pytest.mark.parametrize(
    ("geo", "lengths", "final", "experts", "kv_dtype"),
    _cases(
        [
            ((999, 37), False, "mxfp4", torch.bfloat16),
            ((999, 2998, 64, 1203), True, "mxfp4", torch.bfloat16),
            ((999, 2998, 64, 1203), True, "bf16", torch.bfloat16),
            ((999, 2998, 64, 1203, 37, 1500, 400, 2050), True, "mxfp4", torch.bfloat16),
            ((999, 2998, 64, 1203, 37, 1500, 400, 2050), False, "bf16", torch.bfloat16),
            ((999, 2998, 64, 1203), True, "mxfp4", torch.float8_e4m3fn),
        ],
        [
            ((999, 37), False, "mxfp4", torch.bfloat16),
            ((999, 2998, 64), True, "bf16", torch.bfloat16),
            ((999, 2998, 64, 1203, 37, 1500, 400, 2050), True, "mxfp4", torch.bfloat16),
            ((999, 2998, 64, 1203, 37, 1500, 400, 2050), False, "bf16", torch.bfloat16),
            ((999, 2998, 64, 1203), True, "mxfp4", torch.float8_e4m3fn),
        ],
    ),
)
def test_qsa_layer_rows_equal_one_row_launches(geo, lengths, final, experts, kv_dtype):
    """Each request row of a multi-row launch computes and writes exactly
    what a launch of that row alone does."""
    hidden, width = geo.hidden, geo.width
    rows, page, max_pos = len(lengths), 256, 4096
    g = torch.Generator().manual_seed(20 + rows)
    dev = "cuda"
    tensors = _qsa_tensors(g, final, experts, geo)
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=rows, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h = (torch.randn(rows, width, generator=g) * 3).bfloat16().cuda()
    L = torch.tensor(lengths, device=dev)

    def tables(per_row: int) -> torch.Tensor:
        """Disjoint page tables of ``per_row`` pages per row (page 0 unused)."""
        perm = torch.randperm(rows * per_row, generator=g) + 1
        return perm.view(rows, per_row).int().cuda()

    full_table, qsa_table, recent_table = (
        tables(max_pos // page),
        tables(max_pos // 256),
        tables(max_pos // 64),
    )
    ring_pages = rows * (max_pos // 64) + 1
    initial = {
        "k_cache": torch.randn((rows * max_pos // page + 1) * page, 2, 256, generator=g)
        .to(kv_dtype)
        .cuda(),
        "v_cache": torch.randn((rows * max_pos // page + 1) * page, 2, 256, generator=g)
        .to(kv_dtype)
        .cuda(),
        "compressed": (
            torch.randn(rows * max_pos // 256 + 1, 64, 1, 128, generator=g) * 0.1
        )
        .bfloat16()
        .cuda(),
        "raw_key": torch.randn(ring_pages, 4, 1, 128, generator=g).bfloat16().cuda(),
        "rope_position": torch.zeros(ring_pages, 3, dtype=torch.int64, device=dev),
    }
    for r, length in enumerate(lengths):
        ring = int(recent_table[r, length // 64])
        initial["rope_position"][ring] = (length // 4) * 4

    def run(state, rows_of_launch, step):
        for first in range(0, rows, rows_of_launch):
            r = slice(first, first + rows_of_launch)
            qwen4_exp_qsa_layer_decode(
                fused,
                h[r],
                state["h_out"][r],
                chain=1,
                cos_sin=_cos_sin(max_pos),
                positions=L[r][None].expand(3, -1).contiguous(),
                seq_len=(L[r] + 1).int(),
                full_table=full_table[r],
                page_size=page,
                k_cache=state["k_cache"],
                v_cache=state["v_cache"],
                qsa_table=qsa_table[r],
                recent_table=recent_table[r],
                compressed=state["compressed"],
                raw_key=state["raw_key"],
                rope_position=state["rope_position"],
                staging=None,
                draft=None,
                accepted=None,
                scratch=scratch,
                step=torch.full((1,), step + first, dtype=torch.int32, device=dev),
                layer_index=3,
                mixed_out=state["mixed"][r] if final else None,
                advance_step=False,
            )
        torch.cuda.synchronize()

    together = {k: v.clone() for k, v in initial.items()}
    alone = {k: v.clone() for k, v in initial.items()}
    for state in (together, alone):
        state["h_out"] = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
        state["mixed"] = torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev)
    run(together, rows, 5)
    run(alone, 1, 200)
    for name in together:
        if name != "mixed" or final:
            assert _same(together[name], alone[name]), name


# Requests' first verified positions are block-aligned and not, and before
# and past the top-k (2998 has 749 complete blocks). One case also
# completes a block inside the verify window.
# With an FP8 KV cache, the verify merges its own tokens' k and v as the
# decode steps read them back from the cache.
@pytest.mark.parametrize(
    ("geo", "starts", "chain", "final", "kv_dtype"),
    _cases(
        [
            ((997,), 4, False, torch.bfloat16),
            ((2996,), 4, False, torch.bfloat16),
            ((1001, 38), 2, True, torch.bfloat16),
            ((2998,), 3, False, torch.bfloat16),
            # Two requests' 4-token verifies (8 rows): an MTP verify of 2
            # requests.
            ((997, 2996), 4, True, torch.bfloat16),
            ((997,), 4, False, torch.float8_e4m3fn),
            ((997, 2996), 4, True, torch.float8_e4m3fn),
            # Past 130K tokens a Q3 task scores several key tiles, and the
            # top-k runs over several chunks.
            ((139997,), 4, False, torch.float8_e4m3fn),
        ],
        [
            ((997,), 4, False, torch.bfloat16),
            ((1001, 38), 2, True, torch.bfloat16),
            ((997, 2996), 4, True, torch.bfloat16),
            # The served context (64K) at its far end.
            ((65531,), 4, True, torch.bfloat16),
        ],
    ),
)
def test_qsa_layer_verify_equals_decode_steps(geo, starts, chain, final, kv_dtype):
    """A verify launch of ``chain`` tokens per request computes what as many
    one-token decode steps do (outputs, KV and compressed caches). It also
    stages each token's raw index key, positions and ring location instead
    of writing the recent ring."""
    requests, page = len(starts), 256
    max_pos = max(4096, -(-(max(starts) + chain) // page) * page)
    hidden, width = geo.hidden, geo.width
    rows = requests * chain
    g = torch.Generator().manual_seed(60 + rows)
    dev = "cuda"
    tensors = _qsa_tensors(g, final, "mxfp4", geo)
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=rows, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h = (torch.randn(rows, width, generator=g) * 3).bfloat16().cuda()

    def tables(per_row: int) -> torch.Tensor:
        perm = torch.randperm(requests * per_row, generator=g) + 1
        return perm.view(requests, per_row).int().cuda()

    full_table, qsa_table, recent_table = (
        tables(max_pos // page),
        tables(max_pos // 256),
        tables(max_pos // 64),
    )
    ring_pages = requests * (max_pos // 64) + 1
    initial = {
        "k_cache": torch.randn(
            (requests * max_pos // page + 1) * page, 2, 256, generator=g
        )
        .to(kv_dtype)
        .cuda(),
        "v_cache": torch.randn(
            (requests * max_pos // page + 1) * page, 2, 256, generator=g
        )
        .to(kv_dtype)
        .cuda(),
        "compressed": (
            torch.randn(requests * max_pos // 256 + 1, 64, 1, 128, generator=g) * 0.1
        )
        .bfloat16()
        .cuda(),
        "raw_key": torch.randn(ring_pages, 4, 1, 128, generator=g).bfloat16().cuda(),
        "rope_position": torch.zeros(ring_pages, 3, dtype=torch.int64, device=dev),
    }
    for r, start in enumerate(starts):
        ring = int(recent_table[r, start // 64])
        initial["rope_position"][ring] = (start // 4) * 4
    # Row r * chain + t: token t of request r, at starts[r] + t.
    L = (
        torch.tensor(starts, device=dev)[:, None] + torch.arange(chain, device=dev)
    ).flatten()
    request = torch.arange(requests, device=dev).repeat_interleave(chain)

    def launch(state, row, n, step, staging, recent_pages):
        # Rows by index: the kernel writes copies, and the code below scatters
        # them back.
        h_out = torch.empty(len(row), width, dtype=torch.bfloat16, device=dev)
        mixed = torch.empty(len(row), hidden, dtype=torch.bfloat16, device=dev)
        qwen4_exp_qsa_layer_decode(
            fused,
            h[row],
            h_out,
            chain=n,
            cos_sin=_cos_sin(max_pos),
            positions=L[row][None].expand(3, -1).contiguous(),
            # Per request: its last row's L + 1, and its tables.
            seq_len=(L[row].view(-1, n)[:, -1] + 1).int(),
            full_table=full_table[request[row].view(-1, n)[:, 0]],
            page_size=page,
            k_cache=state["k_cache"],
            v_cache=state["v_cache"],
            qsa_table=qsa_table[request[row].view(-1, n)[:, 0]],
            recent_table=recent_pages[request[row].view(-1, n)[:, 0]],
            compressed=state["compressed"],
            raw_key=state["raw_key"],
            rope_position=state["rope_position"],
            staging=staging,
            draft=None,
            accepted=None,
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            layer_index=3,
            mixed_out=mixed if final else None,
            advance_step=False,
        )
        torch.cuda.synchronize()
        state["h_out"][row] = h_out
        state["mixed"][row] = mixed

    verify = {k: v.clone() for k, v in initial.items()}
    steps = {k: v.clone() for k, v in initial.items()}
    for state in (verify, steps):
        state["h_out"] = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
        state["mixed"] = torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev)
    staged = (
        torch.zeros(rows, 128, dtype=torch.bfloat16, device=dev),
        torch.zeros(rows, 3, dtype=torch.int64, device=dev),
        torch.zeros(rows, dtype=torch.int64, device=dev),
        torch.zeros(rows, dtype=torch.int64, device=dev),
    )
    verify_ring = verify.copy()
    page_bias = 0
    if requests == 1 and starts[0] // 64 == (starts[0] + chain - 1) // 64:
        # Verify only reads this ring page. Alias it at a high page ID to
        # exercise slots above INT32_MAX without allocating the intervening rows.
        page_bias = 1 << 25
        page_id = int(recent_table[0, starts[0] // 64])
        for name in ("raw_key", "rope_position"):
            ring_data = verify[name][page_id : page_id + 1]
            verify_ring[name] = ring_data.expand(
                page_bias + ring_pages, *ring_data.shape[1:]
            )
    launch(
        verify_ring,
        torch.arange(rows, device=dev),
        chain,
        5,
        staged,
        recent_table + page_bias,
    )
    for t in range(chain):
        launch(
            steps,
            torch.arange(requests, device=dev) * chain + t,
            1,
            100 + t,
            None,
            recent_table,
        )

    for name in ("h_out", "k_cache", "v_cache", "compressed") + (
        ("mixed",) if final else ()
    ):
        assert _same(verify[name], steps[name]), name
    # The verify writes no ring. It stages what the decode steps wrote there.
    assert torch.equal(verify["raw_key"], initial["raw_key"])
    assert torch.equal(verify["rope_position"], initial["rope_position"])
    ring = recent_table[request, L // 64].long()
    assert torch.equal(staged[0], steps["raw_key"][ring, L % 4, 0])
    assert torch.equal(staged[1], L[:, None].expand(-1, 3))
    assert torch.equal(staged[2], L)
    assert torch.equal(staged[3], (ring + page_bias) * 64 + L % 64)


# Four draft positions from a block's first token (before and past the top-k),
# and from its third token (the completed block mixes ring and draft members).
# The draft scratch is the attention's; the experts are the MTP draft layer's
# BF16 ones (the decode tests cover MXFP4 experts at one row).
@pytest.mark.parametrize(
    ("geo", "start", "kv_dtype"),
    _cases(
        [
            (1000, torch.bfloat16),
            (1002, torch.bfloat16),
            (2996, torch.bfloat16),
            (1002, torch.float8_e4m3fn),
        ],
        [(1002, torch.bfloat16), (2996, torch.bfloat16)],
    ),
)
def test_qsa_layer_draft_steps_equal_decode_steps(geo, start, kv_dtype):
    """MTP draft steps (one row, ``draft`` scratch) compute what decode steps
    compute (outputs, KV and compressed caches). They stage each index key
    and its group-start position in the draft scratch, which the next steps'
    compression reads, and write no ring."""
    width = geo.width
    page, max_pos = 256, 4096
    g = torch.Generator().manual_seed(80 + start % 7)
    dev = "cuda"
    tensors = _qsa_tensors(g, False, "bf16", geo)
    fused = prepare_qwen4_exp_qsa_layer(max_rows=1, tensors=tensors, dense_tiled=False)
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h = (torch.randn(4, width, generator=g) * 3).bfloat16().cuda()

    def table(pages: int) -> torch.Tensor:
        return (torch.randperm(pages, generator=g) + 1).view(1, pages).int().cuda()

    full_table, qsa_table, recent_table = (
        table(max_pos // page),
        table(max_pos // 256),
        table(max_pos // 64),
    )
    ring_pages = max_pos // 64 + 1
    initial = {
        "k_cache": torch.randn((max_pos // page + 1) * page, 2, 256, generator=g)
        .to(kv_dtype)
        .cuda(),
        "v_cache": torch.randn((max_pos // page + 1) * page, 2, 256, generator=g)
        .to(kv_dtype)
        .cuda(),
        "compressed": (torch.randn(max_pos // 256 + 1, 64, 1, 128, generator=g) * 0.1)
        .bfloat16()
        .cuda(),
        "raw_key": torch.randn(ring_pages, 4, 1, 128, generator=g).bfloat16().cuda(),
        "rope_position": torch.zeros(ring_pages, 3, dtype=torch.int64, device=dev),
    }
    draft = (
        torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16, device=dev),
        torch.zeros(1, 3, dtype=torch.int64, device=dev),
        torch.full((1, 4), -1, dtype=torch.int64, device=dev),
    )

    def launch(state, t, draft_scratch):
        L = start + t
        h_out = torch.empty(1, width, dtype=torch.bfloat16, device=dev)
        qwen4_exp_qsa_layer_decode(
            fused,
            h[t : t + 1],
            h_out,
            chain=1,
            cos_sin=_cos_sin(max_pos),
            positions=torch.full((3, 1), L, dtype=torch.int64, device=dev),
            seq_len=torch.full((1,), L + 1, dtype=torch.int32, device=dev),
            full_table=full_table,
            page_size=page,
            k_cache=state["k_cache"],
            v_cache=state["v_cache"],
            qsa_table=qsa_table,
            recent_table=recent_table,
            compressed=state["compressed"],
            raw_key=state["raw_key"],
            rope_position=state["rope_position"],
            staging=None,
            draft=draft_scratch,
            accepted=None,
            scratch=scratch,
            step=torch.full((1,), 10 + t, dtype=torch.int32, device=dev),
            layer_index=0,
            mixed_out=None,
            advance_step=False,
        )
        torch.cuda.synchronize()
        return h_out

    decode = {k: v.clone() for k, v in initial.items()}
    drafted = {k: v.clone() for k, v in initial.items()}
    for t in range(4):
        assert torch.equal(launch(decode, t, None), launch(drafted, t, draft)), t
        for name in ("k_cache", "v_cache", "compressed"):
            assert _same(decode[name], drafted[name]), (name, t)
    assert torch.equal(drafted["raw_key"], initial["raw_key"])
    assert torch.equal(drafted["rope_position"], initial["rope_position"])
    for t in range(4):
        L = start + t
        ring = int(recent_table[0, L // 64])
        assert torch.equal(draft[0][0, L % 4], decode["raw_key"][ring, L % 4])
        assert int(draft[2][0, L % 4]) == L
        if L % 4 == 0:
            assert torch.equal(draft[1][0], decode["rope_position"][ring])


# Rows 997-1000: 999 completes a block. Accepted lengths before, at and past
# it, with the MTP draft layer's BF16 experts, with and without the final
# mixer. The MXFP4 experts run in one case, whose live row is the third: it
# completes the block, and the last row's index key is masked.
@pytest.mark.parametrize(
    ("geo", "accepted", "experts", "final", "kv_dtype"),
    _cases(
        [
            (accepted, "bf16", final, torch.bfloat16)
            for final in (False, True)
            for accepted in (1, 2, 3, 4)
        ]
        + [(3, "mxfp4", False, torch.bfloat16), (2, "bf16", True, torch.float8_e4m3fn)],
        [(1, "bf16", True, torch.bfloat16), (3, "mxfp4", False, torch.bfloat16)]
        + [(4, "mxfp4", True, torch.bfloat16)],
    ),
)
def test_qsa_layer_draft_first_step_writes_accepted_index_keys(
    geo, accepted, experts, final, kv_dtype
):
    """The MTP draft's first step: a prefix launch over the verified rows as
    a chain, then the live row (the last accepted one, TokenSpeed's draft
    narrowing) as a one-row decode launch. Every row writes K / V as a
    decode step does. Only the accepted rows write index keys and
    compressed keys (TokenSpeed's draft write mask). The live row's output
    and final mixer output are its decode step's."""
    hidden, width = geo.hidden, geo.width
    start, chain, page, max_pos = 997, 4, 256, 4096
    g = torch.Generator().manual_seed(90 + accepted)
    dev = "cuda"
    tensors = _qsa_tensors(g, final, experts, geo)
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=chain, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h = (torch.randn(chain, width, generator=g) * 3).bfloat16().cuda()

    def table(pages: int) -> torch.Tensor:
        return (torch.randperm(pages, generator=g) + 1).view(1, pages).int().cuda()

    full_table, qsa_table, recent_table = (
        table(max_pos // page),
        table(max_pos // 256),
        table(max_pos // 64),
    )
    ring_pages = max_pos // 64 + 1
    initial = {
        "k_cache": torch.randn((max_pos // page + 1) * page, 2, 256, generator=g)
        .to(kv_dtype)
        .cuda(),
        "v_cache": torch.randn((max_pos // page + 1) * page, 2, 256, generator=g)
        .to(kv_dtype)
        .cuda(),
        "compressed": (torch.randn(max_pos // 256 + 1, 64, 1, 128, generator=g) * 0.1)
        .bfloat16()
        .cuda(),
        "raw_key": torch.randn(ring_pages, 4, 1, 128, generator=g).bfloat16().cuda(),
        "rope_position": torch.zeros(ring_pages, 3, dtype=torch.int64, device=dev),
    }
    ring = int(recent_table[0, start // 64])
    initial["rope_position"][ring] = (start // 4) * 4

    def launch(state, first, n, step, limit):
        L = torch.arange(start + first, start + first + n, device=dev)
        prefix = limit is not None
        h_out = (
            None if prefix else torch.empty(n, width, dtype=torch.bfloat16, device=dev)
        )
        mixed = (
            torch.empty(n, hidden, dtype=torch.bfloat16, device=dev)
            if final and not prefix
            else None
        )
        qwen4_exp_qsa_layer_decode(
            fused,
            h[first : first + n],
            h_out,
            chain=n,
            cos_sin=_cos_sin(max_pos),
            positions=L[None].expand(3, -1).contiguous(),
            # One request: its last token's L + 1, and its tables.
            seq_len=(L[-1:] + 1).int(),
            full_table=full_table,
            page_size=page,
            k_cache=state["k_cache"],
            v_cache=state["v_cache"],
            qsa_table=qsa_table,
            recent_table=recent_table,
            compressed=state["compressed"],
            raw_key=state["raw_key"],
            rope_position=state["rope_position"],
            staging=None,
            draft=None,
            accepted=limit,
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            layer_index=0,
            mixed_out=mixed,
            advance_step=False,
        )
        torch.cuda.synchronize()
        return h_out, mixed

    caught_up = {k: v.clone() for k, v in initial.items()}
    launch(
        caught_up,
        0,
        chain,
        5,
        torch.full((1,), start + accepted, dtype=torch.int32, device=dev),
    )
    out = launch(caught_up, accepted - 1, 1, 6, None)
    every_step = {k: v.clone() for k, v in initial.items()}
    accepted_steps = {k: v.clone() for k, v in initial.items()}
    for t in range(chain):
        decode = launch(every_step, t, 1, 100 + t, None)
        if t == accepted - 1:
            assert torch.equal(out[0], decode[0])
            if final:
                assert torch.equal(out[1], decode[1])
        if t < accepted:
            launch(accepted_steps, t, 1, 200 + t, None)
    for name in ("k_cache", "v_cache"):
        assert _same(caught_up[name], every_step[name]), name
    for name in ("raw_key", "rope_position", "compressed"):
        assert torch.equal(caught_up[name], accepted_steps[name]), name


# The first step of several requests: the prefix launch takes up to
# PREFIX_MAX_ROWS verified rows (4 requests of 4) in two passes of 8 rows,
# with Q2 in two rounds past 11 rows of Qwen4-35B, and the live rows run as
# one decode launch. Requests at different lengths and accepted counts; 12
# rows are a second pass of 4 rows and a second round that is not full.
# ``padded`` requests follow the live ones, as in a decode graph of a larger
# batch (3 requests in the graph of 4).
@pytest.mark.parametrize(
    ("geo", "accepted", "padded", "experts", "final", "kv_dtype"),
    _cases(
        [
            ((1, 4, 2, 3), 0, "bf16", True, torch.bfloat16),
            ((3, 1, 4), 0, "bf16", False, torch.bfloat16),
            ((2, 4, 1), 1, "bf16", True, torch.bfloat16),
        ],
        [
            ((1, 4, 2, 3), 0, "bf16", True, torch.bfloat16),
            ((4, 3, 1, 2), 0, "mxfp4", False, torch.bfloat16),
            ((2, 2, 4, 1), 0, "bf16", True, torch.float8_e4m3fn),
            ((3, 1, 4), 0, "bf16", True, torch.bfloat16),
            ((2, 4, 1), 1, "bf16", True, torch.bfloat16),
            ((4, 2), 2, "bf16", True, torch.float8_e4m3fn),
            ((3,), 1, "bf16", True, torch.bfloat16),
        ],
    ),
)
def test_qsa_layer_draft_first_step_of_requests_equals_decode_steps(
    geo, accepted, padded, experts, final, kv_dtype
):
    """The MTP draft's first step of several requests: one prefix launch over
    every request's verified rows (chains of 4), then the requests' live rows
    as one decode launch. Each request's cache writes are those of its own
    decode steps (K / V of every row, index and compressed keys of the
    accepted rows), and each live row's output is its one-row decode step's:
    bit for bit.

    A padded request is a decode graph's: length 1 and no pages (page 0),
    so its verified rows lie before its first token. They change nothing
    outside page 0 (the caches' unowned page), nothing before it, and no
    live request's result."""
    hidden, width = geo.hidden, geo.width
    chain, page, max_pos = 4, 256, 4096
    live_requests = len(accepted)
    requests = live_requests + padded
    rows = requests * chain
    # Each request's first verified position: block starts, middles and ends.
    starts = (997, 1502, 64, 2051)[:live_requests]
    seed = 190 + sum(a << (2 * i) for i, a in enumerate(accepted)) + 1000 * padded
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    tensors = _qsa_tensors(g, final, experts, geo)
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=requests, tensors=tensors, dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h = (torch.randn(rows, width, generator=g) * 3).bfloat16().cuda()

    def table(pages: int) -> torch.Tensor:
        """Each live request's own pages; a padded request has page 0."""
        owned = (torch.randperm(live_requests * pages, generator=g) + 1).view(
            live_requests, pages
        )
        return (
            torch.cat([owned, torch.zeros(padded, pages, dtype=owned.dtype)])
            .int()
            .cuda()
        )

    full_table, qsa_table, recent_table = (
        table(max_pos // page),
        table(max_pos // 256),
        table(max_pos // 64),
    )
    slots = (live_requests * (max_pos // page) + 1) * page
    ring_pages = live_requests * (max_pos // 64) + 1
    # The raw keys and their positions are views past a guard page: a write
    # before page 0 lands in it.
    initial = {
        "k_cache": torch.randn(slots, 2, 256, generator=g).to(kv_dtype).cuda(),
        "v_cache": torch.randn(slots, 2, 256, generator=g).to(kv_dtype).cuda(),
        "compressed": (
            torch.randn(live_requests * (max_pos // 256) + 2, 64, 1, 128, generator=g)
            * 0.1
        )
        .bfloat16()
        .cuda(),
        "raw_key": torch.randn(ring_pages + 1, 4, 1, 128, generator=g)
        .bfloat16()
        .cuda(),
        "rope_position": torch.zeros(ring_pages + 1, 3, dtype=torch.int64, device=dev),
    }
    guarded = ("compressed", "raw_key", "rope_position")
    for r, start in enumerate(starts):
        ring = int(recent_table[r, start // 64])
        initial["rope_position"][1 + ring] = (start // 4) * 4
    cos_sin = _cos_sin(max_pos)

    def launch(state, picked, n, step, limit):
        """A launch of requests ``picked`` (``(request, first token)``),
        ``n`` tokens each: a prefix launch with the accepted lengths
        ``limit``, else decode steps. A padded request's length is 1 and
        its positions are 0."""
        ids = torch.tensor([r for r, _ in picked], device=dev)
        token_rows = torch.tensor(
            [r * chain + t + i for r, t in picked for i in range(n)], device=dev
        )
        L = torch.tensor(
            [
                starts[r] + t + i if r < live_requests else 0
                for r, t in picked
                for i in range(n)
            ],
            device=dev,
        )
        prefix = limit is not None
        count = len(picked) * n
        h_out = (
            None
            if prefix
            else torch.empty(count, width, dtype=torch.bfloat16, device=dev)
        )
        mixed = (
            torch.empty(count, hidden, dtype=torch.bfloat16, device=dev)
            if final and not prefix
            else None
        )
        qwen4_exp_qsa_layer_decode(
            fused,
            h[token_rows].contiguous(),
            h_out,
            chain=n,
            cos_sin=cos_sin,
            positions=L[None].expand(3, -1).contiguous(),
            # Each request's last token's L + 1, and its tables.
            seq_len=(L.view(-1, n)[:, -1] + 1).int(),
            full_table=full_table[ids].contiguous(),
            page_size=page,
            k_cache=state["k_cache"],
            v_cache=state["v_cache"],
            qsa_table=qsa_table[ids].contiguous(),
            recent_table=recent_table[ids].contiguous(),
            compressed=state["compressed"][1:],
            raw_key=state["raw_key"][1:],
            rope_position=state["rope_position"][1:],
            staging=None,
            draft=None,
            accepted=limit,
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            layer_index=0,
            mixed_out=mixed,
            advance_step=False,
        )
        torch.cuda.synchronize()
        return h_out, mixed

    caught_up = {k: v.clone() for k, v in initial.items()}
    # A padded request's published length is 1, as its length before.
    limit = torch.tensor(
        [start + a for start, a in zip(starts, accepted)] + [1] * padded,
        dtype=torch.int32,
        device=dev,
    )
    launch(caught_up, [(r, 0) for r in range(requests)], chain, 5, limit)
    live = [(r, a - 1) for r, a in enumerate(accepted)]
    live += [(r, 0) for r in range(live_requests, requests)]
    out = launch(caught_up, live, 1, 6, None)
    every_step = {k: v.clone() for k, v in initial.items()}
    accepted_steps = {k: v.clone() for k, v in initial.items()}
    for r, a in enumerate(accepted):
        for t in range(chain):
            decode = launch(every_step, [(r, t)], 1, 100 + r * chain + t, None)
            if t == a - 1:
                assert torch.equal(out[0][r], decode[0][0])
                if final:
                    assert torch.equal(out[1][r], decode[1][0])
            if t < a:
                launch(accepted_steps, [(r, t)], 1, 200 + r * chain + t, None)
    # Page 0 (the K / V slots of it, and each guarded field's second page)
    # is no request's.
    for name in ("k_cache", "v_cache"):
        assert _same(caught_up[name][page:], every_step[name][page:]), name
    for name in guarded:
        assert torch.equal(caught_up[name][0], initial[name][0]), name
        assert torch.equal(caught_up[name][2:], accepted_steps[name][2:]), name


# First verified positions whose launch has rows after a block's last row:
# 997 (999 completes; 1000 is the next block's first, on the same ring page),
# 1502 (two rows after 1503), 2051 (the first row completes, three rows
# after it) and 1021 (1023 completes a ring page, a compressed-key page and
# a KV page: 1024 is on the next pages).
@pytest.mark.parametrize(
    ("geo", "start"),
    _cases([997, 1021, 1502, 2051], [997, 1021, 1502, 2051]),
)
def test_qsa_layer_draft_first_step_reads_the_ring_before_later_rows_write_it(
    geo, start
):
    """A prefix launch whose rows are all accepted, from ``start``. The row
    that completes a block pools the block's members before the launch from
    the ring page, and reads the block's rope position there. The rows after
    it write their keys to those members' ring slots, and the next block's
    first row its rope position over the block's: the compressed key must
    come from the ring as the launch found it, and the ring must end as
    after one-row decode steps.

    The rows run on different CTAs, in no fixed order, so the launch repeats
    from the same caches: a row that wrote before the completing row's reads
    showed in about one launch in 100000."""
    width = geo.width
    chain, page, max_pos, launches = 4, 256, 4096, 2000
    g = torch.Generator().manual_seed(300 + start)
    dev = "cuda"
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=chain, tensors=_qsa_tensors(g, False, "bf16", geo), dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    h = (torch.randn(chain, width, generator=g) * 3).bfloat16().cuda()

    def table(pages: int) -> torch.Tensor:
        return (torch.randperm(pages, generator=g) + 1).view(1, pages).int().cuda()

    full_table, qsa_table, recent_table = (
        table(max_pos // page),
        table(max_pos // 256),
        table(max_pos // 64),
    )
    ring_pages = max_pos // 64 + 1
    slots = (max_pos // page + 1) * page
    initial = {
        "k_cache": torch.randn(slots, 2, 256, generator=g).bfloat16().cuda(),
        "v_cache": torch.randn(slots, 2, 256, generator=g).bfloat16().cuda(),
        "compressed": (torch.randn(max_pos // 256 + 1, 64, 1, 128, generator=g) * 0.1)
        .bfloat16()
        .cuda(),
        "raw_key": torch.randn(ring_pages, 4, 1, 128, generator=g).bfloat16().cuda(),
        "rope_position": torch.zeros(ring_pages, 3, dtype=torch.int64, device=dev),
    }
    ring = int(recent_table[0, start // 64])
    initial["rope_position"][ring] = (start // 4) * 4
    cos_sin = _cos_sin(max_pos)
    step = torch.zeros(1, dtype=torch.int32, device=dev)

    def launch(state, first, n, limit):
        L = torch.arange(start + first, start + first + n, device=dev)
        prefix = limit is not None
        step.add_(1)
        qwen4_exp_qsa_layer_decode(
            fused,
            h[first : first + n],
            None if prefix else torch.empty_like(h[:n]),
            chain=n,
            cos_sin=cos_sin,
            positions=L[None].expand(3, -1).contiguous(),
            seq_len=(L[-1:] + 1).int(),
            full_table=full_table,
            page_size=page,
            k_cache=state["k_cache"],
            v_cache=state["v_cache"],
            qsa_table=qsa_table,
            recent_table=recent_table,
            compressed=state["compressed"],
            raw_key=state["raw_key"],
            rope_position=state["rope_position"],
            staging=None,
            draft=None,
            accepted=limit,
            scratch=scratch,
            step=step,
            layer_index=0,
            mixed_out=None,
            advance_step=False,
        )
        torch.cuda.synchronize()

    decode = {k: v.clone() for k, v in initial.items()}
    for t in range(chain):
        launch(decode, t, 1, None)
    index = ("compressed", "raw_key", "rope_position")
    # The steps wrote a compressed key and the next block's ring entries.
    assert all(not torch.equal(decode[name], initial[name]) for name in index)
    state = {k: v.clone() for k, v in initial.items()}
    limit = torch.full((1,), start + chain, dtype=torch.int32, device=dev)
    for i in range(launches):
        for name in index:
            state[name].copy_(initial[name])
        launch(state, 0, chain, limit)
        for name in index:
            assert torch.equal(state[name], decode[name]), (name, i)
    for name in ("k_cache", "v_cache"):
        assert torch.equal(state[name], decode[name]), name


def _shapes(geo: qref.Geometry, kind: str) -> dict:
    """A layer's prepare tensors as empty CPU tensors of their shapes: the
    dimension checks read shapes only."""

    def empty_bf16(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16)

    hidden, width, lowrank, inter = geo.hidden, geo.width, geo.lowrank, geo.inter
    tensors = {
        "attn_mixer": (
            empty_bf16(width),
            empty_bf16(lowrank + 8, width),
            empty_bf16(width, lowrank),
        ),
        "mlp_mixer": (
            empty_bf16(width),
            empty_bf16(lowrank + 8, width),
            empty_bf16(width, lowrank),
        ),
        "router_w": empty_bf16(geo.experts, hidden),
        "shared_gate_w": empty_bf16(1, hidden),
        "experts": "bf16",
        "top_k": geo.top_k,
        "w13": empty_bf16(geo.experts, 2 * inter, hidden),
        "w2": empty_bf16(geo.experts, hidden, inter),
        "shared_gu": empty_bf16(2 * inter, hidden),
        "shared_dn": empty_bf16(hidden, inter),
    }
    if kind == "delta":
        tensors.update(
            qkvzba=empty_bf16(geo.qkv + geo.value + 2 * geo.value_heads, hidden),
            conv_w=empty_bf16(geo.qkv, 4),
            a_log=empty_bf16(geo.value_heads),
            dt_bias=empty_bf16(geo.value_heads),
            norm_w=empty_bf16(HEAD),
            out=empty_bf16(hidden, geo.value),
        )
    else:
        tensors.update(
            qkv=empty_bf16(geo.qkv_n, hidden),
            index_qk=empty_bf16(640, hidden),
            q_norm_w=empty_bf16(256),
            k_norm_w=empty_bf16(256),
            iq_norm_w=empty_bf16(128),
            ik_norm_w=empty_bf16(128),
            index_compress=4,
            index_topk_blocks=512,
            index_max_positions=262144,
            out=empty_bf16(hidden, geo.heads * 256),
        )
    return tensors


# Each case breaks one structural precondition of the stages: the routing's
# logit lanes (384 experts), a value head group (40 value heads over 16 key
# heads), the indexer's top-k (2048 blocks), a KV head's 16 MFMA rows (34
# query heads per KV head), whole MXFP4 cells (a hidden size of 2176), a
# context past the selection's chunks (2097152 positions).
@pytest.mark.parametrize(
    ("kind", "change"),
    [
        ("delta", {"experts": 384}),
        ("delta", {"value_heads": 40}),
        ("qsa", {"index_topk_blocks": 2048}),
        ("qsa", {"index_max_positions": 2097152}),
        ("qsa", {"heads": 68}),
        ("qsa", {"hidden": 2176}),
    ],
)
def test_prepare_refuses_dimensions_the_stages_do_not_serve(kind, change):
    """``prepare_*`` returns None for a layer whose dimensions break a
    structural precondition of the stages (``Dims.unsupported``), so the
    runtime seam's startup error names the layer; the geometries it serves
    pack."""
    prepare = (
        prepare_qwen4_exp_delta_layer
        if kind == "delta"
        else prepare_qwen4_exp_qsa_layer
    )
    fields = {k: v for k, v in change.items() if not k.startswith("index_")}
    tensors = _shapes(qref.Geometry(**{**qref.QWEN4_35B.__dict__, **fields}), kind)
    tensors.update({k: v for k, v in change.items() if k.startswith("index_")})
    assert prepare(max_rows=1, tensors=tensors, dense_tiled=False) is None


@pytest.mark.parametrize("geo", _cases([()], [()]))
def test_layer_launches_compile_once_per_plan(geo):
    """A layer kernel compiles once for each plan (rows, chain): the per-step
    values (lengths, positions, pages, tables, the step, the layer slot) are
    runtime arguments. After warming each class Triton keys an integer
    argument on (the layer slot: 1, divisible by 16, other), launches at
    other lengths, pages and slots compile nothing."""
    g = torch.Generator().manual_seed(7)
    dev = "cuda"
    page, max_pos, rows = 256, 8192, 2
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=rows, tensors=_qsa_tensors(g, False, "mxfp4", geo), dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    pages = max_pos // page
    full_table = torch.stack(
        [torch.randperm(pages) + 1 + r * pages for r in range(rows)]
    )
    qsa_table = torch.stack(
        [torch.randperm(max_pos // 256) + 1 + r * (max_pos // 256) for r in range(rows)]
    )
    recent = torch.stack(
        [torch.randperm(max_pos // 64) + 1 + r * (max_pos // 64) for r in range(rows)]
    )
    k_cache = torch.zeros((rows * pages + 1) * page, 2, 256, dtype=torch.bfloat16)
    caches = {
        "k_cache": k_cache.to(dev),
        "v_cache": torch.zeros_like(k_cache, device=dev),
        "compressed": torch.zeros(
            rows * max_pos // 256 + 1, 64, 1, 128, dtype=torch.bfloat16, device=dev
        ),
        "raw_key": torch.zeros(
            rows * max_pos // 64 + 1, 4, 1, 128, dtype=torch.bfloat16, device=dev
        ),
        "rope_position": torch.zeros(
            rows * max_pos // 64 + 1, 3, dtype=torch.int64, device=dev
        ),
    }
    h = torch.randn(rows, geo.width, generator=g).bfloat16().to(dev)

    def launch(lengths, layer_index, step):
        L = torch.tensor(lengths, device=dev)
        qwen4_exp_qsa_layer_decode(
            fused,
            h,
            torch.empty_like(h),
            chain=1,
            cos_sin=_cos_sin(max_pos),
            positions=L[None].expand(3, -1).contiguous(),
            seq_len=(L + 1).int(),
            full_table=full_table.int().to(dev),
            page_size=page,
            qsa_table=qsa_table.int().to(dev),
            recent_table=recent.int().to(dev),
            staging=None,
            draft=None,
            accepted=None,
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            layer_index=layer_index,
            mixed_out=None,
            advance_step=False,
            **caches,
        )

    launch((999, 37), 3, 1)
    launch((2998, 64), 16, 2)
    launch((511, 12), 1, 3)
    torch.cuda.synchronize()
    with utils.assert_no_triton_compile(layer_kernels.gluon_qwen4_exp_qsa_layer_gfx950):
        for step, (lengths, layer_index) in enumerate(
            [((4100, 7), 5), ((63, 8000), 32), ((2051, 1203), 39), ((100, 101), 1)]
        ):
            launch(lengths, layer_index, 10 + step)
        torch.cuda.synchronize()


@pytest.mark.parametrize("geo", _cases([()], [()]))
def test_prefix_plans_serve_their_rows_in_one_decode_row_of_scratch(geo):
    """A prefix plan exists for every row count up to PREFIX_MAX_ROWS and
    every chain that divides it (constructing a plan checks its deadlock
    rule). It runs the stages up to the cache writes and holds their regions
    only, so its widest launch fits the scratch of a one-row decode launch:
    the prefix launches add no scratch."""
    dims = geo.qsa_dims()
    decode = layer_kernels.qsa_plan(dims, True, 1, 1, "bf16", False)
    for rows in range(1, layer_kernels.PREFIX_MAX_ROWS + 1):
        for chain in range(1, rows + 1):
            if rows % chain:
                continue
            plan = layer_kernels.qsa_plan(dims, True, rows, chain, "bf16", True)
            assert [stage.name for stage in plan.stages] == ["a1", "a2", "q1", "q2"]
            assert set(plan.regions) <= set(decode.regions)
            assert plan.scratch_pairs <= decode.scratch_pairs
    with pytest.raises(ValueError, match="1 to 16 rows"):
        layer_kernels._rows(torch.empty(17, geo.width), layer_kernels.PREFIX_MAX_ROWS)


@pytest.mark.parametrize("geo", _cases([()], [()]))
def test_prefix_launches_compile_once_per_plan(geo):
    """A draft first step's prefix launch compiles once for each plan (rows,
    chain), also past MAX_ROWS rows: the lengths, the accepted lengths, the
    positions, the tables and the layer slot are runtime arguments. After
    warming each class Triton keys an integer argument on (the layer slot:
    1, divisible by 16, other), launches of other requests compile nothing."""
    g = torch.Generator().manual_seed(11)
    dev = "cuda"
    page, max_pos, chain = 256, 8192, 4
    fused = prepare_qwen4_exp_qsa_layer(
        max_rows=1, tensors=_qsa_tensors(g, True, "bf16", geo), dense_tiled=False
    )
    scratch = torch.zeros(fused.scratch_pairs, dtype=torch.int64, device=dev)
    cos_sin = _cos_sin(max_pos)

    def launch(requests, lengths, accepted, layer_index, step):
        rows = requests * chain
        tables = [
            torch.stack(
                [torch.randperm(pages) + 1 + r * pages for r in range(requests)]
            )
            .int()
            .to(dev)
            for pages in (max_pos // page, max_pos // 256, max_pos // 64)
        ]
        k_cache = torch.zeros(
            (requests * (max_pos // page) + 1) * page,
            2,
            256,
            dtype=torch.bfloat16,
            device=dev,
        )
        ring_pages = requests * (max_pos // 64) + 1
        last = torch.tensor(lengths, device=dev)
        positions = (
            last[:, None] - chain + 1 + torch.arange(chain, device=dev)[None, :]
        ).reshape(-1)
        qwen4_exp_qsa_layer_decode(
            fused,
            torch.randn(rows, geo.width, generator=g).bfloat16().to(dev),
            None,
            chain=chain,
            cos_sin=cos_sin,
            positions=positions[None].expand(3, -1).contiguous(),
            seq_len=(last + 1).int(),
            full_table=tables[0],
            page_size=page,
            k_cache=k_cache,
            v_cache=torch.zeros_like(k_cache),
            qsa_table=tables[1],
            recent_table=tables[2],
            compressed=torch.zeros(
                requests * (max_pos // 256) + 1,
                64,
                1,
                128,
                dtype=torch.bfloat16,
                device=dev,
            ),
            raw_key=torch.zeros(
                ring_pages, 4, 1, 128, dtype=torch.bfloat16, device=dev
            ),
            rope_position=torch.zeros(ring_pages, 3, dtype=torch.int64, device=dev),
            staging=None,
            draft=None,
            accepted=(last + 1 - chain + torch.tensor(accepted, device=dev)).int(),
            scratch=scratch,
            step=torch.full((1,), step, dtype=torch.int32, device=dev),
            layer_index=layer_index,
            mixed_out=None,
            advance_step=False,
        )

    # 3 and 4 requests: 12 and 16 rows (a decode graph of 4 requests).
    step = 1
    for requests in (3, 4):
        for layer_index in (1, 16, 3):
            launch(
                requests,
                (999, 37, 2998, 64)[:requests],
                (1,) * requests,
                layer_index,
                step,
            )
            step += 1
    torch.cuda.synchronize()
    with utils.assert_no_triton_compile(layer_kernels.gluon_qwen4_exp_qsa_layer_gfx950):
        for requests, lengths, accepted, layer_index in (
            (4, (4100, 7, 63, 8000), (4, 1, 2, 3), 1),
            (4, (2051, 1203, 100, 101), (2, 2, 4, 1), 39),
            (3, (511, 12, 6003), (3, 4, 1), 32),
            (3, (5, 4099, 300), (1, 2, 4), 1),
        ):
            launch(requests, lengths, accepted, layer_index, step)
            step += 1
        torch.cuda.synchronize()


def _reasons_with(reasons: list[str], text: str) -> list[str]:
    return [reason for reason in reasons if text in reason]


@pytest.mark.parametrize(
    "broken, reported, not_reported",
    [
        ("q_norm_w", "q_norm weight has 128 elements", "out_proj input width"),
        ("out", "out_proj input width is 4160", "q_norm weight"),
        ("index_qk", "index_qk_proj has 512 rows", "q_layernorm weight"),
        ("iq_norm_w", "q_layernorm weight has 64 elements", "index_qk_proj"),
    ],
)
def test_a_qsa_shape_the_kernel_does_not_serve_reports_its_own_cause(
    broken, reported, not_reported
):
    """Each tensor whose shape the QSA monokernel does not serve gives the
    reason that names that tensor, and not the reason of the tensor checked
    with it."""
    geo = qref.QWEN4_35B
    generator = torch.Generator().manual_seed(77)
    tensors = _qsa_tensors(generator, False, "mxfp4", geo)
    replacement = {
        "q_norm_w": torch.zeros(128, dtype=torch.bfloat16).cuda(),
        "out": _bf16_weight(geo.hidden, geo.heads * 256 + 64, generator),
        "index_qk": _bf16_weight(512, geo.hidden, generator),
        "iq_norm_w": torch.zeros(64, dtype=torch.bfloat16).cuda(),
    }
    _, served_reasons = qwen4_weights.qsa_dims(tensors)
    assert served_reasons == []
    _, reasons = qwen4_weights.qsa_dims({**tensors, broken: replacement[broken]})
    assert len(_reasons_with(reasons, reported)) == 1
    assert _reasons_with(reasons, not_reported) == []


def test_a_ple_projection_of_another_shape_reports_both_shapes():
    geo = qref.QWEN4_35B
    generator = torch.Generator().manual_seed(78)
    tensors = _delta_tensors(generator, True, geo)
    _, served_reasons = qwen4_weights.delta_dims(tensors)
    assert served_reasons == []
    rows = 5 * geo.hidden
    ple = {**tensors["ple"], "kv": _bf16_weight(rows + 16, geo.hidden, generator)}
    _, reasons = qwen4_weights.delta_dims({**tensors, "ple": ple})
    assert reasons == [
        f"PLE kv_proj shape is {(rows + 16, geo.hidden)}: it must be "
        f"{(rows, geo.hidden)}"
    ]


def test_index_block_counts_the_selection_does_not_serve_report_their_cause():
    """A block count that is not whole selection groups and a context past
    the selection's chunks are different failures with different reasons."""
    served = qref.QWEN4_35B_1M.qsa_dims()
    group = qwen4_dims.SELECT_GROUP * qwen4_dims.SELECT_CHUNK
    assert served.unsupported() == []
    for max_blocks in (group // 2, group + 1):
        reasons = dataclasses.replace(served, max_blocks=max_blocks).unsupported()
        assert reasons == [
            f"max_blocks is {max_blocks}: it must be a multiple of {group} and "
            f"at least {group}"
        ]
    longest = qwen4_dims.INDEX_COMPRESS * served.max_blocks
    reasons = dataclasses.replace(
        served, max_blocks=2 * served.max_blocks
    ).unsupported()
    assert reasons == [
        f"the longest context is {2 * longest} tokens: the maximum is {longest}"
    ]


@pytest.mark.parametrize("inter, served", [(512, True), (640, True), (576, False)])
def test_bf16_expert_widths_the_stages_serve(inter, served):
    """576 is 512 plus a power of two, but its 288 pairs are not parts of 64."""
    dims = dataclasses.replace(qref.QWEN4_35B.qsa_dims(), inter=inter)
    reasons = moe_bf16.unsupported(dims)
    assert (reasons == []) == served
    if not served:
        assert reasons == [
            f"BF16 experts: inter is {inter}, and it must be 512 or 512 plus a "
            "power of two that is at least 128"
        ]
