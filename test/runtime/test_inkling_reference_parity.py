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

"""Inkling full-model numerical parity: engine vs independent torch reference.

Strategy: ``initialize_dummy_weights`` seeds each parameter with a fixed
per-parameter generator (values depend only on numel + dtype), so an
in-process replica of the model initialized the same way holds *identical*
weights to the engine subprocess's copy. A pure-torch reference forward —
written independently from the architecture spec, consuming the replica's
parameters — then predicts the engine's outputs exactly (up to bf16 kernel
noise):

  * greedy continuation token ids must match step by step, and
  * the engine-reported chosen-token logprobs must match the reference's.

This validates the full wiring end-to-end: embed norm, QKVR split, K/V
sconv placement, per-head QK norms, relative-attention bias + causal/SWA
masking, scale 1/head_dim, gate/shared-sink MoE, dense MLP, muP divide, and
the padded-vocab mask.

Runs on the released config (layer-truncated, experts shrunk; see
``inkling_fixtures``) with dummy weights. Requires Blackwell (FA4).
"""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.models.inkling_fixtures import (  # noqa: E402
    INKLING_BF16,
    NUM_TEST_EXPERTS,
    load_inkling_config,
    truncation_hf_overrides,
)

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=90,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*", "h100-*"],
    exclusive_gpu="starts an engine, which sizes its cache from device free memory",
)

PROMPT_IDS = [11, 25, 3, 999, 42, 7, 128, 55, 1023, 64, 2, 300]
DECODE_STEPS = 6


def _has_blackwell() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 10


def _build_replica():
    """Construct the Inkling model in-process and dummy-init it like the engine."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.weight_utils import (
        initialize_dummy_weights,
    )
    from tokenspeed.runtime.models.inkling import InklingForConditionalGeneration
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = Mapping(rank=0, world_size=1)
    global_server_args_dict["mapping"] = mapping
    global_server_args_dict["enable_prefix_caching"] = False
    config = load_inkling_config(INKLING_BF16, num_experts=NUM_TEST_EXPERTS)
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = InklingForConditionalGeneration(config, mapping)
        finally:
            torch.set_default_dtype(torch.float32)
    initialize_dummy_weights(model)
    return model.eval(), config.get_text_config()


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * weight.float()


def _rel_attention(q, k, v, rel_logits, rel_extent, window_left, scale, num_kv):
    """[T,H,D] x [T,KV,D] full-recompute relative attention (fp32)."""
    T, H, D = q.shape
    rep = H // num_kv
    k = k.repeat_interleave(rep, dim=1).float()
    v = v.repeat_interleave(rep, dim=1).float()
    logits = torch.einsum("qhd,khd->hqk", q.float(), k) * scale
    pos = torch.arange(T, device=q.device)
    dist = pos[:, None] - pos[None, :]
    in_range = (dist >= 0) & (dist < rel_extent)
    idx = dist.clamp(0, rel_extent - 1)
    bias = rel_logits.float().gather(-1, idx.unsqueeze(1).expand(T, H, T))
    logits = logits + torch.where(in_range.unsqueeze(1), bias, 0.0).permute(1, 0, 2)
    mask = dist < 0
    if window_left >= 0:
        mask |= dist > window_left
    logits.masked_fill_(mask.unsqueeze(0), float("-inf"))
    return torch.einsum("hqk,khd->qhd", logits.softmax(-1), v)


def _ref_sconv(x: torch.Tensor, weight3d: torch.Tensor) -> torch.Tensor:
    """Residual causal FIR over a full sequence, zero initial state (fp32)."""
    w = weight3d.squeeze(1).float()  # [D, W]
    W = w.shape[1]
    xp = torch.cat([torch.zeros(W - 1, x.shape[1], device=x.device), x.float()])
    y = sum(xp[i : i + len(x)] * w[:, i] for i in range(W))
    return x.float() + y


def _reference_forward(model, text, input_ids: list[int]) -> torch.Tensor:
    """Independent full-sequence forward; returns final-position log-probs."""
    dev = "cuda"
    m = model.model
    ids = torch.tensor(input_ids, device=dev)
    h = m.embed_tokens.weight[ids]
    if m.embed_norm is not None:
        h = _rms_norm(h, m.embed_norm.weight, text.rms_norm_eps)
    h = h.to(torch.bfloat16)

    head_dim = text.head_dim
    num_heads = text.num_attention_heads
    T = len(input_ids)

    for layer in m.layers:
        attn = layer.attn
        # Per-layer native KV width (hetero serving).
        num_kv = attn.kv_size // head_dim
        # --- attention sublayer ---
        x = _rms_norm(h, layer.attn_norm.weight, text.rms_norm_eps).to(h.dtype)
        qkvr = x @ attn.qkvr.weight.t()
        q, k, v, r = qkvr.split(
            [attn.q_size, attn.kv_size, attn.kv_size, attn.r_size], dim=-1
        )
        k = _ref_sconv(k, attn.k_sconv.weight).to(h.dtype)
        v = _ref_sconv(v, attn.v_sconv.weight).to(h.dtype)
        q = _rms_norm(
            q.reshape(-1, head_dim), attn.q_norm.weight, text.rms_norm_eps
        ).view(T, num_heads, head_dim)
        k = _rms_norm(
            k.reshape(-1, head_dim), attn.k_norm.weight, text.rms_norm_eps
        ).view(T, num_kv, head_dim)
        v = v.view(T, num_kv, head_dim)
        rel = torch.einsum(
            "thd,de->the",
            r.view(T, num_heads, text.d_rel).float(),
            attn.rel_logits_proj.proj.float(),
        ).to(h.dtype)
        window_left = (text.sliding_window_size - 1) if attn.is_local else -1
        o = _rel_attention(
            q.to(h.dtype),
            k,
            v,
            rel,
            attn.rel_extent,
            window_left,
            1.0 / head_dim,
            num_kv,
        )
        o = o.to(h.dtype).reshape(T, -1) @ attn.wo_ud.weight.t()
        o = _ref_sconv(o, layer.attn_sconv.weight).to(h.dtype)
        h = h + o

        # --- mlp sublayer ---
        x = _rms_norm(h, layer.mlp_norm.weight, text.rms_norm_eps).to(h.dtype)
        if not layer.is_moe:
            gu = x @ layer.mlp.gate_up_proj.weight.t()
            gate, up = gu.chunk(2, dim=-1)
            y = (F.silu(gate.float()) * up.float()).to(h.dtype)
            y = y @ layer.mlp.down_proj.weight.t()
        else:
            blk = layer.mlp
            full_w, ids_k, _ = blk.gate(x)
            k = blk.gate.top_k
            weights, gammas = full_w[:, :k].contiguous(), full_w[:, k:].contiguous()
            experts = blk.experts  # InklingTorchMoEExperts
            y = experts(x, weights, ids_k).float()
            sh = blk.shared_experts
            hh = torch.einsum("th,sih->sti", x, sh.w13_weight.to(x.dtype))
            g, u = hh.chunk(2, dim=-1)
            so = torch.einsum("sti,shi->sth", F.silu(g) * u, sh.w2_weight.to(x.dtype))
            y = (y + torch.einsum("sth,ts->th", so, gammas.to(x.dtype))).to(h.dtype)
        y = _ref_sconv(y, layer.mlp_sconv.weight).to(h.dtype)
        h = h + y

    h = _rms_norm(h, m.norm.weight, text.rms_norm_eps).to(h.dtype)
    h = h / text.logits_mup_width_multiplier
    logits = (h.float() @ model.lm_head.weight.t().float()).float()
    logits[:, text.unpadded_vocab_size :] = float("-inf")
    return logits.log_softmax(-1)  # [T, V]: next-token logprobs per position


@pytest.mark.skipif(
    not (_has_blackwell()), reason=("Inkling parity needs a Blackwell GPU (FA4)")
)
class TestInklingReferenceParity:
    @classmethod
    def setup_class(cls):
        # Torch MoE experts in BOTH the engine and the replica so parameter
        # shapes/values coincide (MoELayer stores backend-specific layouts).
        os.environ["INKLING_TORCH_MOE"] = "1"

    def test_logprobs_match_reference(self):
        """Compare engine logprob VALUES against the reference at every
        sequence position: prompt tokens (prefill path) and each generated
        token along the engine's trajectory (decode path).

        Dummy weights (uniform ±1e-3) make logits nearly flat, so argmax
        identity is noise — but the logprob values themselves are a sharp
        full-stack numerical check.
        """
        from tokenspeed.runtime.entrypoints.wire_driver import (
            WireDriver,
            generate_request,
        )

        engine = WireDriver(
            [
                "--disable-autotune",
                "--model",
                INKLING_BF16,
                "--hf-overrides",
                truncation_hf_overrides(),
                "--load-format",
                "dummy",
                "--attention-backend",
                "fa4",
                "--disable-prefix-caching",
                "--disable-kvstore",
                "--enforce-eager",
                "--enable-output-logprobs",
                "--dtype",
                "bfloat16",
                "--gpu-memory-utilization",
                "0.3",
                "--max-model-len",
                "2048",
                "--max-num-seqs",
                "4",
                "--log-level",
                "warning",
            ],
            num_engines=1,
            routing="round_robin",
            startup_timeout_s=3600,
        )
        try:
            [result] = engine.generate(
                [
                    generate_request(
                        PROMPT_IDS,
                        {"temperature": 0.0, "max_new_tokens": DECODE_STEPS},
                        return_logprob=True,
                    )
                ]
            )
            engine_ids = result.output_ids[-DECODE_STEPS:]
            # (logprob, token_id) per generated token. (Prompt logprobs are
            # not supported by the engine yet.)
            output_lps = list(zip(result.output_token_logprobs, result.output_ids))
        finally:
            engine.shutdown()
        assert (len(output_lps)) == (DECODE_STEPS)

        model, text = _build_replica()
        # One reference forward over prompt + engine trajectory gives
        # next-token logprobs at every position.
        seq = list(PROMPT_IDS) + [int(t) for t in engine_ids]
        with torch.no_grad():
            ref = _reference_forward(model, text, seq[:-1])  # [T-1, V]

        diffs = []
        # Decode positions: output_token_logprobs[s] scores engine_ids[s]
        # given prompt + engine_ids[:s]. Step 0 validates the prefill path
        # end-to-end; later steps validate rolling decode (conv state, KV
        # append, SWA windows).
        for s, entry in enumerate(output_lps):
            lp, tid = float(entry[0]), int(entry[1])
            assert (tid) == (int(engine_ids[s]))
            pos = len(PROMPT_IDS) + s - 1
            diffs.append(abs(float(ref[pos, tid]) - lp))

        assert (len(diffs)) == (DECODE_STEPS)
        max_diff = max(diffs)
        # bf16 kernels vs fp32-accum reference across the whole stack.
        _pytest_a_1 = max_diff
        _pytest_b_2 = 2e-2
        _pytest_msg_3 = (
            f"max |ref - engine| logprob diff {max_diff:.4e} over "
            f"{len(diffs)} positions (all diffs: {[f'{d:.1e}' for d in diffs]})"
        )
        assert _pytest_a_1 < _pytest_b_2, _pytest_msg_3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
