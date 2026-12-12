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


"""A BF16 Ergo target with a local dense block and a global MoE block."""

from __future__ import annotations

import gc
import math
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
import torch.nn.functional as F

from tokenspeed.runtime.configs.ergo_config import ErgoConfig

register_cuda_ci(est_time=80, suite="runtime-1gpu")


def _config():
    return ErgoConfig(
        architectures=["ErgoForCausalLM"],
        vocab_size=128,
        hidden_size=256,
        num_attention_heads=2,
        head_dim=128,
        num_key_value_heads=1,
        num_hidden_layers=2,
        num_dense_blocks=1,
        global_attention_every_n_layers=2,
        global_attention_scale=None,
        local_attention_window=13,
        rope_theta=10000,
        max_position_embeddings=192,
        rms_norm_eps=1e-12,
        first_dense_intermediate_size=192,
        shared_intermediate_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        moe_expert_output_rms_norm=True,
        moe_latent_size=0,
        moe_routing_method="sigmoid_topk",
        moe_routed_scaling_factor=2.8284271247461903,
        tie_word_embeddings=False,
    )


def _weights(c):
    # The two precision boundaries in the released checkpoint: embeddings and
    # norm/gate coefficients are FP32; projection operands are BF16.
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float32)

    def proj(*shape):
        return (rand(*shape) / math.sqrt(c.hidden_size)).bfloat16()

    def norm(*shape):
        return 1 + 0.15 * rand(*shape)

    h, d = c.hidden_size, c.head_dim
    w = {
        "tok_embeddings.weight": rand(c.vocab_size, h),
        "norm.weight": norm(h),
        "output.weight": proj(c.vocab_size, h),
    }
    for i in range(2):
        p = f"layers.{i}."
        for name in (
            "attention_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffn_norm",
        ):
            w[f"{p}{name}.weight"] = norm(h)
        for name in ("post_ffn_residual", "post_attention_residual"):
            w[f"{p}{name}.scale"] = rand(h)
        for name in ("q_norm", "k_norm"):
            w[f"{p}attention.{name}.weight"] = norm(d)
        w[f"{p}attention.wqkv.weight"] = proj(4 * d, h)
        w[f"{p}attention.wo.weight"] = proj(h, h)
    p = "layers.0.feed_forward."
    w[f"{p}up.weight"] = proj(c.first_dense_intermediate_size, h)
    w[f"{p}down.weight"] = proj(h, c.first_dense_intermediate_size)
    p = "layers.1.feed_forward."
    e, width = c.num_experts, c.moe_intermediate_size
    w[f"{p}up_proj"] = proj(e, h, width)
    w[f"{p}down_proj"] = proj(e, width, h)
    w[f"{p}gate_kernel"] = proj(h, e).float()
    w[f"{p}router_bias"] = torch.tensor([0.0, 0.3, 0.6, 0.9], dtype=torch.float32)
    w[f"{p}expert_output_norm.scale"] = norm(e, h)
    w[f"{p}shared_up_proj"] = proj(h, c.shared_intermediate_size)
    w[f"{p}shared_down_proj"] = proj(c.shared_intermediate_size, h)
    w[f"{p}shared_expert_output_norm.scale"] = norm(h)
    return w


def _reference(c, w, ids):
    def rms(x, weight):
        x = x.float()
        return x * (x.square().mean(-1, keepdim=True) + c.rms_norm_eps).rsqrt() * weight

    def mix(residual, branch, scale):
        gate = scale.sigmoid()
        return residual * torch.sqrt(1 - gate.square()) + branch * gate

    positions = torch.arange(len(ids))
    distance = positions[:, None] - positions[None, :]
    x = w["tok_embeddings.weight"][ids]
    taps = []
    for i in range(2):
        p = f"layers.{i}."
        a = f"{p}attention."
        qkv = F.linear(
            rms(x, w[f"{p}attention_norm.weight"]).bfloat16(), w[f"{a}wqkv.weight"]
        )
        q, k, v = qkv.view(len(ids), 4, c.head_dim).split([2, 1, 1], dim=1)
        q = rms(q, w[f"{a}q_norm.weight"]).bfloat16()
        k = rms(k, w[f"{a}k_norm.weight"]).bfloat16()
        mask = distance >= 0
        if i == 0:
            # Interleaved RoPE pairs only on the sliding layer.
            freq = c.rope_theta ** (
                -torch.arange(0, c.head_dim, 2).float() / c.head_dim
            )
            angles = positions[:, None, None] * freq

            def rotate(x):
                even, odd = x.float()[..., ::2], x.float()[..., 1::2]
                return (
                    torch.stack(
                        (
                            even * angles.cos() - odd * angles.sin(),
                            even * angles.sin() + odd * angles.cos(),
                        ),
                        -1,
                    )
                    .flatten(-2)
                    .bfloat16()
                )

            q, k = rotate(q), rotate(k)
            mask &= distance < c.local_attention_window
        scores = torch.einsum("thd,sd->hts", q.float(), k[:, 0].float()) / math.sqrt(
            c.head_dim
        )
        probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        heads = torch.einsum("hts,sd->thd", probs, v[:, 0].float()).bfloat16()
        branch = F.linear(heads.flatten(1), w[f"{a}wo.weight"])
        x = mix(
            x,
            rms(branch, w[f"{p}post_attention_norm.weight"]),
            w[f"{p}post_attention_residual.scale"],
        )
        hidden = rms(x, w[f"{p}ffn_norm.weight"]).bfloat16()
        m = f"{p}feed_forward."
        if i == 0:
            branch = F.linear(
                F.linear(hidden, w[f"{m}up.weight"]).relu().square(),
                w[f"{m}down.weight"],
            )
        else:
            shared = (hidden @ w[f"{m}shared_up_proj"]).relu().square() @ w[
                f"{m}shared_down_proj"
            ]
            shared = rms(shared, w[f"{m}shared_expert_output_norm.scale"]).bfloat16()
            scores = (
                hidden.float() @ w[f"{m}gate_kernel"].bfloat16().float()
            ).sigmoid()
            experts = (
                (scores + w[f"{m}router_bias"])
                .topk(c.num_experts_per_tok, dim=-1)
                .indices
            )
            weights = scores.gather(1, experts)
            weights = (
                weights / weights.sum(-1, keepdim=True) * c.moe_routed_scaling_factor
            ).bfloat16()
            routed = torch.zeros_like(hidden, dtype=torch.float32)
            for e in range(c.num_experts):
                rows, slots = torch.where(experts == e)
                out = (hidden[rows] @ w[f"{m}up_proj"][e]).relu().square() @ w[
                    f"{m}down_proj"
                ][e]
                out = rms(out, w[f"{m}expert_output_norm.scale"][e]).bfloat16()
                routed[rows] += out.float() * weights[rows, slots, None].float()
            branch = shared + routed.bfloat16()
        x = mix(
            x,
            rms(branch, w[f"{p}post_ffn_norm.weight"]),
            w[f"{p}post_ffn_residual.scale"],
        )
        taps.append(x.bfloat16())
    logits = rms(x, w["norm.weight"]).bfloat16().float() @ w["output.weight"].float().T
    return [*taps, logits]


def _attention(c, checkpoint):
    from test.runtime.models.conftest import model_config, server_args

    from tokenspeed.runtime.layers.attention.registry import create_attn_components

    c.to_json_file(checkpoint / "config.json")
    args = server_args(
        checkpoint,
        device="cuda",
        attention_backend="trtllm",
        max_model_len=c.max_position_embeddings,
        enable_memory_saver=True,
        weight_memory_policy="cpu_backup",
    )
    build = create_attn_components(
        args,
        model_config(args),
        gpu_id=0,
        rank=0,
        gpu_memory=1 << 30,
        enable_memory_saver=True,
        graph_reserve_bytes=0,
        post_profile_bytes=0,
        probe_batch_rows=None,
        profiled_cache_bytes=16 << 20,
        reuse_target_backend=None,
        reuse_draft_backend=None,
    )
    return build.attn_backend, build.token_to_kv_pool


def _run():
    from functools import partial
    from tempfile import TemporaryDirectory

    from tokenspeed_kernel.workspace import set_zeroed_state_region
    from transformers import Qwen3Config

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.paged_attention import bind_cache_groups
    from tokenspeed.runtime.models.dspark import DSparkDraftModel
    from tokenspeed.runtime.models.ergo import ErgoForCausalLM
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    c = _config()
    w = _weights(c)
    # The first decode starts a new page. Both groups allocate disjoint
    # live blocks from the same physical LCM pool.
    ids = torch.randint(
        c.vocab_size, (66,), generator=torch.Generator().manual_seed(42)
    )
    expected = _reference(c, w, ids)
    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    set_zeroed_state_region(partial(saver.named_region, "workspace"))
    torch.set_default_dtype(torch.bfloat16)
    global_server_args_dict["speculative_num_draft_tokens"] = 9
    with saver.region("weights", enable_cpu_backup=True), torch.device("cuda"):
        model = ErgoForCausalLM(c, Mapping(rank=0, world_size=1), quant_config=None)
        model.load_weights(w.items())
        model.set_dflash_layers_to_capture([0, 1])
        draft_config = Qwen3Config(
            hidden_size=c.hidden_size,
            num_hidden_layers=1,
            num_attention_heads=c.num_attention_heads,
            num_key_value_heads=c.num_key_value_heads,
            head_dim=c.head_dim,
            intermediate_size=c.intermediate_size,
            vocab_size=c.vocab_size,
            max_position_embeddings=c.max_position_embeddings,
            dflash_target_context_len=c.max_position_embeddings,
            block_size=8,
            markov_rank=4,
            dflash_config={"target_layer_ids": [0, 1]},
        )
        draft = DSparkDraftModel(draft_config, model.mapping)
        draft_table = draft.layers[0].self_attn.rotary_emb.cos_sin_cache
    # Speculative positions can extend beyond the checkpoint's final row.
    draft_tail = draft_table[c.max_position_embeddings :].cpu()
    assert draft_tail.size(0) == 36
    draft_address = draft_table.data_ptr()
    with TemporaryDirectory() as checkpoint:
        router, pool = _attention(c, Path(checkpoint))
    with saver.named_region("attention_state"):
        router.init_cuda_graph_state(1, max_extend_tokens=c.max_position_embeddings)
    bind_cache_groups(model, pool)
    with saver.named_region("executor_inputs"):
        group_by_layer = pool.history_group_by_layer()
        assert group_by_layer[0] != group_by_layer[1]
        tables = {
            g: torch.tensor([pages], device="cuda", dtype=torch.int32)
            for g, pages in (
                (group_by_layer[0], [2, 5, 7]),
                (group_by_layer[1], [1, 4, 3]),
            )
        }
        slot = torch.tensor([0], dtype=torch.int32, device="cuda")
        device_ids = ids.cuda()
    addresses = [p.data_ptr() for p in model.parameters()]

    def forward(prefix, length, mode):
        extending = int(mode.is_extend())
        with saver.named_region("attention_state"):
            total = torch.tensor([prefix + length], device="cuda", dtype=torch.int32)
            if extending:
                seq = torch.tensor([length], dtype=torch.int32)
                cached = torch.tensor([prefix], dtype=torch.int32)
                router.init_forward_metadata(
                    1,
                    1,
                    slot,
                    total,
                    mode,
                    block_tables=tables,
                    extend_seq_lens=seq.cuda(),
                    extend_seq_lens_cpu=seq,
                    extend_prefix_lens=cached.cuda(),
                    extend_prefix_lens_cpu=cached,
                    extend_replay_lens_cpu=torch.zeros_like(seq),
                    extend_prompt_lens_cpu=seq + cached,
                    extend_with_prefix=prefix > 0,
                    query_shard=None,
                    block_tables_cpu={},
                )
            else:
                router.refresh_decode_metadata(
                    1, 1, slot, total, forward_mode=mode, block_tables=tables
                )
        ctx = ForwardContext(
            router,
            pool,
            bs=1,
            num_extends=extending,
            input_num_tokens=length,
            forward_mode=mode,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            output_layout=ForwardOutputLayout(extending, extending, 1 - extending, 1),
        )
        span = slice(prefix, prefix + length)
        pos = torch.arange(prefix, prefix + length, device="cuda")
        if extending:
            ctx.gather_ids = torch.tensor([length - 1], device="cuda")
        result = model(ctx, device_ids[span], pos)
        taps = result.hidden_states.split(c.hidden_size, dim=-1)
        outputs = (*taps, result.next_token_logits)
        wanted = (
            expected[0][span],
            expected[1][span],
            expected[2][prefix + length - 1 : prefix + length],
        )
        for got, want in zip(outputs, wanted, strict=True):
            assert got.dtype == want.dtype
            torch.testing.assert_close(
                got.cpu().float(), want.float(), atol=0.07, rtol=0.02
            )
        return tuple(x.cpu() for x in outputs)

    def chunks():
        return [
            forward(0, 64, ForwardMode.EXTEND),
            forward(64, 1, ForwardMode.DECODE),
            forward(65, 1, ForwardMode.DECODE),
        ]

    with torch.inference_mode():
        # Check the reference on both sides of the Q/K norm tile change at 64 rows.
        forward(0, 65, ForwardMode.EXTEND)
        first = chunks()
        for _ in range(2):
            gc.collect()
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.empty_cache()
            ordinary = sum(
                seg["total_size"]
                for seg in torch.cuda.memory_snapshot()
                if seg["device"] == torch.cuda.current_device()
                and tuple(seg["segment_pool_id"]) == (0, 0)
            )
            assert ordinary == 0, ordinary
            saver.resume()
            assert [p.data_ptr() for p in model.parameters()] == addresses
            assert draft_table.data_ptr() == draft_address
            torch.testing.assert_close(
                draft_tail,
                draft_table[c.max_position_embeddings :].cpu(),
                rtol=0,
                atol=0,
            )
            for before, after in zip(first, chunks(), strict=True):
                for a, b in zip(before, after, strict=True):
                    assert torch.equal(a, b)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="TRT-LLM paged MHA requires Blackwell",
)
def test_ergo_cached_logits_taps_and_release_resume():
    import torch_memory_saver

    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.models.test_ergo import _run; _run()",
            ],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            timeout=600,
        )


@pytest.mark.parametrize("global_interval", [1, 2])
def test_target_rope_warning_uses_addressable_positions(
    tmp_path, monkeypatch, caplog, global_interval
):
    from test.runtime.models.conftest import model_config, server_args

    import tokenspeed.runtime.execution.model_executor as executor
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.ergo import ErgoForCausalLM
    from tokenspeed.runtime.utils.env import global_server_args_dict

    config = _config()
    config.global_attention_every_n_layers = global_interval
    config.to_json_file(tmp_path / "config.json")
    args = server_args(tmp_path, max_model_len=config.max_position_embeddings)
    cfg = model_config(args)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", cfg.context_len)
    monkeypatch.setitem(global_server_args_dict, "speculative_num_draft_tokens", 9)
    with set_default_torch_dtype(torch.bfloat16):
        model = ErgoForCausalLM(config, Mapping(rank=0), quant_config=None)
    monkeypatch.setattr(executor.logger, "propagate", True)
    caplog.clear()
    with caplog.at_level("WARNING"):
        # A final speculative verify reads beyond the request's admitted context.
        executor.warn_past_rope_table(model, cfg, cfg.context_len, cfg.context_len + 27)
        assert caplog.text == ""
        executor.warn_past_rope_table(model, cfg, cfg.context_len, cfg.context_len + 37)
    if global_interval == 1:
        # Every layer uses NoPE, so there is no table bound to warn about.
        assert caplog.text == ""
    else:
        assert (
            f"{cfg.context_len + 36} positions of the target model's rope tables"
            in caplog.text
        )


def test_incomplete_startup_checkpoint_and_partial_live_update():
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.base.weight_update import weight_update_session
    from tokenspeed.runtime.models.ergo import ErgoForCausalLM

    config = _config()
    weights = _weights(config)
    with set_default_torch_dtype(torch.bfloat16):
        model = ErgoForCausalLM(
            config, Mapping(rank=0, world_size=1), quant_config=None
        )

    norm = weights.pop("norm.weight")
    with pytest.raises(
        ValueError, match=r"Missing Ergo checkpoint tensors: .*model\.norm\.weight"
    ):
        model.load_weights(weights.items())

    weights["norm.weight"] = norm
    model.load_weights(weights.items())
    with weight_update_session([model], require_complete=False, cpu_group=None):
        model.load_weights([("norm.weight", norm + 1)])
        model.load_weights([("output.weight", -weights["output.weight"])])
    torch.testing.assert_close(model.model.norm.weight, norm + 1)
    torch.testing.assert_close(model.lm_head.weight, -weights["output.weight"])


def test_interleaved_rope_at_end_of_million_token_context():
    from tokenspeed.runtime.models.ergo import ErgoRotaryEmbedding

    rotary = ErgoRotaryEmbedding(
        head_size=8,
        rotary_dim=8,
        max_position_embeddings=1048576,
        base=1_000_000,
        is_neox_style=False,
        dtype=torch.float32,
    )
    positions = torch.tensor([511, 1048575])
    frequencies = (1.0 / (1_000_000 ** (torch.arange(0, 8, 2).float() / 8))).double()
    angles = positions.double()[:, None] * frequencies[None, :]
    reference = torch.cat((angles.cos(), angles.sin()), -1).float()
    torch.testing.assert_close(
        rotary.cos_sin_cache[positions], reference, atol=0, rtol=0
    )
