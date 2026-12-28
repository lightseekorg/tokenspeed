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

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.sampling.triton import dflash2_sample_path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

from tokenspeed.runtime.configs.model_config import _is_dflash2_mla
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter import get_drafter_impl
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashAdaptiveVerify
from tokenspeed.runtime.execution.drafter.dspark import DSpark
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import prepare_draft_extend_metadata
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
    CacheGroupGeometry,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.configs.base import (
    resolve_speculative_num_tokens,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.layers.attention.registry import (
    _BACKEND_REGISTRY,
    _get_backend_cls,
)
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.models import dflash as dflash_model
from tokenspeed.runtime.models.dflash import DFlashDraftModel
from tokenspeed.runtime.models.dflash2 import (
    CandidateSelector,
    DFlash2DecoderLayer,
    DFlash2DraftModel,
    DFlash2MonokernelDecoderLayer,
    DFlashGroupedConv,
    _dflash2_mla_rope,
    _dflash2_uses_mla,
    _grouped_conv,
    _score_edges,
)
from tokenspeed.runtime.models.monokernel import MonokernelState


def cpu_dflash(drafter_cls=DFlash):
    """Initialize real host state while replacing GPU/weight setup only."""
    from contextlib import ExitStack
    from dataclasses import dataclass, field

    @dataclass
    class Config:
        hidden_size: int = 8
        dflash_config: dict = field(default_factory=lambda: {"mask_token_id": 0})

    @dataclass
    class Args:
        speculative_draft_model_path: str = "unused-cpu-fixture"
        enable_adaptive_verify: bool = False

    @dataclass
    class Runner:
        model: torch.nn.Module
        server_args: Args = field(default_factory=Args)
        device: str = "cpu"

    @dataclass
    class Capacity:
        max_bs: int = 2

    model = torch.nn.Module()
    model.config = Config()
    model.target_layer_ids = []
    model.markov_head = torch.nn.Linear(1, 1)
    with ExitStack() as patches:
        for name in (
            "_init_native_buffers",
            "_validate_draft_attention_window",
            "_validate_draft_window_sink",
            "_validate_draft_forward_batch_invariance",
            "_init_fused_kv_helper",
            "_init_context_taps",
        ):
            patches.enter_context(mock.patch.object(DFlash, name))
        return drafter_cls(
            4, 1, draft_model_runner=Runner(model), input_buffers=Capacity()
        )


_CUDA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


@pytest.mark.parametrize("m", [8, 16, 24, 32])
def test_draft_projections_use_common_gemm_dispatch(m: int) -> None:
    conv = DFlashGroupedConv(16, taps=2, group_size=4, block_size=8)
    selector = CandidateSelector(16, vocab_size=32, rank=4, top_k=4)
    for layer in (conv.kernel_projection, selector.hidden_projection):
        assert isinstance(layer, ReplicatedLinear)
        assert isinstance(layer.quant_method, UnquantizedLinearMethod)
        x = torch.randn(m, layer.weight.shape[1], dtype=layer.weight.dtype)
        # New N/K signatures reach the shared tuning entry without a winner table.
        with (
            mock.patch(
                "tokenspeed.runtime.layers.dense.unquant.kernel_mm",
                side_effect=torch.nn.functional.linear,
            ) as gemm,
        ):
            layer(x)
        assert gemm.call_args.args[0] is x
        assert gemm.call_args.args[1] is layer.weight


def test_the_conv_commutes_with_a_shard_reduction() -> None:
    """What lets the all-reduce move to the far side of ``conv.finish``."""
    conv = DFlashGroupedConv(
        16, taps=2, group_size=4, block_size=8, params_dtype=torch.float64
    )
    torch.nn.init.normal_(conv.base_kernel)
    coefficients = torch.randn(8, 2, 4, dtype=torch.float64)
    shards = [torch.randn(8, 16, dtype=torch.float64) for _ in range(3)]
    reduced_after = sum(conv.finish(shard, coefficients) for shard in shards)
    torch.testing.assert_close(reduced_after, conv.finish(sum(shards), coefficients))


def test_dflash2_architecture_dispatches_to_its_selector_runtime() -> None:
    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    assert get_drafter_impl("DFLASH", model) is DFlash2


@pytest.mark.parametrize(
    ("architecture", "attention_mode", "expected"),
    (
        ("DFlash2DraftModel", "mla", True),
        ("DFlash2DraftModel", "gqa", False),
        ("DFlashDraftModel", "mla", False),
    ),
)
def test_dflash2_mla_attention_family_detection(
    architecture: str, attention_mode: str, expected: bool
) -> None:
    config = SimpleNamespace(
        architectures=[architecture],
        dflash_config={"attention_mode": attention_mode},
    )
    assert _is_dflash2_mla(config, config) is expected


def test_dflash2_mla_model_mode_and_yarn_config() -> None:
    config = SimpleNamespace(
        dflash_config={"attention_mode": "mla"},
        rope_theta=1_000_000.0,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 50_000.0,
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
    )

    assert _dflash2_uses_mla(config)
    rope_theta, scaling = _dflash2_mla_rope(config)
    assert rope_theta == 50_000.0
    assert scaling == {
        "rope_type": "deepseek_yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 32768,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    }


def _mla_dflash2_config(*, num_attention_heads: int):
    from transformers import PretrainedConfig

    return PretrainedConfig(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=1024,
        decode_monokernel=False,
        dflash_config={
            "attention_mode": "mla",
            "block_size": 16,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [0],
        },
    )


@_CUDA_ONLY
def test_mla_draft_layers_build_windowed_mla_attention() -> None:
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.kimi_k3_dspark import K3DSparkAttention

    config = _mla_dflash2_config(num_attention_heads=2)
    with torch.device("cuda"):
        model = DFlash2DraftModel(config, Mapping(rank=0, world_size=1))

    for layer, window in zip(model.layers, (1023, -1), strict=True):
        assert isinstance(layer.self_attn, K3DSparkAttention)
        assert layer.self_attn.attn_mqa.sliding_window_size == window
        assert layer.self_attn.attn_mha.sliding_window_size == window
        assert layer.comm_manager is not None


@_CUDA_ONLY
def test_an_mla_draft_load_returns_every_parameter_it_loaded() -> None:
    """The MLA draft's load_weights returns the names it loaded, as the GQA
    draft's does, so the base loader records them."""
    from tokenspeed.runtime.distributed.mapping import Mapping

    config = _mla_dflash2_config(num_attention_heads=2)
    with torch.device("cuda"):
        model = DFlash2DraftModel(config, Mapping(rank=0, world_size=1))
    params = dict(model.named_parameters())
    # The checkpoint's names: gate_up_proj and the fused q_a / kv_a
    # projection come as their halves.
    weights: list[tuple[str, torch.Tensor]] = []
    for name, param in params.items():
        value = torch.randn_like(param)
        if ".gate_up_proj." in name:
            gate, up = value.chunk(2)
            weights.append((name.replace("gate_up_proj", "gate_proj"), gate))
            weights.append((name.replace("gate_up_proj", "up_proj"), up))
        elif ".fused_qkv_a_proj_with_mqa." in name:
            q_rows = int(config.q_lora_rank)
            weights.append(
                (name.replace("fused_qkv_a_proj_with_mqa", "q_a_proj"), value[:q_rows])
            )
            weights.append(
                (
                    name.replace("fused_qkv_a_proj_with_mqa", "kv_a_proj_with_mqa"),
                    value[q_rows:],
                )
            )
        else:
            weights.append((name, value))

    assert model.load_weights(weights) == set(params)


def test_mla_draft_layers_skip_pre_attn_all_gather_under_dep() -> None:
    """DFlash2 layers reduce attention over ``attn`` and run replicated MLPs,
    so every rank holds full rows at every layer boundary even when
    ``mapping.replicated_for_draft()`` sets ``dense.tp_size == 1``."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.context import ForwardContext

    dep_mapping = Mapping(
        rank=0,
        world_size=16,
        attn_tp_size=8,
        attn_dp_size=2,
        moe_ep_size=16,
        attn_kvp_size=8,
    )
    model = DFlash2DraftModel(_mla_dflash2_config(num_attention_heads=8), dep_mapping)
    assert model.mapping.attn.tp_size == 8
    assert model.mapping.dense.tp_size == 1

    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=4,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        global_num_tokens=[4] * 16,
    )
    rows = torch.randn(4, 256)
    for layer in model.layers:
        assert layer.comm_manager is not None
        assert not layer.comm_manager.needs_pre_attn_all_gather()
        assert layer.comm_manager.pre_attn_comm(rows, ctx) is rows


@pytest.mark.parametrize(
    ("attention_config", "expected_sliding_window"),
    (
        ({"layer_types": ["sliding_attention"], "sliding_window": 1024}, 1023),
        ({}, -1),
    ),
)
def test_block_drafter_declares_only_its_sliding_mask(
    attention_config: dict[str, object], expected_sliding_window: int
) -> None:
    """The draft layer states its compute visibility and nothing about
    storage: the cache plan binds it to the target's full-history group."""
    config = SimpleNamespace(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        **attention_config,
    )
    mapping = SimpleNamespace(attn=SimpleNamespace(tp_rank=0, tp_size=1, tp_group=None))
    paged_attention = mock.Mock(return_value=torch.nn.Identity())

    def identity_module(*args, **kwargs):
        return torch.nn.Identity()

    with (
        mock.patch.object(
            dflash_model, "QKVParallelLinear", side_effect=identity_module
        ),
        mock.patch.object(
            dflash_model, "RowParallelLinear", side_effect=identity_module
        ),
        mock.patch.object(dflash_model, "RMSNorm", side_effect=identity_module),
        mock.patch.object(dflash_model, "get_rope", side_effect=identity_module),
        mock.patch.object(dflash_model, "PagedAttention", paged_attention),
    ):
        dflash_model.DFlashAttention(
            config,
            mapping,
            layer_id=0,
            quant_config=None,
            prefix="",
        )

    assert "group_id" not in paged_attention.call_args.kwargs
    assert (
        paged_attention.call_args.kwargs["sliding_window_size"]
        == expected_sliding_window
    )


def test_candidate_logits_processor_is_created_after_target_wiring() -> None:
    drafter = DFlash2.__new__(DFlash2)
    drafter.model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=32), fp8_head=None, monokernel_state=None
    )
    drafter.output_multiplier = 1.25
    drafter.final_logit_softcapping = 8.0
    drafter.candidate_logits_processor = None
    drafter.selector_top_k = 4
    drafter.spec_num_tokens = 8
    drafter.input_buffers = SimpleNamespace(max_bs=2)
    drafter.lm_head = SimpleNamespace()
    drafter.logits_processor = SimpleNamespace(
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        skip_all_gather=False,
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )

    with mock.patch("tokenspeed.runtime.execution.drafter.dflash2.DFlash.wire_target"):
        drafter.wire_target(SimpleNamespace())

    assert drafter.candidate_logits_processor is not None
    assert drafter.candidate_logits_processor.logit_scale == 1.25
    assert drafter.candidate_logits_processor.final_logit_softcapping == 8.0
    # tp_size == 1 leaves nothing to gather, so the shard-local path stays off.
    assert not drafter.candidate_topk.enabled


def test_candidate_unary_logits_are_promoted_to_fp32() -> None:
    drafter = DFlash2.__new__(DFlash2)
    drafter.selector_top_k = 2
    drafter.candidates_use_fp8_head = False
    drafter.lm_head = object()
    drafter.candidate_topk = SimpleNamespace(enabled=False)
    drafter.candidate_logits_processor = mock.Mock()
    drafter.candidate_logits_processor._get_logits.return_value = torch.tensor(
        [[1.0, 4.0, 3.0]], dtype=torch.bfloat16
    )

    candidate_ids, unary_logits = drafter._compute_candidates(
        torch.zeros(1, 4, dtype=torch.bfloat16)
    )

    assert candidate_ids.dtype == torch.int64
    assert unary_logits.dtype == torch.float32
    torch.testing.assert_close(
        unary_logits.sort(dim=-1).values,
        torch.tensor([[3.0, 4.0]], dtype=torch.float32),
    )


_COPY_READ = "tokenspeed.runtime.models.dflash2.mv_fp8_weight_supported"


def _fp8_head_drafter(
    fp8_source,
    lm_head,
    *,
    vocab,
    softcap,
    scale,
    top_k,
    rows,
    fp8=True,
    tp_rank=0,
    tp_size=1,
):
    """A wired DFlash2 drafter scoring through ``lm_head`` for a target whose
    head is ``fp8_source``. With ``fp8`` the draft is built with
    fp8_weight_only and holds the FP8 copy of that head; ``tp_rank`` of
    ``tp_size`` places the heads' vocabulary shard."""
    from tokenspeed.runtime.layers.quantization.fp8_weight_only import (
        Fp8WeightOnlyConfig,
    )

    draft = DFlash2DraftModel.__new__(DFlash2DraftModel)
    torch.nn.Module.__init__(draft)
    draft.quant_config = Fp8WeightOnlyConfig() if fp8 else None
    draft.fp8_head = None
    target = torch.nn.Module()
    target.lm_head = fp8_source
    target.logits_processor = SimpleNamespace(dp_lm_head_tp=False)
    # The copy is made on every platform, to check its projection there.
    with mock.patch(_COPY_READ, return_value=True):
        draft.copy_target_head_fp8(target)
    drafter = DFlash2.__new__(DFlash2)
    drafter.model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=vocab),
        fp8_head=draft.fp8_head,
        monokernel_state=None,
    )
    drafter.output_multiplier = scale
    drafter.final_logit_softcapping = softcap
    drafter.candidate_logits_processor = None
    drafter.selector_top_k = top_k
    drafter.spec_num_tokens = rows + 1
    drafter.input_buffers = SimpleNamespace(max_bs=1)
    drafter.lm_head = lm_head
    drafter.logits_processor = SimpleNamespace(
        tp_rank=tp_rank, tp_size=tp_size, tp_group=tuple(range(tp_size)),
        skip_all_gather=False, attn_tp_size=1, dp_lm_head_tp=False,
    )  # fmt: skip
    with mock.patch("tokenspeed.runtime.execution.drafter.dflash2.DFlash.wire_target"):
        drafter.wire_target(SimpleNamespace(lm_head=fp8_source))
    assert not drafter.candidate_topk.enabled
    return drafter


def _random_head(vocab, hidden_size, gen, **kwargs):
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    head = ParallelLMHead(
        vocab, hidden_size, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1,
        tp_group=(0,), **kwargs,
    ).cuda()  # fmt: skip
    real = int(head.shard_indices.num_org_elements)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[:real].copy_(
            torch.randn(real, hidden_size, device="cuda", generator=gen) * 0.05
        )
    return head


def _assert_candidates_match(candidate_ids, unary_logits, reference, top_k):
    """The candidates are the reference's best ``top_k`` up to the rounding of
    BF16 logits: a near-tie may swap the last candidate, never a clear winner."""
    expected, _ = torch.topk(reference, top_k, dim=-1)
    chosen = reference.gather(-1, candidate_ids)
    # One BF16 rounding of the projection and one of the scaled logits.
    tolerance = 2**-7 * expected.abs().amax(dim=-1, keepdim=True) + 1e-3
    assert torch.all(chosen >= expected[:, -1:] - tolerance)
    torch.testing.assert_close(
        unary_logits.sort(dim=-1).values,
        chosen.sort(dim=-1).values,
        rtol=2**-7,
        atol=1e-3,
    )


_SUPPORTED = "tokenspeed.runtime.execution.drafter.dflash2.mv_fp8_weight_supported"


def _served_by_a_dedicated_fp8_gemv(hidden, weight):
    """The dedicated FP8 GEMV where this platform has one (gfx950); elsewhere a
    stand-in for it, so the copy's projection is checked on every platform
    (the portable reference then computes it)."""
    from contextlib import nullcontext

    from tokenspeed_kernel.ops.gemm import mv_fp8_weight_supported

    if mv_fp8_weight_supported(hidden, weight):
        return nullcontext()
    return mock.patch(_SUPPORTED, return_value=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 GEMV runs on the GPU")
@pytest.mark.parametrize("vocab", [320, 300], ids=["unpadded", "padded"])
@pytest.mark.parametrize("softcap", [0.0, 1.0], ids=["no_softcap", "softcap"])
def test_replicated_candidates_project_through_the_fp8_head_copy(
    vocab: int, softcap: float
) -> None:
    """Without the vocabulary-parallel top-k (one rank), a draft built with
    fp8_weight_only scores the rows a dedicated FP8 GEMV serves through its
    FP8 head copy, scaled and softcapped like the 16-bit head's logits. At one
    rank the padded vocabulary only checks that the copy covers the head: its
    padding columns are sliced off either way."""
    hidden_size, top_k, scale, rows = 64, 4, 1.25, 7
    gen = torch.Generator(device="cuda").manual_seed(3)
    head = _random_head(vocab, hidden_size, gen)
    drafter = _fp8_head_drafter(
        head, head, vocab=vocab, softcap=softcap, scale=scale, top_k=top_k, rows=rows
    )
    assert drafter.candidates_use_fp8_head
    weight, weight_scale = drafter.model.fp8_head
    # Candidates must come from the copy: the 16-bit head no longer scores.
    with torch.no_grad():
        head.weight.zero_()
    hidden = torch.randn(rows, hidden_size, device="cuda", generator=gen).bfloat16()

    with _served_by_a_dedicated_fp8_gemv(hidden, weight):
        candidate_ids, unary_logits = drafter._compute_candidates(hidden)

    # FP32 reference over the dequantized copy, scaled then softcapped.
    logits = (
        hidden.float() @ (weight.float() * weight_scale.float()[:, None]).T
    ) * scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    _assert_candidates_match(candidate_ids, unary_logits, logits, top_k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 GEMV runs on the GPU")
def test_a_head_the_fp8_copy_does_not_cover_keeps_the_16bit_projection() -> None:
    """Under attention DP the drafter swaps in a whole-vocabulary head for the
    target's vocab shard the FP8 copy holds: the 16-bit head scores."""
    hidden_size, top_k, scale, vocab = 64, 4, 1.25, 320
    gen = torch.Generator(device="cuda").manual_seed(5)
    shard = _random_head(vocab // 2, hidden_size, gen)
    whole = _random_head(vocab, hidden_size, gen)
    drafter = _fp8_head_drafter(
        shard, whole, vocab=vocab, softcap=0.0, scale=scale, top_k=top_k, rows=7
    )
    assert not drafter.candidates_use_fp8_head
    hidden = torch.randn(7, hidden_size, device="cuda", generator=gen).bfloat16()

    candidate_ids, unary_logits = drafter._compute_candidates(hidden)

    logits = (hidden.float() @ whole.weight.float().T) * scale
    _assert_candidates_match(candidate_ids, unary_logits, logits, top_k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 GEMV runs on the GPU")
def test_a_head_with_added_tokens_keeps_the_16bit_projection() -> None:
    """The FP8 copy holds no added-token rows, so such a head scores through
    its 16-bit weights, as the vocabulary-parallel top-k leaves it."""
    hidden_size, top_k, scale, vocab = 64, 4, 1.25, 320
    gen = torch.Generator(device="cuda").manual_seed(7)
    head = _random_head(vocab + 64, hidden_size, gen, org_num_embeddings=vocab)
    drafter = _fp8_head_drafter(
        head, head, vocab=vocab, softcap=0.0, scale=scale, top_k=top_k, rows=7
    )
    assert not drafter.candidates_use_fp8_head
    hidden = torch.randn(7, hidden_size, device="cuda", generator=gen).bfloat16()

    candidate_ids, unary_logits = drafter._compute_candidates(hidden)

    logits = (hidden.float() @ head.weight[:vocab].float().T) * scale
    _assert_candidates_match(candidate_ids, unary_logits, logits, top_k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 GEMV runs on the GPU")
@pytest.mark.parametrize(
    "rows,supported",
    [(40, None), (7, False)],
    ids=["past_one_launch", "no_shape_tuned_kernel"],
)
def test_rows_no_shape_tuned_fp8_gemv_serves_keep_the_16bit_projection(
    rows: int, supported: bool | None
) -> None:
    """Rows past one FP8 GEMV launch (any platform), and rows no dedicated FP8
    GEMV serves (a platform without one), score through the 16-bit head even
    with the copy held. The copy is zeroed, so scoring through it would fail
    the match."""
    hidden_size, top_k, scale, vocab = 64, 4, 1.25, 320
    gen = torch.Generator(device="cuda").manual_seed(11)
    head = _random_head(vocab, hidden_size, gen)
    drafter = _fp8_head_drafter(
        head, head, vocab=vocab, softcap=0.0, scale=scale, top_k=top_k, rows=rows
    )
    assert drafter.candidates_use_fp8_head
    with torch.no_grad():
        drafter.model.fp8_head[1].zero_()
    hidden = torch.randn(rows, hidden_size, device="cuda", generator=gen).bfloat16()

    if supported is None:
        candidate_ids, unary_logits = drafter._compute_candidates(hidden)
    else:
        with mock.patch(_SUPPORTED, return_value=supported):
            candidate_ids, unary_logits = drafter._compute_candidates(hidden)

    logits = (hidden.float() @ head.weight.float().T) * scale
    _assert_candidates_match(candidate_ids, unary_logits, logits, top_k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 GEMV runs on the GPU")
def test_a_draft_without_fp8_weight_only_scores_through_the_16bit_head() -> None:
    """Without fp8_weight_only the draft holds no copy, so the 16-bit head
    scores the candidates."""
    hidden_size, top_k, scale, vocab = 64, 4, 1.25, 320
    gen = torch.Generator(device="cuda").manual_seed(13)
    head = _random_head(vocab, hidden_size, gen)
    drafter = _fp8_head_drafter(
        head, head, vocab=vocab, softcap=0.0, scale=scale, top_k=top_k, rows=7,
        fp8=False,
    )  # fmt: skip
    assert drafter.model.fp8_head is None
    assert not drafter.candidates_use_fp8_head
    hidden = torch.randn(7, hidden_size, device="cuda", generator=gen).bfloat16()

    candidate_ids, unary_logits = drafter._compute_candidates(hidden)

    logits = (hidden.float() @ head.weight.float().T) * scale
    _assert_candidates_match(candidate_ids, unary_logits, logits, top_k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 GEMV runs on the GPU")
def test_a_padded_two_way_shard_gathers_the_fp8_logits_at_the_16bit_width() -> None:
    """Two ranks with a padded vocabulary turn the vocabulary-parallel top-k
    off, so the processor all-gathers each rank's FP8 logits. This is the last
    rank, whose shard holds the padding: its logits must come back at the
    16-bit head's padded width, the width every rank gathers, for the
    vocabulary to land at its token ids. A hand-computed peer stands in for
    rank 0 behind an all-gather that, like the collective, takes equal-width
    shards in rank order."""
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    hidden_size, top_k, scale, vocab, rows = 64, 4, 1.25, 300, 7
    gen = torch.Generator(device="cuda").manual_seed(15)
    whole = (torch.randn(vocab, hidden_size, device="cuda", generator=gen) * 0.05).to(
        torch.bfloat16
    )
    head = ParallelLMHead(
        vocab, hidden_size, params_dtype=torch.bfloat16, tp_rank=1, tp_size=2,
        tp_group=(0, 1),
    ).cuda()  # fmt: skip
    shard = head.shard_indices
    start, real = int(shard.org_vocab_start_index), int(shard.num_org_elements)
    width = int(head.weight.shape[0])
    assert start + real == vocab and real < width
    with torch.no_grad():
        head.weight.zero_()
        head.weight[:real].copy_(whole[start:])
    drafter = _fp8_head_drafter(
        head, head, vocab=vocab, softcap=0.0, scale=scale, top_k=top_k, rows=rows,
        tp_rank=1, tp_size=2,
    )  # fmt: skip
    assert drafter.candidates_use_fp8_head
    weight, weight_scale = drafter.model.fp8_head
    hidden = torch.randn(rows, hidden_size, device="cuda", generator=gen).bfloat16()
    # Each rank scales its own shard before the gather.
    peer = (hidden.float() @ whole[:start].float().T * scale).to(torch.bfloat16)
    assert peer.shape[1] == width

    def gather(processor, logits, lm_head, *, require_full_vocab):
        assert logits.shape[1] == peer.shape[1], "unequal shards in the gather"
        return torch.cat([peer, logits], dim=1)

    with (
        _served_by_a_dedicated_fp8_gemv(hidden, weight),
        mock.patch.object(
            LogitsProcessor, "_gather_vocab_logits", autospec=True, side_effect=gather
        ),
    ):
        candidate_ids, unary_logits = drafter._compute_candidates(hidden)

    copy = hidden.float() @ (weight.float() * weight_scale.float()[:, None]).T
    logits = torch.cat([peer.float(), copy * scale], dim=1)
    _assert_candidates_match(candidate_ids, unary_logits, logits, top_k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 GEMV runs on the GPU")
def test_the_fp8_head_view_writes_a_padded_shard_in_one_buffer() -> None:
    """The copy holds a padded shard's real rows; its logits come back at the
    16-bit head's padded width with zero padding columns. The GEMV writes the
    real columns in place, so padding costs no second full-width buffer."""
    from tokenspeed.runtime.execution.drafter import dflash2

    gen = torch.Generator(device="cuda").manual_seed(9)
    head = _random_head(300, 64, gen)
    copy = _fp8_head_drafter(
        head, head, vocab=300, softcap=0.0, scale=1.0, top_k=4, rows=7
    ).model.fp8_head
    view = dflash2._Fp8ShardHeadView(head, copy)
    hidden = torch.randn(7, 64, device="cuda", generator=gen).bfloat16()

    gemv = dflash2.mv_fp8_weight
    with mock.patch.object(dflash2, "mv_fp8_weight", side_effect=gemv) as spy:
        logits = view.quant_method.apply(view, hidden)

    assert logits.shape == (7, int(head.weight.shape[0])) and logits.shape[1] > 300
    assert torch.equal(logits[:, :300], gemv(hidden, *copy))
    assert not logits[:, 300:].any()
    assert spy.call_args.kwargs["out"].data_ptr() == logits.data_ptr()


# Registered backends declaring sliding-window support, including QSA's
# dense MHA path and V4.1's model-specific window.
_WINDOW_AWARE_BACKENDS = frozenset(
    (
        "mha",
        "fa3",
        "fa4",
        "triton",
        "flashinfer",
        "trtllm",
        "mla",
        "gluon",
        "tokenspeed_mla",
        "qsa",
        "deepseek_v41",
    )
)


def _draft_attention(
    window: int, sink: int = 0, *, layer_id: int = 0
) -> PagedAttention:
    """A real draft attention layer carrying the given window and sink."""
    return PagedAttention(
        num_heads=1,
        head_dim=8,
        scaling=1.0,
        num_kv_heads=1,
        layer_id=layer_id,
        sliding_window_size=window,
        sliding_window_sink=sink,
        rotary_emb=None,
        qk_norm=None,
    )


def _window_validator(*windows: int, supported: bool, backend: str) -> DFlash:
    """A DFlash stub whose draft layers carry the given window_lefts."""
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(
        _draft_attention(window, layer_id=layer_id)
        for layer_id, window in enumerate(windows)
    )
    drafter = cpu_dflash()
    drafter.model = model
    drafter.attn_backend = SimpleNamespace(supports_layer_sliding_window=supported)
    drafter.draft_model_runner = SimpleNamespace(
        server_args=SimpleNamespace(drafter_attention_backend=backend)
    )
    return drafter


def _sink_validator(*sinks: int, supported: bool, backend: str) -> DFlash:
    """A DFlash stub whose draft layers carry the given window sinks.

    A sink needs a window, so every layer gets one.
    """
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(
        _draft_attention(4095, sink, layer_id=layer_id)
        for layer_id, sink in enumerate(sinks)
    )
    drafter = cpu_dflash()
    drafter.model = model
    drafter.attn_backend = SimpleNamespace(supports_layer_window_sink=supported)
    drafter.draft_model_runner = SimpleNamespace(
        server_args=SimpleNamespace(drafter_attention_backend=backend)
    )
    return drafter


def test_only_the_documented_backends_apply_per_layer_sliding_windows() -> None:
    claiming = {
        name
        for name, (archs, _) in _BACKEND_REGISTRY.items()
        for arch in archs
        if _get_backend_cls(name, arch).supports_layer_sliding_window
    }

    assert claiming == _WINDOW_AWARE_BACKENDS & set(_BACKEND_REGISTRY)


def test_a_sliding_window_draft_rejects_a_backend_that_drops_the_window() -> None:
    drafter = _window_validator(4095, -1, supported=False, backend="trtllm_mla")

    with pytest.raises(ValueError, match="trtllm_mla.*ignores per-layer"):
        drafter._validate_draft_attention_window()


def test_draft_attention_window_validation_accepts_the_served_combinations() -> None:
    honoured = _window_validator(4095, -1, supported=True, backend="mla")
    unwindowed = _window_validator(-1, -1, supported=False, backend="mla")

    honoured._validate_draft_attention_window()
    unwindowed._validate_draft_attention_window()


def test_a_window_sink_draft_rejects_a_backend_that_drops_the_sink() -> None:
    drafter = _sink_validator(128, 0, supported=False, backend="fa3")

    with pytest.raises(ValueError, match="fa3.*cannot keep those leading tokens"):
        drafter._validate_draft_window_sink()


def test_draft_window_sink_validation_accepts_the_served_combinations() -> None:
    honoured = _sink_validator(128, 0, supported=True, backend="triton")
    sinkless = _sink_validator(0, 0, supported=False, backend="fa3")

    honoured._validate_draft_window_sink()
    sinkless._validate_draft_window_sink()


def test_draft_validation_ignores_a_non_attention_module_of_the_same_name() -> None:
    """Only a PagedAttention declares the draft's visibility.

    A sibling module carrying an attribute of the same name is not an
    attention layer, so its value must not reach the backend check.
    """
    drafter = _window_validator(-1, supported=False, backend="trtllm_mla")
    impostor = torch.nn.Module()
    impostor.sliding_window_size = 4095
    impostor.sliding_window_sink = 128
    drafter.model.add_module("impostor", impostor)
    drafter.attn_backend = SimpleNamespace(
        supports_layer_sliding_window=False, supports_layer_window_sink=False
    )

    drafter._validate_draft_attention_window()
    drafter._validate_draft_window_sink()


@pytest.mark.parametrize("block_size", (6, 8))
@pytest.mark.parametrize(
    "device",
    ("cpu", pytest.param("cuda", marks=_CUDA_ONLY)),
)
def test_grouped_conv_matches_a_block_local_reference(
    block_size: int, device: str
) -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2 * block_size, 12, device=device)
    delta = torch.randn(2 * block_size, 3, 3, device=device)
    base = torch.randn(3, 12, device=device)
    actual = _grouped_conv(hidden, delta, base, block_size, 3, 4, 3)

    expected = torch.zeros_like(hidden)
    for row in range(2 * block_size):
        position = row % block_size
        for tap in range(min(position + 1, 3)):
            for group in range(3):
                sl = slice(group * 4, (group + 1) * 4)
                expected[row, sl] += (base[tap, sl] + delta[row, tap, group]) * hidden[
                    row - tap, sl
                ]
    torch.testing.assert_close(actual, expected)


def _draft_with_convs(block_size: int):
    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    model.block_size = block_size
    model.layers = [
        SimpleNamespace(
            attention_conv=DFlashGroupedConv(
                16, taps=2, group_size=4, block_size=block_size
            ),
            mlp_conv=DFlashGroupedConv(16, taps=2, group_size=4, block_size=block_size),
        )
        for _ in range(2)
    ]
    return model


def _conv_block_sizes(model) -> list[int]:
    return [
        conv.block_size
        for layer in model.layers
        for conv in (layer.attention_conv, layer.mlp_conv)
    ]


def test_every_conv_takes_the_launch_verify_width() -> None:
    """Each conv mixes the rows of one request's block, so a launch wider
    than the checkpoint's block (a block-5 checkpoint drafting 7 tokens)
    lays them out at its own verify width."""
    model = _draft_with_convs(5)
    model.set_block_size(8)
    assert model.block_size == 8
    assert _conv_block_sizes(model) == [8] * 4

    with pytest.raises(ValueError, match=r"conv_kernel_size=2"):
        model.set_block_size(1)
    assert _conv_block_sizes(model) == [8] * 4


def test_the_drafter_hands_its_verify_width_to_the_draft() -> None:
    model = mock.Mock()
    model.config = SimpleNamespace(dflash_config={"selector_top_k": 4}, vocab_size=32)

    def base_init(self, *args, **kwargs) -> None:
        self.model = model
        self.spec_num_tokens = self.verify_width = self.draft_query_width = 8
        self.device = torch.device("cpu")
        self.input_buffers = SimpleNamespace(max_bs=2)

    with mock.patch.object(DFlash, "__init__", base_init):
        DFlash2()
    model.set_block_size.assert_called_once_with(8)


def test_candidate_selector_edges_match_the_official_equation() -> None:
    torch.manual_seed(1)
    batch, steps, top_k, vocab, rank = 2, 3, 4, 19, 5
    predecessor = torch.randn(vocab, rank)
    successor = torch.randn(vocab, rank)
    candidate_ids = torch.randint(vocab, (batch, steps, top_k))
    unary = torch.randn(batch, steps, top_k)
    hidden = torch.randn(batch, steps, rank)
    anchors = torch.randint(vocab, (batch,))

    actual = _score_edges(
        predecessor, successor, candidate_ids, unary, hidden, anchors, top_k
    )
    expected = torch.empty_like(actual)
    for b in range(batch):
        for step in range(steps):
            for previous in range(top_k):
                predecessor_id = (
                    anchors[b] if step == 0 else candidate_ids[b, step - 1, previous]
                )
                for candidate in range(top_k):
                    successor_id = candidate_ids[b, step, candidate]
                    expected[b, step, previous, candidate] = unary[
                        b, step, candidate
                    ] + torch.dot(
                        predecessor[predecessor_id] * hidden[b, step],
                        successor[successor_id],
                    )
    torch.testing.assert_close(actual, expected)


class _GreedyWalk:
    """A deterministic walk for the greedy reference.

    Every row reads row 0 of one greedy (top_k 1) pool and writes its chain
    to a scratch row of its own."""

    def __init__(self, batch_size: int, num_steps: int, top_k: int) -> None:
        device = torch.device("cuda")
        self.pool_indices = torch.zeros(batch_size, dtype=torch.int64, device=device)
        self.temperature = torch.ones(1, dtype=torch.float32, device=device)
        self.top_k = torch.ones(1, dtype=torch.int32, device=device)
        self.top_p = torch.ones(1, dtype=torch.float32, device=device)
        self.seed = torch.zeros(1, dtype=torch.int64, device=device)
        self.valid_cache_lengths = torch.zeros(1, dtype=torch.int32, device=device)
        self.table_rows = torch.arange(batch_size, dtype=torch.int64, device=device)
        self.q = torch.empty(batch_size, num_steps, top_k, device=device)
        self.q_ids = torch.empty(
            batch_size, num_steps, top_k, dtype=torch.int32, device=device
        )
        self.pos = torch.empty(
            batch_size, num_steps + 1, dtype=torch.int32, device=device
        )
        self.slot = torch.empty(
            batch_size, num_steps + 1, dtype=torch.int32, device=device
        )

    def __call__(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        dflash2_sample_path(
            candidate_ids,
            scores,
            anchor_token_ids,
            self.pool_indices,
            self.temperature,
            self.top_k,
            self.top_p,
            self.seed,
            self.valid_cache_lengths,
            scores.shape[1] + 1,
            1 << 20,
            out,
            self.table_rows,
            self.q,
            self.q_ids,
            self.pos,
            self.slot,
            point_ids=False,
        )
        return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_official_nodes_capture_and_replay_in_one_cuda_graph() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    conv = DFlashGroupedConv(16, taps=2, group_size=4, block_size=8).to(device)
    selector = CandidateSelector(16, vocab_size=32, rank=4, top_k=4).to(device)
    for module in (conv, selector):
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter)
    static_hidden = torch.randn(8, 16, device=device)
    static_candidates = torch.randint(32, (1, 7, 4), device=device)
    static_unary = torch.randn(1, 7, 4, device=device)
    static_anchor = torch.tensor([3], device=device)
    static_out = torch.empty(1, 8, dtype=torch.int32, device=device)
    walk = _GreedyWalk(1, 7, 4)

    for _ in range(3):
        prepared, coefficients = conv.prepare(static_hidden)
        finished = conv.finish(prepared, coefficients)
        scores = selector(
            static_candidates, static_unary, finished[1:].unsqueeze(0), static_anchor
        )
        walk(static_candidates, scores, static_anchor, static_out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepared, coefficients = conv.prepare(static_hidden)
        finished = conv.finish(prepared, coefficients)
        scores = selector(
            static_candidates, static_unary, finished[1:].unsqueeze(0), static_anchor
        )
        walk(static_candidates, scores, static_anchor, static_out)

    new_hidden = torch.randn_like(static_hidden)
    static_hidden.copy_(new_hidden)
    graph.replay()
    torch.cuda.synchronize()
    replayed = static_out.clone()

    prepared, coefficients = conv.prepare(new_hidden)
    finished = conv.finish(prepared, coefficients)
    eager_scores = selector(
        static_candidates, static_unary, finished[1:].unsqueeze(0), static_anchor
    )
    assert torch.isfinite(eager_scores).all()
    expected = torch.empty_like(static_out)
    walk(static_candidates, eager_scores, static_anchor, expected)
    torch.testing.assert_close(replayed, expected)


@_CUDA_ONLY
def test_the_fused_mla_context_write_reproduces_the_per_layer_chain() -> None:
    """One GEMM + one launch must land what norm -> RoPE -> scatter lands."""
    from tokenspeed_kernel.ops.kvcache.triton import (
        LatentPlanes,
        mla_latent_norm_rope_scatter,
    )

    from tokenspeed.runtime.layers.layernorm import RMSNorm
    from tokenspeed.runtime.layers.rotary_embedding import get_rope

    torch.manual_seed(3)
    device, dtype = torch.device("cuda"), torch.bfloat16
    layers, tokens, hidden, q_lora, kv_lora, rope_dim = 3, 16, 64, 8, 32, 16
    width = kv_lora + rope_dim
    rotary = get_rope(
        rope_dim, rotary_dim=rope_dim, max_position=128, base=10000, is_neox_style=False
    ).to(device)
    norms = [
        RMSNorm(kv_lora, eps=1e-6).to(device=device, dtype=dtype) for _ in range(layers)
    ]
    for norm in norms:
        norm.weight.data.normal_()
    weights = [
        torch.randn(q_lora + width, hidden, device=device, dtype=dtype)
        for _ in range(layers)
    ]
    hidden_states = torch.randn(tokens, hidden, device=device, dtype=dtype)
    positions = torch.randint(128, (tokens,), device=device)
    loc = torch.randperm(tokens, device=device).to(torch.int32)

    expected = torch.zeros(tokens, width, device=device, dtype=dtype)
    planes = []
    for index, weight in enumerate(weights):
        latent = torch.nn.functional.linear(hidden_states, weight[q_lora:])
        latent = torch.cat(
            (norms[index](latent[..., :kv_lora].contiguous()), latent[..., kv_lora:]),
            dim=-1,
        )
        k_pe = latent[..., kv_lora:].reshape(-1, 1, rope_dim).clone()
        _, rotated = rotary(positions, k_pe.new_empty(k_pe.shape), k_pe)
        latent[..., kv_lora:] = rotated.reshape(tokens, rope_dim)
        plane = torch.zeros_like(expected)
        plane[loc.long()] = latent
        planes.append(plane)

    stacked = torch.mm(
        hidden_states,
        torch.cat([w[q_lora:] for w in weights], dim=0).t().contiguous(),
    ).view(tokens, layers, width)
    actual = [torch.zeros_like(expected).unsqueeze(1) for _ in range(layers)]
    mla_latent_norm_rope_scatter(
        stacked,
        torch.stack([norm.weight.data for norm in norms]),
        torch.full((layers,), 1e-6, device=device),
        rotary.cos_sin_cache,
        positions,
        loc,
        LatentPlanes.from_buffers(actual),
        write_mask=None,
        is_neox=rotary.is_neox_style,
        sanitize=False,
    )

    for index in range(layers):
        torch.testing.assert_close(
            actual[index].squeeze(1).float(),
            planes[index].float(),
            atol=2e-2,
            rtol=2e-2,
        )


def test_a_mixed_batch_derives_draft_lengths_without_reading_the_device() -> None:
    """Prefill+decode batches must not stop the stream once per request."""
    drafter = cpu_dflash()
    drafter.spec_num_tokens = 4
    drafter.device = torch.device("cpu")
    positions = torch.tensor([10, 11, 12, 13, 14, 20, 21, 22, 23, 30, 31, 32, 33])
    drafter.input_buffers = SimpleNamespace(
        input_lengths_buf=torch.tensor([5, 1, 1], dtype=torch.int32),
        req_pool_indices_buf=torch.tensor([0, 1, 2]),
        positions_buf=positions,
        out_cache_loc_buf=torch.arange(positions.numel(), dtype=torch.int32),
    )
    drafter.runtime_states = SimpleNamespace(
        valid_cache_lengths=torch.tensor([100, 200, 300], dtype=torch.int32)
    )
    drafter.draft_seq_lens_buf = torch.zeros(3, dtype=torch.int32)
    drafter.context_starts_buf = torch.zeros(3, dtype=torch.int64)
    drafter.context_locs_buf = torch.zeros(12, dtype=torch.int64)
    written = []
    drafter._write_native_cache = lambda *args, **kwargs: written.append(
        (args[2].tolist(), kwargs)
    )

    def resolve(out, starts, width):
        # Pages offset by 1000: each slot names its position.
        rows = 1000 + starts[:, None] + torch.arange(width)
        out[: rows.numel()] = rows.reshape(-1)
        return out

    ctx = ForwardContext(
        token_to_kv_pool=None,
        forward_mode=ForwardMode.DECODE,
        output_layout=None,
        dspark_context_producer=None,
        bs=3,
        num_extends=1,
        input_num_tokens=positions.numel(),
        attn_backend=SimpleNamespace(
            group_ids=("full_attention",),
            extend_span_locations=lambda: torch.arange(5, dtype=torch.int32),
            decode_window_locations=lambda: torch.arange(5, 13, dtype=torch.int32),
        ),
    )
    drafter.attn_backend = SimpleNamespace(
        group_ids=("draft_swa",),
        extend_span_locations=lambda: torch.arange(105, 110, dtype=torch.int32),
        draft_write_locations_uniform=resolve,
    )
    drafter._update_native_cache_from_target(
        ctx,
        SimpleNamespace(hidden_states=torch.zeros(positions.numel(), 8)),
        # Row 0 is a prefill chunk; row 1 keeps two tokens, row 2 keeps none.
        accept_lengths=torch.tensor([0, 2, 0], dtype=torch.int32),
    )

    assert drafter.draft_seq_lens_buf.tolist() == [15, 22, 300]
    assert written == [
        (
            list(range(105, 110)) + list(range(1020, 1024)) + list(range(1030, 1034)),
            {"decode_only": False},
        )
    ]


class _DraftLeaf(PagedAttentionBackend):
    """A paged leaf without kernels; the router resolves every slot."""

    def __init__(self, query_width: int) -> None:
        config = SimpleNamespace(
            device="cpu",
            dtype=torch.bfloat16,
            is_draft=True,
            speculative_num_draft_tokens=query_width,
            context_len=64,
        )
        component = SimpleNamespace(
            num_attention_heads=1, num_kv_heads=1, attn_tp_size=1, head_dim=8
        )
        super().__init__(config, component, kernel_page_size=4)

    def init_forward_metadata(self, *args, **kwargs) -> None:
        del args, kwargs

    def refresh_decode_metadata(self, *args, **kwargs) -> None:
        del args, kwargs

    def forward_decode(self, *args, **kwargs):
        raise AssertionError("a context write runs no attention")

    def forward_extend(self, *args, **kwargs):
        raise AssertionError("a context write runs no attention")


# Raw blocks of 4 tokens per request, one kernel page each.
_CONTEXT_TABLES = {
    "full_attention": torch.tensor([[3, 5, 7], [9, 2, 6]], dtype=torch.int32)
}


def _dspark_context_drafter(
    positions: torch.Tensor, input_lengths: list[int]
) -> tuple[DSpark, list[list[int]]]:
    """A DSpark drafter verifying 4 rows over the router a DSpark draft gets."""
    server_args = SimpleNamespace(
        speculative_num_draft_tokens=4, speculative_algorithm="DSPARK"
    )
    query_width = resolve_speculative_num_tokens(
        server_args, is_draft=True, sample_from_anchor=True
    )
    router = CacheGroupRouter(
        None,
        is_draft=True,
        spec_num_tokens=query_width,
        device="cpu",
        consumed_group_ids=None,
    )
    router.bind(
        CacheGroupGeometry(
            granularities={"full_attention": 4},
            attn_kinds={"full_attention": "full_history"},
            full_history_group_id="full_attention",
            row_geometry={"full_attention": (4, 1)},
            windows={"full_attention": None},
        ),
        {"full_attention": _DraftLeaf(query_width)},
    )
    router.set_cache_pool(
        make_mha_pool_for_groups(
            (CacheGroupSpec("full_attention", "full_history", 4, 1, replayable=False),),
            device="cpu",
        )
    )
    router.init_cuda_graph_state(2)

    drafter = cpu_dflash(DSpark)
    drafter.spec_num_tokens = 4
    drafter.attn_backend = router
    drafter.input_buffers = SimpleNamespace(
        positions_buf=positions,
        input_lengths_buf=torch.tensor(input_lengths, dtype=torch.int32),
        req_pool_indices_buf=torch.arange(2),
    )
    drafter.runtime_states = SimpleNamespace(
        valid_cache_lengths=torch.zeros(2, dtype=torch.int32)
    )
    drafter.draft_seq_lens_buf = torch.zeros(2, dtype=torch.int32)
    drafter.context_starts_buf = torch.zeros(2, dtype=torch.int64)
    drafter.context_locs_buf = torch.zeros(8, dtype=torch.int64)
    drafter._tap_rows = torch.empty(positions.numel(), 1)
    # A target whose decode kernels leave the taps to the drafter's sink.
    drafter.target_model = SimpleNamespace(stores_capture_taps=lambda ctx: False)
    written = []
    drafter._write_native_cache = lambda hidden, rows, slots, **kwargs: written.append(
        slots.tolist()
    )
    return drafter, written


def test_dspark_context_writes_cover_every_target_verify_row() -> None:
    """The target verifies one row more than a DSpark draft attends.

    The draft router's decode window has the draft's query width, so a context
    write naming its slots through that window would come one row short per
    request and shifted by one position.
    """
    positions = torch.tensor([6, 7, 8, 9, 3, 4, 5, 6, 0, 0])
    drafter, written = _dspark_context_drafter(positions, [1, 1])
    # The runner's refresh of the draft router before the target forward.
    drafter.attn_backend.refresh_decode_metadata(
        2,
        2,
        torch.arange(2, dtype=torch.int32),
        torch.tensor([10, 7], dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=_CONTEXT_TABLES,
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        output_layout=None,
        dspark_context_producer=None,
        target_capture_sink=None,
        bs=2,
        num_extends=0,
        input_num_tokens=8,
        forward_mode=ForwardMode.DECODE,
    )
    # Request 0 verifies positions 6..9, request 1 positions 3..6.
    expected = [22, 23, 28, 29, 39, 8, 9, 10]

    drafter.prepare_target_forward(ctx)
    assert ctx.target_capture_sink is drafter
    assert drafter._sink_cache_locs.tolist() == expected
    assert drafter._sink_cache_locs.numel() == drafter._sink_positions.numel()

    # A draft without the capture sink writes the same rows after verify.
    drafter._update_native_cache_from_target(
        ctx,
        SimpleNamespace(hidden_states=torch.zeros(8, 1)),
        accept_lengths=torch.tensor([2, 4], dtype=torch.int32),
    )
    assert written == [expected]


def test_a_mixed_dspark_round_writes_the_extend_span_then_whole_verify_rows() -> None:
    positions = torch.tensor([4, 5, 6, 3, 4, 5, 6, 0])
    drafter, written = _dspark_context_drafter(positions, [3, 1])
    extend, prefix = (torch.tensor([n], dtype=torch.int32) for n in (3, 4))
    prepare_draft_extend_metadata(
        drafter.attn_backend,
        drafter,
        padded_bs=2,
        num_extends=1,
        req_pool_indices=torch.arange(2, dtype=torch.int32),
        seq_lens=torch.tensor([7, 7], dtype=torch.int32),
        forward_mode=ForwardMode.MIXED,
        block_tables=_CONTEXT_TABLES,
        extend_seq_lens=extend,
        extend_seq_lens_cpu=extend.clone(),
        extend_prefix_lens=prefix,
        extend_prefix_lens_cpu=prefix.clone(),
        extend_replay_lens_cpu=torch.zeros_like(prefix),
        extend_prompt_lens_cpu=prefix + extend,
        extend_with_prefix=True,
        block_tables_cpu={},
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        output_layout=None,
        dspark_context_producer=None,
        bs=2,
        num_extends=1,
        input_num_tokens=7,
        forward_mode=ForwardMode.MIXED,
    )

    drafter._update_native_cache_from_target(
        ctx,
        SimpleNamespace(hidden_states=torch.zeros(7, 1)),
        accept_lengths=torch.tensor([0, 2], dtype=torch.int32),
    )
    # Request 0 extends positions 4..6; request 1 verifies positions 3..6.
    assert written == [[20, 21, 22, 39, 8, 9, 10]]


def test_the_draft_residual_buffer_is_reused_and_recleared() -> None:
    """A resident residual costs one allocation, not one per draft forward."""
    model = DFlashDraftModel.__new__(DFlashDraftModel)
    model._residual_buffer = None

    first = DFlashDraftModel._zeroed_residual(model, torch.ones(4, 8))
    first.add_(3)
    second = DFlashDraftModel._zeroed_residual(model, torch.ones(2, 8))

    assert second.data_ptr() == first.data_ptr()
    assert second.shape == (2, 8)
    assert not second.any()


@pytest.mark.parametrize(
    "rows, tp_size, served",
    [(1024, 8, True), (8192, 1, False), (8192, 8, False)],
)
def test_the_context_write_monokernel_takes_the_column_parallel_fc(
    rows: int, tp_size: int, served: bool
) -> None:
    """The context write's monokernel reads each rank's own fc rows, the shard
    the column-parallel ``fc`` holds; a replicated ``fc`` is not its layout."""
    from tokenspeed.runtime.models import muse_spark_dflash2_monokernel as seam

    model = SimpleNamespace(
        fc=SimpleNamespace(
            quant_method=UnquantizedLinearMethod(),
            tp_size=tp_size,
            weight=torch.empty(rows, 5 * 8192, dtype=torch.bfloat16, device="meta"),
        ),
        hidden_norm=SimpleNamespace(
            weight=torch.empty(8192, dtype=torch.bfloat16, device="meta"),
            variance_epsilon=seam.RMS_NORM_EPS,
        ),
    )
    assert (seam.context_reasons(model) == []) is served


class _Layer(torch.nn.Module):
    """A draft layer that adds one, and as a monokernel launch would, marks
    the state launched; the last one may also run the final norm (it writes
    ``lm_head_input`` and moves the step counter itself)."""

    def __init__(
        self, state: MonokernelState, launches: bool, normed: torch.Tensor | None
    ) -> None:
        super().__init__()
        self.state = state
        self.launches = launches
        self.normed = normed

    def forward(self, *, positions, hidden_states, ctx, residual):
        if self.launches:
            self.state.launched = True
        if self.normed is not None:
            self.state.lm_head_input = self.normed
            self.state.step[:1].add_(1)
        return hidden_states + 1, residual


@pytest.mark.parametrize("launches", ["none", "layers", "final norm"])
def test_a_draft_block_takes_the_last_launchs_final_norm(launches: str) -> None:
    """The draft's run_decoder resets the state before its layers and ends the
    step after them: when the last launch ran the final norm, its output is
    the block's, else the model's own final norm runs; the step counter moves
    once for a block with launches, and not for one without."""
    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    torch.nn.Module.__init__(model)
    state = MonokernelState(torch.zeros(1, dtype=torch.int64))
    # A previous block's leftovers, which the reset must clear.
    state.launched = True
    state.lm_head_input = torch.full((2, 3), -7.0)
    normed = torch.full((2, 3), 9.0)
    model.monokernel_state = state
    model.layers = torch.nn.ModuleList(
        [
            _Layer(state, launches != "none", None),
            _Layer(
                state, launches != "none", normed if launches == "final norm" else None
            ),
        ]
    )
    model.final_norm = lambda hidden_states, residual, ctx: -hidden_states
    hidden = torch.zeros(2, 3)

    out = model.run_decoder(torch.zeros(2), hidden, torch.zeros(2, 3), None)

    want = normed if launches == "final norm" else -(hidden + 2)
    torch.testing.assert_close(out, want)
    assert state.lm_head_input is None
    assert int(state.step[0]) == (0 if launches == "none" else 1)


@pytest.mark.parametrize("muse_draft", [False, True])
@pytest.mark.parametrize("switch", [False, True])
def test_the_drafts_config_switch_picks_the_monokernel_layer_class(
    switch: bool, muse_draft: bool
) -> None:
    """With ``decode_monokernel`` on the draft's config (load_model_config
    declares it on every draft's, True for the draft of a Muse Spark target
    under --decode-monokernel) the draft builds its layers
    from the monokernel class whatever its shape: a draft the kernels don't
    serve then fails at packing and names why, never falls back silently."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.models import muse_spark_dflash2_monokernel as seam

    shape = dict(seam.KERNEL_SHAPE)
    if not muse_draft:
        shape["num_hidden_layers"] = 3
    config = PretrainedConfig(
        **shape, dflash_config=dict(seam.KERNEL_DFLASH), decode_monokernel=switch
    )
    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    torch.nn.Module.__init__(model)
    model.config = config
    expected = DFlash2MonokernelDecoderLayer if switch else DFlash2DecoderLayer
    assert model.decoder_layer_cls is expected


@pytest.mark.parametrize("switch", [False, True])
def test_a_draft_takes_the_decode_monokernels_only_for_a_target_they_serve(
    switch: bool,
) -> None:
    """Under --decode-monokernel a DFlash2 draft of a Muse Spark target and the
    MTP draft of a Qwen3.8 target get the switch; a Qwen3.8 target's DFlash2
    draft and a Muse Spark target's other drafts keep their regular layers."""
    from tokenspeed.runtime.utils.server_args import draft_takes_decode_monokernel

    muse, dflash2 = ["MuseSparkForConditionalGeneration"], ["DFlash2DraftModel"]
    mtp = ["Qwen4ExpForCausalLMNextN"]
    for qwen in (["Qwen4ExpForCausalLM"], ["Qwen4ExpForConditionalGeneration"]):
        assert draft_takes_decode_monokernel(switch, qwen, mtp) is switch
        assert not draft_takes_decode_monokernel(switch, qwen, dflash2)
    assert draft_takes_decode_monokernel(switch, muse, dflash2) is switch
    assert not draft_takes_decode_monokernel(switch, muse, mtp)
    assert not draft_takes_decode_monokernel(switch, [], dflash2)
    assert not draft_takes_decode_monokernel(switch, muse, ["DFlashDraftModel"])
    assert not draft_takes_decode_monokernel(switch, muse, ["LlamaForCausalLMEagle3"])
    assert not draft_takes_decode_monokernel(switch, muse, [])


@pytest.mark.parametrize("initial_rows", [0, 2])
def test_draft_capture_does_not_replace_persistent_residual(monkeypatch, initial_rows):
    model = DFlashDraftModel.__new__(DFlashDraftModel)
    buffer = torch.full((initial_rows, 8), 3.0) if initial_rows else None
    model._residual_buffer = buffer
    # CPU tensors stand in for unavailable device graph capture.
    monkeypatch.setattr(
        "tokenspeed.runtime.models.dflash.is_current_stream_capturing",
        lambda device: True,
    )
    residual = model._zeroed_residual(torch.ones(4, 8))
    assert model._residual_buffer is buffer
    assert residual.shape == (4, 8)
    assert not residual.any()
    if buffer is not None:
        assert torch.all(buffer == 3)


@pytest.mark.parametrize("shared", [False, True], ids=["local", "shared_across_dp"])
@pytest.mark.parametrize("served", [False, True], ids=["portable", "dedicated"])
def test_the_fp8_head_copy_is_made_only_where_drafting_reads_it(served, shared) -> None:
    """A draft projects through the copy where a dedicated FP8 GEMV serves the
    head shard's shape, and every row of a head shared across attention DP.
    Elsewhere the copy would only take memory from the KV cache."""
    from tokenspeed.runtime.layers.quantization.fp8_weight_only import (
        Fp8WeightOnlyConfig,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    target = torch.nn.Module()
    target.lm_head = ParallelLMHead(
        300, 64, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1, tp_group=(0,)
    )
    target.logits_processor = SimpleNamespace(dp_lm_head_tp=shared)
    torch.nn.init.normal_(target.lm_head.weight, std=0.05)
    draft = DFlash2DraftModel.__new__(DFlash2DraftModel)
    torch.nn.Module.__init__(draft)
    draft.quant_config = Fp8WeightOnlyConfig()
    draft.fp8_head = None

    with mock.patch(_COPY_READ, return_value=served) as supported:
        draft.copy_target_head_fp8(target)

    assert (draft.fp8_head is not None) == (served or shared)
    if not shared:
        row, weight = supported.call_args.args
        assert (row.shape, row.dtype) == ((1, 64), torch.bfloat16)
        assert (weight.shape, weight.dtype) == ((300, 64), torch.float8_e4m3fn)


def test_copy_target_head_fp8_rewrites_the_copy_in_place() -> None:
    """A live target update re-copies the head into the FP8 tensors the
    candidate top-k and captured graphs hold."""
    from tokenspeed.runtime.layers.dense.fp8_weight_only import (
        quantize_fp8_weight_rows,
    )
    from tokenspeed.runtime.layers.quantization.fp8_weight_only import (
        Fp8WeightOnlyConfig,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    head = ParallelLMHead(
        320, 64, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1, tp_group=(0,)
    )
    torch.manual_seed(16)
    with torch.no_grad():
        head.weight.copy_(torch.randn_like(head.weight) * 0.05)
    draft = DFlash2DraftModel.__new__(DFlash2DraftModel)
    torch.nn.Module.__init__(draft)
    draft.quant_config = Fp8WeightOnlyConfig()
    draft.fp8_head = None
    target = torch.nn.Module()
    target.lm_head = head
    target.logits_processor = SimpleNamespace(dp_lm_head_tp=False)
    with mock.patch(_COPY_READ, return_value=True):
        draft.copy_target_head_fp8(target)
    q, scale = draft.fp8_head
    with torch.no_grad():
        head.weight.mul_(-2.0)

    draft.copy_target_head_fp8(target)

    expected_q, expected_scale = quantize_fp8_weight_rows(
        head.weight[: int(head.shard_indices.num_org_elements)]
    )
    assert draft.fp8_head[0] is q and draft.fp8_head[1] is scale
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(scale, expected_scale)


class _GqaAttention(torch.nn.Module):
    """A GQA draft attention's weights the stacked context write reads."""

    def __init__(self, hidden: int, q_size: int, kv_size: int, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.q_size, self.kv_size = q_size, kv_size
        self.qkv_proj = torch.nn.Linear(hidden, q_size + 2 * kv_size, bias=False)
        self.k_norm = torch.nn.RMSNorm(kv_size)
        self.k_norm.weight.data.uniform_(0.5, 1.5)


class _MlaAttention(torch.nn.Module):
    """An MLA draft attention's weights the stacked context write reads."""

    def __init__(self, hidden: int, q_lora: int, kv_width: int, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.q_lora_rank = q_lora
        self.fused_qkv_a_proj_with_mqa = torch.nn.Linear(
            hidden, q_lora + kv_width, bias=False
        )
        self.kv_a_layernorm = torch.nn.RMSNorm(kv_width)
        self.kv_a_layernorm.weight.data.uniform_(0.5, 1.5)


@pytest.mark.parametrize("mla", [False, True])
@pytest.mark.parametrize("adaptive", [False, True])
def test_a_weight_refresh_restacks_the_context_write_weights_in_place(
    mla, adaptive
) -> None:
    """A draft weight refresh rewrites the per-layer K|V weights; the update
    hook copies them into the stacked tensors the fused write and its
    captured graphs read."""
    from tokenspeed.runtime.execution.drafter.dflash import (
        _gqa_fused_kv_rows,
        _mla_fused_kv_rows,
    )

    width = 12
    layers = torch.nn.ModuleList()
    for seed in range(3):
        layer = torch.nn.Module()
        layer.self_attn = (
            _MlaAttention(16, 8, width, seed) if mla else _GqaAttention(16, 8, 6, seed)
        )
        layers.append(layer)

    class _Runner:
        model = torch.nn.Module()

    _Runner.model.layers = layers
    drafter = cpu_dflash()
    drafter.draft_model_runner = _Runner()
    drafter._adaptive_verify = None
    if adaptive:
        from test.runtime.test_dflash_adaptive_verify import controller_for

        from tokenspeed.runtime.execution.drafter.dflash_verify import (
            DFlashVerifyState,
        )
        from tokenspeed.runtime.execution.drafter.verify_calibration import (
            VerifyCalibration,
        )

        state = DFlashVerifyState(width=4, max_bs=2, device="cpu", single_rank=True)
        controller = controller_for(state)
        controller.costs.install(
            "default",
            (VerifyCalibration(2, 1, 256, 4, 10.0, ((4, 0.1),), 8),),
            policy_ms=0.0,
        )
        drafter._adaptive_verify = DFlashAdaptiveVerify(controller, state)
    drafter._fused_kv_enabled = True
    drafter._fused_kv_is_mla = mla
    drafter._fused_kv_layer_out_dim = width

    def stacked_rows():
        if mla:
            weights, norms = _mla_fused_kv_rows(layers, width)
            return torch.cat(weights).t().contiguous(), torch.stack(norms)
        weights, norms = _gqa_fused_kv_rows(layers)
        return torch.cat(weights).contiguous(), torch.stack(norms)

    weight, norm = stacked_rows()
    if mla:
        drafter._fused_kv_flat_weight_t = weight
    else:
        drafter._fused_kv_flat_weight = weight
    drafter._fused_kv_k_norm_weight = norm
    with torch.no_grad():
        for param in layers.parameters():
            param.mul_(-2.0)

    drafter.on_target_weights_updated()
    if adaptive:
        assert controller.can_pack(graph_bs=2, replay_variant="default")
        drafter.release_round_graphs()
        assert not controller.can_pack(graph_bs=2, replay_variant="default")

    expected_weight, expected_norm = stacked_rows()
    kept = drafter._fused_kv_flat_weight_t if mla else drafter._fused_kv_flat_weight
    assert kept is weight and drafter._fused_kv_k_norm_weight is norm
    assert torch.equal(weight, expected_weight)
    assert torch.equal(norm, expected_norm)


def test_initialized_dflash_keeps_native_verification():
    drafter = cpu_dflash()
    drafter.spec_num_tokens = 4
    drafter.prepare_round_sampling([])
    drafter.prepare_request_state([], [], num_extends=0)
    drafter.profile_startup(None)
    drafter.release_round_graphs()
    assert not drafter.requires_full_target_logits
    assert (
        drafter.prepare_decode_graph_token_layout(
            ForwardContext(None, None, 2, 0, 8, ForwardMode.DECODE, None),
            actual_bs=2,
            padded_bs=2,
        )
        == 8
    )


def test_native_target_rows_accept_context_without_packed_metadata():
    drafter = cpu_dflash()
    drafter.spec_num_tokens = 4
    drafter.input_buffers = SimpleNamespace(
        input_lengths_buf=torch.tensor([3, 4]), positions_buf=torch.arange(7)
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        forward_mode=ForwardMode.DECODE,
        output_layout=None,
        bs=2,
        num_extends=1,
        input_num_tokens=7,
    )
    counts, last = drafter._accepted_target_rows(ctx, torch.tensor([0, 2]))
    assert counts.tolist() == [3, 2]
    assert last.tolist() == [2, 4]
    torch.testing.assert_close(drafter._target_positions(ctx), torch.arange(7))


def test_eager_round_does_not_reuse_prior_packed_layout():
    from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashVerifyState

    drafter = cpu_dflash()
    state = DFlashVerifyState(width=4, max_bs=2, device="cpu", single_rank=True)
    from test.runtime.test_dflash_adaptive_verify import controller_for

    drafter._adaptive_verify = DFlashAdaptiveVerify(controller_for(state), state)
    drafter._adaptive_layout = state.capture_layout(batch_size=2, query_capacity=4)
    # Native eager round has no graph extent; stale layout must not reach prepare_step.
    drafter._adaptive_query_extent = None
    drafter.input_buffers = mock.Mock()
    drafter._adaptive_sampler = mock.Mock()
    ctx = ForwardContext(None, None, 1, 0, 4, ForwardMode.DECODE, None)
    with mock.patch.object(state, "prepare_step", wraps=None) as prepare:
        with drafter.target_forward_context(ctx):
            assert ctx.adaptive_verify_layout is None
        assert prepare.call_args.kwargs["layout"] is None


@pytest.mark.parametrize("width", [4, 8, 16])
def test_packed_gdn_rejects_every_deferred_recurrent_width(width):
    from test.runtime.test_gdn_state_paging import _paged_gdn_backend

    for defer_recurrent_state in (False, True):
        backend = _paged_gdn_backend(
            width=width,
            history_capacity=None,
            defer_recurrent_state=defer_recurrent_state,
        )
        assert backend.supports_packed_verify is (not defer_recurrent_state)


def test_deferred_gdn_adaptive_flag_rejected_before_model_setup():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="deferred GDN"):
        ServerArgs(
            model="unused",
            speculative_algorithm="DFLASH",
            enable_adaptive_verify=True,
            enable_deferred_gdn_state=True,
        )


def test_dspark_cumulative_probabilities_keep_the_upstream_rejection():
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    with pytest.raises(ValueError, match="cumulative"):
        prepare_server_args(
            [
                "--model",
                "unused",
                "--speculative-algorithm",
                "DSPARK",
                "--enable-dsv41-adaptive-dspark",
                "--enable-output-cumulative-probs",
            ]
        )


def test_idle_graph_round_clears_previous_active_request_mask():
    from test.runtime.test_dflash_adaptive_verify import controller_for

    from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashVerifyState

    drafter = cpu_dflash()
    state = DFlashVerifyState(width=4, max_bs=2, device="cpu", single_rank=True)
    drafter._adaptive_verify = DFlashAdaptiveVerify(controller_for(state), state)
    drafter._adaptive_sampler = mock.Mock()
    drafter._adaptive_sampler.cuda_graph_replay_variant.return_value = "default"
    state.prepare_requests(2)
    ctx = ForwardContext(None, None, 0, 0, 0, ForwardMode.DECODE, None)
    assert drafter.prepare_decode_graph_token_layout(ctx, actual_bs=0, padded_bs=2) == 8
    assert state.active.tolist() == [False, False]


def test_dflash_adaptive_rejects_cumulative_probabilities_in_its_own_validator():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(
        ValueError,
        match="adaptive verification does not support --enable-output-cumulative-probs",
    ):
        ServerArgs(
            model="unused",
            speculative_algorithm="DFLASH",
            sampling_backend="flashinfer",
            enable_adaptive_verify=True,
            enable_output_logprobs=True,
            enable_output_cumulative_probs=True,
        )
