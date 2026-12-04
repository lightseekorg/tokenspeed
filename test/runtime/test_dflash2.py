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
from tokenspeed.runtime.execution.drafter import get_drafter_impl
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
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
    drafter = DFlash.__new__(DFlash)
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
    drafter = DFlash.__new__(DFlash)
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
    """The walk as DFlash2 runs it with --enable-speculative-sampling off:
    every row reads row 0 of one greedy (top_k 1) pool and writes its chain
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
    drafter = DFlash.__new__(DFlash)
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

    ctx = SimpleNamespace(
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

    drafter = DSpark.__new__(DSpark)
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
    ctx = SimpleNamespace(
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
    ctx = SimpleNamespace(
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
def test_a_weight_refresh_restacks_the_context_write_weights_in_place(mla) -> None:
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
    drafter = DFlash.__new__(DFlash)
    drafter.draft_model_runner = _Runner()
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

    expected_weight, expected_norm = stacked_rows()
    kept = drafter._fused_kv_flat_weight_t if mla else drafter._fused_kv_flat_weight
    assert kept is weight and drafter._fused_kv_k_norm_weight is norm
    assert torch.equal(weight, expected_weight)
    assert torch.equal(norm, expected_norm)


def _mla_dflash2_context_config(
    *,
    num_layers: int = 2,
    hidden_size: int = 128,
    kv_lora_rank: int = 64,
    qk_rope_head_dim: int = 16,
):
    from transformers import PretrainedConfig

    return PretrainedConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        q_lora_rank=32,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=32,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=32,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        layer_types=["sliding_attention"] * num_layers,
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


def _random_mla_dflash2_weights(
    model: DFlash2DraftModel, config, *, seed: int
) -> list[tuple[str, torch.Tensor]]:
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    weights: list[tuple[str, torch.Tensor]] = []
    q_rows = int(config.q_lora_rank)
    for name, param in model.named_parameters():
        value = (
            torch.randn(
                param.shape, dtype=param.dtype, device=param.device, generator=gen
            )
            * 0.1
        )
        if ".gate_up_proj." in name:
            gate, up = value.chunk(2)
            weights.append((name.replace("gate_up_proj", "gate_proj"), gate))
            weights.append((name.replace("gate_up_proj", "up_proj"), up))
        elif ".fused_qkv_a_proj_with_mqa." in name:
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
    return weights


def _cpu_mla_latent_scatter_ref(
    latent,
    norm_weight,
    eps,
    cos_sin_cache,
    positions,
    loc,
    planes,
    *,
    write_mask,
    is_neox,
    sanitize,
    layer_buffers,
) -> None:
    """CPU reference for Triton mla_latent_norm_rope_scatter."""
    del sanitize
    rows, n_layers, width = latent.shape
    kv_lora = norm_weight.shape[-1]
    rope_dim = width - kv_lora
    half = rope_dim // 2
    cos = cos_sin_cache[positions, :half].float()
    sin = cos_sin_cache[positions, half:].float()
    for layer_idx in range(n_layers):
        raw = latent[:, layer_idx, :]
        x = raw[:, :kv_lora].float()
        rstd = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps[layer_idx])
        nope = (x * rstd * norm_weight[layer_idx].float()).to(raw.dtype)
        rope_in = raw[:, kv_lora:].float()
        if is_neox:
            x1, x2 = rope_in[:, :half], rope_in[:, half:]
            r1 = (x1 * cos - x2 * sin).to(raw.dtype)
            r2 = (x2 * cos + x1 * sin).to(raw.dtype)
            rope_out = torch.cat((r1, r2), dim=-1)
        else:
            x1, x2 = rope_in[:, 0::2], rope_in[:, 1::2]
            r1 = (x1 * cos - x2 * sin).to(raw.dtype)
            r2 = (x2 * cos + x1 * sin).to(raw.dtype)
            rope_out = torch.stack((r1, r2), dim=-1).flatten(-2)
        out_row = torch.cat((nope, rope_out), dim=-1)
        buf = layer_buffers[layer_idx]
        for row_idx in range(rows):
            if write_mask is not None and not bool(write_mask[row_idx]):
                continue
            slot = int(loc[row_idx])
            if buf.ndim == 4:
                buf[slot // planes.page_size, slot % planes.page_size, 0] = out_row[
                    row_idx
                ].to(buf.dtype)
            else:
                buf[slot, 0] = out_row[row_idx].to(buf.dtype)


class _CpuLatentPool:
    """Minimal CPU KV pool double for fused MLA context-write tests."""

    def __init__(self, buffers: list[torch.Tensor], quant_method: str = "none") -> None:
        self.buffers = buffers
        self.quant_method = quant_method

    def kv_write_target(self, layer_id: int, slots, write_mask):
        """Return the layer cache buffer and sanitize flag."""
        del slots, write_mask
        return SimpleNamespace(kv_cache=self.buffers[layer_id], sanitize=False)


def _cpu_per_layer_mla_context_ref(
    attns,
    ctx_hidden: torch.Tensor,
    positions: torch.Tensor,
    local_locs: torch.Tensor,
    write_mask: torch.Tensor | None,
    ref_buffers: list[torch.Tensor],
    *,
    kv_lora: int,
    rope_dim: int,
) -> None:
    """Write per-layer CPU MLA context reference rows into ``ref_buffers``."""
    width = kv_lora + rope_dim
    half = rope_dim // 2
    num_tokens = ctx_hidden.shape[0]
    for layer_idx, attn in enumerate(attns):
        kv_w = attn.fused_qkv_a_proj_with_mqa.weight[
            attn.q_lora_rank : attn.q_lora_rank + width
        ]
        raw = torch.nn.functional.linear(ctx_hidden, kv_w)
        x = raw[:, :kv_lora].float()
        rstd = torch.rsqrt(
            (x * x).mean(dim=-1, keepdim=True)
            + float(attn.kv_a_layernorm.variance_epsilon)
        )
        nope = (x * rstd * attn.kv_a_layernorm.weight.float()).to(raw.dtype)
        cos_sin = attn.rotary_emb.cos_sin_cache
        cos = cos_sin[positions, :half].float()
        sin = cos_sin[positions, half:].float()
        rope_in = raw[:, kv_lora:].float()
        if attn.rotary_emb.is_neox_style:
            x1, x2 = rope_in[:, :half], rope_in[:, half:]
            rope_out = torch.cat(
                (
                    (x1 * cos - x2 * sin).to(raw.dtype),
                    (x2 * cos + x1 * sin).to(raw.dtype),
                ),
                dim=-1,
            )
        else:
            x1, x2 = rope_in[:, 0::2], rope_in[:, 1::2]
            rope_out = torch.stack(
                (
                    (x1 * cos - x2 * sin).to(raw.dtype),
                    (x2 * cos + x1 * sin).to(raw.dtype),
                ),
                dim=-1,
            ).flatten(-2)
        rows = torch.cat((nope, rope_out), dim=-1)
        buf = ref_buffers[layer_idx]
        for row_idx in range(num_tokens):
            if write_mask is not None and not bool(write_mask[row_idx]):
                continue
            buf[int(local_locs[row_idx]), 0] = rows[row_idx]


@pytest.mark.parametrize("kvp_degree", [1, 4, 8])
@pytest.mark.parametrize("stacked", [True, False])
def test_dflash2_mla_post_load_stacks_and_fused_write_matches_per_layer(
    monkeypatch, kvp_degree: int, stacked: bool
) -> None:
    """Verify MLA weight stacking, reload address stability, and fused writes.

    DFlash2 MLA stacks context weights in ``post_load_weights`` (preserving
    addresses across reload) and fused ``write_context_kv`` matches the
    per-layer reference across KVP placements.
    """
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.attention.dcp.placement import (
        CachePlacement,
        resolve_cache_slots,
    )
    from tokenspeed.runtime.models import mla_context_writer

    config = _mla_dflash2_context_config()
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = DFlash2DraftModel(config, Mapping(rank=0, world_size=1))

        model.load_weights(_random_mla_dflash2_weights(model, config, seed=11))
        assert model._kv_a_weight is not None
        assert model._kv_norm_weight is not None
        assert model._kv_norm_eps is not None
        a_ptr = model._kv_a_weight.data_ptr()
        norm_ptr = model._kv_norm_weight.data_ptr()
        eps_ptr = model._kv_norm_eps.data_ptr()

        # Reloading weights updates stacked tensors in place (graph-safe).
        model.load_weights(_random_mla_dflash2_weights(model, config, seed=29))
        assert model._kv_a_weight.data_ptr() == a_ptr
        assert model._kv_norm_weight.data_ptr() == norm_ptr
        assert model._kv_norm_eps.data_ptr() == eps_ptr

        kv_lora = int(config.kv_lora_rank)
        rope_dim = int(config.qk_rope_head_dim)
        width = kv_lora + rope_dim
        for idx, layer in enumerate(model.layers):
            attn = layer.self_attn
            expected_kv = attn.fused_qkv_a_proj_with_mqa.weight[
                attn.q_lora_rank : attn.q_lora_rank + width
            ]
            torch.testing.assert_close(
                model._kv_a_weight[idx * width : (idx + 1) * width],
                expected_kv,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                model._kv_norm_weight[idx],
                attn.kv_a_layernorm.weight,
                rtol=0,
                atol=0,
            )

        # CPU tensors keep _can_fuse_mla_context_write False by default.
        torch.manual_seed(7)
        num_tokens = 24
        block_granularity = 4
        virtual_blocks = 16
        ctx_hidden = torch.randn(
            num_tokens, int(config.hidden_size), dtype=torch.bfloat16
        )
        positions = torch.arange(num_tokens, dtype=torch.int64)
        cache_locs = torch.arange(4, 4 + num_tokens, dtype=torch.int32)
        placement = (
            None
            if kvp_degree == 1
            else CachePlacement(
                block_granularity=block_granularity,
                virtual_block_count=virtual_blocks,
                group=tuple(range(kvp_degree)),
                rank=1 % kvp_degree,
            )
        )
        attn_backend = SimpleNamespace(cache_placement=lambda layer: placement)
        num_slots = virtual_blocks * block_granularity
        sentinel = 3.25
        ref_buffers = [
            torch.full((num_slots, 1, width), sentinel, dtype=torch.bfloat16)
            for _ in model.layers
        ]
        fused_buffers = [buf.clone() for buf in ref_buffers]

        attns = [layer.self_attn for layer in model.layers]
        assert not model._can_fuse_mla_context_write(
            ctx_hidden, _CpuLatentPool(fused_buffers), attns, attn_backend
        )

        # Pure-PyTorch per-layer reference (RMSNorm/RoPE are GPU kernels).
        local_locs, write_mask = resolve_cache_slots(cache_locs, placement)
        _cpu_per_layer_mla_context_ref(
            attns,
            ctx_hidden,
            positions,
            local_locs,
            write_mask,
            ref_buffers,
            kv_lora=kv_lora,
            rope_dim=rope_dim,
        )

        # Exercise fused write_context_kv with CPU stand-ins for GPU-only
        # kernel_mm and Triton scatter (both stacked and unstacked paths).
        if not stacked:
            model._kv_a_weight = None
        monkeypatch.setattr(
            model,
            "_can_fuse_mla_context_write",
            lambda _h, pool, _attns, _backend: pool.quant_method != "per_token_head",
        )
        monkeypatch.setattr(
            mla_context_writer,
            "kernel_mm",
            lambda x, w: torch.nn.functional.linear(x, w),
        )
        monkeypatch.setattr(
            mla_context_writer,
            "mla_latent_norm_rope_scatter",
            lambda *args, **kwargs: _cpu_mla_latent_scatter_ref(
                *args, **kwargs, layer_buffers=fused_buffers
            ),
        )
        model.write_context_kv(
            ctx_hidden,
            positions,
            cache_locs,
            _CpuLatentPool(fused_buffers),
            attn_backend=attn_backend,
        )

        for ref_buf, fused_buf in zip(ref_buffers, fused_buffers, strict=True):
            torch.testing.assert_close(
                fused_buf.float(), ref_buf.float(), atol=2e-2, rtol=2e-2
            )
            # Non-owned slots retain the untouched sentinel value.
            untouched = ref_buf[:, 0, 0] == sentinel
            assert torch.all(fused_buf[untouched] == sentinel)

        # Rebinding the cache pool through DFlash2 or DFlash2Domino drops
        # cached plane pointers and forwards the replacement pool to DFlash.
        from tokenspeed.runtime.execution.drafter.dflash2_domino import DFlash2Domino

        assert model._latent_planes is not None
        forwarded: list[object] = []
        monkeypatch.setattr(
            DFlash, "set_cache_pool", lambda self, pool: forwarded.append(pool)
        )
        for drafter_cls in (DFlash2, DFlash2Domino):
            model._latent_planes = object()
            model._latent_planes_key = ("sentinel",)
            drafter = drafter_cls.__new__(drafter_cls)
            drafter.model = model
            sentinel_pool = object()
            drafter.set_cache_pool(sentinel_pool)
            assert model._latent_planes is None
            assert model._latent_planes_key is None
            assert forwarded[-1] is sentinel_pool
    finally:
        torch.set_default_dtype(prev_dtype)


def _check_dflash2_mla_fused_context_write_cuda_and_zero_occupancy() -> None:
    """Verify fused CUDA MLA writes match per-layer with 0 B pool delta.

    Exercises KVP 1/4/8, stacked and unstacked projections, and BF16/FP8
    caches, then checks ordinary allocator pool (0, 0) adds zero bytes.
    """
    import gc

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement

    def _ordinary_pool_bytes() -> int:
        torch.cuda.synchronize()
        gc.collect()
        clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_cublas is not None:
            clear_cublas()
        torch.cuda.empty_cache()
        return sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )

    device = torch.device("cuda")
    # Real MLA geometry: set_mla_kv_buffer_triton needs kv_lora_rank % 256.
    config = _mla_dflash2_context_config(kv_lora_rank=512, qk_rope_head_dim=64)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        # Warm one-time GEMM/FlashInfer library workspaces before baseline.
        from tokenspeed_kernel.ops.gemm import mm as kernel_mm

        warm_x = torch.randn(32, int(config.hidden_size), device=device)
        warm_w = torch.randn(
            int(config.num_hidden_layers)
            * (int(config.kv_lora_rank) + int(config.qk_rope_head_dim)),
            int(config.hidden_size),
            device=device,
        )
        _ = kernel_mm(warm_x, warm_w)
        _ = torch.nn.functional.linear(warm_x, warm_w)
        del _, warm_x, warm_w
        baseline_bytes = _ordinary_pool_bytes()

        def _run_fused_vs_per_layer() -> None:
            with torch.device(device):
                model = DFlash2DraftModel(config, Mapping(rank=0, world_size=1))
            model = model.cuda()
            model.load_weights(_random_mla_dflash2_weights(model, config, seed=19))
            width = int(config.kv_lora_rank) + int(config.qk_rope_head_dim)
            ctx_hidden = torch.randn(
                32, int(config.hidden_size), dtype=torch.bfloat16, device=device
            )
            positions = torch.arange(32, dtype=torch.int64, device=device)
            cache_locs = torch.arange(4, 36, dtype=torch.int32, device=device)

            class _CudaPool:
                def __init__(self, buffers: list[torch.Tensor]) -> None:
                    self.buffers = buffers
                    self.quant_method = "none"

                def kv_write_target(self, layer_id: int, slots, write_mask):
                    del slots, write_mask
                    return SimpleNamespace(
                        kv_cache=self.buffers[layer_id], sanitize=False
                    )

                def set_mla_kv_buffer(
                    self, layer, loc, cache_k_nope, cache_k_rope, *, write_mask
                ) -> None:
                    from tokenspeed_kernel.ops.kvcache.triton import (
                        set_mla_kv_buffer_triton,
                    )

                    set_mla_kv_buffer_triton(
                        self.buffers[layer.layer_id],
                        loc,
                        cache_k_nope,
                        cache_k_rope,
                        sanitize=False,
                        write_mask=write_mask,
                    )

            saved_kv_a = model._kv_a_weight
            for stacked in (True, False):
                model._kv_a_weight = saved_kv_a if stacked else None
                for cache_dtype in (torch.bfloat16, torch.float8_e4m3fn):
                    for degree in (1, 4, 8):
                        placement = (
                            None
                            if degree == 1
                            else CachePlacement(4, 16, tuple(range(degree)), 1 % degree)
                        )
                        backend = SimpleNamespace(
                            cache_placement=lambda layer, p=placement: p
                        )
                        fused_bufs = [
                            torch.full((64, 1, width), 3.25, device=device).to(
                                cache_dtype
                            )
                            for _ in model.layers
                        ]
                        ref_bufs = [b.clone() for b in fused_bufs]
                        model.write_context_kv(
                            ctx_hidden,
                            positions,
                            cache_locs,
                            _CudaPool(fused_bufs),
                            attn_backend=backend,
                        )
                        saved_norm = model._kv_norm_weight
                        model._kv_norm_weight = None
                        try:
                            model.write_context_kv(
                                ctx_hidden,
                                positions,
                                cache_locs,
                                _CudaPool(ref_bufs),
                                attn_backend=backend,
                            )
                        finally:
                            model._kv_norm_weight = saved_norm
                        for fused_b, ref_b in zip(fused_bufs, ref_bufs, strict=True):
                            torch.testing.assert_close(
                                fused_b.float(), ref_b.float(), atol=2e-2, rtol=2e-2
                            )
                        del fused_b, ref_b, fused_bufs, ref_bufs

            model._kv_a_weight = saved_kv_a
            model.clear_latent_planes()

        _run_fused_vs_per_layer()
        # Outside TorchMemorySaver, get_rope caches cos_sin_cache in
        # _ROPE_DICT; clear it so only PR-owned leaks can remain.
        from tokenspeed.runtime.layers import rotary_embedding

        rotary_embedding._ROPE_DICT.clear()
        ordinary_bytes = _ordinary_pool_bytes()
        assert ordinary_bytes <= baseline_bytes, (ordinary_bytes, baseline_bytes)
    finally:
        torch.set_default_dtype(prev_dtype)


def _check_dflash2_mla_fused_context_write_memory_saver() -> None:
    """Verify fused MLA context state survives 3 VMM memory-saver cycles.

    Checks stacked context weights and lazily built LatentPlanes preserve
    addresses and values with 0 B in ordinary pool (0, 0) while paused.
    """
    import gc

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    device = torch.device("cuda")
    # Real MLA geometry: set_mla_kv_buffer_triton needs kv_lora_rank % 256.
    config = _mla_dflash2_context_config(kv_lora_rank=512, qk_rope_head_dim=64)
    prev_dtype = torch.get_default_dtype()
    prev_saver = global_server_args_dict["enable_memory_saver"]
    global_server_args_dict["enable_memory_saver"] = True
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    torch.set_default_dtype(torch.bfloat16)
    try:
        with saver.region(tag="weights", enable_cpu_backup=True):
            with torch.device(device):
                model = DFlash2DraftModel(config, Mapping(rank=0, world_size=1))
            model = model.cuda()
            model.load_weights(_random_mla_dflash2_weights(model, config, seed=23))

        width = int(config.kv_lora_rank) + int(config.qk_rope_head_dim)
        with saver.region(tag="kv_cache", enable_cpu_backup=False):
            kv_buffers = [
                torch.full((64, 1, width), 3.25, dtype=torch.bfloat16, device=device)
                for _ in model.layers
            ]

        class _Pool:
            def __init__(self, buffers: list[torch.Tensor]) -> None:
                self.buffers = buffers
                self.quant_method = "none"

            def kv_write_target(self, layer_id: int, slots, write_mask):
                del slots, write_mask
                return SimpleNamespace(kv_cache=self.buffers[layer_id], sanitize=False)

        placement = CachePlacement(4, 16, (0, 1, 2, 3), 1)
        backend = SimpleNamespace(cache_placement=lambda layer: placement)

        # Warm once to build _latent_planes in named_region("cache_layout").
        ctx_hidden = torch.randn(
            16, int(config.hidden_size), dtype=torch.bfloat16, device=device
        )
        positions = torch.arange(16, dtype=torch.int64, device=device)
        cache_locs = torch.arange(4, 20, dtype=torch.int32, device=device)
        model.write_context_kv(
            ctx_hidden, positions, cache_locs, _Pool(kv_buffers), attn_backend=backend
        )
        expected_after_warm = [buf.cpu() for buf in kv_buffers]
        assert model._latent_planes is not None
        retained = [
            model._kv_a_weight,
            model._kv_norm_weight,
            model._kv_norm_eps,
            model._latent_planes.ptrs,
        ]
        snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
        ctx_cpu = ctx_hidden.cpu()
        pos_cpu = positions.cpu()
        locs_cpu = cache_locs.cpu()
        del ctx_hidden, positions, cache_locs

        for _ in range(3):
            torch.cuda.synchronize()
            gc.collect()
            saver.pause(tag="kv_cache")
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                seg["total_size"]
                for seg in torch.cuda.memory_snapshot()
                if seg["device"] == torch.cuda.current_device()
                and tuple(seg["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume(tag="weights")
            saver.resume(tag="kv_cache")
            for tensor, pointer, reference in snapshots:
                assert tensor.data_ptr() == pointer
                torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
            for buf in kv_buffers:
                buf.fill_(3.25)
            model.write_context_kv(
                ctx_cpu.to(device),
                pos_cpu.to(device),
                locs_cpu.to(device),
                _Pool(kv_buffers),
                attn_backend=backend,
            )
            for buf, expected in zip(kv_buffers, expected_after_warm, strict=True):
                torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)
    finally:
        global_server_args_dict["enable_memory_saver"] = prev_saver
        torch.set_default_dtype(prev_dtype)


@_CUDA_ONLY
def test_dflash2_mla_fused_context_write_cuda_and_zero_occupancy() -> None:
    """Run CUDA fused MLA context-write accuracy and zero-occupancy checks."""
    import subprocess
    from pathlib import Path

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test.runtime.test_dflash2 import "
            "_check_dflash2_mla_fused_context_write_cuda_and_zero_occupancy; "
            "_check_dflash2_mla_fused_context_write_cuda_and_zero_occupancy()",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=300,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_dflash2_mla_fused_context_write_survives_memory_saver_sleep() -> None:
    """Run CUDA VMM memory-saver sleep/resume check for fused MLA writes."""
    import subprocess
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_dflash2 import "
                "_check_dflash2_mla_fused_context_write_memory_saver; "
                "_check_dflash2_mla_fused_context_write_memory_saver()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=120,
        )
