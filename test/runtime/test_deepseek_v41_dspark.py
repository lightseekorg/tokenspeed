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

"""CPU capture/schema checks; the graph test requires an explicitly free GPU.

DEEPSEEK_V41_REFERENCE_DIR enables JSON-only local checkpoint coverage.
"""

import argparse
import importlib.util
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from test.runtime.test_deepseek_v41_engram import _mapping
from test.runtime.test_deepseek_v41_model import (
    _Backend,
    _checkpoint,
    _config,
    _ctx,
    _loader_model,
    _quant,
    _require_packed_mhc,
)
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.platform import current_platform
from torch import nn
from typing_extensions import override

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter import get_drafter_impl, needs_pd_draft_probs
from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
    DeepseekV41DSpark,
)
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import VerifyCalibration
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.model_runner import ModelRunner
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention import registry as attention_registry
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
    V41DecoderView,
    V41PrefillSpan,
)
from tokenspeed.runtime.layers.linear import LinearBase
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import deepseek_v41 as v41
from tokenspeed.runtime.models.deepseek_v41 import (
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
)
from tokenspeed.runtime.models.deepseek_v41_dspark import (
    DeepseekV41DSparkModel,
    DeepseekV41ForCausalLMDSpark,
    _quantized_kv,
    _WindowAttention,
    _WindowSelection,
    _write_window_rows,
)
from tokenspeed.runtime.moe.expert_location import build_expert_placement
from tokenspeed.runtime.sampling.backends.base import SamplingBackend
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.hf_transformers_utils import get_config
from tokenspeed.runtime.utils.server_args import ServerArgs, prepare_server_args
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu", exclusive_group="process-groups")


@pytest.mark.parametrize(
    "capture_mode",
    [CaptureHiddenMode.FULL, CaptureHiddenMode.LAST, CaptureHiddenMode.NULL, None],
)
def test_target_capture_is_mean_layer_input_after_engram(capture_mode):
    embeddings = torch.tensor([[1.0, 2.0], [11.0, 12.0]])
    streams = torch.tensor([0.0, 2.0, 6.0, 12.0]).view(1, 4, 1)
    events = []

    class Engram(nn.Module):
        def __init__(self, layer_id):
            super().__init__()
            self.layer_id = layer_id
            self.layer_hash_index = layer_id - 37

        def serves_mxfp8_rows(self, hash_ids):
            # CPU hashes take the BF16 lookup: no layer gathers rows ahead.
            return False

        def forward(self, hidden, hashes, mask, *, query_shard=None, prefetched=None):
            assert query_shard is None and prefetched is None
            events.append(("engram", self.layer_id))
            assert hashes.tolist() == [[self.layer_hash_index] * 3] * 2
            assert mask.tolist() == [True, True]
            return hidden + 100 * (self.layer_hash_index + 1)

    class Layer(nn.Module):
        def __init__(self, layer_id):
            super().__init__()
            self.layer_id = layer_id
            self.engram = Engram(layer_id) if layer_id >= 37 else None

        def forward(
            self,
            hidden,
            pre_mix,
            positions,
            image_mask,
            ctx,
            *,
            pending_post,
            allow_ffn_reduce_fusion,
            capture_input,
            engram_prefetch,
        ):
            events.append(("layer", self.layer_id))
            assert engram_prefetch is None
            assert allow_ffn_reduce_fusion == (
                self.layer_id not in (19, 20) and self.layer_id < 36
            )
            rows = v41._row_plan(self.layer_id, 20, ctx)
            assert rows.keep_rows is None and rows.source is rows.query
            # Distinct HC streams and a non-mean final mix catch weighted/output taps.
            return (
                embeddings[:, None, :] + streams + 10 * self.layer_id,
                pre_mix,
                SimpleNamespace(finish=lambda residual: residual),
                hidden.mean(dim=1) if capture_input else None,
                None,
            )

    target = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(target)
    target.model = DeepseekV41Model.__new__(DeepseekV41Model)
    nn.Module.__init__(target.model)
    target.model.mapping = _mapping(0, 1, 1)
    target.model.config = SimpleNamespace(
        num_hidden_layers=40,
        hidden_size=2,
        hc_mult=4,
        engram_layer_ids=[37, 38, 39],
        engram_max_ngram_size=4,
        engram_n_heads=1,
    )
    target.model.ced_decoder_start = 20
    target.model.decoder_uses_engram = True
    target.model.random_prefill_gate = False
    target.model.monokernel = None
    target.model.layers = nn.ModuleList(Layer(i) for i in range(40))
    target.model.norm = SimpleNamespace(weight=torch.ones(2), variance_epsilon=1e-6)
    target.set_dspark_layers_to_capture([37, 38, 39])
    assert target.model.dspark_capture_layers == (37, 38, 39)
    assert target.capture_aux_hidden_states
    positions = torch.tensor([0, 1])
    backend = _Backend(positions, torch.zeros(2, dtype=torch.int64))
    ctx = _ctx(backend, 2, ForwardMode.EXTEND)
    ctx.capture_hidden_mode = capture_mode
    sink_calls: list[tuple[int, torch.Tensor]] = []
    ctx.target_capture_sink = SimpleNamespace(
        on_target_capture=lambda idx, tap: sink_calls.append((idx, tap.clone()))
    )
    _, captures = target.model(
        torch.tensor([1, 2]),
        positions,
        ctx,
        input_embeds=embeddings,
        pp_inbound=None,
        engram_hash_ids=torch.arange(3).view(1, 3, 1).expand(2, 3, 3),
        engram_token_mask=torch.ones(2, dtype=torch.bool),
        image_mask=None,
    )
    assert events == [("layer", i) for i in range(37)] + [
        ("engram", 37),
        ("layer", 37),
        ("engram", 38),
        ("layer", 38),
        ("engram", 39),
        ("layer", 39),
    ]
    if capture_mode in (None, CaptureHiddenMode.NULL):
        assert captures is None
        assert sink_calls == []
    else:
        # Layer 36/37/38 outputs + Engram 100/200/300 + unweighted stream mean 5.
        expected = torch.cat(
            [embeddings + 465, embeddings + 575, embeddings + 685], dim=-1
        )
        assert len(captures) == 3  # No extra final HC/pre-norm capture.
        assert all(capture.shape == (2, 2) for capture in captures)
        torch.testing.assert_close(
            torch.cat(captures, dim=-1), expected, rtol=0, atol=0
        )
        assert [idx for idx, _ in sink_calls] == [0, 1, 2]
        torch.testing.assert_close(
            torch.cat([tap for _, tap in sink_calls], dim=-1),
            expected,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    "layer_ids", [[], [38, 37, 39], [37, 37, 39], [-1, 37, 39], [37, 38, 40]]
)
def test_target_capture_rejects_invalid_taps(layer_ids):
    target = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(target)
    target.model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=40))
    target.set_dspark_layers_to_capture([37, 38, 39])
    with pytest.raises(ValueError, match="ordered target layer IDs"):
        target.set_dspark_layers_to_capture(layer_ids)
    assert target.model.dspark_capture_layers == (37, 38, 39)


def _draft_config():
    config = _config()
    config.dspark_num_stages = config.num_nextn_predict_layers = 3
    config.dspark_block_size = 5
    config.dspark_target_layer_ids = [37, 38, 39]
    config.dspark_n_routed_experts = 4
    config.dspark_num_experts_per_tok = 2
    config.dspark_markov_rank = 32
    config.dspark_noise_token_id = 7
    config.sliding_window = 128
    return config


def _draft_checkpoint(model):
    config = model.config
    raw = _checkpoint(config)
    weights = {
        name.replace("layers.", "mtp.", 1): tensor
        for name, tensor in raw.items()
        if name.startswith("layers.")
    }
    h = config.hidden_size
    weights["mtp.0.main_proj.weight"] = torch.full(
        (h, h * 3), 0.125, dtype=torch.float8_e4m3fn
    )
    weights["mtp.0.main_proj.scale"] = torch.full(
        (h // 32, h * 3 // 32), 121, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    weights["mtp.0.main_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    weights["mtp.2.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    for name in ("embed", "head"):
        weights[f"mtp.2.markov_head.{name}.weight"] = torch.full(
            (config.vocab_size, config.dspark_markov_rank), 0.125, dtype=torch.bfloat16
        )
    weights["mtp.2.confidence_head.proj.weight"] = torch.ones(
        (1, h + config.dspark_markov_rank), dtype=torch.bfloat16
    )
    return weights


@pytest.fixture
def dspark_backend_aliases():
    from tokenspeed.runtime.plugins.registry import recording, register_sampling_backend
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend

    with recording() as registrations:
        register_sampling_backend("sonic_alias", SonicSamplingBackend)
    try:
        yield
    finally:
        for undo in reversed(registrations.undo):
            undo()


@pytest.mark.usefixtures("dspark_backend_aliases")
@pytest.mark.parametrize(
    "backend,role,attn_tp,replicated",
    [
        ("greedy", "null", 4, False),
        ("flashinfer", "prefill", 4, True),
        ("flashinfer", "decode", 4, True),
        ("sonic", "prefill", 4, True),
        ("sonic", "decode", 4, True),
        ("sonic", "null", 4, True),
        ("deepinfer", "prefill", 4, True),
        ("deepinfer", "decode", 4, True),
        ("deepinfer", "null", 4, True),
        ("sonic_alias", "decode", 4, True),
        ("greedy", "decode", 1, True),
        ("flashinfer", "decode", 1, True),
        ("sonic", "decode", 1, True),
    ],
)
def test_tp_markov_projection_loading(monkeypatch, backend, role, attn_tp, replicated):
    if backend in ("sonic", "flashinfer") and not current_platform().is_nvidia:
        pytest.skip(f"{backend} requires NVIDIA CUDA")
    from test.runtime.test_deepseek_v41_model import _mock_loader_hardware

    from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41Config
    from tokenspeed.runtime.distributed.mapping import Mapping

    config = _draft_config()
    config.vocab_size = 500 if attn_tp == 1 else 512
    mapping = Mapping(
        rank=2,
        world_size=4,
        attn_tp_size=attn_tp,
        attn_dp_size=4 // attn_tp,
        dense_tp_size=attn_tp,
        lm_head_tp_size=4,
        moe_ep_size=4,
    )
    _mock_loader_hardware(monkeypatch, mapping)
    monkeypatch.setitem(global_server_args_dict, "sampling_backend", backend)
    monkeypatch.setitem(global_server_args_dict, "disaggregation_mode", role)
    model = DeepseekV41ForCausalLMDSpark(
        DeepseekV41Config(text_config=vars(config)), mapping, _quant()
    )
    assert model.lm_head.weight.shape[0] == 512 // 4
    weights = _draft_checkpoint(model.model)
    projection = weights["mtp.2.markov_head.head.weight"]
    projection[:, 0] = torch.arange(config.vocab_size)
    model.load_weights(weights.items())
    expected = projection if replicated else projection.chunk(4)[2]
    torch.testing.assert_close(
        model.model.markov_head.projection.weight, expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_draft_checkpoint_strict_shards(monkeypatch, rank):
    config = _draft_config()
    _loader_model(monkeypatch, config, rank, "cpu")
    model = DeepseekV41ForCausalLMDSpark(
        SimpleNamespace(text_config=config), _mapping(rank, 4, 4), _quant()
    )
    weights = _draft_checkpoint(model.model)
    model.load_weights(reversed(list(weights.items())))
    assert model.checkpoint_load_report["loaded"] > 0
    # The context write's merged projection holds every stage's wkv shard,
    # loaded from the same checkpoint tensors as the stage's own wq_a_wkv.
    merged = model.model.context_wkv
    d, q_lora = config.head_dim, config.q_lora_rank
    for stage, layer in enumerate(model.model.layers):
        rows = slice(stage * d, (stage + 1) * d)
        torch.testing.assert_close(
            merged.weight[rows], layer.attn.wq_a_wkv.weight[q_lora:], rtol=0, atol=0
        )
        torch.testing.assert_close(
            merged.weight_scale_inv[rows],
            layer.attn.wq_a_wkv.weight_scale_inv[q_lora:],
            rtol=0,
            atol=0,
        )
    assert config.n_shared_experts == model.model.config.n_shared_experts == 1
    assert all(layer.ffn.shared_experts is not None for layer in model.model.layers)
    assert all(
        f"mtp.{stage}.ffn.shared_experts.{shard}.{suffix}" in weights
        for stage in range(3)
        for shard in ("w1", "w2", "w3")
        for suffix in ("weight", "scale")
    )
    assert not any("hc_head" in name for name, _ in model.named_parameters())
    assert get_drafter_impl("DSPARK", model) is DeepseekV41DSpark
    location = model.get_model_config_for_expert_location(model.config)
    assert (location.num_layers, location.num_logical_experts) == (3, 4)
    with pytest.raises(ValueError, match="Missing"):
        model.load_weights(
            (n, w) for n, w in weights.items() if n != "mtp.0.main_norm.weight"
        )
    with pytest.raises(ValueError, match="Missing"):
        model.load_weights(
            (n, w)
            for n, w in weights.items()
            if n != "mtp.1.ffn.shared_experts.w2.scale"
        )
    with pytest.raises(ValueError, match="Duplicate"):
        model.load_weights(
            [
                *weights.items(),
                ("mtp.0.main_norm.weight", weights["mtp.0.main_norm.weight"]),
            ]
        )
    with pytest.raises(ValueError, match="Unexpected"):
        model.load_weights([("mtp.3.norm.weight", torch.ones(config.hidden_size))])


def _paged_slots(positions, rows_per_page):
    """Map absolute positions onto pages 1.. of a fake window field; -1 stays."""
    slots = rows_per_page + positions
    return torch.where(positions < 0, torch.full_like(slots, -1), slots)


def _history_slots(starts, window, rows_per_page):
    wanted = starts[:, None] - (window - 1) + torch.arange(window, device=starts.device)
    wanted = wanted.masked_fill(wanted < 0, -1)
    return _paged_slots(wanted, rows_per_page).to(torch.int32)


def _window_backend(positions, cache, history, block, rows_per_page):
    """One stage's borrowed window over the block geometry ``dspark_block`` derives."""
    n = history.shape[0]
    anchors = torch.zeros(n, dtype=torch.int64, device=history.device)
    _, _, _, request_indices, page, row, indices = dsv41.dspark_block(
        anchors, anchors, history, 0, rows_per_page, 1, block
    )
    return _WindowAttention(
        positions,
        cache,
        history,
        block,
        _WindowSelection(page, row, indices),
        request_indices,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_window_workspace_preserves_deferred_norm():
    device = "cuda"
    torch.manual_seed(418)
    config = _config()
    config.head_dim, config.qk_rope_head_dim = 512, 64
    config.max_position_embeddings = 512
    positions = torch.tensor([4, 5, 6, 7], device=device)
    history = torch.tensor([[64, 65, -1, -1]], device=device)
    cache = torch.randn(3, 64, 512, dtype=torch.bfloat16, device=device)
    backend = _window_backend(positions, cache, history, 4, 64)
    norm = v41.RMSNorm(512, eps=config.rms_norm_eps).to(
        device=device, dtype=torch.bfloat16
    )
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    rotary = v41.DeepseekV41RotaryEmbedding(config, 0)
    rotary._prepare_cache(torch.device(device))
    rope_cache = rotary.cos_sin_cache
    swa = torch.randn(4, 512, dtype=torch.bfloat16, device=device)
    original = swa.clone()
    expected = backend._workspace(
        v41._norm(swa, norm),
        positions,
        rope_cache,
        None,
        norm.variance_epsilon,
    )
    actual = backend._workspace(
        swa,
        positions,
        rope_cache,
        norm.weight,
        norm.variance_epsilon,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(swa, original, rtol=0, atol=0)


def test_window_workspace_refuses_deferred_norm_off_the_fused_path():
    # The model defers the SWA norm only to the fused 512-wide CUDA rows; any
    # other path must not drop it.
    history = torch.tensor([[-1, -1]])
    backend = _WindowAttention(
        torch.tensor([0, 1]),
        torch.zeros(1, 64, 64, dtype=torch.bfloat16),
        history,
        2,
        _WindowSelection(
            torch.zeros_like(history),
            torch.zeros_like(history),
            torch.full((2, 4), -1, dtype=torch.int32),
        ),
        torch.zeros(2, dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="requires 512-wide CUDA rows"):
        backend._workspace(
            torch.randn(2, 64, dtype=torch.bfloat16),
            torch.tensor([0, 1]),
            None,
            torch.ones(64, dtype=torch.bfloat16),
            1e-6,
        )


def test_window_attention_matches_dense_reference():
    torch.manual_seed(41)
    batch, block, heads, dim, window, rows = 2, 5, 2, 64, 8, 4
    q = torch.randn(batch * block, heads, dim, dtype=torch.bfloat16)
    current = torch.randn(batch * block, dim, dtype=torch.bfloat16)
    cache = torch.randn(6, rows, dim, dtype=torch.bfloat16)
    starts = torch.tensor([3, 12])
    history = _history_slots(starts, window, rows)
    positions = (starts[:, None] + 1 + torch.arange(block)).flatten()
    sink = torch.tensor([0.1, -0.3])
    backend = _window_backend(positions, cache, history, block, rows)
    actual = backend.forward_v41(
        q,
        current,
        layer_id=0,
        positions=positions,
        request_indices=backend.meta.request_indices,
        forward_mode=ForwardMode.DECODE,
        index_q=None,
        index_weights=None,
        attn_sink=sink,
        softmax_scale=dim**-0.5,
        index_process_group=None,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=None,
        key_rows=None,
    )
    decoded = _quantized_kv(current).reshape(batch, block, dim)
    expected = torch.empty_like(q).reshape(batch, block, heads, dim)
    for b in range(batch):
        live = history[b][history[b] >= 0].long()
        assert live.numel() == min(window, int(starts[b]) + 1)
        kv = torch.cat((cache[live // rows, live % rows], decoded[b])).float()
        for j in range(block):
            for h in range(heads):
                scores = kv @ q[b * block + j, h].float() * dim**-0.5
                probs = torch.cat((scores, sink[h : h + 1])).softmax(0)[:-1]
                expected[b, j, h] = probs @ kv
    torch.testing.assert_close(
        actual, expected.reshape_as(actual), rtol=0.01, atol=0.01
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_window_attention_kernel_matches_reference():
    """The workspace kernel path reproduces the fp32 reference on real shapes.

    Rows cover an empty, a partial and a full 128-row history plus one graph
    padding row (all -1 slots); q arrives 64-head padded with a -inf padded
    sink exactly as ``DeepseekV41Attention.forward`` hands it over, and the
    window field is strided like the LCM arena so the gather cannot rely on a
    flat view.
    """
    from tokenspeed_kernel.ops.attention.dsv41.flash_mla import (
        is_flash_mla_v41_available,
    )
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41RotaryEmbedding

    torch.manual_seed(7)
    device = torch.device("cuda:0")
    block, real_heads, padded_heads, dim, window, rows = 5, 2, 64, 512, 128, 64
    config = _config()
    config.head_dim, config.qk_rope_head_dim = dim, 64
    config.max_position_embeddings = 4096
    rotary = DeepseekV41RotaryEmbedding(config, 0)
    rotary._prepare_cache(device)
    starts = torch.tensor([0, 40, 300, -1], device=device)
    batch = starts.numel()
    history = _history_slots(starts.clamp_min(0), window, rows).to(device)
    history[3] = -1
    positions = starts.clamp_min(0)[:, None] + 1 + torch.arange(block, device=device)
    positions = positions.flatten()
    # 97-row strides: reshape(-1, dim) on this field would copy, not view.
    field = torch.randn(9, 97, dim, dtype=torch.bfloat16, device=device)[:, :rows]
    field_before = field.clone()
    q = torch.zeros(
        batch * block, padded_heads, dim, dtype=torch.bfloat16, device=device
    )
    q[:, :real_heads] = torch.randn(batch * block, real_heads, dim, device=device)
    swa = torch.randn(batch * block, dim, dtype=torch.bfloat16, device=device)
    sink = torch.full(
        (padded_heads,), -float("inf"), dtype=torch.float32, device=device
    )
    sink[:real_heads] = torch.tensor([0.1, -0.3], device=device)
    backend = _window_backend(positions, field, history, block, rows)
    kwargs = dict(
        layer_id=0,
        positions=positions,
        request_indices=backend.meta.request_indices,
        forward_mode=ForwardMode.DECODE,
        index_q=None,
        index_weights=None,
        attn_sink=sink,
        softmax_scale=dim**-0.5,
        index_process_group=None,
        swa_rope_cache=rotary.cos_sin_cache,
        swa_norm_weight=None,
        swa_norm_eps=config.rms_norm_eps,
        fused_decode_groups=None,
        key_rows=None,
    )
    actual = backend.forward_v41(q, swa, **kwargs)
    kv = backend._workspace(
        swa, positions, rotary.cos_sin_cache, None, config.rms_norm_eps
    )
    current = dsv41.dspark_rows(
        swa,
        None,
        None,
        positions,
        rotary.cos_sin_cache,
        None,
        None,
        torch.empty_like(swa),
    )
    separate = torch.cat(
        (
            field[backend.selection.page, backend.selection.row],
            current.reshape(batch, block, dim),
        ),
        dim=1,
    )
    torch.testing.assert_close(kv, separate, rtol=0, atol=0)
    expected = backend._reference_forward(q, kv, sink, dim**-0.5)
    # Both branches feed the kernel the very same quantized block rows.
    torch.testing.assert_close(
        backend._workspace(
            swa, positions, rotary.cos_sin_cache, None, config.rms_norm_eps
        ),
        kv,
        rtol=0,
        atol=0,
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual[:, :real_heads], expected[:, :real_heads], rtol=0.02, atol=0.004
    )
    assert torch.equal(field, field_before)
    # The same launch on the same bytes must be deterministic: graph replay
    # parity in test_draft_forward_graph_and_context_seeding relies on it.
    torch.testing.assert_close(
        backend.forward_v41(q, swa, **kwargs), actual, rtol=0, atol=0
    )
    if not backend.pads_decode_query_heads:
        # AMD skips rope_pad_query: the real heads arrive unpadded with the
        # same -inf padded sink. The two launches may take different kernels
        # (on gfx950 the compact sparse one for the padded heads, the dense
        # one for the real heads), so they agree to BF16 rounding, with and
        # without the output RoPE.
        unpadded = q[:, :real_heads].contiguous()
        narrow = backend.forward_v41(unpadded, swa, **kwargs)
        assert narrow.shape == (batch * block, real_heads, dim)
        torch.testing.assert_close(
            narrow, actual[:, :real_heads], rtol=0.02, atol=0.004
        )
        torch.testing.assert_close(
            narrow, expected[:, :real_heads], rtol=0.02, atol=0.004
        )
        out_rope = dict(kwargs, out_rope_cache=rotary.cos_sin_cache)
        torch.testing.assert_close(
            backend.forward_v41(unpadded, swa, **out_rope),
            backend.forward_v41(q, swa, **out_rope)[:, :real_heads],
            rtol=0.02,
            atol=0.004,
        )
    selected = select_kernel(
        "attention",
        "dsv41_selected_attention",
        format_signature(x=dense_tensor_format(torch.bfloat16)),
        features=None,
        platform=None,
        traits={"flashmla_eligible": is_flash_mla_v41_available()},
        solution=None,
        override=None,
    )
    # Expect what the registry can serve here: FlashMLA inside its declared
    # arch window (sm90-sm103, not sm107) when importable, a specialized Gluon
    # kernel on the AMD parts that register one, the portable Triton kernel
    # everywhere else.
    registry, platform = KernelRegistry.get(), current_platform()

    def _registered_here(name: str) -> bool:
        spec = registry.get_by_name(name)
        return spec is not None and spec.capability.satisfied_by(platform)

    if is_flash_mla_v41_available() and _registered_here(
        "flashmla_dsv41_selected_attention"
    ):
        expected = "flashmla_dsv41_selected_attention"
    else:
        specialized = [
            name
            for name in (
                "gluon_dsv41_selected_attention_gfx950",
                "gluon_dsv41_selected_attention_gfx1250",
            )
            if _registered_here(name)
        ]
        expected = specialized[0] if specialized else "triton_dsv41_selected_attention"
    assert selected.name == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "sampled,hidden_size,proposal_count",
    [
        pytest.param(False, 256, 3, id="greedy-three-proposals"),
        pytest.param(False, 5120, 5, id="packed-mhc"),
        pytest.param(
            True,
            256,
            5,
            id="sampled",
            marks=pytest.mark.skipif(
                not (torch.cuda.is_available() and current_platform().is_hopper_plus),
                reason="sampled adaptive DSpark requires NVIDIA SM90+",
            ),
        ),
    ],
)
def test_draft_forward_graph_and_context_seeding(
    monkeypatch, sampled, hidden_size, proposal_count
):
    if hidden_size == 5120:
        _require_packed_mhc()
        monkeypatch.setitem(global_server_args_dict, "layer_boundary_norm", "unfused")
    if sampled:
        monkeypatch.setitem(global_server_args_dict, "sampling_backend", "deepinfer")
    config = _draft_config()
    config.hidden_size = hidden_size
    config.moe_intermediate_size = 256
    config.head_dim = 512
    config.qk_rope_head_dim = 64
    config.q_lora_rank = 128
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    dtype = torch.bfloat16 if hidden_size == 5120 else torch.get_default_dtype()
    with set_default_torch_dtype(dtype), torch.device("cuda:0"):
        adapter = DeepseekV41ForCausalLMDSpark(
            SimpleNamespace(text_config=config), _mapping(0, 1, 1), _quant()
        )
    adapter.load_weights(_draft_checkpoint(adapter.model).items())
    # The target lends its BF16 embedding and head; the draft's own are placeholders.
    adapter.set_embed_and_head(
        *(
            nn.Parameter(torch.full_like(p, 0.1, dtype=torch.bfloat16))
            for p in (adapter.model.embed_tokens.weight, adapter.lm_head.weight)
        )
    )
    model = adapter.model
    for module in model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
        elif isinstance(module, MoELayer):
            module.process_weights_after_loading(module)
    for layer in model.layers:
        layer.prepare_decode_mhc_weights()
    if hidden_size == 5120:
        assert [layer.hc_attn_packed_weight is not None for layer in model.layers] == [
            False,
            True,
            True,
        ]
        assert all(layer.hc_ffn_packed_weight is not None for layer in model.layers)
    # Three stage fields over eight 64-row pages; page 0 is the null page.
    windows = torch.zeros(3, 8, 64, 512, dtype=torch.bfloat16, device="cuda:0")
    pool = SimpleNamespace(dspark_kv=lambda stage: windows[stage])
    hidden = torch.randn(
        8, 3 * config.hidden_size, dtype=torch.bfloat16, device="cuda:0"
    )
    positions = torch.cat((torch.arange(4), torch.arange(130, 134))).to("cuda:0")
    slots = _paged_slots(positions, 64)
    model.write_context_kv(hidden, positions, slots, pool)
    assert windows[:, 0].count_nonzero() == 0
    written = windows[:, slots // 64, slots % 64]
    assert written.count_nonzero() > 0
    assert windows.count_nonzero() == written.count_nonzero()
    # The fused multi-stage row kernel reproduces the eager reference chain
    # (kv_norm, RoPE, FP8 round trip, masked scatter) bit for bit, and the
    # fused main_norm + context_wkv projection agrees with the unfused path and
    # each stage's own wkv columns.
    kv = model._context_kv(hidden)
    main_x = model._main_input(hidden)
    unfused_kv, _ = model.context_wkv(main_x, block_scale=None, output_dtype=None)
    torch.testing.assert_close(kv, unfused_kv, rtol=0.02, atol=0.02)
    reference = torch.zeros_like(windows)
    for stage, layer in enumerate(model.layers):
        stage_kv = kv[:, stage * 512 : (stage + 1) * 512]
        qkv, _ = layer.attn.wq_a_wkv(main_x, block_scale=None, output_dtype=None)
        torch.testing.assert_close(
            stage_kv, qkv[:, config.q_lora_rank :], rtol=0.02, atol=0.02
        )
        _write_window_rows(
            reference[stage], slots, model._main_kv(layer.attn, stage_kv, positions)
        )
    torch.testing.assert_close(windows, reference, rtol=0, atol=0)
    # A -1 slot is a padding or nonresident row: the null page stays zero.
    model.write_context_kv(
        hidden[:1], positions[:1], torch.tensor([-1], device="cuda:0"), pool
    )
    assert windows[:, 0].count_nonzero() == 0

    _assert_drafter_run_writes_rows_and_drafts(adapter, windows, pool)
    _assert_drafts_follow_their_rows(adapter, windows, pool, sampled=False)

    bonus = torch.tensor([3, 4], device="cuda:0")
    starts = torch.tensor([4, 4], device="cuda:0")
    history = torch.empty(2, 128, dtype=torch.int32, device="cuda:0")
    history.copy_(_history_slots(starts, 128, 64))
    ctx = _ctx(None, 2 * proposal_count, ForwardMode.DECODE)
    ctx.bs, ctx.num_extends = 2, 0
    ctx.output_layout = ForwardOutputLayout(0, 0, 2, proposal_count)

    confidence_features = torch.empty(
        2, proposal_count, config.hidden_size, dtype=torch.bfloat16, device="cuda:0"
    )

    def forward():
        return model.forward_backbone(
            bonus,
            starts,
            history,
            pool,
            ctx,
            confidence_hidden_out=confidence_features,
        )

    with torch.inference_mode():
        for _ in range(3):
            forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = forward()
        for position in (5, 127, 128, 129, 133):
            starts.fill_(position)
            history.copy_(_history_slots(starts, 128, 64))
            expected = forward()
            expected_features = confidence_features.clone()
            ordinary = model.forward_backbone(bonus, starts, history, pool, ctx)
            # ``confidence_hidden_out=None`` fuses HC collapse + RMSNorm via
            # ``_v41_hc_input``, whose FP32 accumulation order can differ from
            # unfused ``_norm(v41_hc_pre(...))`` by one BF16 ULP.
            torch.testing.assert_close(ordinary, expected, rtol=2e-2, atol=2e-2)
            values = expected_features.float()
            normalized = (
                values
                * torch.rsqrt(
                    values.square().mean(-1, keepdim=True) + model.norm.variance_epsilon
                )
                * model.norm.weight.float()
            ).to(expected.dtype)
            torch.testing.assert_close(expected, normalized)
            torch.testing.assert_close(ordinary, normalized, rtol=2e-2, atol=2e-2)
            graph.replay()
            torch.testing.assert_close(
                confidence_features, expected_features, rtol=0, atol=0
            )
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
            assert torch.isfinite(captured).all()
        graph.reset()
    with monkeypatch.context() as adaptive:
        adaptive.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
        adaptive.setitem(global_server_args_dict, "dsv41_dspark_min_batch_size", 1)
        _assert_adaptive_inputs_and_state(adapter)
        _assert_drafts_follow_their_rows(adapter, windows, pool, sampled=sampled)


def _make_forward_sampler(
    backend: str,
    *,
    width: int,
    vocab: int,
    synthetic_acceptance_length: float | None,
) -> SamplingBackend:
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.registry import resolve_sampling_backend_class
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    config = SamplingBackendConfig(
        synthetic_acceptance_length=synthetic_acceptance_length,
        sampling_stream="per-request",
        logprob_order="torch",
        enable_packed_verify=global_server_args_dict["enable_dsv41_adaptive_dspark"],
        max_bs=3,
        max_draft_tokens_per_req=width,
        max_req_pool_size=8,
        vocab_size=vocab,
        device="cuda:0",
    )
    sampler = resolve_sampling_backend_class(backend)(config)
    if backend != "greedy":
        params = [
            SamplingParams(temperature=0.8, top_p=0.9, seed=11),
            SamplingParams(temperature=0.7, top_k=32, top_p=0.95, seed=22),
            SamplingParams(temperature=0.0),
        ]
        for sp in params:
            sp.verify(vocab)
            sp.normalize(None)
        slots = [1, 2, 3]
        sampler.prepare_step(slots, slots, params, width)
    return sampler


def _make_forward_drafter(
    adapter, backend: str, *, synthetic_acceptance_length: float | None
) -> tuple[DeepseekV41DSpark, SamplingBackend]:
    from test.runtime.block_draft_test_utils import make_v41_drafter

    sampler = _make_forward_sampler(
        backend,
        width=adapter.model.block_size + 1,
        vocab=adapter.model.config.vocab_size,
        synthetic_acceptance_length=synthetic_acceptance_length,
    )
    saver = TorchMemorySaverAdapter.create(enable=False, device="cuda:0")
    return make_v41_drafter(adapter, sampler, saver), sampler


@torch.inference_mode()
def _assert_drafts_follow_their_rows(adapter, windows, pool, *, sampled):
    """Permuting a decode batch permutes its drafts: no row reads another's state.

    Three decode requests with different bonus tokens, accept lengths and
    windows run as ``[A, B, C]`` and as ``[C, A, B]``; each request's block
    must come out the same in both orders. The block sampler once read the
    drafter's strided bonus column as contiguous, which gave every row after
    the first another row's anchor -- a single-request batch never sees that.
    """
    drafter, _ = _make_forward_drafter(
        adapter, "deepinfer" if sampled else "greedy", synthetic_acceptance_length=None
    )
    ib = drafter.input_buffers
    width, block, n = drafter.spec_num_tokens, drafter.block_size, ib.max_bs
    torch.manual_seed(3)
    # The synthetic checkpoint's Markov weights are constants, which makes the
    # bigram bias the same for every anchor; random weights make the drafts
    # depend on which anchor each row reads.
    for weight in (
        adapter.model.markov_embedding.weight,
        adapter.model.markov_projection.weight,
    ):
        weight.copy_(torch.randn_like(weight, dtype=torch.float32).to(weight.dtype))
    # Positions stay inside the eight fake pages (slot = 64 + position).
    starts = [300, 40, 380]
    accepts = [4, 1, 6]
    hidden = torch.randn(
        n, width, drafter.hidden_width, dtype=torch.bfloat16, device="cuda:0"
    )
    tokens = torch.randint(
        0, adapter.model.config.vocab_size, (n, width), device="cuda:0"
    ).to(torch.int32)

    def run(order, *, packed=False, state_write_slots=None):
        lengths = [accepts[i] if packed else width for i in order]
        positions = torch.cat(
            [
                torch.arange(starts[i], starts[i] + length, device="cuda:0")
                for i, length in zip(order, lengths, strict=True)
            ]
        )
        meta = SimpleNamespace(
            positions=positions,
            swa_write_slots=_paged_slots(positions, 64),
            request_indices=torch.arange(n, device="cuda:0").repeat_interleave(
                torch.tensor(lengths, device="cuda:0")
            ),
        )
        backend = SimpleNamespace(
            query_metadata=lambda mode: meta,
            decoder_view=lambda: V41DecoderView(meta, None, (), None, None),
            window_slots=lambda group, start_pos, requests: (
                _history_slots(start_pos, 128, 64),
                None,
            ),
        )
        ctx = _ctx(None, sum(lengths), ForwardMode.DECODE)
        if packed:
            ctx.decode_query_indptr = torch.tensor(
                [0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda:0"
            )
        ctx.bs, ctx.num_extends = n, 0
        ctx.output_layout = ForwardOutputLayout(0, 0, n, width)
        ctx.attn_backend, ctx.token_to_kv_pool = backend, pool
        windows.zero_()
        slots = torch.tensor([i + 1 for i in order], device="cuda:0")
        write_slots = (
            slots
            if state_write_slots is None
            else torch.tensor(state_write_slots, device="cuda:0")
        )
        ib.req_pool_indices_buf[:n].copy_(slots)
        ib.state_write_req_pool_indices_buf[:n].copy_(write_slots)
        logits_output = SimpleNamespace(
            hidden_states=torch.cat(
                [hidden[i, :length] for i, length in zip(order, lengths, strict=True)]
            )
        )
        output_tokens = tokens[order].reshape(-1)
        accept_lengths = torch.tensor(
            [accepts[i] for i in order], device="cuda:0", dtype=torch.int32
        )

        def draft():
            return drafter.run(
                base_ctx=ctx,
                logits_output=logits_output,
                output_tokens=output_tokens,
                accept_lengths=accept_lengths,
            )

        result = draft().clone()
        if sampled and order == [0, 1, 2] and not packed and state_write_slots is None:
            expected_q = drafter.runtime_states.draft_probs[1:4, :block].clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                draft()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = draft()
            drafter.runtime_states.draft_probs[1:4, :block].zero_()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            torch.testing.assert_close(captured, result, rtol=0, atol=0)
            torch.testing.assert_close(
                drafter.runtime_states.draft_probs[1:4, :block],
                expected_q,
                rtol=0,
                atol=0,
            )
            stream.synchronize()
            graph.reset()
        if drafter.confidence_scores is not None:
            expected = adapter.model.confidence_logits(
                drafter.confidence_features[:n], result[:, :-1]
            )
            torch.testing.assert_close(
                drafter.confidence_scores.index_select(0, write_slots),
                expected,
                rtol=0,
                atol=0,
            )
        return result

    forward = run([0, 1, 2])
    proposal_laws = None
    if sampled:
        proposal_laws = drafter.runtime_states.draft_probs[1:4, :block].clone()
        torch.testing.assert_close(
            proposal_laws.sum(-1), torch.ones(n, block, device="cuda:0")
        )
        assert (proposal_laws.gather(-1, forward[:, 1:, None].long()) > 0).all()
    forward_scores = (
        None
        if drafter.confidence_scores is None
        else drafter.confidence_scores[1:4].clone()
    )
    # Dropping unverified suffix rows must preserve the next draft exactly:
    # the anchor, bonus and accepted context are unchanged.
    torch.testing.assert_close(run([0, 1, 2], packed=True), forward, rtol=0, atol=0)
    torch.testing.assert_close(
        run([2, 0, 1], packed=True), forward[[2, 0, 1]], rtol=0, atol=0
    )
    rotated = run([2, 0, 1])
    torch.testing.assert_close(rotated, forward[[2, 0, 1]], rtol=0, atol=0)
    if proposal_laws is not None:
        torch.testing.assert_close(
            drafter.runtime_states.draft_probs[1:4, :block],
            proposal_laws,
            rtol=0,
            atol=0,
        )
        # A masked state write must use the dummy slot without overwriting
        # the original request's proposal state or changing its read-side RNG.
        drafter.runtime_states.draft_probs[1].fill_(-17)
        masked = run([0, 1, 2], state_write_slots=[0, 2, 3])
        torch.testing.assert_close(masked, forward, rtol=0, atol=0)
        assert (drafter.runtime_states.draft_probs[1] == -17).all()
        torch.testing.assert_close(
            drafter.runtime_states.draft_probs[0, :block],
            proposal_laws[0],
            rtol=0,
            atol=0,
        )
        run([0, 1, 2])
        torch.testing.assert_close(
            drafter.runtime_states.draft_probs[1:4, :block],
            proposal_laws,
            rtol=0,
            atol=0,
        )
    if forward_scores is not None:
        torch.testing.assert_close(
            drafter.confidence_scores[1:4], forward_scores, rtol=0, atol=0
        )
    if forward_scores is not None:
        from test.runtime.test_deepseek_v41_cache import _tables, _verify_backend

        # Exercise packed target metadata using the real draft candidates.
        assert torch.isfinite(forward_scores).all()
        drafter.prepare_verify_layout((1,) * n, num_tokens=n)
        drafter.set_decode_graph_query_extent(n)
        backend = _verify_backend("cuda:0", n, width)
        slots = torch.tensor([1, 2, 3], device="cuda:0")
        ib.req_pool_indices_buf[:n].copy_(slots)
        ib.seq_lens_buf[:n].copy_(
            torch.tensor([position + width for position in starts], device="cuda:0")
        )
        ib.input_ids_buf[: n * width].copy_(forward.flatten())
        backend.refresh_decode_metadata(
            n,
            n,
            slots,
            ib.seq_lens_buf[:n],
            forward_mode=ForwardMode.DECODE,
            # This check only prepares metadata; it never writes target KV.
            block_tables={
                key: torch.cat((table, torch.zeros_like(table[:1])))
                for key, table in _tables("cuda:0").items()
            },
            for_graph_replay=False,
        )
        ib.positions_buf[: n * width].copy_(
            backend.query_metadata(ForwardMode.DECODE).positions
        )
        ctx = _ctx(backend, n * width, ForwardMode.DECODE)
        ctx.bs = n
        ctx.output_layout = ForwardOutputLayout(0, 0, n, width)
        with drafter.target_forward_context(ctx):
            assert ctx.input_num_tokens == n
            assert ctx.decode_query_indptr.tolist() == [0, 1, 2, 3]
            torch.testing.assert_close(ib.input_ids_buf[:n], forward[:, 0])
        torch.testing.assert_close(ib.input_ids_buf[: n * width], forward.flatten())
        drafter.set_decode_graph_query_extent(None)
    # The requests differ, so identical drafts would mean the rows collapsed.
    assert not torch.equal(forward[0], forward[1])
    assert not torch.equal(forward[1], forward[2])
    # A target head whose local vocabulary diverges from the Markov
    # projection's must fail instead of drafting with wrong shard offsets.
    drafter.lm_head = SimpleNamespace(weight=adapter.lm_head.weight[:-1])
    with pytest.raises(ValueError, match="Markov projection.*vocabulary"):
        run([0, 1, 2])


def _assert_drafter_run_writes_rows_and_drafts(adapter, windows, pool):
    """Draft the last prompt row and the accepted decode row in one batch."""
    drafter, _ = _make_forward_drafter(
        adapter, "greedy", synthetic_acceptance_length=None
    )
    ib = drafter.input_buffers
    states = drafter.runtime_states
    width = drafter.spec_num_tokens
    ib.req_pool_indices_buf.copy_(torch.tensor([4, 3, 2], device="cuda:0"))
    ib.state_write_req_pool_indices_buf.copy_(torch.tensor([7, 3, 5], device="cuda:0"))
    # CED keeps the completing prompt's tail, one compute-only row of an
    # unfinished prompt and the full verify block of the decode request.
    extend_positions = torch.tensor([200, 201, 202, 7], device="cuda:0")
    decode_positions = torch.arange(300, 306, device="cuda:0")
    kept = SimpleNamespace(positions=extend_positions)
    view_positions = torch.cat((extend_positions, decode_positions))
    view = V41DecoderView(
        SimpleNamespace(
            positions=view_positions,
            seq_lens=torch.tensor([203, 8, 306], dtype=torch.int32, device="cuda:0"),
            swa_write_slots=_paged_slots(view_positions, 64),
            request_indices=torch.tensor([0, 0, 0, 1] + [2] * width, device="cuda:0"),
        ),
        kept,
        (V41PrefillSpan(0, 0, 200, 3, 200), V41PrefillSpan(1, 3, 7, 1, 7)),
        torch.tensor([2, 3, 4, 12, 13, 14, 15, 16, 17, 18], device="cuda:0"),
        torch.tensor([2, 4, 5, 6, 7, 8, 9], device="cuda:0"),
    )
    seen = {"groups": set()}

    def window_slots(group_id, start_pos, request_indices):
        seen["groups"].add(group_id)
        seen["start_pos"] = start_pos.clone()
        seen["requests"] = request_indices.clone()
        return _history_slots(start_pos, 128, 64), None

    backend = SimpleNamespace(
        decoder_view=lambda: view,
        window_slots=window_slots,
    )
    ctx = _ctx(backend, 13 + width, ForwardMode.MIXED)
    ctx.bs, ctx.num_extends = 3, 2
    ctx.output_layout = ForwardOutputLayout(2, 1, 1, width)
    ctx.token_to_kv_pool = pool
    hidden = torch.randn(
        4 + width, drafter.hidden_width, dtype=torch.bfloat16, device="cuda:0"
    )
    output_tokens = torch.arange(1, 2 + width, device="cuda:0", dtype=torch.int32)
    accept_lengths = torch.tensor([1, 0, 4], device="cuda:0", dtype=torch.int32)
    windows.zero_()
    drafter.next_tokens_buf.fill_(-1)
    next_tokens = drafter.run(
        base_ctx=ctx,
        logits_output=SimpleNamespace(hidden_states=hidden),
        output_tokens=output_tokens,
        accept_lengths=accept_lengths,
    )
    assert next_tokens.shape == (3, width)
    assert (next_tokens[1] == -1).all()
    assert next_tokens[0, 0] == output_tokens[0]
    assert next_tokens[2, 0] == output_tokens[1 + 3]
    assert states.draft_probs is None
    assert states.point_proposals
    write_slots = torch.tensor([7, 5], device="cuda:0")
    states.publish_draft_window(write_slots, next_tokens[[0, 2]], proposed=True)
    assert (states.draft_sample_ids[[4, 3, 2]] == -1).all()
    assert not states.invalid_draft_rows(write_slots, next_tokens[[0, 2], 1:]).any()
    assert seen["start_pos"].tolist() == [202, 303]
    assert seen["requests"].tolist() == [0, 2]
    assert seen["groups"] == {"v41.swa"}
    # Exactly the kept extend rows and the verify rows were written; the two
    # extend rows the decoder dropped (198, 199) were never captured.
    written = torch.cat((extend_positions, decode_positions))
    slots = _paged_slots(written, 64)
    assert windows[:, 0].count_nonzero() == 0
    assert (windows[:, slots // 64, slots % 64] != 0).any(dim=-1).all()
    assert (
        windows.count_nonzero() == windows[:, slots // 64, slots % 64].count_nonzero()
    )
    dropped = _paged_slots(torch.arange(198, 200, device="cuda:0"), 64)
    assert windows[:, dropped // 64, dropped % 64].count_nonzero() == 0


@pytest.fixture(params=["temporary", "reference"])
def dspark_checkpoint_dir(request, tmp_path):
    if request.param == "reference":
        root = os.environ.get("DEEPSEEK_V41_REFERENCE_DIR")
        if root is None:
            pytest.skip("set DEEPSEEK_V41_REFERENCE_DIR for JSON-only integration")
        assert Path(root).is_dir()
    else:
        root = str(tmp_path)
        text = vars(_draft_config()).copy()
        # Stage count must come from the index, not a pre-populated config field.
        del text["dspark_num_stages"]
        text.update(model_type="deepseek_v41_text", max_position_embeddings=512)
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "deepseek_v41",
                    "architectures": ["DeepseekV41ForCausalLM"],
                    "dtype": "bfloat16",
                    "text_config": text,
                }
            ),
            encoding="utf-8",
        )
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        f"mtp.{stage}.ffn.shared_experts.w1.weight": "not-loaded.safetensors"
                        for stage in range(3)
                    }
                }
            ),
            encoding="utf-8",
        )

    return root


def _eplb_configs(checkpoint, *, rank, **options):
    args = ServerArgs(
        model=checkpoint,
        data_parallel_size=2,
        ep_size=2,
        speculative_algorithm="DSPARK",
        enable_eplb=True,
        ep_dispatch_algorithm="static",
        expert_distribution_recorder_mode="stat",
        eplb_rebalance_num_iterations=10,
        **options,
    )
    args.mapping.rank = rank
    target = ModelConfig(args.model, model_override_args="{}", server_args=args)
    draft = ModelConfig(
        args.model, model_override_args="{}", server_args=args, is_draft_worker=True
    )
    return args, target, draft


def test_online_eplb_draft_choice(dspark_checkpoint_dir):
    args, target, draft = _eplb_configs(dspark_checkpoint_dir, rank=0, device="cpu")
    assert build_expert_placement(args, target, draft=False) is not None
    # The target architecture only supports EPLB in the target role.
    assert build_expert_placement(args, target, draft=True) is None
    with pytest.raises(
        ValueError, match="--eplb-balance-draft or --no-eplb-balance-draft"
    ):
        build_expert_placement(args, draft, draft=True)
    args.eplb_balance_draft = False
    assert build_expert_placement(args, draft, draft=True) is None
    args.eplb_balance_draft = True
    placement = build_expert_placement(args, draft, draft=True)
    assert placement.num_logical_experts == draft.hf_text_config.dspark_n_routed_experts


def test_draft_ep_num_redundant_experts_placement_and_cli(dspark_checkpoint_dir):
    """Verify draft EP redundancy sizing, CLI parsing, and no-balance-draft."""
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    opts = parser.parse_args(
        ["--model", dspark_checkpoint_dir, "--draft-ep-num-redundant-experts", "64"]
    )
    assert opts.draft_ep_num_redundant_experts == 64

    with pytest.raises(ValueError, match="non-negative"):
        ServerArgs(
            model=dspark_checkpoint_dir,
            data_parallel_size=2,
            ep_size=2,
            draft_ep_num_redundant_experts=-1,
        )
    with pytest.raises(ValueError, match="ep_size=1"):
        ServerArgs(
            model=dspark_checkpoint_dir,
            draft_ep_num_redundant_experts=2,
            ep_dispatch_algorithm="static",
        )

    # Draft-only redundancy keeps target unplaced and gives draft static slots.
    draft_only = ServerArgs(
        model=dspark_checkpoint_dir,
        device="cpu",
        data_parallel_size=2,
        ep_size=2,
        speculative_algorithm="DSPARK",
        draft_ep_num_redundant_experts=4,
    )
    draft_only.mapping.rank = 0
    assert draft_only.ep_dispatch_algorithm == "static"
    target = ModelConfig(
        draft_only.model, model_override_args="{}", server_args=draft_only
    )
    draft = ModelConfig(
        draft_only.model,
        model_override_args="{}",
        server_args=draft_only,
        is_draft_worker=True,
    )
    assert build_expert_placement(draft_only, target, draft=False) is None
    draft_pl = build_expert_placement(draft_only, draft, draft=True)
    assert draft_pl is not None
    assert (
        draft_pl.num_physical_experts
        == draft.hf_text_config.dspark_n_routed_experts + 4
    )
    assert draft_pl.physical_load is None

    # Independent target/draft redundancy under online EPLB with draft
    # rebalancing off keeps draft load counters disabled.
    no_bal, target, draft = _eplb_configs(
        dspark_checkpoint_dir,
        rank=0,
        device="cpu",
        eplb_balance_draft=False,
        ep_num_redundant_experts=2,
        draft_ep_num_redundant_experts=4,
    )
    target_pl = build_expert_placement(no_bal, target, draft=False)
    draft_static = build_expert_placement(no_bal, draft, draft=True)
    assert target_pl is not None and target_pl.physical_load is not None
    assert target_pl.num_physical_experts == target.hf_text_config.n_routed_experts + 2
    assert draft_static is not None and draft_static.physical_load is None
    assert (
        draft_static.num_physical_experts
        == draft.hf_text_config.dspark_n_routed_experts + 4
    )

    # With --eplb-balance-draft, draft gets its own redundancy and counters.
    no_bal.eplb_balance_draft = True
    draft_bal = build_expert_placement(no_bal, draft, draft=True)
    assert draft_bal is not None and draft_bal.physical_load is not None
    assert (
        draft_bal.num_physical_experts
        == draft.hf_text_config.dspark_n_routed_experts + 4
    )


def test_checkpoint_model_config_and_no_draft_paged_attention(
    monkeypatch, dspark_checkpoint_dir
):
    class ConfigArgs(SimpleNamespace):
        validate_tp_batch_invariant_weights = (
            ServerArgs.validate_tp_batch_invariant_weights
        )

    args = ConfigArgs(
        tp_batch_invariant="none",
        mapping=_mapping(0, 4, 4),
        gpu_memory_utilization=0.9,
        gpu_memory_reserve_gib=0.0,
        speculative_algorithm="DSPARK",
        speculative_num_steps=None,
        speculative_num_draft_tokens=None,
        _speculative_widths_explicit=False,
        attention_backend=None,
        drafter_attention_backend=None,
        dsa_index_k_format=None,
        enable_prefill_throwaway=False,
        load_format="auto",
        download_dir=None,
        disaggregation_mode="null",
        decode_monokernel=False,
        enable_ple_hot_cache=False,
        ple_table_layout=ServerArgs.ple_table_layout,
        inkling2_loop_num_passes=None,
        inkling2_loop_share_cache=False,
        validate_tp_batch_invariant_weights=Mock(),
    )
    configs = [
        ModelConfig(
            model_path=dspark_checkpoint_dir,
            trust_remote_code=False,
            revision=None,
            context_length=512,
            model_override_args="{}",
            dtype="bfloat16",
            quantization=None,
            override_config_file=None,
            is_draft_worker=is_draft,
            server_args=args,
        )
        for is_draft in (False, True)
    ]
    target, draft = configs
    assert target.hf_config.architectures == ["DeepseekV41ForCausalLM"]
    assert target.is_multimodal and not draft.is_multimodal
    assert draft.hf_config.architectures == ["DeepseekV41ForCausalLMDSpark"]
    assert draft.hf_text_config.dspark_target_layer_ids == [37, 38, 39]
    assert draft.num_attention_layers == draft.hf_text_config.dspark_num_stages == 3
    assert draft.hf_text_config.num_nextn_predict_layers == 3
    assert draft.spec_block_size == args.speculative_num_steps == 5
    assert args.speculative_num_draft_tokens == 6
    assert draft.dspark_prefix_replay_tokens == 0
    assert (
        target.hf_text_config.n_shared_experts
        == draft.hf_text_config.n_shared_experts
        == 1
    )
    side = attention_registry._resolve_attn_side(draft, None)
    assert side.is_dspark

    # Stop at the allocation boundary, after the real registry chooses both sides.
    config_builder = Mock(
        return_value=SimpleNamespace(component=lambda cls: None, kvp_size=1)
    )
    monkeypatch.setattr(attention_registry, "_create_attn_config", config_builder)
    monkeypatch.setattr(
        attention_registry, "_resolve_cache_family", Mock(return_value="deepseek_v41")
    )
    monkeypatch.setattr(
        attention_registry, "_resolve_full_attn_backend_name", Mock(return_value=None)
    )
    monkeypatch.setattr(
        attention_registry,
        "profile_available_cache_memory_bytes",
        Mock(side_effect=RuntimeError("CPU test allocation boundary")),
    )
    with pytest.raises(RuntimeError, match="CPU test allocation boundary"):
        attention_registry.create_attn_components(
            server_args=args,
            model_config=target,
            gpu_id=0,
            rank=0,
            gpu_memory=0,
            enable_memory_saver=False,
            draft_model_config=draft,
            decode_input_tokens=6,
            overlap_schedule_depth=0,
            graph_reserve_bytes=0,
            post_profile_bytes=0,
            probe_batch_rows=None,
            profiled_cache_bytes=None,
            reuse_target_backend=None,
            reuse_draft_backend=None,
        )
    config_builder.assert_called_once_with(args, target)


def test_reference_draft_architecture():
    root = os.environ.get("DEEPSEEK_V41_REFERENCE_DIR")
    if root is None:
        pytest.skip("set DEEPSEEK_V41_REFERENCE_DIR for checkpoint config coverage")
    config = get_config(
        root,
        trust_remote_code=False,
        revision=None,
        model_override_args=None,
        is_draft_worker=True,
        speculative_algorithm="DSPARK",
        local_files_only=True,
    )
    assert config.architectures == ["DeepseekV41ForCausalLMDSpark"]
    assert config.text_config.dspark_block_size == 5
    assert config.text_config.dspark_target_layer_ids == [37, 38, 39]
    index = json.loads((Path(root) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert {int(n.split(".")[1]) for n in index if n.startswith("mtp.")} == {0, 1, 2}
    assert all(f"mtp.{i}.ffn.shared_experts.w1.weight" in index for i in range(3))


class TestDSparkBaseLogits:
    @pytest.mark.skipif(
        not current_platform().is_ascend_950, reason="requires Ascend 950"
    )
    def test_ascend_draft_reads_shared_bf16_head_and_emits_fp32(self):
        pytest.importorskip("deep_gemm")
        model = object.__new__(DeepseekV41DSparkModel)
        # n=8192 covers a vocabulary shard and makes a full FP32 head copy observable.
        rows, width, vocab = 24, 5120, 8192
        gen = torch.Generator().manual_seed(854)
        x = torch.randn((rows, width), generator=gen).bfloat16()
        w = torch.randn((vocab, width), generator=gen).bfloat16()
        hidden, head = x.npu().reshape(8, 3, width), w.npu()
        model.local_base_logits(hidden, head)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            logits = model.local_base_logits(hidden, head)
        assert torch.npu.max_memory_allocated() - before < head.numel() * 4
        assert logits.dtype == torch.float32
        assert logits.shape == (8, 3, vocab)
        for sign in (1, -1):
            if sign == -1:
                head.neg_()
            graph.replay()
            expected = x.float() @ w[:32].float().T * sign
            torch.testing.assert_close(
                logits[:, :, :32].cpu().reshape_as(expected),
                expected,
                atol=5e-4,
                rtol=2e-5,
            )

    def test_dspark_base_logits_use_public_fp32_head_math(self):
        model = object.__new__(DeepseekV41DSparkModel)
        hidden = torch.tensor([[[1.0, -2.0]], [[0.5, 4.0]]], dtype=torch.bfloat16)
        head = torch.tensor([[0.5, 0.25], [-1.0, 2.0]], dtype=torch.bfloat16)

        logits = model.local_base_logits(hidden, head)

        assert logits.dtype == torch.float32
        assert logits.shape == (2, 1, 2)
        assert torch.equal(logits, hidden.float() @ head.float().T)
        with pytest.raises(ValueError, match="hidden dtype"):
            model.local_base_logits(hidden, head.float())

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
    def test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph(
        self, monkeypatch, numerics
    ):
        """Verify CUDA base logits dtype and in-place head visibility."""
        monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
        monkeypatch.setitem(global_server_args_dict, "sampling_backend", "greedy")
        model = object.__new__(DeepseekV41DSparkModel)
        hidden = torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16, device="cuda")
        head = torch.tensor(
            [[0.5, 0.25], [-1.0, 2.0]], dtype=torch.bfloat16, device="cuda"
        )
        expected_dtype = (
            torch.float32
            if numerics == "rl-bitwise" or current_platform().is_cdna5
            else torch.bfloat16
        )

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                model.local_base_logits(hidden, head)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = model.local_base_logits(hidden, head)
        graph.replay()
        torch.cuda.synchronize()
        assert logits.dtype == expected_dtype
        assert torch.equal(logits, (hidden.float() @ head.float().T).to(expected_dtype))

        # No separate head copy sits between the target's head and the draft:
        # an in-place weight update is visible to the next replay as is.
        head.add_(1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(logits, (hidden.float() @ head.float().T).to(expected_dtype))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    @pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
    @pytest.mark.parametrize("batch", [1, 16])
    def test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard(
        self, monkeypatch, numerics, batch
    ):
        """Verify BF16 auto and FP32 bitwise accuracy on TP4 vocab shards."""
        # V4.1 Flash: 5120 hidden, a 129280 / 4 vocabulary shard, block 5.
        monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
        monkeypatch.setitem(global_server_args_dict, "sampling_backend", "greedy")
        model = object.__new__(DeepseekV41DSparkModel)
        generator = torch.Generator(device="cuda").manual_seed(batch)
        expected_dtype = (
            torch.float32
            if numerics == "rl-bitwise" or current_platform().is_cdna5
            else torch.bfloat16
        )

        def draw_hidden():
            return torch.randn(
                batch, 5, 5120, device="cuda", generator=generator
            ).bfloat16()

        hidden = draw_hidden()
        head = (
            torch.randn(32320, 5120, device="cuda", generator=generator) * 0.02
        ).bfloat16()

        def assert_head_math(logits):
            assert logits.dtype == expected_dtype
            assert logits.shape == (batch, 5, 32320)
            ref = hidden.double() @ head.double().T
            if expected_dtype == torch.float32:
                # Exact BF16 products summed in FP32 differ from FP64 only by
                # summation order; one BF16 rounding would exceed this.
                torch.testing.assert_close(
                    logits.double(),
                    ref,
                    atol=1e-4,
                    rtol=1e-4,
                )
            else:
                torch.testing.assert_close(
                    logits.float(),
                    ref.to(torch.bfloat16).float(),
                    atol=2e-2,
                    rtol=1e-2,
                )

        assert_head_math(model.local_base_logits(hidden, head))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = model.local_base_logits(hidden, head)
        hidden.copy_(draw_hidden())
        graph.replay()
        torch.cuda.synchronize()
        assert_head_math(logits)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("mode", ["prefill", "decode", "null"])
def test_tp1_ep2_draft_checkpoint_and_idle_schedule(monkeypatch, rank, mode):
    from test.runtime.test_deepseek_v41_model import _mock_loader_hardware

    from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41Config
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_runner import ModelRunner

    mapping = Mapping(
        rank=rank,
        world_size=2,
        attn_tp_size=1,
        attn_dp_size=2,
        dense_tp_size=1,
        dense_dp_size=2,
        moe_tp_size=1,
        moe_ep_size=2,
        moe_dp_size=1,
        vision_tp_size=1,
        vision_dp_size=1,
        linear_attn_tp_size=1,
        nprocs_per_node=2,
        nnodes=1,
    )
    _mock_loader_hardware(monkeypatch, mapping)
    monkeypatch.delitem(global_server_args_dict, "disaggregation_mode", raising=False)
    config = _draft_config()
    # Ordinary EP requires this alignment; use the same geometry for both
    # loaded backends in the local-graph admission check below.
    config.hidden_size = 256
    adapter = DeepseekV41ForCausalLMDSpark(
        DeepseekV41Config(text_config=vars(config)), mapping, _quant()
    )
    adapter.load_weights(_draft_checkpoint(adapter.model).items())
    # The runner's GPU initialization is outside this CPU checkpoint test.
    runner = Mock(spec=ModelRunner)
    runner.model, runner.mapping, runner.device = adapter, mapping, "cpu"
    runner.server_args = ServerArgs(
        model="unused",
        disaggregation_mode=mode,
        sampling_backend="greedy",
        speculative_algorithm="DSPARK",
        speculative_num_steps=5,
        speculative_num_draft_tokens=6,
    )
    kwargs = dict(
        spec_num_tokens=6,
        spec_num_steps=5,
        draft_model_runner=runner,
        attn_backend=None,
        token_to_kv_pool=None,
        runtime_states=None,
        input_buffers=InputBuffers(3, 1024, 8, device="cpu"),
        vocab_size=adapter.model.config.vocab_size,
    )
    drafter = DeepseekV41DSpark(**kwargs)
    assert needs_pd_draft_probs(runner.server_args, type(drafter)) == (mode != "null")
    # Idle and active ranks must perform the same number of block forwards.
    assert drafter.idle_forward_global_num_tokens(
        [0, 18], [0, 3], global_num_decodes=[0, 3]
    ) == [[0, 15]]
    assert drafter.idle_forward_global_num_tokens(
        [128, 18], [1, 3], global_num_decodes=[0, 3]
    ) == [[5, 15]]
    assert drafter.idle_forward_global_num_tokens(
        [140, 18], [3, 3], global_num_decodes=[2, 3]
    ) == [[15, 15]]
    assert drafter.idle_forward_global_num_tokens(
        [128, 0], [1, 0], global_num_decodes=[0, 0]
    ) == [[5, 0]]
    assert (
        adapter.lm_head.weight.shape[0]
        == adapter.model.markov_projection.weight.shape[0]
    )
    assert adapter.checkpoint_load_report["loaded"] > 0

    # This loader fixture constructs real MegaMoE layers on CPU.
    drafter.target_model = adapter
    drafter.configure_decode_graph_scope(local=True)
    drafter.configure_decode_graph_scope(local=False)
    from tokenspeed.runtime.layers.moe import expert as expert_module
    from tokenspeed.runtime.layers.moe.utils import MoeBackend
    from tokenspeed.runtime.models import deepseek_v41_moe as v4

    with monkeypatch.context() as ordinary:
        for module in (v41, v4, expert_module):
            ordinary.setattr(module, "get_moe_backend", lambda: MoeBackend.TRITON)
        layer = v41.DeepseekV41MoE(
            adapter.model.config,
            mapping,
            _quant(),
            0,
            "ordinary",
            None,
            load_stream=None,
        )
    adapter.model.layers[0].ffn = layer
    with pytest.raises(ValueError, match="target and draft MegaMoE"):
        drafter.configure_decode_graph_scope(local=True)
    drafter.target_model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match="native V4.1 target model"):
        drafter.configure_decode_graph_scope(local=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_v41_confidence_uses_predecessor_embeddings_and_fp32(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm")
    config = _draft_config()
    _loader_model(monkeypatch, config, 0, "cpu")
    adapter = DeepseekV41ForCausalLMDSpark(
        SimpleNamespace(text_config=config), _mapping(0, 4, 4), _quant()
    )
    model = adapter.model
    model.markov_embedding.to(device)
    model.confidence_projection.to(device)
    with torch.no_grad():
        model.markov_embedding.weight.zero_()
        model.markov_embedding.weight[:, 0].copy_(
            torch.arange(config.vocab_size, device=device)
        )
        model.confidence_projection.weight.zero_()
        model.confidence_projection.weight[0, 0] = 0.25
        model.confidence_projection.weight[0, config.hidden_size] = -0.5
    hidden = torch.zeros(
        2,
        config.dspark_block_size,
        config.hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    hidden[..., 0] = 2
    previous = torch.arange(10, device=device).view(2, 5)
    expected = 0.5 - 0.5 * previous.float()
    score = model.confidence_logits(hidden, previous)
    assert score.dtype == torch.float32
    torch.testing.assert_close(score, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="aligned block"):
        model.confidence_logits(hidden, previous[:, :-1])
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.confidence_logits(hidden, previous)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = model.confidence_logits(hidden, previous)
        previous.add_(1)
        graph.replay()
        torch.testing.assert_close(
            captured, 0.5 - 0.5 * previous.float(), rtol=0, atol=0
        )
        graph.reset()


@torch.inference_mode()
def _assert_adaptive_inputs_and_state(adapter):
    from test.runtime.test_deepseek_v41_cache import _tables, _verify_backend
    from test.runtime.test_deepseek_v41_engram import _config, _Tokenizer

    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.models.deepseek_v41_engram import EngramHashState

    device, width = "cuda:0", 6
    ib = InputBuffers(2, 1024, 4, device=device)
    hash_state = EngramHashState(_config(), _Tokenizer(), device)
    ib.init_ngram_buffers(3, hash_state.input_parameters, len(_Tokenizer()))
    original_hashes = torch.arange(
        ib.ngram_hash_ids_buf[:12].numel(),
        device=device,
        dtype=ib.ngram_hash_ids_buf.dtype,
    ).reshape_as(ib.ngram_hash_ids_buf[:12])
    original_mask = torch.arange(12, device=device) % 2 == 0
    state = RuntimeStates(4, 128, 128, width, device=device)
    backend = _verify_backend(device, 2, width)
    tables = _tables(device)
    drafter = DeepseekV41DSpark(
        spec_num_tokens=width,
        spec_num_steps=5,
        draft_model_runner=SimpleNamespace(
            model=adapter, mapping=adapter.mapping, device=device
        ),
        attn_backend=backend,
        token_to_kv_pool=backend.cache_pool,
        runtime_states=state,
        input_buffers=ib,
        vocab_size=128,
    )
    drafter.wire_target(adapter)
    original = torch.arange(12, device=device, dtype=ib.input_ids_buf.dtype)

    def prepare(ids, slots):
        drafter.prepare_request_state(ids, slots, 0)
        ib.req_pool_indices_buf[:2].copy_(torch.tensor(slots, device=device))
        ib.input_ids_buf[:12].copy_(original)
        ib.ngram_hash_ids_buf[:12].copy_(original_hashes)
        ib.ngram_token_mask_buf[:12].copy_(original_mask)
        ib.seq_lens_buf[:2].copy_(torch.tensor([18, 30], device=device))
        backend.refresh_decode_metadata(
            2,
            2,
            ib.req_pool_indices_buf[:2],
            ib.seq_lens_buf[:2],
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            for_graph_replay=False,
        )
        ib.positions_buf[:12].copy_(
            backend.query_metadata(ForwardMode.DECODE).positions
        )
        ctx = _ctx(backend, 12, ForwardMode.DECODE)
        ctx.bs = 2
        ctx.output_layout = ForwardOutputLayout(0, 0, 2, width)
        return ctx

    ctx = prepare([101, 102], [1, 3])
    drafter.confidence_scores[1].copy_(torch.tensor([1, -1, 1, 1, 1], device=device))
    drafter.confidence_scores[3].copy_(torch.tensor([1, 1, -1, 1, 1], device=device))
    saved_positions = ib.positions_buf[:12].clone()
    drafter.prepare_verify_layout((2, 3), num_tokens=5)
    drafter.set_decode_graph_query_extent(5)
    ctx.global_num_tokens = [12] * 8
    with drafter.target_forward_context(ctx):
        assert ctx.global_num_tokens == [5] * 8
        assert ctx.input_num_tokens == 5
        assert ctx.decode_query_indptr.tolist() == [0, 2, 5]
        assert ctx.decode_live_rows is not None
        assert ctx.decode_live_rows.data_ptr() == drafter._verify_live_rows.data_ptr()
        assert ctx.decode_live_rows.tolist() == [True] * 5
        assert ib.input_ids_buf[:5].tolist() == [0, 1, 6, 7, 8]
        assert ib.positions_buf[:5].tolist() == [12, 13, 24, 25, 26]
        torch.testing.assert_close(drafter.verify_candidates().flatten(), original)
        rows = torch.tensor([0, 1, 6, 7, 8], device=device)
        torch.testing.assert_close(ib.ngram_hash_ids_buf[:5], original_hashes[rows])
        torch.testing.assert_close(ib.ngram_token_mask_buf[:5], original_mask[rows])
    assert ctx.global_num_tokens == [12] * 8
    assert ctx.decode_live_rows is None
    torch.testing.assert_close(ib.input_ids_buf[:12], original)
    torch.testing.assert_close(ib.ngram_hash_ids_buf[:12], original_hashes)
    torch.testing.assert_close(ib.ngram_token_mask_buf[:12], original_mask)
    torch.testing.assert_close(ib.positions_buf[:12], saved_positions)

    # Reusing a layout still reads this round's inputs, not the saved
    # candidates from the preceding round.
    ctx = prepare([101, 102], [1, 3])
    changed = original.flip(0)
    ib.input_ids_buf[:12].copy_(changed)
    with drafter.target_forward_context(ctx):
        assert ctx.decode_query_indptr.tolist() == [0, 2, 5]
        torch.testing.assert_close(
            ib.input_ids_buf[:5], changed[torch.tensor([0, 1, 6, 7, 8], device=device)]
        )
        torch.testing.assert_close(drafter.verify_candidates().flatten(), changed)
    torch.testing.assert_close(ib.input_ids_buf[:12], changed)

    # The allocator publishes the layout for the reordered request rows.
    ctx = prepare([102, 101], [3, 1])
    drafter.prepare_verify_layout((3, 2), num_tokens=5)
    with pytest.raises(RuntimeError, match="target failed"):
        with drafter.target_forward_context(ctx):
            assert ctx.decode_query_indptr.tolist() == [0, 3, 5]
            assert ctx.decode_live_rows is not None
            raise RuntimeError("target failed")
    assert ctx.decode_live_rows is None
    torch.testing.assert_close(ib.input_ids_buf[:12], original)
    torch.testing.assert_close(ib.ngram_hash_ids_buf[:12], original_hashes)
    torch.testing.assert_close(ib.ngram_token_mask_buf[:12], original_mask)

    image = torch.empty(drafter.slot_state_bytes(), dtype=torch.uint8, device=device)
    stream = torch.cuda.current_stream()
    drafter.export_slot_state(1, image, stream, admission_id=101)
    drafter.import_slot_state(2, image, stream, admission_id=101)
    drafter.prepare_request_state([101], [2], 0)
    torch.testing.assert_close(
        drafter.confidence_scores[2], drafter.confidence_scores[1]
    )
    drafter.export_slot_state(1, image, stream, admission_id=999)
    drafter.import_slot_state(0, image, stream, admission_id=999)
    assert torch.isposinf(drafter.confidence_scores[0]).all()

    ctx = prepare([103, 102], [1, 3])
    assert torch.isposinf(drafter.confidence_scores[1]).all()
    drafter.set_decode_graph_query_extent(None)
    with drafter.target_forward_context(ctx):
        assert ctx.decode_query_indptr is None
    drafter.on_target_weights_updated()
    ctx = prepare([103, 102], [1, 3])
    with drafter.target_forward_context(ctx):
        assert ctx.decode_query_indptr is None
        assert ctx.input_num_tokens == 12

    # Full-capacity execution must not reuse the previous packed layout.
    ctx = prepare([101, 102], [1, 3])
    drafter.set_decode_graph_query_extent(12)
    with drafter.target_forward_context(ctx):
        assert ctx.decode_query_indptr is None
        assert drafter._verify_candidates is None
        torch.testing.assert_close(ib.input_ids_buf[:12], original)
        torch.testing.assert_close(
            backend.query_metadata(ForwardMode.DECODE).positions, saved_positions
        )
    drafter.set_decode_graph_query_extent(None)

    # One captured six-row forward must serve different live CSR layouts,
    # preserve fresh candidates, and restore full scheduler-width inputs.
    ctx = prepare([101, 102], [1, 3])
    drafter.prepare_verify_layout((2, 3), num_tokens=6)
    drafter.set_decode_graph_query_extent(6)

    def packed_step():
        with drafter.target_forward_context(ctx):
            return (
                ib.input_ids_buf[:6].clone(),
                ib.ngram_hash_ids_buf[:6].clone(),
                backend.query_metadata(ForwardMode.DECODE).positions.clone(),
                drafter.verify_candidates().clone(),
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            packed_step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = packed_step()
    for counts in ((3, 2), (1, 5), (2, 3)):
        changed = original + sum(counts)
        ib.input_ids_buf[:12].copy_(changed)
        drafter.prepare_verify_layout(counts, num_tokens=6)
        graph.replay()
        live = sum(counts)
        indices = torch.tensor(
            [r * width + c for r, n in enumerate(counts) for c in range(n)],
            device=device,
        )
        torch.testing.assert_close(captured[0][:live], changed[indices])
        torch.testing.assert_close(captured[1][:live], original_hashes[indices])
        torch.testing.assert_close(captured[2][:live], saved_positions[indices])
        torch.testing.assert_close(captured[3].flatten(), changed)
        torch.testing.assert_close(ib.input_ids_buf[:12], changed)
        torch.testing.assert_close(ib.ngram_hash_ids_buf[:12], original_hashes)
    graph.reset()
    drafter.set_decode_graph_query_extent(None)


def test_packed_grammar_mask_gather_uses_published_verify_rows():
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.device = torch.device("cpu")
    drafter.spec_num_tokens = 4
    drafter._verify_rows = torch.empty(12, dtype=torch.int64)
    drafter._verify_indptr = torch.empty(4, dtype=torch.int64)
    drafter._verify_live_rows = torch.empty(12, dtype=torch.bool)
    drafter._verify_layout_counts = None
    drafter.prepare_verify_layout((2, 4, 1), num_tokens=9)

    vocab_mask = torch.arange(48, dtype=torch.int32).reshape(12, 4)
    packed = drafter.pack_grammar_vocab_mask(vocab_mask, num_tokens=9)
    expected_rows = torch.tensor([0, 1, 4, 5, 6, 7, 8, 0, 0])
    torch.testing.assert_close(packed, vocab_mask.index_select(0, expected_rows))
    assert drafter._verify_indptr.tolist() == [0, 2, 6, 7]
    assert drafter._verify_live_rows[:9].tolist() == [True] * 7 + [False, False]


@pytest.mark.parametrize(
    "field,value",
    [
        (None, None),
        ("speculative_algorithm", "EAGLE3"),
        ("sampling_backend", "triton"),
        ("disable_prefill_graph", False),
        ("kv_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("query_context_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("dp_sampling", True),
        ("enable_output_cumulative_probs", True),
        ("speculative_eagle_topk", 2),
        ("synthetic_acceptance_length", 2.5),
        ("synthetic_acceptance_length", 4),
        ("enforce_eager", True),
        ("disable_sampling_tp_sync", True),
    ],
)
def test_adaptive_v41_launch_contract(field, value):
    args = ServerArgs.__new__(ServerArgs)
    args.enable_dsv41_adaptive_dspark = True
    args.speculative_algorithm = "DSPARK"
    args.sampling_backend = "greedy"
    args.enforce_eager = False
    args.disable_prefill_graph = True
    args.grammar_backend = "none"
    args.mapping = _mapping(0, 1, 1)
    args.normalize_adaptive_verify()
    if field is not None:
        setattr(args, field, value)
        with pytest.raises(ValueError):
            args.validate_dsv41_adaptive_dspark()
    else:
        args.validate_dsv41_adaptive_dspark()
    # With no opt-in, existing launch configurations incur no new restrictions.
    args.enable_dsv41_adaptive_dspark = False
    args.enable_adaptive_verify = False
    args.validate_dsv41_adaptive_dspark()
    sonic_args = ServerArgs.__new__(ServerArgs)
    sonic_args.enable_dsv41_adaptive_dspark = True
    sonic_args.speculative_algorithm = "DSPARK"
    sonic_args.sampling_backend = "sonic"
    sonic_args.enforce_eager = False
    sonic_args.disable_prefill_graph = True
    sonic_args.grammar_backend = "none"
    sonic_args.mapping = _mapping(0, 1, 1)
    sonic_args.validate_dsv41_adaptive_dspark()


def _adaptive_dp_local_cli(sampling_backend: str) -> list[str]:
    argv = [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--sampling-backend",
        sampling_backend,
        "--moe-backend",
        "mega_moe",
        "--enable-dp-local-cuda-graph",
        "--enable-dsv41-adaptive-dspark",
        "--disable-prefill-graph",
        "--grammar-backend",
        "xgrammar",
        "--enable-output-logprobs",
    ]
    if sampling_backend in ("sonic", "deepinfer"):
        argv += [
            "--sampling-stream",
            "per-request",
            "--speculative-rejection-sample-method",
            "standard",
        ]
    return argv


@pytest.mark.parametrize("sampling_backend", ["greedy", "sonic", "deepinfer"])
def test_adaptive_dp_local_accepts_xgrammar_and_output_logprobs(sampling_backend):
    args = prepare_server_args(
        _adaptive_dp_local_cli(sampling_backend)
        + ["--data-parallel-size", "2", "--enable-expert-parallel"]
    )
    assert args.mapping.attn.dp_size == 2
    assert args.enable_dp_local_cuda_graph
    assert args.grammar_backend == "xgrammar"
    assert args.enable_output_logprobs


@pytest.mark.parametrize("sampling_backend", ["greedy", "sonic", "deepinfer"])
def test_adaptive_dp_local_still_rejects_cumulative_probs(sampling_backend):
    with pytest.raises(ValueError, match="adaptive verification does not support"):
        prepare_server_args(
            _adaptive_dp_local_cli(sampling_backend)
            + ["--enable-output-cumulative-probs"]
        )


@pytest.mark.parametrize("sampling_backend", ["greedy", "sonic", "deepinfer"])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("full_vocab_top_k", [0, 128])
def test_full_vocab_output_rejects_only_adaptive_dspark(
    sampling_backend, adaptive, full_vocab_top_k
):
    argv = _adaptive_dp_local_cli(sampling_backend)
    if not adaptive:
        argv.remove("--enable-dsv41-adaptive-dspark")
        argv.remove("--enable-dp-local-cuda-graph")
    argv += [
        "--full-vocab-top-k",
        str(full_vocab_top_k),
        "--logprob-order",
        "blockwise",
    ]
    if adaptive and full_vocab_top_k:
        with pytest.raises(ValueError, match="--enable-dsv41-adaptive-dspark"):
            prepare_server_args(argv)
    else:
        args = prepare_server_args(argv)
        assert args.full_vocab_top_k == full_vocab_top_k
        assert args.enable_dsv41_adaptive_dspark is adaptive


@pytest.mark.parametrize(
    "bs,capacity", [(32, 128), (32, 144), (32, 192), (16, 64), (4, 16)]
)
def test_verify_graph_token_capacity(bs, capacity):
    """Verify capture layout counts are valid and sum to capacity."""
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = False
    drafter.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cpu"
    )
    drafter.device = torch.device("cpu")
    drafter.spec_num_tokens = 6
    drafter.adaptive_min_batch_size = 1
    drafter.confidence_scores = torch.empty(1)
    drafter.verify_graph_token_step = 16
    drafter._verify_rows = torch.empty(bs * 6, dtype=torch.int64)
    drafter._verify_indptr = torch.empty(bs + 1, dtype=torch.int64)
    drafter._verify_live_rows = torch.empty(bs * 6, dtype=torch.bool)
    drafter._verify_layout_counts = None
    drafter.prepare_decode_graph_token_capture_layout(bs=bs, query_tokens=capacity)
    assert drafter._verify_indptr[bs].item() == capacity
    assert drafter._verify_live_rows[:capacity].all()
    assert all(1 <= n <= 6 for n in drafter._verify_layout_counts)
    assert capacity in drafter.decode_graph_query_capacities(bs)


@pytest.mark.parametrize("actual,padded", [(0, 32), (29, 32), (16, 16)])
def test_small_or_padded_batches_keep_full_verification(actual, padded):
    """Verify batches below min size or padded keep full verify width."""
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = False
    drafter.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cpu"
    )
    drafter.spec_num_tokens = 6
    drafter.block_size = 5
    drafter.adaptive_verify = drafter._new_adaptive_verify(
        VerifyBudgetPolicy(True, 32, 6, 0.02, reserve_padding_anchors=True)
    )
    drafter.draft_model = SimpleNamespace(mapping=_mapping(0, 1, 1))
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=actual,
        num_extends=0,
        input_num_tokens=actual * 6,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, actual, 6),
    )
    assert (
        drafter.prepare_decode_graph_token_layout(
            ctx, actual_bs=actual, padded_bs=padded
        )
        == padded * 6
    )
    drafter.adaptive_verify = None
    assert (
        drafter.prepare_decode_graph_token_layout(
            ctx, actual_bs=actual, padded_bs=padded
        )
        == padded * 6
    )


def test_fine_verify_graph_capture_plan_and_keys():
    """Verify capture plan and CUDA graph keys match fine query capacities."""
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = False
    drafter.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cpu"
    )
    drafter.device = torch.device("cpu")
    drafter.spec_num_tokens = 6
    drafter.adaptive_min_batch_size = 1
    drafter.adaptive_verify = None
    drafter.confidence_scores = torch.empty(1)
    drafter.verify_graph_token_step = 8
    runner = object.__new__(ForwardStepRunner)
    runner.dp_local_graph = False
    runner.disable = False
    runner.capture_bs = [1, 8, 16, 32]
    runner.sampling_backend = None
    runner.max_tokens_per_req = 6
    runner.drafter = drafter
    runner.attn_backend = object.__new__(AttentionBackend)
    plans = {bs: runner._cuda_graph_capture_plans(bs) for bs in runner.capture_bs}
    for bs in runner.capture_bs:
        capacities = [plan.query_tokens for plan in plans[bs]]
        assert sorted(capacities) == list(drafter.decode_graph_query_capacities(bs))
    runner.graphs = {
        plan.graph_key: object() for bs, items in plans.items() for plan in items
    }
    runner._decode_query_tokens = 152
    key = runner._cuda_graph_key(32)
    assert key == ("default:query152", 32)
    assert [
        plan.query_tokens for plan in plans[32] if plan.graph_variant == key[0]
    ] == [152]
    runner._decode_query_tokens = 192
    assert runner._cuda_graph_key(32) == ("default", 32)

    # With an uncut-enabled FlashInferSamplingBackend, dspark_uncut is captured
    # only at full query capacity; packed query steps fall back to default.
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT,
        SamplingBackendConfig,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    fi_backend = FlashInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="softmax",
            enable_packed_verify=False,
            max_bs=32,
            max_draft_tokens_per_req=6,
            max_req_pool_size=64,
            vocab_size=128,
            device=torch.device("cpu"),
        )
    )
    fi_backend.enable_dspark_uncut_graph_variant()
    fi_backend.prepare_step(
        [1],
        [1],
        [SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=1)],
        num_tokens_per_req=6,
    )
    runner.sampling_backend = fi_backend
    uncut_plans = {bs: runner._cuda_graph_capture_plans(bs) for bs in runner.capture_bs}
    for bs in runner.capture_bs:
        full_q = bs * runner.max_tokens_per_req
        assert [
            plan.query_tokens
            for plan in uncut_plans[bs]
            if plan.sampler_variant == CUDA_GRAPH_VARIANT_DSPARK_UNCUT
        ] == [full_q]
    runner.graphs = {}
    for items in uncut_plans.values():
        for plan in items:
            runner.graphs[plan.graph_key] = object()
    runner._decode_query_tokens = 152
    assert runner._cuda_graph_key(32) == ("default:query152", 32)
    runner._decode_query_tokens = 192
    assert runner._cuda_graph_key(32) == ("dspark_uncut", 32)

    # Sonic's whole-verify variant is still captured and replayed at packed
    # query capacities because decode_graph_query_variant_supported rejects only
    # dspark_uncut.
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend

    sonic = SonicSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=32,
            max_draft_tokens_per_req=6,
            max_req_pool_size=64,
            vocab_size=512,
            device="cpu",
        )
    )
    sonic.prepare_step(
        [1],
        [1],
        [SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=1)],
        num_tokens_per_req=6,
    )
    runner.sampling_backend = sonic
    sonic_plans = {bs: runner._cuda_graph_capture_plans(bs) for bs in runner.capture_bs}
    runner.graphs = {}
    for items in sonic_plans.values():
        for plan in items:
            runner.graphs[plan.graph_key] = object()
    runner._decode_query_tokens = 152
    assert runner._cuda_graph_key(32) == ("sonic_whole_verify:query152", 32)


@pytest.fixture(autouse=True)
def adaptive_test_small_batches(monkeypatch):
    # Small model fixtures exercise the adaptive path; serving defaults to 32.
    monkeypatch.setitem(global_server_args_dict, "dsv41_dspark_min_batch_size", 1)


@pytest.mark.parametrize("minimum", [0, -1, True, 1.5])
def test_invalid_adaptive_minimum_batch_size(minimum):
    args = ServerArgs(model="unused", disaggregation_mode="null")
    args.dsv41_dspark_min_batch_size = minimum
    with pytest.raises(ValueError, match="minimum batch size"):
        args.validate_dsv41_adaptive_dspark()


def test_budget_switch_validation_is_repeatable():
    args = ServerArgs.__new__(ServerArgs)
    args.enable_dsv41_adaptive_dspark = True
    args.speculative_algorithm = "DSPARK"
    args.sampling_backend = "greedy"
    args.disable_prefill_graph = True
    args.grammar_backend = "none"
    args.mapping = _mapping(0, 1, 1)
    args.validate_dsv41_adaptive_dspark()
    args.validate_dsv41_adaptive_dspark()
    assert args.enable_dsv41_adaptive_dspark is True
    assert args.dsv41_dspark_min_batch_size == 32


@pytest.mark.skipif(
    not (torch.cuda.is_available() or current_platform().is_npu),
    reason="requires device graphs",
)
@torch.inference_mode()
@pytest.mark.parametrize("backend", ["sonic", "deepinfer"])
def test_budget_allocation_graphs_are_prepared_and_reused(
    tmp_path, monkeypatch, backend
):
    """Verify budget graphs are prepared, reused, cached, and invalidated."""
    from tokenspeed_kernel.ops.attention.dsv41 import verify_layout

    device = "npu" if current_platform().is_npu else "cuda"
    if backend == "sonic" and not current_platform().is_nvidia:
        pytest.skip("Sonic requires NVIDIA CUDA")
    module = torch.get_device_module(device)
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = False
    drafter.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cpu"
    )

    tp = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    module.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    mapping = _mapping(rank, tp, tp)
    if tp > 1:
        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager,
        )

        process_group_manager.init_distributed(
            mapping,
            distributed_init_method="env://",
            backend="nccl",
            timeout=120,
            device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])),
        )
        process_group_manager.init_process_group(mapping.attn.tp_group, backend="nccl")
    drafter.draft_model = Mock(spec=ModelRunner)
    drafter.draft_model.mapping = mapping
    drafter.draft_model.monokernel = None
    drafter.tp_group = mapping.attn.tp_group
    drafter._verify_cache_initialized = True
    drafter._verify_cache = None
    drafter._cached_verify_profiles = ()
    drafter.device = device
    drafter.spec_num_tokens = 6
    drafter.block_size = 5
    drafter.adaptive_min_batch_size = 4
    drafter.adaptive_verify = drafter._new_adaptive_verify(
        VerifyBudgetPolicy(True, 4, 6, 0.02, reserve_padding_anchors=True)
    )
    monkeypatch.setitem(global_server_args_dict, "sampling_backend", backend)
    drafter.confidence_scores = torch.full((4, 5), torch.inf, device=device)
    drafter.input_buffers = InputBuffers(4, 24, 0, device=device)
    drafter.input_buffers.req_pool_indices_buf[:4].copy_(torch.arange(4, device=device))
    drafter.verify_graph_token_step = 4
    drafter._verify_rows = torch.empty(24, dtype=torch.int64, device=device)
    drafter._verify_indptr = torch.empty(5, dtype=torch.int64, device=device)
    drafter._verify_live_rows = torch.empty(24, dtype=torch.bool, device=device)
    drafter._verify_layout_counts = None
    drafter._verify_budget_graphs = {}
    drafter._verify_budget_buffers = {}
    drafter._verify_budget_counts = {}
    drafter._verify_budget_context_bounds = None
    stream = module.Stream()
    pool = module.graph_pool_handle()
    drafter.capture_round_graphs(2, stream=stream, pool=pool)
    assert not drafter._verify_budget_graphs
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    graphs = dict(drafter._verify_budget_graphs)
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    assert drafter._verify_budget_graphs == graphs
    oversized_bs = dsv41.VERIFY_LAYOUT_MAX_TOKENS // drafter.spec_num_tokens + 1
    drafter.capture_round_graphs(oversized_bs, stream=stream, pool=pool)
    assert oversized_bs not in drafter._verify_budget_buffers
    assert drafter.decode_graph_query_capacities(oversized_bs) == (
        oversized_bs * drafter.spec_num_tokens,
    )
    assert drafter._verify_budget_graphs == graphs
    scores = torch.randn(4, 5, device=device)
    for capacity in (20, 4, 12, 8, 16, 12):
        scores.neg_()
        drafter.prepare_verify_budget_layout(
            scores, batch_size=4, query_capacity=capacity
        )
        rows = torch.empty(capacity, dtype=torch.int64, device=device)
        indptr = torch.empty(5, dtype=torch.int64, device=device)
        counts = torch.empty(4, dtype=torch.int64, device=device)
        valid = torch.empty((), dtype=torch.bool, device=device)
        verify_layout(
            scores,
            query_capacity=capacity,
            rows_out=rows,
            indptr_out=indptr,
            counts_out=counts,
            valid_out=valid,
            latest_scores=None,
            request_slots=None,
            active_count=None,
        )
        torch.testing.assert_close(
            drafter._verify_rows[:capacity], rows, atol=0, rtol=0
        )
        torch.testing.assert_close(drafter._verify_indptr, indptr, atol=0, rtol=0)
        assert drafter._verify_live_rows[:capacity].tolist() == [True] * capacity
    drafter.prepare_verify_budget_layout(
        scores, batch_size=4, query_capacity=12, actual_bs=2
    )
    expected_live = torch.arange(12, device=device) < drafter._verify_indptr[2]
    assert torch.equal(drafter._verify_live_rows[:12], expected_live)
    assert drafter._prepare_calibrated_budget(actual_bs=4, padded_bs=4) == 24
    profile = VerifyCalibration(4, 100, 200, 6, 10.0, ((12, 1.0),), 3)
    drafter.install_verify_calibration((profile,), policy_ms=0.0)
    assert drafter._prepare_calibrated_budget(actual_bs=4, padded_bs=4) == 24
    ids, slots = ["a", "b", "c", "d"], [0, 1, 2, 3]
    drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    drafter.adaptive_verify.feedback.publish(
        drafter.adaptive_verify.feedback.snapshot(),
        [[0.0 if rank == 0 else -1000.0] * 5] * 4,
        context_lengths=[120 if rank == 0 else 10000] * 4,
    )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    assert drafter._prepare_calibrated_budget(actual_bs=4, padded_bs=4) == 12
    assert drafter._verify_indptr.tolist() == [0, 3, 6, 9, 12]
    if backend == "deepinfer":
        # Same delayed budget, new proposals. Rank the cumulative probabilities
        # of the current slot owners, breaking equal scores in request order.
        drafter.confidence_scores.zero_()
        drafter.confidence_scores[2].fill_(30)
        for order, expected in [
            ([0, 1, 2, 3], [0, 2, 4, 10, 12]),
            ([2, 1, 0, 3], [0, 6, 8, 10, 12]),
        ]:
            drafter.input_buffers.req_pool_indices_buf[:4].copy_(
                torch.tensor(order, device=device)
            )
            assert drafter._prepare_calibrated_budget(actual_bs=4, padded_bs=4) == 12
            assert drafter._verify_indptr.tolist() == expected
        drafter.confidence_scores.fill_(torch.inf)
    assert drafter._verify_budget_buffers[4].valid.item()
    assert drafter._prepare_calibrated_budget(actual_bs=4, padded_bs=8) == 48
    profile = VerifyCalibration(4, 100, 125, 6, 10.0, ((12, 1.0),), 3)
    drafter.install_verify_calibration((profile,), policy_ms=0.0)
    assert drafter._prepare_calibrated_budget(actual_bs=4, padded_bs=4) == 24
    drafter.input_buffers = InputBuffers(4, 24, 0, device=device)
    drafter.input_buffers.req_pool_indices_buf[:4].copy_(torch.arange(4, device=device))
    drafter.input_buffers.seq_lens_buf[:4].fill_(120)
    drafter.confidence_scores = torch.zeros((4, 5), device=device)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=4,
        num_extends=0,
        input_num_tokens=24,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 4, 6),
    )
    assert (
        drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4) == 24
    )
    drafter.confidence_scores.add_(1)
    drafter.finish_round(ctx, graph_bs=4)
    module.synchronize()
    drafter._poll_verify_feedback()
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    assert drafter.adaptive_verify.feedback.scores() == ((1.0,) * 5,) * 4
    # N-2 feedback bounds include two possible full-width decode advances.
    assert drafter.adaptive_verify.feedback.context_bounds() == (120, 132)
    # Padded rounds do not publish feedback for an exact-BS allocation.
    assert (
        drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=8) == 48
    )
    drafter.finish_round(ctx, graph_bs=8)
    assert not drafter.adaptive_verify.pending
    # Startup-installed costs survive cache reload; no request-side profiling.
    automatic = VerifyCalibration(
        4,
        1,
        16384,
        6,
        24.0,
        tuple((q, float(q)) for q in (4, 8, 12, 16, 20)),
        8,
    )
    drafter.install_verify_calibration((automatic,), policy_ms=0.0)
    drafter._save_verify_calibration()
    # Rebuilding graphs invalidates already queued score feedback.
    drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4)
    drafter.finish_round(ctx, graph_bs=4)
    old_snapshot = drafter.adaptive_verify.feedback.snapshot()
    drafter.release_round_graphs()
    module.synchronize()
    drafter._poll_verify_feedback()
    assert drafter.adaptive_verify.feedback.snapshot() == ()
    drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    drafter.adaptive_verify.feedback.publish(
        old_snapshot, [[0.0] * 5] * 4, context_lengths=[120] * 4
    )
    for _ in range(2):
        drafter.adaptive_verify.feedback.prepare(ids, slots, num_extends=0)
    assert drafter.adaptive_verify.feedback.scores() is None
    assert drafter.adaptive_verify.feedback.context_bounds() is None
    assert not drafter._verify_budget_graphs
    assert not drafter._verify_budget_buffers
    with pytest.raises(ValueError, match="not prepared"):
        drafter.prepare_verify_budget_layout(scores, batch_size=4, query_capacity=12)

    # Re-capture restores completed regions without recalibration.
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    assert drafter.adaptive_verify.costs.profiles("default") == (automatic,)

    if device == "npu":
        # ACL graphs recapture verified in-memory costs without a CUDA cache.
        return

    from transformers import PretrainedConfig

    from tokenspeed.runtime.utils.server_args import prepare_server_args

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    runner = Mock(spec=ModelRunner)
    runner.server_args = prepare_server_args(["--model", str(tmp_path / "checkpoint")])
    runner.model_config = Mock(spec=ModelConfig)
    runner.model_config.hf_config = PretrainedConfig(hidden_size=128)
    drafter.draft_model_runner = runner
    drafter._verify_cache_initialized = False
    drafter._initialize_verify_cache()
    if rank == 0:
        assert drafter._verify_cache is not None
    drafter._save_verify_calibration()
    drafter._cached_verify_profiles = ()
    drafter._verify_cache_initialized = False
    drafter._restore_verify_calibration(4)
    assert drafter.adaptive_verify.costs.profiles("default") == (automatic,)
    drafter.on_target_weights_updated()
    assert not drafter.adaptive_verify.costs.profiles("default")
    assert not drafter._cached_verify_profiles
    assert drafter._verify_cache is None

    if tp > 1:
        torch.distributed.destroy_process_group()


def test_sonic_dspark_server_args_allow_fixed_width_sampled_verification():
    for extra in (
        [],
        [
            "--speculative-config",
            '{"method": "dspark", "num_speculative_tokens": 4}',
        ],
        [
            "--moe-backend",
            "mega_moe",
            "--enable-dp-local-cuda-graph",
        ],
    ):
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--speculative-algorithm",
                "DSPARK",
                "--speculative-num-steps",
                "4",
                "--speculative-num-draft-tokens",
                "5",
                "--sampling-backend",
                "sonic",
                "--data-parallel-size",
                "16",
                "--enable-expert-parallel",
                "--disaggregation-mode",
                "decode",
                *extra,
            ]
        )
        assert args.enable_dsv41_adaptive_dspark is False
        assert args.sampling_backend == "sonic"
        assert args.mapping.attn.dp_size == 16
        assert args.mapping.attn.tp_size == 1
        assert args.enable_dp_local_cuda_graph is (
            "--enable-dp-local-cuda-graph" in extra
        )


@pytest.mark.parametrize(
    "head_tp,backend,extra,expected",
    [
        (1, "flashinfer", [], None),
        (2, "flashinfer", [], (120, 100)),
        (1, "sonic", [], None),
        (2, "sonic", [], (120, 100)),
        (4, "sonic", [], (120, 100)),
        (8, "sonic", [], (120, 100)),
        (16, "sonic", [], (120, 100)),
        (4, "greedy", [], (0, 100)),
        (4, "greedy", ["--enable-output-logprobs"], (120, 100)),
        (4, "greedy", ["--grammar-backend", "xgrammar"], (120, 100)),
        (4, "sonic", ["--enforce-eager"], None),
        (4, "sonic", ["--disaggregation-mode", "prefill"], None),
    ],
)
def test_only_native_v41_prepares_coordinated_sharded_projections(
    head_tp, backend, extra, expected
):
    if backend in ("sonic", "flashinfer") and not current_platform().is_nvidia:
        pytest.skip(f"{backend} requires NVIDIA CUDA")
    from tokenspeed.runtime.models.kimi_k3_dspark import K3DSparkModel

    args = prepare_server_args(
        [
            "--model",
            "x",
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-num-steps",
            "5",
            "--speculative-num-draft-tokens",
            "6",
            "--lm-head-tp-size",
            str(head_tp),
            "--sampling-backend",
            backend,
            "--attn-tp-size",
            "1",
            "--data-parallel-size",
            "16",
            "--ep-size",
            "16",
            "--moe-backend",
            "mega_moe",
            "--max-num-seqs",
            "320",
            "--max-cudagraph-capture-size",
            "20",
            "--cudagraph-capture-sizes",
            "1",
            "4",
            "20",
            *extra,
        ]
    )
    for model_cls, capacities in (
        (DeepseekV41ForCausalLMDSpark, expected),
        (K3DSparkModel, None),
    ):
        model = model_cls.__new__(model_cls)
        nn.Module.__init__(model)
        drafter = get_drafter_impl(args.speculative_algorithm, model)
        assert drafter.decode_projection_capacities(args) == capacities


def _dp_local_sampled_dspark_cli(*extra: str) -> list[str]:
    """A DEP16 sampled DSpark decode launch with DP-local CUDA graphs."""
    return [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-num-steps",
        "4",
        "--speculative-num-draft-tokens",
        "5",
        "--data-parallel-size",
        "16",
        "--enable-expert-parallel",
        "--disaggregation-mode",
        "decode",
        "--moe-backend",
        "mega_moe",
        "--enable-dp-local-cuda-graph",
        *extra,
    ]


@pytest.mark.parametrize(
    "extra,error",
    [
        # The native V4.1 drafter records no proposals for triton.
        (
            [
                "--sampling-backend",
                "triton",
                "--speculative-rejection-sample-method",
                "block",
            ],
            "DP-local CUDA graphs require deepinfer, greedy or sonic",
        ),
        # The packed adaptive verifier has the token-wise rule only.
        (
            [
                "--sampling-backend",
                "sonic",
                "--speculative-rejection-sample-method",
                "block",
                "--enable-dsv41-adaptive-dspark",
                "--sampling-stream",
                "per-request",
                "--disable-prefill-graph",
            ],
            "with sampled drafts requires.*flashinfer sampling backend",
        ),
        # Adaptive verification requires real acceptance, not synthetic.
        (
            [
                "--sampling-backend",
                "sonic",
                "--synthetic-acceptance-length",
                "3.51",
                "--enable-dsv41-adaptive-dspark",
                "--sampling-stream",
                "per-request",
                "--disable-prefill-graph",
            ],
            "adaptive verification requires real acceptance",
        ),
    ],
)
def test_dp_local_graphs_refuse_unsupported_v41_backends(extra, error):
    """DP-local graphs refuse sampled verifiers with no V4.1 DSpark path."""
    with pytest.raises(ValueError, match=error):
        prepare_server_args(_dp_local_sampled_dspark_cli(*extra))


@pytest.mark.parametrize("adaptive", [False, True])
def test_dp_local_graphs_accept_deepinfer_dspark(adaptive):
    extra = [
        "--sampling-backend",
        "deepinfer",
        "--sampling-stream",
        "per-request",
        "--speculative-rejection-sample-method",
        "standard",
    ]
    if adaptive:
        extra += ["--enable-dsv41-adaptive-dspark", "--disable-prefill-graph"]
    args = prepare_server_args(_dp_local_sampled_dspark_cli(*extra))
    assert args.sampling_backend == "deepinfer"
    assert args.enable_dp_local_cuda_graph
    assert args.enable_dsv41_adaptive_dspark is adaptive


def test_bind_sampling_backend_contracts_for_sonic():
    from unittest.mock import patch

    from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
    from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend

    vocab, pool, width = 512, 6, 5
    states = RuntimeStates(pool, vocab, vocab, width, device="cpu")
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)

    def _drafter(*, adaptive: bool, attn_tp: int = 1, runtime_states=states):
        drafter = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
        drafter.device = torch.device("cpu")
        drafter.vocab_size = vocab
        drafter.spec_num_tokens = width
        drafter.spec_num_steps = width - 1
        drafter.runtime_states = runtime_states
        drafter.input_buffers = InputBuffers(4, 4 * width, pool, device="cpu")
        drafter.draft_model = SimpleNamespace(
            mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=attn_tp))
        )
        drafter.model = SimpleNamespace(
            markov_embedding=SimpleNamespace(
                embedding_dim=8, weight=SimpleNamespace(dtype=torch.bfloat16)
            ),
            markov_projection=SimpleNamespace(
                num_embeddings_per_partition=vocab, tp_size=1
            ),
        )
        drafter.block_size = width - 1
        drafter.adaptive_verify = (
            drafter._new_adaptive_verify(
                VerifyBudgetPolicy(True, 1, width, 0.02, reserve_padding_anchors=True)
            )
            if adaptive
            else None
        )
        drafter.candidates = None
        drafter.partials = None
        drafter._sampled_workspace = None
        return drafter

    sonic_cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=4,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device="cpu",
    )
    sonic = SonicSamplingBackend(sonic_cfg)
    bound = _drafter(adaptive=False)
    bound.bind_sampling_backend(sonic)
    assert bound._sampled_workspace is not None

    with pytest.raises(ValueError, match="adaptive.*attention TP1"):
        _drafter(adaptive=True, attn_tp=2).bind_sampling_backend(sonic)
    adaptive = _drafter(adaptive=True)
    adaptive.bind_sampling_backend(sonic)
    assert adaptive._sampled_workspace is not None

    with patch.object(
        torch.cuda,
        "get_device_properties",
        return_value=SimpleNamespace(multi_processor_count=4),
    ):
        triton_backend = TritonSamplingBackend(sonic_cfg)
    with pytest.raises(ValueError, match="flashinfer, sonic or deepinfer"):
        _drafter(adaptive=False).bind_sampling_backend(triton_backend)

    unallocated_states = RuntimeStates(pool, vocab, vocab, width, device="cpu")
    with pytest.raises(ValueError, match="requires dense draft_probs"):
        _drafter(
            adaptive=False, runtime_states=unallocated_states
        ).bind_sampling_backend(triton_backend)

    greedy = GreedySamplingBackend(sonic_cfg)
    point_states = RuntimeStates(pool, vocab, vocab, width, device="cpu")
    point_states.init_point_proposals(width)
    greedy_drafter = _drafter(adaptive=False, runtime_states=point_states)
    greedy_drafter.bind_sampling_backend(greedy)
    assert greedy_drafter.candidates is not None
    assert greedy_drafter._sampled_workspace is None

    with pytest.raises(ValueError, match="point proposals or dense draft_probs"):
        _drafter(
            adaptive=False, runtime_states=unallocated_states
        ).bind_sampling_backend(greedy)

    # Binding FlashInfer when the fused Top-K/Top-P workspace is unavailable
    # (CPU or small vocab) must not enable the dspark_uncut graph variant.
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    fi_cpu = FlashInferSamplingBackend(sonic_cfg)
    assert fi_cpu.dspark_topk_topp_workspace_size(4, vocab) == 0
    _drafter(adaptive=False).bind_sampling_backend(fi_cpu)
    assert CUDA_GRAPH_VARIANT_DSPARK_UNCUT not in fi_cpu.cuda_graph_capture_variants(
        width
    )
    fi_cpu.prepare_step(
        [1],
        [1],
        [SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=1)],
        num_tokens_per_req=width,
    )
    assert not fi_cpu.dspark_batch_all_uncut()

    local_mass_states = RuntimeStates(pool, vocab, vocab, width, device="cpu")
    local_mass_states.local_draft_mass = lambda rows, tokens: torch.ones_like(
        tokens, dtype=torch.float32
    )
    local_mass_states.init_draft_sample_ids(width)
    with pytest.raises(ValueError, match="local_draft_mass"):
        _drafter(
            adaptive=False, runtime_states=local_mass_states
        ).bind_sampling_backend(sonic)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_bind_sampling_backend_enables_uncut_variant_with_fused_workspace():
    """Verify bind_sampling_backend gates dspark_uncut on fused filter."""
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT,
        SamplingBackendConfig,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    vocab, pool, width = 1024, 6, 5
    device = torch.device("cuda:0")
    states = RuntimeStates(pool, vocab, vocab, width, device=device)
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)

    drafter = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
    drafter.device = device
    drafter.vocab_size = vocab
    drafter.spec_num_tokens = width
    drafter.spec_num_steps = width - 1
    drafter.runtime_states = states
    drafter.input_buffers = InputBuffers(4, 4 * width, pool, device=device)
    drafter.draft_model = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1))
    )
    drafter.model = SimpleNamespace(
        markov_embedding=SimpleNamespace(
            embedding_dim=8, weight=SimpleNamespace(dtype=torch.bfloat16)
        ),
        markov_projection=SimpleNamespace(
            num_embeddings_per_partition=vocab, tp_size=1
        ),
    )
    drafter.block_size = width - 1
    drafter.adaptive_verify = None
    drafter.candidates = None
    drafter.partials = None
    drafter._sampled_workspace = None

    fi_cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="softmax",
        enable_packed_verify=False,
        max_bs=4,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device=device,
    )
    fi_cuda = FlashInferSamplingBackend(fi_cfg)
    has_fused_ws = fi_cuda.dspark_topk_topp_workspace_size(4, vocab) > 0
    drafter.bind_sampling_backend(fi_cuda)
    assert (
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT in fi_cuda.cuda_graph_capture_variants(width)
    ) == has_fused_ws
    fi_cuda.prepare_step(
        [1],
        [1],
        [SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=1)],
        num_tokens_per_req=width,
    )
    assert fi_cuda.dspark_batch_all_uncut() == has_fused_ws


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="requires NVIDIA CUDA",
)
@torch.inference_mode()
def test_flashinfer_verify_uncut_variant_matches_default_on_gpu():
    """Verify uncut FlashInfer verify matches default eagerly and in graphs."""
    from tokenspeed_kernel.ops.sampling.flashinfer import (
        verify_softmax_deferred_supports,
    )

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DEFAULT,
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT,
        SamplingBackendConfig,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    device = torch.device("cuda:0")
    bs, width, pool, vocab = 4, 5, 8, 129280
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=bs,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device=device,
    )
    ref_backend = FlashInferSamplingBackend(cfg)
    uncut_backend = FlashInferSamplingBackend(cfg)
    uncut_backend.enable_dspark_uncut_graph_variant()

    torch.manual_seed(73)
    logits = torch.randn((bs * width, vocab), dtype=torch.bfloat16, device=device)
    if not uncut_backend._uses_fused_filter(logits):
        pytest.skip("fused Top-K/Top-P filter unavailable")
    assert verify_softmax_deferred_supports(logits)
    candidates = torch.randint(0, vocab, (bs, width), dtype=torch.int32, device=device)
    draft_probs = torch.softmax(
        torch.randn((pool + 1, width, vocab), dtype=torch.float32, device=device),
        dim=-1,
    )
    req_pool_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
    valid_cache_lengths = torch.full((pool + 1,), 16, dtype=torch.int32, device=device)
    sampling_info = SamplingBatchInfo(
        req_pool_indices=req_pool_indices,
        valid_cache_lengths=valid_cache_lengths,
        draft_probs=draft_probs,
        vocab_size=vocab,
        device=device,
    )
    logits_output = LogitsProcessorOutput(next_token_logits=logits)
    params = [
        SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=11),
        SamplingParams(temperature=0.0, seed=12),
        SamplingParams(temperature=1.1, top_k=-1, top_p=1.0, seed=13),
        SamplingParams(temperature=0.6, top_k=-1, top_p=1.0, seed=14),
    ]

    # Eager parity: both backends see identical inputs and coins.
    ref_backend.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], params, width)
    uncut_backend.prepare_step([1, 2, 3, 4], [1, 2, 3, 4], params, width)
    assert uncut_backend.dspark_batch_all_uncut()
    assert not ref_backend.dspark_batch_all_uncut()

    ref_tokens, ref_acc = ref_backend.verify(
        logits_output, sampling_info, candidates, tree=None
    )
    uncut_tokens, uncut_acc = uncut_backend.verify(
        logits_output, sampling_info, candidates, tree=None
    )
    torch.testing.assert_close(uncut_tokens, ref_tokens, rtol=0, atol=0)
    torch.testing.assert_close(uncut_acc, ref_acc, rtol=0, atol=0)

    # CUDA graph capture and replay parity on identical inputs and coins.
    g_logits = logits.clone()
    g_candidates = candidates.clone()
    g_out_logits = LogitsProcessorOutput(next_token_logits=g_logits)

    ref_backend.prepare_capture_variant(bs, width, CUDA_GRAPH_VARIANT_DEFAULT)
    uncut_backend.prepare_capture_variant(bs, width, CUDA_GRAPH_VARIANT_DSPARK_UNCUT)
    assert uncut_backend.dspark_batch_all_uncut()
    ref_graph = torch.cuda.CUDAGraph()
    uncut_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ref_graph):
        g_ref_tokens, g_ref_acc = ref_backend.verify(
            g_out_logits, sampling_info, g_candidates, tree=None
        )
    with torch.cuda.graph(uncut_graph):
        g_uncut_tokens, g_uncut_acc = uncut_backend.verify(
            g_out_logits, sampling_info, g_candidates, tree=None
        )
    ref_backend.reset_capture_state()
    uncut_backend.reset_capture_state()

    ref_backend.prepare_step([11, 12, 13, 14], [1, 2, 3, 4], params, width)
    uncut_backend.prepare_step([11, 12, 13, 14], [1, 2, 3, 4], params, width)
    assert uncut_backend.cuda_graph_replay_variant(width) == (
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT
    )
    # Poison uncut output views before replay so missing graph writes fail.
    g_uncut_tokens[::width].fill_(-1)
    g_uncut_acc.fill_(-1)
    ref_graph.replay()
    uncut_graph.replay()
    torch.testing.assert_close(g_uncut_tokens, g_ref_tokens, rtol=0, atol=0)
    torch.testing.assert_close(g_uncut_acc, g_ref_acc, rtol=0, atol=0)
    ref_graph.reset()
    uncut_graph.reset()


def _sampled_v41_draft_model(monkeypatch, rejection_method: str, *, adaptive: bool):
    """A small native V4.1 DSpark draft model with random Markov weights.

    Args:
        monkeypatch: Pytest fixture scoping the server-args overrides.
        rejection_method: The server's speculative rejection method.
        adaptive: Whether the verifier packs variable-length queries.

    Returns:
        ``(config, adapter)``: the draft text config and the loaded model.
    """
    torch.manual_seed(19)
    config = _draft_config()
    config.vocab_size = 1024
    config.hidden_size = 256
    config.moe_intermediate_size = 256
    config.head_dim = 512
    config.qk_rope_head_dim = 64
    config.q_lora_rank = 128
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    monkeypatch.setitem(
        global_server_args_dict, "enable_dsv41_adaptive_dspark", adaptive
    )
    monkeypatch.setitem(global_server_args_dict, "dsv41_dspark_min_batch_size", 1)
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", rejection_method
    )
    with torch.device("cuda:0"):
        adapter = DeepseekV41ForCausalLMDSpark(
            SimpleNamespace(text_config=config), _mapping(0, 1, 1), _quant()
        )
    adapter.load_weights(_draft_checkpoint(adapter.model).items())
    adapter.set_embed_and_head(
        *(
            nn.Parameter(torch.full_like(p, 0.1, dtype=torch.bfloat16))
            for p in (adapter.model.embed_tokens.weight, adapter.lm_head.weight)
        )
    )
    model = adapter.model
    for module in model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
        elif isinstance(module, MoELayer):
            module.process_weights_after_loading(module)
    for weight in (
        model.markov_embedding.weight,
        model.markov_projection.weight,
    ):
        weight.copy_(torch.randn_like(weight, dtype=torch.float32).to(weight.dtype))
    return config, adapter


@dataclass(frozen=True)
class _DraftRound:
    """One decode round of sampled V4.1 drafting, replayable in any order.

    Attributes:
        drafter: The drafter under test, bound to its verifier.
        windows: ``[stages, pages, 64, 512]`` BF16 draft window cache.
        hidden: ``[rows, width, hidden_width]`` BF16 target hidden captures.
        tokens: ``[rows, width]`` int32 verified tokens per request.
        starts: Each request's first verify position.
        accepts: Each request's accepted length.
    """

    drafter: DeepseekV41DSpark
    windows: torch.Tensor
    hidden: torch.Tensor
    tokens: torch.Tensor
    starts: tuple[int, ...]
    accepts: tuple[int, ...]

    def prepare(self, order: list[int], *, state_write_slots=None) -> tuple:
        """Stage the round's requests in ``order`` into the drafter buffers.

        Args:
            order: Request indices in batch order; request ``i`` owns slot
                ``i + 1``.
            state_write_slots: Optional destination slot per row; None writes
                each request's own slot.

        Returns:
            ``drafter.run``'s ``(base_ctx, logits_output, output_tokens,
            accept_lengths)`` arguments.
        """
        rows, width = self.tokens.shape
        positions = torch.cat(
            [
                torch.arange(self.starts[i], self.starts[i] + width, device="cuda:0")
                for i in order
            ]
        )
        meta = SimpleNamespace(
            positions=positions,
            swa_write_slots=_paged_slots(positions, 64),
            request_indices=torch.arange(rows, device="cuda:0").repeat_interleave(
                width
            ),
        )
        backend = SimpleNamespace(
            query_metadata=lambda mode: meta,
            decoder_view=lambda: V41DecoderView(meta, None, (), None, None),
            window_slots=lambda group, start_pos, requests: (
                _history_slots(start_pos, 128, 64),
                None,
            ),
        )
        ctx = _ctx(None, rows * width, ForwardMode.DECODE)
        ctx.bs, ctx.num_extends = rows, 0
        ctx.output_layout = ForwardOutputLayout(0, 0, rows, width)
        ctx.attn_backend = backend
        ctx.token_to_kv_pool = SimpleNamespace(
            dspark_kv=lambda stage: self.windows[stage]
        )
        slots = torch.tensor([i + 1 for i in order], device="cuda:0")
        write_slots = (
            slots
            if state_write_slots is None
            else torch.tensor(state_write_slots, device="cuda:0")
        )
        buffers = self.drafter.input_buffers
        buffers.req_pool_indices_buf[:rows].copy_(slots)
        buffers.state_write_req_pool_indices_buf[:rows].copy_(write_slots)
        return (
            ctx,
            SimpleNamespace(
                hidden_states=self.hidden[order].reshape(-1, self.hidden.shape[-1])
            ),
            self.tokens[order].reshape(-1),
            torch.tensor(
                [self.accepts[i] for i in order], device="cuda:0", dtype=torch.int32
            ),
        )

    def run_prepared(self, prepared: tuple) -> torch.Tensor:
        """Draft from staged inputs over a cleared window cache.

        Returns:
            The drafter's ``[rows, width]`` int32 next-round tokens.
        """
        ctx, logits_output, output_tokens, accept_lengths = prepared
        self.windows.zero_()
        return self.drafter.run(
            base_ctx=ctx,
            logits_output=logits_output,
            output_tokens=output_tokens,
            accept_lengths=accept_lengths,
        )

    def run(self, order: list[int], *, state_write_slots=None) -> torch.Tensor:
        """Stage and draft the round's requests in ``order``.

        Returns:
            The drafter's ``[rows, width]`` int32 next-round tokens.
        """
        return self.run_prepared(
            self.prepare(order, state_write_slots=state_write_slots)
        )


def _sampled_draft_round(
    monkeypatch,
    sampling_backend: str,
    rejection_method: str,
    synthetic_acceptance_length: float | None,
    *,
    adaptive: bool,
) -> tuple[_DraftRound, SamplingBackend]:
    monkeypatch.setitem(global_server_args_dict, "sampling_backend", sampling_backend)
    config, adapter = _sampled_v41_draft_model(
        monkeypatch, rejection_method, adaptive=adaptive
    )
    drafter, sampler = _make_forward_drafter(
        adapter,
        sampling_backend,
        synthetic_acceptance_length=synthetic_acceptance_length,
    )
    rows, width = drafter.next_tokens_buf.shape
    return (
        _DraftRound(
            drafter=drafter,
            windows=torch.zeros(3, 8, 64, 512, dtype=torch.bfloat16, device="cuda:0"),
            hidden=torch.randn(
                rows, width, drafter.hidden_width, dtype=torch.bfloat16, device="cuda:0"
            ),
            tokens=torch.randint(
                0, config.vocab_size, (rows, width), device="cuda:0"
            ).to(torch.int32),
            starts=(300, 40, 380),
            accepts=(4, 1, 6),
        ),
        sampler,
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="sampled V4.1 DSpark verifiers require NVIDIA CUDA",
)
@pytest.mark.parametrize("sampling_backend", ["sonic", "deepinfer"])
@torch.inference_mode()
def test_prefill_first_block_survives_pd(monkeypatch, sampling_backend):
    from test.runtime.test_deepseek_v41_cache import _extend, _tables, _verify_backend
    from test.runtime.test_deepseek_v41_inputs import _op, _state

    from tokenspeed.runtime.engine.result_buffers import (
        completed_result,
        unpack_draft_probs,
    )
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.types import ModelExecutionResult
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput

    draft, verifier = _sampled_draft_round(
        monkeypatch, sampling_backend, "standard", None, adaptive=False
    )
    drafter, buffers = draft.drafter, draft.drafter.input_buffers
    source = drafter.runtime_states
    vocab, width = source.vocab_size, drafter.spec_num_tokens
    device = draft.tokens.device
    prefill_sampler = _make_forward_sampler(
        sampling_backend,
        width=1,
        vocab=vocab,
        synthetic_acceptance_length=None,
    )
    drafter.bind_sampling_backend(prefill_sampler)
    backend = _verify_backend("cuda:0", 2, width)
    tables = _tables("cuda:0")
    ctx = _ctx(backend, 137, ForwardMode.EXTEND)
    ctx.bs = ctx.num_extends = 2
    ctx.output_layout = ForwardOutputLayout(2, 1, 0, width)
    ctx.token_to_kv_pool = SimpleNamespace(dspark_kv=lambda stage: draft.windows[stage])
    slots = torch.tensor([1, 2], device=device)
    buffers.req_pool_indices_buf[:2].copy_(slots)
    buffers.state_write_req_pool_indices_buf[:2].copy_(slots)
    # The first prompt completes after a prefix hit. Only its last 128 rows
    # enter the draft window. The second prompt has no sampled token yet.
    _extend(backend, tables, [130, 7], [64, 0], [0, 0], [194, 25])
    view = backend.decoder_view()
    hidden = torch.randn(
        view.metadata.positions.numel(),
        drafter.hidden_width,
        device=device,
        dtype=torch.bfloat16,
    )
    source.draft_probs[2].fill_(-7)
    drafter.next_tokens_buf[1].fill_(-1)
    tokens = drafter.run(
        ctx,
        LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden),
        torch.tensor([17], dtype=torch.int32, device=device),
        torch.tensor([1, 0], dtype=torch.int32, device=device),
    )
    assert tokens[0, 0] == 17
    assert (tokens[1] == -1).all()
    assert (source.draft_probs[2] == -7).all()
    assert (source.draft_sample_ids[2] == -1).all()
    source.publish_draft_window(
        slots[:1], tokens[:1], proposed=drafter.proposes_on_prefill
    )
    q = source.bootstrap_draft_probs(slots[:1])
    torch.testing.assert_close(q.sum(-1), torch.ones(1, width - 1, device=device))
    exported = completed_result(
        ModelExecutionResult(
            output_tokens=tokens[:1, 0].cpu(),
            output_lengths=torch.ones(1, dtype=torch.int32),
            next_input_ids=tokens[:1].cpu(),
            bootstrap_draft_probs=([0], q.cpu()),
        ),
        serving_compiles=None,
        grammar_terminated_at=None,
    )

    dest = RuntimeStates(8, vocab, vocab, width, device=device)
    dest.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    dest.valid_cache_lengths[1] = 194
    dest.write_remote_spec_candidate_ids(
        1, exported[4][0], unpack_draft_probs(exported[10][0])
    )
    op = _op({"a": _state([1] * 194, [17])}, ["a"], [1], [width], [], [], [17])
    invalid = buffers.load_round_inputs(op, dest, width, [17], ngram_inputs=None)
    assert not invalid.any()
    assert not buffers.force_single_token_verify_buf[0]
    candidates = buffers.input_ids_buf[:width].view(1, width)
    assert torch.equal(candidates, tokens[:1])
    _check_markov_verification(verifier, dest, slots[:1], candidates, adaptive=False)

    if sampling_backend == "deepinfer":
        assert source.validate_local_drafts
        # An ordinary local round has no explicit handoff ID. Its independent
        # draw record and selected probability must still be checked.
        for corrupt in ("id", "mass"):
            source.record_draft_samples(slots[:1], tokens[:1, 1:], step=0)
            source.publish_draft_window(slots[:1], tokens[:1], proposed=True)
            if corrupt == "id":
                source.draft_sample_ids[1, 0] = -1
            else:
                source.draft_probs[1, 0].zero_()
            invalid = buffers.load_round_inputs(
                op, source, width, None, ngram_inputs=None
            )
            assert invalid.tolist() == [True]


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="sampled V4.1 DSpark verifiers require NVIDIA CUDA",
)
@pytest.mark.parametrize(
    "sampling_backend,rejection_method,synthetic_acceptance_length,adaptive",
    [
        ("sonic", "standard", None, False),
        ("sonic", "standard", None, True),
        ("sonic", "synthetic", 3.51, False),
        ("deepinfer", "standard", None, False),
        ("deepinfer", "standard", None, True),
    ],
)
@torch.inference_mode()
def test_dspark_markov_draws_and_verification_replay(
    monkeypatch,
    sampling_backend,
    rejection_method,
    synthetic_acceptance_length,
    adaptive,
):
    """Check the Markov draws, their write slots and standard verification on replay."""
    draft_round, sampler = _sampled_draft_round(
        monkeypatch,
        sampling_backend,
        rejection_method,
        synthetic_acceptance_length,
        adaptive=adaptive,
    )
    drafter = draft_round.drafter
    assert (drafter.adaptive_verify is not None) == adaptive
    assert drafter._sampled_workspace is not None
    states = drafter.runtime_states
    rows, block = 3, drafter.block_size

    forward = draft_round.run([0, 1, 2]).clone()
    proposal_laws = states.draft_probs[1:4, :block].clone()
    torch.testing.assert_close(
        proposal_laws.sum(-1), torch.ones(rows, block, device="cuda:0")
    )
    assert (proposal_laws.gather(-1, forward[:, 1:, None].long()) > 0).all()

    capture_inputs = draft_round.prepare([0, 1, 2])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        draft_round.run_prepared(capture_inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = draft_round.run_prepared(capture_inputs)
    states.draft_probs[1:4, :block].zero_()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(captured, forward, rtol=0, atol=0)
    torch.testing.assert_close(
        states.draft_probs[1:4, :block], proposal_laws, rtol=0, atol=0
    )
    stream.synchronize()
    graph.reset()

    slots = torch.tensor([1, 2, 3], device="cuda")
    assert not states.invalid_draft_rows(slots, forward[:, 1:]).any()
    if rejection_method == "standard":
        _check_markov_verification(sampler, states, slots, forward, adaptive=adaptive)

    rotated = draft_round.run([2, 0, 1])
    torch.testing.assert_close(rotated, forward[[2, 0, 1]], rtol=0, atol=0)
    states.draft_probs[1].fill_(-17)
    masked = draft_round.run([0, 1, 2], state_write_slots=[0, 2, 3])
    torch.testing.assert_close(masked, forward, rtol=0, atol=0)
    assert (states.draft_probs[1] == -17).all()
    torch.testing.assert_close(
        states.draft_probs[0, :block], proposal_laws[0], rtol=0, atol=0
    )


def _check_markov_verification(sampler, states, slots, forward, *, adaptive: bool):
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    n, width = forward.shape
    info = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=states.valid_cache_lengths,
        draft_probs=states.draft_probs,
        vocab_size=states.vocab_size,
        device="cuda",
    )
    # One-hot target rows put all mass on the actual Markov draws. Only
    # computed rows can be accepted, including the terminal bonus row.
    counts = [4, 1, width] if adaptive else [width] * n
    boundaries = (
        torch.tensor([0, 4, 5, 5 + width], device="cuda", dtype=torch.int64)
        if adaptive
        else None
    )
    expected = torch.cat([forward[:, 1:], torch.zeros_like(forward[:, :1])], dim=1)
    ids = torch.cat([row[:count] for row, count in zip(expected, counts, strict=True)])
    logits = torch.full((ids.numel(), states.vocab_size), -100.0, device="cuda")
    logits.scatter_(1, ids.long()[:, None], 100.0)

    def verify():
        return sampler.verify(
            LogitsProcessorOutput(next_token_logits=logits.clone()),
            info,
            forward,
            tree=None,
            query_start_loc=boundaries,
        )

    verify()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        emitted, lengths = verify()
    graph.replay()
    assert lengths.tolist() == counts
    for row, count in enumerate(counts):
        assert torch.equal(emitted.view(n, width)[row, :count], expected[row, :count])
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_dp_local_device_budget_finish_round_replay_and_invalidation():
    """Verify TP1 DP-local GPU budget selection, replay, and invalidation."""
    drafter = object.__new__(DeepseekV41DSpark)
    drafter.dp_local_graph = True
    drafter.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cpu"
    )
    mapping = _mapping(0, 1, 1)
    drafter.draft_model = Mock(spec=ModelRunner)
    drafter.draft_model.mapping = mapping
    drafter.draft_model.monokernel = None
    drafter.tp_group = mapping.attn.tp_group
    drafter._verify_cache_initialized = True
    drafter._verify_cache = None
    drafter._cached_verify_profiles = ()
    drafter.device = "cuda"
    drafter.spec_num_tokens = 6
    drafter.block_size = 5
    drafter.adaptive_min_batch_size = 2
    drafter.adaptive_verify = drafter._new_adaptive_verify(
        VerifyBudgetPolicy(True, 2, 6, 0.02, reserve_padding_anchors=True)
    )
    drafter.confidence_scores = torch.full((8, 5), float("inf"), device="cuda")
    drafter._confidence_admission_ids = [None] * 8
    drafter.input_buffers = InputBuffers(4, 24, 0, device="cuda")
    drafter.input_buffers.req_pool_indices_buf[:4].copy_(
        torch.tensor([1, 3, 5, 7], dtype=torch.int32, device="cuda")
    )
    drafter.input_buffers.seq_lens_buf[:4].fill_(128)
    drafter.verify_graph_token_step = 4
    drafter._verify_rows = torch.empty(24, dtype=torch.int64, device="cuda")
    drafter._verify_indptr = torch.empty(5, dtype=torch.int64, device="cuda")
    drafter._verify_live_rows = torch.empty(24, dtype=torch.bool, device="cuda")
    drafter._verify_layout_counts = None
    drafter._verify_budget_graphs = {}
    drafter._verify_budget_buffers = {}
    drafter._verify_budget_counts = {}
    drafter._verify_budget_context_bounds = None

    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    drafter.install_verify_calibration(
        (
            VerifyCalibration(4, 1, 8192, 6, 100.0, ((12, 1.0),), 8),
            VerifyCalibration(4, 8193, 32768, 6, 100.0, ((16, 1.0),), 8),
        ),
        policy_ms=0.0,
    )

    def _ctx(bs: int) -> ForwardContext:
        return ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=bs,
            num_extends=0,
            input_num_tokens=bs * 6,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, bs, 6),
        )

    drafter.prepare_request_state([101, 102, 103, 104], [1, 3, 5, 7], num_extends=4)
    # Device selector reads live slot scores without VerifyFeedback copies.
    drafter.confidence_scores[1] = torch.tensor(
        [8.0, 8.0, 8.0, 8.0, 8.0], device="cuda"
    )
    drafter.confidence_scores[3] = -8.0
    drafter.confidence_scores[5] = -8.0
    drafter.confidence_scores[7] = -8.0
    drafter.finish_round(_ctx(4), graph_bs=4)
    assert not drafter.adaptive_verify.pending
    torch.cuda.synchronize()

    drafter.prepare_request_state([101, 102, 103, 104], [1, 3, 5, 7], num_extends=0)
    assert drafter.adaptive_verify.feedback.scores() is None
    previous_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        selected = drafter.prepare_decode_graph_token_layout(
            _ctx(4), actual_bs=4, padded_bs=4
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
    assert selected == 12
    assert drafter._verify_indptr.diff().cpu().tolist() == [6, 2, 2, 2]
    assert drafter._verify_live_rows[:12].all()
    assert drafter._verify_budget_buffers[4].scores.abs().sum().item() == 0.0

    # Padded batch (`actual_bs=3 < padded_bs=4`) leaves trailing slot at 1.
    drafter.input_buffers.req_pool_indices_buf[:3].copy_(
        torch.tensor([1, 3, 5], dtype=torch.int32, device="cuda")
    )
    drafter.input_buffers.seq_lens_buf[:3].fill_(8181)
    drafter.prepare_request_state([101, 102, 103], [1, 3, 5], num_extends=0)
    drafter.finish_round(_ctx(3), graph_bs=4)
    torch.cuda.synchronize()
    drafter.prepare_request_state([101, 102, 103], [1, 3, 5], num_extends=0)
    previous_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        selected = drafter.prepare_decode_graph_token_layout(
            _ctx(3), actual_bs=3, padded_bs=4
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync)
    # 8181 + 12 = 8193 moves into the second calibration region (capacity 16).
    assert selected == 16
    counts = drafter._verify_indptr.diff().cpu().tolist()
    assert counts[-1] == 1
    assert sum(counts) == 16
    expected_live = torch.arange(16, device="cuda") < drafter._verify_indptr[3]
    assert torch.equal(drafter._verify_live_rows[:16], expected_live)
    assert not bool(drafter._verify_live_rows[15].item())

    # Re-admission and calibration updates invalidate pending/completed state.
    drafter.prepare_request_state([201, 102, 103], [1, 3, 5], num_extends=1)
    assert (
        drafter.prepare_decode_graph_token_layout(_ctx(3), actual_bs=3, padded_bs=4)
        == 24
    )
    drafter.install_verify_calibration(
        (VerifyCalibration(4, 1, 8192, 6, 100.0, ((12, 1.0),), 8),),
        policy_ms=0.0,
    )
    drafter.prepare_request_state([201, 102, 103], [1, 3, 5], num_extends=0)
    assert (
        drafter.prepare_decode_graph_token_layout(_ctx(3), actual_bs=3, padded_bs=4)
        == 24
    )
    drafter.release_round_graphs()
    assert not drafter._verify_budget_buffers


def _load_kernel_test_utils():
    """Load shared kernel compile-monitor helpers from tokenspeed-kernel."""
    helper_path = (
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test" / "utils.py"
    )
    helper_spec = importlib.util.spec_from_file_location(
        "dspark_kernel_test_utils", helper_path
    )
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)
    return helper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_dp_local_device_budget_warmup_avoids_finish_round_compile(monkeypatch):
    """Verify capture_round_graphs warms select_verify_budget for serving."""
    from tokenspeed_kernel.ops.attention.dsv41.triton import (
        _select_verify_budget_kernel,
    )

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    helper = _load_kernel_test_utils()
    vocab, pool_rows, width, steps, max_bs = 64, 64, 6, 5, 64
    mapping = _mapping(0, 1, 1)
    draft_model = SimpleNamespace(
        mapping=mapping,
        model=SimpleNamespace(
            block_size=steps,
            target_layer_ids=(0,),
            hidden_size=128,
            aux_stream=None,
            markov_projection=SimpleNamespace(num_embeddings_per_partition=vocab),
            embed_tokens=SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16)),
        ),
    )
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
    monkeypatch.setitem(global_server_args_dict, "dsv41_dspark_min_batch_size", 2)
    states = RuntimeStates(
        req_pool_size=pool_rows,
        input_vocab_size=vocab,
        vocab_size=vocab,
        output_length=width,
        device="cuda",
    )
    ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_bs * width,
        state_write_padding_pool_index=pool_rows,
        device="cuda",
    )
    assert ib.req_pool_indices_buf.dtype == torch.int64
    assert ib.seq_lens_buf.dtype == torch.int32
    drafter = DeepseekV41DSpark(
        spec_num_tokens=width,
        spec_num_steps=steps,
        draft_model_runner=SimpleNamespace(model=draft_model, device="cuda"),
        attn_backend=None,
        token_to_kv_pool=None,
        runtime_states=states,
        input_buffers=ib,
        vocab_size=vocab,
    )
    drafter.dp_local_graph = True
    drafter._verify_cache_initialized = True
    cached_caps = drafter.decode_graph_query_capacities(4)[:-1]
    drafter._cached_verify_profiles = (
        VerifyCalibration(
            4,
            1,
            8192,
            width,
            100.0,
            tuple((cap, 1.0 if cap == 12 else 99.0) for cap in cached_caps),
            8,
        ),
    )
    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()

    def warm() -> None:
        """Warm cached-table and cold-table capture_round_graphs buckets."""
        for graph_bs in (4, 32, 48, 64):
            drafter.capture_round_graphs(graph_bs, stream=stream, pool=pool)
        assert drafter._verify_budget_buffers[4].device_cal is not None
        assert drafter._verify_budget_buffers[32].device_cal is None
        drafter.install_verify_calibration(
            (
                *drafter.adaptive_verify.costs.profiles("default"),
                VerifyCalibration(32, 1, 8192, width, 100.0, ((64, 1.0),), 8),
                VerifyCalibration(48, 1, 8192, width, 100.0, ((96, 1.0),), 8),
                VerifyCalibration(64, 1, 8192, width, 100.0, ((128, 1.0),), 8),
            ),
            policy_ms=0.0,
        )

    def run_serving_step(case: tuple[int, int, int]) -> None:
        """Run finish_round with real InputBuffers dtypes and check budget."""
        graph_bs, bs, expected_cap = case
        ids = list(range(1, bs + 1))
        slots = list(range(bs))
        ib.req_pool_indices_buf[:bs].copy_(
            torch.tensor(slots, dtype=ib.req_pool_indices_buf.dtype, device="cuda")
        )
        ib.seq_lens_buf[:bs].fill_(128)
        drafter.prepare_request_state(ids, slots, num_extends=0)
        drafter.confidence_scores[:bs].fill_(0.0)
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=bs,
            num_extends=0,
            input_num_tokens=bs * width,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, bs, width),
        )
        drafter.finish_round(ctx, graph_bs=graph_bs)
        torch.cuda.synchronize()
        drafter.prepare_request_state(ids, slots, num_extends=0)
        assert (
            drafter.prepare_decode_graph_token_layout(
                ctx, actual_bs=bs, padded_bs=graph_bs
            )
            == expected_cap
        )

    sweep = (
        (4, 2, 12),
        (4, 3, 12),
        (4, 4, 12),
        (32, 16, 64),
        (32, 17, 64),
        (32, 32, 64),
        (48, 32, 96),
        (48, 48, 96),
        (64, 16, 128),
        (64, 33, 128),
        (64, 64, 128),
    )
    try:
        helper.assert_warmup_covers(
            (_select_verify_budget_kernel,), warm, run_serving_step, sweep
        )
    finally:
        drafter.release_round_graphs()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_warmup_extend_compiles_anchors_and_rows(monkeypatch):
    """Warms every anchor and window-row variant launched by DSpark run().

    A prefill-only role skips the decode warmup that reaches run(), so
    warmup_extend must compile both anchor layouts and the context-KV write
    at the runtime dtypes.
    """
    from tokenspeed_kernel.ops.attention.dsv41.triton import (
        _dspark_anchors_kernel,
        _dspark_rows_multi_kernel,
    )
    from tokenspeed_kernel.ops.quantization.triton import _rmsnorm_fp8_group32_ue8m0
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    helper = _load_kernel_test_utils()

    config = _draft_config()
    config.hidden_size = 256
    config.moe_intermediate_size = 256
    config.head_dim = 512
    config.qk_rope_head_dim = 64
    config.q_lora_rank = 128
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    device = "cuda:0"
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        adapter = DeepseekV41ForCausalLMDSpark(
            SimpleNamespace(text_config=config), _mapping(0, 1, 1), _quant()
        )
    adapter.load_weights(_draft_checkpoint(adapter.model).items())
    adapter.set_embed_and_head(
        *(
            nn.Parameter(torch.full_like(p, 0.1, dtype=torch.bfloat16))
            for p in (adapter.model.embed_tokens.weight, adapter.lm_head.weight)
        )
    )
    for module in adapter.model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
        elif isinstance(module, MoELayer):
            module.process_weights_after_loading(module)
    adapter.post_load_weights()

    expects_fused_norm = (
        isinstance(
            adapter.model.context_wkv.quant_method, v41._ReferenceFp8LinearMethod
        )
        and adapter.model.context_wkv.weight.dtype == torch.float8_e4m3fn
    )
    assert adapter.model.main_norm.weight.dtype == torch.bfloat16
    assert (
        adapter.model._uses_fused_main_norm_fp8(
            torch.empty((1, config.hidden_size), dtype=torch.bfloat16, device=device)
        )
        == expects_fused_norm
    )

    # As in serving: the windows live in the target's pool, and the drafter
    # owns neither a draft pool nor a draft attention backend.
    states = RuntimeStates(4, 128, 128, 6, device=device)
    states.init_point_proposals(6)
    drafter = DeepseekV41DSpark(
        spec_num_tokens=6,
        spec_num_steps=5,
        draft_model_runner=SimpleNamespace(
            model=adapter,
            mapping=adapter.mapping,
            device=device,
            server_args=ServerArgs(model="unused", disaggregation_mode="prefill"),
        ),
        attn_backend=None,
        token_to_kv_pool=None,
        runtime_states=states,
        input_buffers=InputBuffers(2, 1024, 4, device=device),
        vocab_size=128,
    )
    drafter.wire_target(adapter)
    drafter.bind_sampling_backend(
        _make_forward_sampler(
            "greedy", width=1, vocab=128, synthetic_acceptance_length=None
        )
    )
    torch.cuda.synchronize()
    _dspark_anchors_kernel.device_caches.clear()
    _dspark_rows_multi_kernel.device_caches.clear()
    _rmsnorm_fp8_group32_ue8m0.device_caches.clear()
    with (
        kernel_warmup(enabled=True),
        helper.recorded_kernel_launches(
            _dspark_rows_multi_kernel, _rmsnorm_fp8_group32_ue8m0
        ) as (warm_rows, warm_norm),
    ):
        drafter.warmup_extend(16)
    assert len(warm_rows) >= 1
    assert (len(warm_norm) >= 1) == expects_fused_norm

    # Use 16 pages so a pool whose page count is divisible by 16 is covered.
    windows = torch.zeros(3, 16, 64, 512, dtype=torch.bfloat16, device=device)
    pool = SimpleNamespace(dspark_kv=lambda stage: windows[stage])
    with (
        helper.assert_no_triton_compile(
            _dspark_anchors_kernel,
            _dspark_rows_multi_kernel,
            _rmsnorm_fp8_group32_ue8m0,
        ),
        helper.recorded_kernel_launches(
            _dspark_rows_multi_kernel, _rmsnorm_fp8_group32_ue8m0
        ) as (serve_rows, serve_norm),
    ):
        next_tokens = torch.empty((1, 6), dtype=torch.int32, device=device)
        dsv41.dspark_anchors(
            torch.tensor([5], dtype=torch.int32, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
            torch.zeros((0,), dtype=torch.int64, device=device),
            1,
            6,
            next_tokens,
            torch.zeros((0,), dtype=torch.int64, device=device),
            num_prefill_outputs=1,
            decode_query_indptr=None,
        )
        assert (next_tokens == 5).all()
        dsv41.dspark_anchors(
            torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32, device=device),
            torch.tensor([2], dtype=torch.int32, device=device),
            torch.tensor([10, 11], dtype=torch.int64, device=device),
            0,
            6,
            next_tokens,
            torch.zeros((1,), dtype=torch.int64, device=device),
            num_prefill_outputs=0,
            decode_query_indptr=torch.tensor([0, 2], dtype=torch.int64, device=device),
        )
        assert (next_tokens == 2).all()
        adapter.model.write_context_kv(
            torch.randn((2, drafter.hidden_width), dtype=torch.bfloat16, device=device),
            torch.tensor([0, 1], dtype=torch.int64, device=device),
            torch.tensor([64, 65], dtype=torch.int64, device=device),
            pool,
        )
    assert len(serve_rows) == 1
    assert (len(serve_norm) == 1) == expects_fused_norm
    # Slots 64 and 65 are rows 0 and 1 of page 1 in every stage's window.
    assert windows[:, 1, :2].count_nonzero() > 0
    assert windows[:, 0].count_nonzero() == 0
    assert windows[:, 2:].count_nonzero() == 0


class _RecordedEvent:
    """CPU stand-in for a stream event that appends synchronization steps."""

    def __init__(self, name: str, log: list[tuple[str, ...]]) -> None:
        self.name = name
        self._log = log

    def record(self, stream) -> None:
        """Record this event on ``stream``."""
        self._log.append(("record", self.name, stream.name))


class _RecordedStream:
    """CPU stand-in for a CUDA stream recording event waits."""

    def __init__(
        self, name: str, log: list[tuple[str, ...]], device: torch.device
    ) -> None:
        self.name = name
        self.device = device
        self._log = log

    def wait_event(self, event: _RecordedEvent) -> None:
        """Order this stream after ``event``."""
        self._log.append(("wait", self.name, event.name))


class _RecordedDeviceModule:
    """CPU stand-in for ``torch.cuda`` tracking active stream switches."""

    def __init__(self, log: list[tuple[str, ...]], device: torch.device) -> None:
        self._log = log
        self.main = _RecordedStream("main", log, device)
        self.aux = _RecordedStream("aux", log, device)
        self._active = self.main
        self._event_names = iter(("fork", "join"))

    def Event(self) -> _RecordedEvent:
        """Create the fork or join event for the stream double."""
        return _RecordedEvent(next(self._event_names), self._log)

    def current_stream(self) -> _RecordedStream:
        """Return the currently active recorded stream."""
        return self._active

    @contextmanager
    def stream(self, target: _RecordedStream):
        """Temporarily switch the active recorded stream to ``target``."""
        previous = self._active
        self._active = target
        self._log.append(("enter_stream", target.name))
        try:
            yield
        finally:
            self._log.append(("exit_stream", target.name))
            self._active = previous


class _OverlapDraftModel(DeepseekV41DSparkModel):
    """Test subclass logging which stream executes ``write_context_kv``."""

    def __init__(
        self,
        config,
        mapping,
        quant_config,
        prefix: str,
        *,
        device_module: _RecordedDeviceModule,
        log: list[tuple[str, ...]],
    ) -> None:
        super().__init__(config, mapping, quant_config, prefix)
        self.aux_stream = device_module.aux
        self._device_module = device_module
        self._log = log

    @override
    def write_context_kv(
        self,
        captured_hidden_states,
        positions,
        slots,
        cache_pool,
        *,
        windows=None,
        rope_tables=None,
    ) -> None:
        """Log active stream and delegate to the real ``write_context_kv``."""
        self._log.append(
            ("write_context_kv", self._device_module.current_stream().name)
        )
        super().write_context_kv(
            captured_hidden_states,
            positions,
            slots,
            cache_pool,
            windows=windows,
            rope_tables=rope_tables,
        )


class _OverlapDrafter(DeepseekV41DSpark):
    """Test subclass logging stream ordering when ``_draft_blocks`` starts."""

    def __init__(self, *args, log: list[tuple[str, ...]], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._log = log
        self.observed_windows: list[torch.Tensor] = []

    @override
    def _draft_blocks(self, base_ctx, start_pos, next_tokens) -> None:
        """Record draft-block entry and snapshot the written stage windows."""
        self._log.append(
            ("draft_blocks", self._context_device_module.current_stream().name)
        )
        self.observed_windows = [
            base_ctx.token_to_kv_pool.dspark_kv(stage).clone()
            for stage in range(self.model.num_stages)
        ]
        next_tokens[:, 1:].zero_()


def _make_cpu_overlap_drafter(monkeypatch, log: list[tuple[str, ...]]):
    """Build a CPU DSpark drafter wired to recorded main/aux stream doubles."""
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.linear import UnquantizedLinearMethod

    config = _draft_config()
    config.hidden_size = 256
    config.moe_intermediate_size = 256
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    mapping = _mapping(0, 1, 1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setattr(MoELayer, "process_weights_after_loading", Mock())
    device_module = _RecordedDeviceModule(log, torch.device("cpu"))
    monkeypatch.setattr(torch, "get_device_module", lambda _device=None: device_module)

    adapter = DeepseekV41ForCausalLMDSpark(
        SimpleNamespace(text_config=config), mapping, _quant()
    )
    adapter.model = _OverlapDraftModel(
        config,
        mapping,
        _quant(),
        "model",
        device_module=device_module,
        log=log,
    )
    adapter.load_weights(_draft_checkpoint(adapter.model).items())
    for linear in (adapter.model.main_proj, adapter.model.context_wkv):
        scale = linear.weight_scale_inv.data.view(torch.float8_e8m0fnu).float()
        bf16_weight = (
            (linear.weight.data.float().unflatten(-1, (-1, 32)) * scale.unsqueeze(-1))
            .flatten(-2)
            .to(torch.bfloat16)
        )
        linear.weight = nn.Parameter(bf16_weight, requires_grad=False)
        linear.register_parameter("weight_scale_inv", None)
        linear.quant_method = UnquantizedLinearMethod()
    adapter.set_embed_and_head(
        *(
            nn.Parameter(torch.full_like(p, 0.05, dtype=torch.bfloat16))
            for p in (adapter.model.embed_tokens.weight, adapter.lm_head.weight)
        )
    )
    states = RuntimeStates(6, config.vocab_size, config.vocab_size, 6, device="cpu")
    states.init_point_proposals(6)
    ib = InputBuffers(2, 128, 6, device="cpu")
    ib.req_pool_indices_buf[:2].copy_(torch.tensor([1, 2], dtype=torch.int64))
    ib.state_write_req_pool_indices_buf[:2].copy_(
        torch.tensor([1, 2], dtype=torch.int64)
    )
    drafter = _OverlapDrafter(
        spec_num_tokens=6,
        spec_num_steps=5,
        draft_model_runner=SimpleNamespace(
            model=adapter, mapping=mapping, device="cpu"
        ),
        attn_backend=None,
        token_to_kv_pool=None,
        runtime_states=states,
        input_buffers=ib,
        vocab_size=config.vocab_size,
        log=log,
    )
    drafter.wire_target(adapter)
    return config, adapter, drafter, device_module


def test_dspark_aux_stream_overlap_ordering_and_parity(monkeypatch):
    """Verify aux_stream fork/join ordering, parity, and sink guards on CPU."""
    from tokenspeed.runtime.layers.logits_processor import LogitsMetadata

    log: list[tuple[str, ...]] = []
    config, adapter, drafter, device_module = _make_cpu_overlap_drafter(
        monkeypatch, log
    )
    width = 6
    positions = torch.cat((torch.arange(10, 16), torch.arange(20, 26)))
    slots = _paged_slots(positions, 64)
    view = V41DecoderView(
        SimpleNamespace(
            positions=positions,
            seq_lens=torch.tensor([16, 26], dtype=torch.int32),
            swa_write_slots=slots,
            request_indices=torch.tensor([0] * width + [1] * width),
        ),
        None,
        (),
        None,
        None,
    )
    backend = SimpleNamespace(
        decoder_view=lambda: view,
        query_metadata=lambda _mode: view.metadata,
        window_slots=lambda _gid, start_pos, _req: (
            _history_slots(start_pos, 128, 64),
            None,
        ),
    )
    windows_overlap = torch.zeros(3, 4, 64, config.head_dim, dtype=torch.bfloat16)
    windows_inline = torch.zeros_like(windows_overlap)
    pool_overlap = SimpleNamespace(dspark_kv=lambda stage: windows_overlap[stage])
    pool_inline = SimpleNamespace(dspark_kv=lambda stage: windows_inline[stage])

    # Extend, idle, and non-capturing contexts never arm the capture sink.
    for mode, bs, num_extends, num_tokens, capture_mode in (
        (ForwardMode.EXTEND, 2, 2, 2 * width, CaptureHiddenMode.FULL),
        (ForwardMode.IDLE, 0, 0, 0, CaptureHiddenMode.FULL),
        (ForwardMode.DECODE, 2, 0, 2 * width, CaptureHiddenMode.NULL),
    ):
        guarded_ctx = _ctx(backend, num_tokens, mode)
        guarded_ctx.bs, guarded_ctx.num_extends = bs, num_extends
        guarded_ctx.capture_hidden_mode = capture_mode
        guarded_ctx.token_to_kv_pool = pool_overlap
        drafter.prepare_target_forward(guarded_ctx)
        assert guarded_ctx.target_capture_sink is None

    decode_ctx = _ctx(backend, 2 * width, ForwardMode.DECODE)
    decode_ctx.bs, decode_ctx.num_extends = 2, 0
    decode_ctx.output_layout = ForwardOutputLayout(0, 0, 2, width)
    decode_ctx.capture_hidden_mode = CaptureHiddenMode.FULL
    decode_ctx.token_to_kv_pool = pool_overlap

    torch.manual_seed(9)
    taps = [
        torch.randn(2 * width, config.hidden_size, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    drafter.prepare_target_forward(decode_ctx)
    assert decode_ctx.target_capture_sink is drafter
    assert (
        LogitsMetadata.from_forward_context(decode_ctx).capture_hidden_mode
        == CaptureHiddenMode.NULL
    )
    for idx, tap in enumerate(taps):
        decode_ctx.target_capture_sink.on_target_capture(idx, tap)
    # Target lm_head and sampling run on main while aux writes context KV.
    log.append(("target_lm_head_and_verify", device_module.current_stream().name))

    output_tokens = torch.arange(1, 2 * width + 1, dtype=torch.int32)
    accept_lengths = torch.tensor([3, 5], dtype=torch.int32)
    drafter.run(
        base_ctx=decode_ctx,
        logits_output=SimpleNamespace(hidden_states=None),
        output_tokens=output_tokens,
        accept_lengths=accept_lengths,
    )
    assert drafter._pending_context_write is None

    # Compare written context windows against the inline write path.
    adapter.model.write_context_kv(
        torch.cat(taps, dim=-1), positions, slots, pool_inline
    )
    for stage in range(3):
        torch.testing.assert_close(
            drafter.observed_windows[stage], windows_inline[stage], rtol=0, atol=0
        )
    assert windows_overlap[:, slots // 64, slots % 64].count_nonzero() > 0

    # Verify fork before target lm_head/verify and join before draft_blocks.
    assert log[:7] == [
        ("record", "fork", "main"),
        ("enter_stream", "aux"),
        ("wait", "aux", "fork"),
        ("write_context_kv", "aux"),
        ("record", "join", "aux"),
        ("exit_stream", "aux"),
        ("target_lm_head_and_verify", "main"),
    ]
    assert log.index(("wait", "main", "join")) < log.index(("draft_blocks", "main"))

    # Missing taps must fail explicitly instead of drafting stale windows.
    incomplete_ctx = _ctx(backend, 2 * width, ForwardMode.DECODE)
    incomplete_ctx.bs, incomplete_ctx.num_extends = 2, 0
    incomplete_ctx.output_layout = ForwardOutputLayout(0, 0, 2, width)
    incomplete_ctx.capture_hidden_mode = CaptureHiddenMode.FULL
    incomplete_ctx.token_to_kv_pool = pool_overlap
    drafter.prepare_target_forward(incomplete_ctx)
    with pytest.raises(RuntimeError, match="never handed over its last tap"):
        drafter.run(
            base_ctx=incomplete_ctx,
            logits_output=SimpleNamespace(hidden_states=None),
            output_tokens=output_tokens,
            accept_lengths=accept_lengths,
        )


def test_dspark_aux_stream_skips_globally_mixed_dp_round(monkeypatch):
    """Verify decode-only DP ranks keep inline writes in mixed DP rounds."""
    log: list[tuple[str, ...]] = []
    config, adapter, drafter, _ = _make_cpu_overlap_drafter(monkeypatch, log)
    width = 6
    positions = torch.cat((torch.arange(10, 16), torch.arange(20, 26)))
    slots = _paged_slots(positions, 64)
    view = V41DecoderView(
        SimpleNamespace(
            positions=positions,
            seq_lens=torch.tensor([16, 26], dtype=torch.int32),
            swa_write_slots=slots,
            request_indices=torch.tensor([0] * width + [1] * width),
        ),
        None,
        (),
        None,
        None,
    )
    backend = SimpleNamespace(
        decoder_view=lambda: view,
        query_metadata=lambda _mode: view.metadata,
        window_slots=lambda _gid, start_pos, _req: (
            _history_slots(start_pos, 128, 64),
            None,
        ),
    )
    windows_mixed = torch.zeros(3, 4, 64, config.head_dim, dtype=torch.bfloat16)
    windows_ref = torch.zeros_like(windows_mixed)
    pool_mixed = SimpleNamespace(dspark_kv=lambda stage: windows_mixed[stage])
    pool_ref = SimpleNamespace(dspark_kv=lambda stage: windows_ref[stage])

    # A peer is prefilling, so staged PrefillGraph replay bypasses forward().
    mixed_ctx = _ctx(backend, 2 * width, ForwardMode.DECODE)
    mixed_ctx.bs, mixed_ctx.num_extends = 2, 0
    mixed_ctx.output_layout = ForwardOutputLayout(0, 0, 2, width)
    mixed_ctx.capture_hidden_mode = CaptureHiddenMode.FULL
    mixed_ctx.global_num_tokens = [2 * width, 128]
    mixed_ctx.all_decode_or_idle = False
    mixed_ctx.token_to_kv_pool = pool_mixed
    drafter.prepare_target_forward(mixed_ctx)
    assert mixed_ctx.target_capture_sink is None

    torch.manual_seed(11)
    hidden = torch.randn(2 * width, 3 * config.hidden_size, dtype=torch.bfloat16)
    drafter.run(
        base_ctx=mixed_ctx,
        logits_output=SimpleNamespace(hidden_states=hidden),
        output_tokens=torch.arange(1, 2 * width + 1, dtype=torch.int32),
        accept_lengths=torch.tensor([3, 5], dtype=torch.int32),
    )
    assert log == [("write_context_kv", "main"), ("draft_blocks", "main")]
    adapter.model.write_context_kv(hidden, positions, slots, pool_ref)
    for stage in range(3):
        torch.testing.assert_close(
            drafter.observed_windows[stage], windows_ref[stage], rtol=0, atol=0
        )

    # A globally decode-or-idle DP round still arms the auxiliary sink.
    all_decode_ctx = _ctx(backend, 2 * width, ForwardMode.DECODE)
    all_decode_ctx.bs, all_decode_ctx.num_extends = 2, 0
    all_decode_ctx.output_layout = ForwardOutputLayout(0, 0, 2, width)
    all_decode_ctx.capture_hidden_mode = CaptureHiddenMode.FULL
    all_decode_ctx.global_num_tokens = [2 * width, 2 * width]
    all_decode_ctx.all_decode_or_idle = True
    all_decode_ctx.token_to_kv_pool = pool_mixed
    drafter.prepare_target_forward(all_decode_ctx)
    assert all_decode_ctx.target_capture_sink is drafter


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_aux_stream_cuda_graph_overlap_and_parity(monkeypatch):
    """Verify CUDA-graph and eager aux_stream overlap match inline writes."""
    config = _draft_config()
    config.hidden_size = 256
    config.moe_intermediate_size = 256
    config.head_dim = 512
    config.qk_rope_head_dim = 64
    config.q_lora_rank = 128
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    device = "cuda:0"
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        adapter = DeepseekV41ForCausalLMDSpark(
            SimpleNamespace(text_config=config), _mapping(0, 1, 1), _quant()
        )
    adapter.load_weights(_draft_checkpoint(adapter.model).items())
    adapter.set_embed_and_head(
        *(
            nn.Parameter(torch.full_like(p, 0.1, dtype=torch.bfloat16))
            for p in (adapter.model.embed_tokens.weight, adapter.lm_head.weight)
        )
    )
    for module in adapter.model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
        elif isinstance(module, MoELayer):
            module.process_weights_after_loading(module)
    adapter.post_load_weights()
    drafter, _ = _make_forward_drafter(
        adapter, "greedy", synthetic_acceptance_length=None
    )
    width = drafter.spec_num_tokens
    bs = 2
    req_slots = torch.tensor([1, 2], dtype=torch.int64, device=device)
    drafter.input_buffers.req_pool_indices_buf[:bs].copy_(req_slots)
    drafter.input_buffers.state_write_req_pool_indices_buf[:bs].copy_(req_slots)
    positions = torch.cat(
        (torch.arange(10, 10 + width), torch.arange(70, 70 + width))
    ).to(device)
    slots = _paged_slots(positions, 64)
    view = V41DecoderView(
        SimpleNamespace(
            positions=positions,
            seq_lens=torch.tensor(
                [10 + width, 70 + width], dtype=torch.int32, device=device
            ),
            swa_write_slots=slots,
            request_indices=torch.tensor(
                [0] * width + [1] * width, dtype=torch.int64, device=device
            ),
        ),
        None,
        (),
        None,
        None,
    )
    backend = SimpleNamespace(
        decoder_view=lambda: view,
        query_metadata=lambda _mode: view.metadata,
        window_slots=lambda _gid, start_pos, _req: (
            _history_slots(start_pos, 128, 64).to(device),
            None,
        ),
    )
    torch.manual_seed(17)
    taps = [
        torch.randn(bs * width, config.hidden_size, dtype=torch.bfloat16, device=device)
        for _ in range(3)
    ]
    output_tokens = torch.randint(
        0, config.vocab_size, (bs * width,), dtype=torch.int32, device=device
    )
    accept_lengths = torch.tensor([3, 5], dtype=torch.int32, device=device)

    windows_ref = torch.zeros(3, 6, 64, 512, dtype=torch.bfloat16, device=device)
    pool_ref = SimpleNamespace(dspark_kv=lambda stage: windows_ref[stage])

    def run_inline() -> torch.Tensor:
        ctx_ref = _ctx(backend, bs * width, ForwardMode.DECODE)
        ctx_ref.bs, ctx_ref.num_extends = bs, 0
        ctx_ref.output_layout = ForwardOutputLayout(0, 0, bs, width)
        ctx_ref.capture_hidden_mode = CaptureHiddenMode.FULL
        ctx_ref.token_to_kv_pool = pool_ref
        return drafter.run(
            base_ctx=ctx_ref,
            logits_output=SimpleNamespace(hidden_states=torch.cat(taps, dim=-1)),
            output_tokens=output_tokens,
            accept_lengths=accept_lengths,
        ).clone()

    windows_ov = torch.zeros_like(windows_ref)
    pool_ov = SimpleNamespace(dspark_kv=lambda stage: windows_ov[stage])

    def run_overlapped() -> torch.Tensor:
        ctx = _ctx(backend, bs * width, ForwardMode.DECODE)
        ctx.bs, ctx.num_extends = bs, 0
        ctx.output_layout = ForwardOutputLayout(0, 0, bs, width)
        ctx.capture_hidden_mode = CaptureHiddenMode.FULL
        ctx.token_to_kv_pool = pool_ov
        drafter.prepare_target_forward(ctx)
        assert ctx.target_capture_sink is drafter
        for idx, tap in enumerate(taps):
            ctx.target_capture_sink.on_target_capture(idx, tap)
        return drafter.run(
            base_ctx=ctx,
            logits_output=SimpleNamespace(hidden_states=None),
            output_tokens=output_tokens,
            accept_lengths=accept_lengths,
        )

    with torch.inference_mode():
        expected_tokens = run_inline()
        eager_tokens = run_overlapped().clone()
        torch.testing.assert_close(windows_ov, windows_ref, rtol=0, atol=0)
        assert torch.equal(eager_tokens, expected_tokens)

        # Warm up and capture the forked aux_stream branch in a CUDA graph.
        run_overlapped()
        torch.cuda.synchronize()
        windows_ov.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_tokens = run_overlapped()
        windows_ov.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(windows_ov, windows_ref, rtol=0, atol=0)
        assert torch.equal(captured_tokens, expected_tokens)

        # Updating the captured tap buffers in place must propagate on replay.
        for tap in taps:
            tap.neg_()
        windows_ref.zero_()
        expected_flipped = run_inline()
        windows_ov.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(windows_ov, windows_ref, rtol=0, atol=0)
        assert torch.equal(captured_tokens, expected_flipped)
        graph.reset()


def test_window_attention_passes_prepared_rope_positions(monkeypatch):
    """Verify _WindowAttention forwards PreparedRoPEPositions on match."""
    seen: list[object] = []

    def fake_selected_attention_fp8(
        q,
        _swa_cache,
        _swa_slots,
        _swa_lens,
        _global_cache,
        _global_slots,
        _global_lens,
        _attn_sink,
        _softmax_scale,
        positions,
        _cos_sin_cache,
        _num_groups,
        _prefill_kv,
        _prefill_indices,
        *,
        positions_nonnegative,
        out,
    ):
        del positions_nonnegative, out
        seen.append(positions)
        return q, torch.empty((q.shape[0], 1, 1), dtype=torch.int32)

    import tokenspeed.runtime.models.deepseek_v41_dspark as dspark_model

    monkeypatch.setattr(dsv41, "selected_attention_fp8", fake_selected_attention_fp8)
    monkeypatch.setattr(dspark_model, "rope_inplace", lambda x, *_args: x)
    positions = torch.tensor([4, 5], dtype=torch.int64)
    prepared = dsv41.PreparedRoPEPositions(torch.tensor([4, 5], dtype=torch.int32))
    history = torch.tensor([[-1, -1]], dtype=torch.int32)
    selection = _WindowSelection(
        torch.zeros_like(history, dtype=torch.int64),
        torch.zeros_like(history, dtype=torch.int64),
        torch.full((2, 4), -1, dtype=torch.int32),
        prepared,
    )
    backend = _WindowAttention(
        positions,
        torch.zeros(1, 64, 64, dtype=torch.bfloat16),
        history,
        2,
        selection,
        torch.zeros(2, dtype=torch.int64),
    )
    q = torch.zeros(2, 64, 64, dtype=torch.bfloat16)
    swa = torch.zeros(2, 64, dtype=torch.bfloat16)
    sink = torch.zeros(64, dtype=torch.float32)
    rope_cache = torch.zeros(16, 64, dtype=torch.float32)

    backend.forward_v41(
        q,
        swa,
        layer_id=0,
        positions=positions,
        request_indices=backend.meta.request_indices,
        forward_mode=ForwardMode.DECODE,
        index_q=None,
        index_weights=None,
        attn_sink=sink,
        softmax_scale=64**-0.5,
        index_process_group=None,
        swa_rope_cache=rope_cache,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=8,
        key_rows=None,
    )
    assert seen[-1] is prepared

    other_positions = positions.clone()
    backend.forward_v41(
        q,
        swa,
        layer_id=0,
        positions=other_positions,
        request_indices=backend.meta.request_indices,
        forward_mode=ForwardMode.DECODE,
        index_q=None,
        index_weights=None,
        attn_sink=sink,
        softmax_scale=64**-0.5,
        index_process_group=None,
        swa_rope_cache=rope_cache,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=8,
        key_rows=None,
    )
    assert seen[-1] is other_positions


def test_dspark_main_norm_fp8_fusion_guard(monkeypatch):
    """Fused ``main_norm`` FP8 quant requires CUDA/NPU BF16 and FP8 weights."""
    from tokenspeed.runtime.layers.linear import UnquantizedLinearMethod

    config = _draft_config()
    config.hidden_size = 128
    config.moe_intermediate_size = 128
    config.head_dim = 64
    config.qk_rope_head_dim = 16
    config.q_lora_rank = 32
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    mapping = _mapping(0, 1, 1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)

    quantized = DeepseekV41DSparkModel(config, mapping, _quant(), "model")
    cpu_proj = torch.randn(4, 128, dtype=torch.bfloat16)
    assert not quantized._uses_fused_main_norm_fp8(cpu_proj)
    assert isinstance(quantized.context_wkv.quant_method, v41._ReferenceFp8LinearMethod)

    # Swapping to BF16/unquantized weights (as Hopper does) disables fusion.
    quantized.context_wkv.quant_method = UnquantizedLinearMethod()
    assert not quantized._uses_fused_main_norm_fp8(cpu_proj)


class _WorkspaceOverlapModel(DeepseekV41DSparkModel):
    """CPU draft model bound to recorded main and aux streams."""

    def __init__(
        self,
        config,
        mapping,
        quant_config,
        prefix: str,
        *,
        device_module: _RecordedDeviceModule,
    ) -> None:
        super().__init__(config, mapping, quant_config, prefix)
        self.aux_stream = device_module.aux
        self._workspace_device_module = device_module
        self._workspace_fork_event = device_module.Event()
        self._workspace_join_event = device_module.Event()


def test_dspark_workspace_history_aux_stream_ordering_and_parity(monkeypatch):
    """Verify workspace history forks onto aux_stream and joins per stage."""
    import tokenspeed.runtime.models.deepseek_v41_dspark as dspark_model

    log: list[tuple[str, ...]] = []
    device_module = _RecordedDeviceModule(log, torch.device("cpu"))
    config = _draft_config()
    config.hidden_size = 128
    config.moe_intermediate_size = 128
    config.head_dim = 512
    config.qk_rope_head_dim = 64
    config.q_lora_rank = 64
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    mapping = _mapping(0, 1, 1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)

    model = _WorkspaceOverlapModel(
        config, mapping, _quant(), "model", device_module=device_module
    )
    torch.manual_seed(29)
    batch, history_w, block_size = 2, 4, 2
    windows = torch.randn(3, 2, 64, 512, dtype=torch.bfloat16)
    pool = SimpleNamespace(dspark_kv=lambda stage: windows[stage])
    bonus = torch.tensor([1, 2], dtype=torch.int32)
    start_pos = torch.tensor([10, 20], dtype=torch.int64)
    history_slots = torch.tensor(
        [[64, 65, -1, 66], [67, -1, 68, 69]], dtype=torch.int32
    )
    page = history_slots.clamp_min(0).long() // 64
    row = history_slots.clamp_min(0).long() % 64
    indices = torch.zeros(
        (batch * block_size, history_w + block_size), dtype=torch.int32
    )
    positions = torch.tensor([11, 12, 21, 22], dtype=torch.int64)
    req_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    pre_mix = torch.ones((batch * block_size, config.hc_mult), dtype=torch.float32)

    def fake_dspark_block(*_args, rope_positions):
        rope_positions.copy_(positions.to(torch.int32))
        return (
            torch.tensor([1, 0, 2, 0], dtype=torch.int32),
            positions,
            pre_mix,
            req_idx,
            page,
            row,
            indices,
        )

    def fake_workspace_history(window, p, r, out):
        log.append(("workspace_history", device_module.current_stream().name))
        out[:, : p.shape[1]].copy_(window[p, r])
        return out

    monkeypatch.setattr(dsv41, "dspark_block", fake_dspark_block)
    monkeypatch.setattr(dsv41, "dspark_workspace_history", fake_workspace_history)
    monkeypatch.setattr(dspark_model, "rope_inplace", lambda x, *_a: x)
    monkeypatch.setattr(dspark_model, "graph_branches_overlap", lambda: True)

    observed_ov: list[torch.Tensor] = []
    observed_inline: list[torch.Tensor] = []
    swa_inputs = [
        torch.randn((batch * block_size, 512), dtype=torch.bfloat16) for _ in range(3)
    ]

    def make_stage_layer(stage: int, sink: list[torch.Tensor]):
        def fake_layer(
            h,
            pre,
            pos,
            *,
            image_mask,
            ctx,
            pending_post,
            allow_ffn_reduce_fusion,
            capture_input,
            engram_prefetch,
            **kwargs,
        ):
            del (
                image_mask,
                allow_ffn_reduce_fusion,
                capture_input,
                engram_prefetch,
                kwargs,
            )
            log.append((f"stage{stage}_proj", device_module.current_stream().name))
            ws = ctx.attn_backend._workspace(swa_inputs[stage], pos, None, None, None)
            sink.append(ws.clone())
            return h, pre, pending_post, None, None

        return fake_layer

    ctx = _ctx(None, batch * block_size, ForwardMode.DECODE)
    ctx.bs = batch
    ctx.output_layout = ForwardOutputLayout(0, 0, batch, block_size)

    model.layers = nn.ModuleList([nn.Identity() for _ in range(3)])
    for stage in range(3):
        model.layers[stage].forward = make_stage_layer(stage, observed_ov)
    model.forward_backbone(bonus, start_pos, history_slots, pool, ctx)

    # Every stage must fork history onto aux before main projections and join
    # before consuming the workspace.
    for stage in range(3):
        proj_idx = log.index((f"stage{stage}_proj", "main"))
        hist_positions = [
            i for i, entry in enumerate(log) if entry == ("workspace_history", "aux")
        ]
        wait_positions = [
            i for i, entry in enumerate(log) if entry == ("wait", "main", "join")
        ]
        assert hist_positions[stage] < proj_idx < wait_positions[stage]

    # Compare against inline (aux_stream=None) workspaces bit for bit.
    model.aux_stream = None
    for stage in range(3):
        model.layers[stage].forward = make_stage_layer(stage, observed_inline)
    model.forward_backbone(bonus, start_pos, history_slots, pool, ctx)
    for stage in range(3):
        torch.testing.assert_close(
            observed_ov[stage], observed_inline[stage], rtol=0, atol=0
        )

    # When graph_branches_overlap() is False (HIP graph policy), history stays
    # inline on the main stream instead of forking onto aux_stream.
    log.clear()
    model.aux_stream = device_module.aux
    observed_hip: list[torch.Tensor] = []
    for stage in range(3):
        model.layers[stage].forward = make_stage_layer(stage, observed_hip)
    monkeypatch.setattr(dspark_model, "graph_branches_overlap", lambda: False)
    model.forward_backbone(bonus, start_pos, history_slots, pool, ctx)
    assert ("workspace_history", "aux") not in log
    for stage in range(3):
        torch.testing.assert_close(
            observed_hip[stage], observed_inline[stage], rtol=0, atol=0
        )
    monkeypatch.setattr(dspark_model, "graph_branches_overlap", lambda: True)

    # An exception inside a stage must still join aux_stream via finally.
    log.clear()
    model.aux_stream = device_module.aux

    def failing_layer(*_args, **_kwargs):
        raise RuntimeError("boom")

    model.layers[0].forward = failing_layer
    with pytest.raises(RuntimeError, match="boom"):
        model.forward_backbone(bonus, start_pos, history_slots, pool, ctx)
    assert ("workspace_history", "aux") in log
    assert ("wait", "main", "join") in log


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dspark_workspace_history_aux_stream_cuda_graph_parity(monkeypatch):
    """Verify CUDA-graph and eager workspace history overlap match inline."""
    config = _draft_config()
    config.hidden_size = 256
    config.moe_intermediate_size = 256
    config.head_dim = 512
    config.qk_rope_head_dim = 64
    config.q_lora_rank = 128
    config.num_attention_heads = config.o_groups = 2
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    device = "cuda:0"
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        adapter = DeepseekV41ForCausalLMDSpark(
            SimpleNamespace(text_config=config), _mapping(0, 1, 1), _quant()
        )
    adapter.load_weights(_draft_checkpoint(adapter.model).items())
    adapter.set_embed_and_head(
        *(
            nn.Parameter(torch.full_like(p, 0.1, dtype=torch.bfloat16))
            for p in (adapter.model.embed_tokens.weight, adapter.lm_head.weight)
        )
    )
    for module in adapter.model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
        elif isinstance(module, MoELayer):
            module.process_weights_after_loading(module)
    adapter.post_load_weights()

    batch, block_size = 2, 5
    torch.manual_seed(31)
    windows = torch.randn(3, 6, 64, 512, dtype=torch.bfloat16, device=device)
    pool = SimpleNamespace(dspark_kv=lambda stage: windows[stage])
    bonus = torch.tensor([5, 11], dtype=torch.int32, device=device)
    start_pos = torch.tensor([15, 75], dtype=torch.int64, device=device)
    history_slots = _history_slots(start_pos, 128, 64).to(device)
    ctx = _ctx(None, batch * block_size, ForwardMode.DECODE)
    ctx.bs = batch
    ctx.output_layout = ForwardOutputLayout(0, 0, batch, block_size)

    with torch.inference_mode():
        saved_aux = adapter.model.aux_stream
        adapter.model.aux_stream = None
        expected = adapter.model.forward_backbone(
            bonus, start_pos, history_slots, pool, ctx
        ).clone()
        adapter.model.aux_stream = saved_aux
        eager_ov = adapter.model.forward_backbone(
            bonus, start_pos, history_slots, pool, ctx
        ).clone()
        torch.testing.assert_close(eager_ov, expected, rtol=0, atol=0)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            adapter.model.forward_backbone(bonus, start_pos, history_slots, pool, ctx)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = adapter.model.forward_backbone(
                bonus, start_pos, history_slots, pool, ctx
            )
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)

        windows.neg_()
        adapter.model.aux_stream = None
        expected_neg = adapter.model.forward_backbone(
            bonus, start_pos, history_slots, pool, ctx
        ).clone()
        adapter.model.aux_stream = saved_aux
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        torch.testing.assert_close(captured, expected_neg, rtol=0, atol=0)
        graph.reset()


class _FakeCapturingGraph:
    """Minimal CUDA-graph double tracking IF-node open/close transitions."""

    def __init__(self) -> None:
        self.depth = 0
        self.predicates: list[torch.Tensor] = []

    def begin_capture_to_if_node(self, predicate: torch.Tensor) -> None:
        """Open one conditional IF node gated by ``predicate``."""
        self.depth += 1
        self.predicates.append(predicate)

    def end_capture_to_conditional_node(self) -> None:
        """Close the innermost conditional IF node."""
        self.depth -= 1


def test_dspark_markov_workspace_and_conditional_if_guards(monkeypatch):
    """Verify BLOCK_V=2048 workspace sizing, IF-node guards, and badd checks."""
    from tokenspeed_kernel.ops.sampling import (
        capturing_cuda_graph_for_if_node,
        dspark_markov_sample_workspace,
    )
    from tokenspeed_kernel.thirdparty.deepgemm import cublaslt_gemm_nt_add_inplace

    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        _capture_if_node,
    )

    ws_direct = dspark_markov_sample_workspace(
        max_rows=4,
        vocab_size=129280,
        rank=64,
        embed_dtype=torch.bfloat16,
        device="cpu",
        record_uncut_rows=True,
    )
    assert ws_direct.block_size_v == 2048
    assert ws_direct.block_p == 64
    assert ws_direct.any_filtered is not None
    assert ws_direct.any_filtered.shape == ()
    assert ws_direct.any_filtered.dtype == torch.bool

    ws_plain = dspark_markov_sample_workspace(
        max_rows=4,
        vocab_size=129280,
        rank=64,
        embed_dtype=torch.bfloat16,
        device="cpu",
        record_uncut_rows=False,
    )
    assert ws_plain.block_size_v == 2048
    assert ws_plain.block_p == 64
    assert ws_plain.any_filtered is None

    # CPU and non-capturing calls must never enable conditional IF capture.
    assert capturing_cuda_graph_for_if_node(torch.device("cpu")) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert capturing_cuda_graph_for_if_node(torch.device("cuda")) is None
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", "12.3")
    assert capturing_cuda_graph_for_if_node(torch.device("cuda")) is None

    # _capture_if_node opens/closes cleanly and unwinds on exceptions.
    graph = _FakeCapturingGraph()
    pred = torch.tensor(True, dtype=torch.bool)
    with _capture_if_node(graph, pred):
        assert graph.depth == 1
    assert graph.depth == 0
    assert graph.predicates == [pred]

    with pytest.raises(RuntimeError, match="inner"):
        with _capture_if_node(graph, pred):
            assert graph.depth == 1
            raise RuntimeError("inner")
    assert graph.depth == 0

    with pytest.raises(ValueError, match="predicate"):
        with _capture_if_node(graph, None):
            pass

    # Default capture wraps each step's renorm+scatter inside an IF node while
    # keeping softmax (and its cuBLASLt bias add) on the main capture stream.
    # Uncut capture (is_batch_uncut() == True) omits all IF nodes, renorm,
    # scatter, and any_filtered tracking completely.
    from tokenspeed.runtime.models import deepseek_v41_dspark_heads as dspark_heads
    from tokenspeed.runtime.sampling.backends.base import (
        CUDA_GRAPH_VARIANT_DEFAULT,
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT,
        SamplingBackendConfig,
        SpeculativeSamplingPools,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    capture_graph = _FakeCapturingGraph()
    events: list[tuple[str, int, int, bool]] = []
    monkeypatch.setattr(
        dspark_heads, "capturing_cuda_graph_for_if_node", lambda _dev: capture_graph
    )
    monkeypatch.setattr(
        dspark_heads,
        "dspark_markov_softmax_inplace",
        lambda _b, step, *_a, prepare_step_inputs, **_k: (
            events.append(("softmax", step, capture_graph.depth, True))
            or ws_direct.probs[:2]
        ),
    )
    monkeypatch.setattr(
        dspark_heads,
        "dspark_markov_softmax_inplace_untracked",
        lambda _b, step, *_a, prepare_step_inputs, **_k: (
            events.append(("softmax", step, capture_graph.depth, False))
            or ws_direct.probs[:2]
        ),
    )
    monkeypatch.setattr(
        dspark_heads,
        "dspark_probs_scatter_filtered",
        lambda _p, _ws, _dp, step, *_a: events.append(
            ("scatter", step, capture_graph.depth, False)
        ),
    )
    monkeypatch.setattr(
        dspark_heads,
        "dspark_probs_sample_direct",
        lambda _ws, _dp, step, *_a, **_k: events.append(
            ("sample", step, capture_graph.depth, False)
        ),
    )
    rows, block, vocab = 2, 4, 129280
    pools = SpeculativeSamplingPools(
        temperature=torch.ones(4),
        top_k=torch.full((4,), -1, dtype=torch.int32),
        top_p=torch.ones(4),
        seed=torch.zeros(4, dtype=torch.int64),
    )
    markov = SimpleNamespace(
        embedding=SimpleNamespace(
            weight=torch.empty((vocab, 64), dtype=torch.bfloat16)
        ),
        projection=SimpleNamespace(
            weight=torch.empty((vocab, 64), dtype=torch.bfloat16)
        ),
    )
    out = torch.empty((rows, block), dtype=torch.int32)

    sampled_ws_default = dspark_heads.DsparkSampledWorkspace(
        kernel_ws=ws_direct,
        topk_topp_ws=torch.empty((16,), dtype=torch.uint8),
        pools=pools,
        renorm_probs=lambda probs, *_a, **_k: (
            events.append(("renorm", -1, capture_graph.depth, False)) or probs
        ),
        is_batch_uncut=lambda: False,
    )
    dspark_heads.sample_dspark_block_sampled_inplace(
        torch.empty((rows, block, vocab), dtype=torch.bfloat16),
        torch.zeros((rows,), dtype=torch.int32),
        markov,
        torch.zeros((rows,), dtype=torch.int64),
        torch.zeros((rows,), dtype=torch.int64),
        torch.zeros((rows,), dtype=torch.int64),
        torch.empty((4, block, vocab), dtype=torch.float32),
        sampled_ws_default,
        vocab,
        out,
    )
    assert capture_graph.depth == 0
    assert capture_graph.predicates == [ws_direct.any_filtered] * block
    assert events == [
        ("softmax", 0, 0, True),
        ("renorm", -1, 1, False),
        ("scatter", 0, 1, False),
        ("sample", 0, 0, False),
        ("softmax", 1, 0, True),
        ("renorm", -1, 1, False),
        ("scatter", 1, 1, False),
        ("sample", 1, 0, False),
        ("softmax", 2, 0, True),
        ("renorm", -1, 1, False),
        ("scatter", 2, 1, False),
        ("sample", 2, 0, False),
        ("softmax", 3, 0, True),
        ("renorm", -1, 1, False),
        ("scatter", 3, 1, False),
        ("sample", 3, 0, False),
    ]

    # Uncut variant: zero IF nodes, zero renorm/scatter,
    # and track_any_filtered=False.
    uncut_graph = _FakeCapturingGraph()
    events.clear()
    monkeypatch.setattr(
        dspark_heads, "capturing_cuda_graph_for_if_node", lambda _dev: uncut_graph
    )
    sampled_ws_uncut = dspark_heads.DsparkSampledWorkspace(
        kernel_ws=ws_direct,
        topk_topp_ws=torch.empty((16,), dtype=torch.uint8),
        pools=pools,
        renorm_probs=lambda probs, *_a, **_k: (
            events.append(("renorm", -1, uncut_graph.depth, False)) or probs
        ),
        is_batch_uncut=lambda: True,
    )
    dspark_heads.sample_dspark_block_sampled_inplace(
        torch.empty((rows, block, vocab), dtype=torch.bfloat16),
        torch.zeros((rows,), dtype=torch.int32),
        markov,
        torch.zeros((rows,), dtype=torch.int64),
        torch.zeros((rows,), dtype=torch.int64),
        torch.zeros((rows,), dtype=torch.int64),
        torch.empty((4, block, vocab), dtype=torch.float32),
        sampled_ws_uncut,
        vocab,
        out,
    )
    assert uncut_graph.depth == 0
    assert uncut_graph.predicates == []
    assert events == [
        ("softmax", 0, 0, False),
        ("sample", 0, 0, False),
        ("softmax", 1, 0, False),
        ("sample", 1, 0, False),
        ("softmax", 2, 0, False),
        ("sample", 2, 0, False),
        ("softmax", 3, 0, False),
        ("sample", 3, 0, False),
    ]

    # FlashInferSamplingBackend exposes the uncut graph variant only once
    # DSpark enables it and routes uncut/greedy batches to DSPARK_UNCUT while
    # routing any filtered request back to DEFAULT.
    fi_cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="softmax",
        enable_packed_verify=False,
        max_bs=4,
        max_draft_tokens_per_req=5,
        max_req_pool_size=8,
        vocab_size=vocab,
        device=torch.device("cpu"),
    )
    fi_backend = FlashInferSamplingBackend(fi_cfg)
    assert (
        CUDA_GRAPH_VARIANT_DSPARK_UNCUT not in fi_backend.cuda_graph_capture_variants(5)
    )
    assert not fi_backend.dspark_batch_all_uncut()

    fi_backend.enable_dspark_uncut_graph_variant()
    assert fi_backend.cuda_graph_capture_variants(1) == (CUDA_GRAPH_VARIANT_DEFAULT,)
    assert CUDA_GRAPH_VARIANT_DSPARK_UNCUT in fi_backend.cuda_graph_capture_variants(5)

    fi_backend.prepare_capture_variant(4, 5, CUDA_GRAPH_VARIANT_DEFAULT)
    assert not fi_backend.dspark_batch_all_uncut()
    fi_backend.prepare_capture_variant(4, 5, CUDA_GRAPH_VARIANT_DSPARK_UNCUT)
    assert fi_backend.dspark_batch_all_uncut()
    fi_backend.reset_capture_state()
    assert not fi_backend.dspark_batch_all_uncut()

    # Uncut stochastic + greedy batch -> DSPARK_UNCUT.
    fi_backend.prepare_step(
        [1, 2],
        [1, 2],
        [
            SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=1),
            SamplingParams(temperature=0.0, seed=2),
        ],
        num_tokens_per_req=5,
    )
    assert fi_backend.dspark_batch_all_uncut()
    assert fi_backend.cuda_graph_replay_variant(5) == CUDA_GRAPH_VARIANT_DSPARK_UNCUT

    # Mixed batch with top_p < 1.0 -> DEFAULT.
    fi_backend.prepare_step(
        [1, 3],
        [1, 3],
        [
            SamplingParams(temperature=0.8, top_k=-1, top_p=1.0, seed=3),
            SamplingParams(temperature=0.8, top_p=0.95, seed=4),
        ],
        num_tokens_per_req=5,
    )
    assert not fi_backend.dspark_batch_all_uncut()
    assert fi_backend.cuda_graph_replay_variant(5) == CUDA_GRAPH_VARIANT_DEFAULT

    # Filtered top_k -> never DSPARK_UNCUT.
    fi_backend.prepare_step(
        [4],
        [4],
        [SamplingParams(temperature=0.8, top_k=50, top_p=1.0, seed=5)],
        num_tokens_per_req=5,
    )
    assert not fi_backend.dspark_batch_all_uncut()
    assert fi_backend.cuda_graph_replay_variant(5) != CUDA_GRAPH_VARIANT_DSPARK_UNCUT

    # Idle DP rank (empty batch, sentinel slots only) -> DSPARK_UNCUT.
    fi_backend.prepare_step([], [], [], num_tokens_per_req=5)
    assert fi_backend.dspark_batch_all_uncut()
    assert fi_backend.cuda_graph_replay_variant(5) == CUDA_GRAPH_VARIANT_DSPARK_UNCUT

    # cublaslt_gemm_nt_add_inplace rejects unsupported dtypes and shapes.
    a = torch.empty((4, 8), dtype=torch.bfloat16)
    b = torch.empty((16, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP32 or BF16"):
        cublaslt_gemm_nt_add_inplace(a, b, torch.empty((4, 16), dtype=torch.float16))
    with pytest.raises(ValueError, match="BF16"):
        cublaslt_gemm_nt_add_inplace(
            a.float(), b, torch.empty((4, 16), dtype=torch.bfloat16)
        )
    with pytest.raises(ValueError, match="2D"):
        cublaslt_gemm_nt_add_inplace(
            a.unsqueeze(0), b, torch.empty((4, 16), dtype=torch.bfloat16)
        )

    # Split workspace ops reject malformed output tensors and negative history.
    values = torch.empty((2, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-negative"):
        dsv41.dspark_workspace_current(
            values,
            None,
            None,
            None,
            None,
            torch.empty((1, 2, 512), dtype=torch.bfloat16),
            -1,
            2,
        )
    with pytest.raises(ValueError, match="DSpark workspace out"):
        dsv41.dspark_workspace_current(
            values,
            None,
            None,
            None,
            None,
            torch.empty((2, 512), dtype=torch.bfloat16),
            0,
            2,
        )
    with pytest.raises(ValueError, match="accelerator device"):
        dsv41.dspark_workspace_history(
            torch.empty((1, 64, 512), dtype=torch.bfloat16),
            torch.zeros((1, 4), dtype=torch.int32),
            torch.zeros((1, 4), dtype=torch.int32),
            torch.empty((1, 2, 512), dtype=torch.bfloat16),
        )
