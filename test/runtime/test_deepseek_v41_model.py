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

"""V4.1 backbone checks. Optional upstream comparison uses DEEPSEEK_V41_REFERENCE_DIR.

All checkpoint-sized construction is on meta. CUDA checks use tiny weights and
real FlatKV arenas. Launch the distributed test with torchrun --nproc_per_node=4
and select free devices with CUDA_VISIBLE_DEVICES.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import os
import re
import sys
import time
import weakref
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from pathlib import Path
from test.runtime.test_deepseek_v41_cache import R1, R2, _backend, _extend, _tables
from test.runtime.test_deepseek_v41_engram import (
    _graph_capture,
    _mapping,
    _Tokenizer,
)
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenspeed_kernel.numerics.torch.residual import torch_mhc_mixes
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.gemm import (
    dsv4_linear_fp32,
    fp8_projection,
    grouped_fp8_projection,
    grouped_fp8_projection_quantize_fp8,
    has_grouped_fp8_projection,
    mm,
)
from tokenspeed_kernel.ops.moe import (
    MEGA_GATE_MIN_TOKENS,
    MegaMoEStagingBuffers,
    deep_gemm,
    mega_gate_warmup_token_counts,
    moe_topk,
)
from tokenspeed_kernel.ops.quantization import MXFP8Rows
from tokenspeed_kernel.ops.residual import mhc_apply_pre_quantize_fp8
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled
from tokenspeed_kernel.selection import NoKernelFoundError, kernel_override
from torch import nn

from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import CapturedRows, ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
    V41DecoderView,
    V41PrefillSpan,
)
from tokenspeed.runtime.layers.linear import LinearBase, ReplicatedLinear
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
from tokenspeed.runtime.layers.moe import expert as expert_module
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.utils import MoeBackend
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.model_loader import loader as loader_module
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import deepseek_v41 as v41
from tokenspeed.runtime.models import deepseek_v41_moe as v4
from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM
from tokenspeed.runtime.models.base.weight_update import weight_update_session
from tokenspeed.runtime.models.deepseek_v41 import (
    DeepseekV41Attention,
    DeepseekV41DecoderLayer,
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
    DeepseekV41RotaryEmbedding,
    v41_hc_post,
    v41_hc_pre,
    v41_mxfp8_config,
    v41_quantize_fp8,
)
from tokenspeed.runtime.models.deepseek_v41_engram import (
    DeepseekV41Engram,
    EngramHostAlloc,
    EngramPrefetch,
    is_engram_embed_checkpoint_name,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=120, suite="runtime-1gpu", exclusive_group="process-groups")

_ENGRAM_INDEX = "model.safetensors.index.json"


def _bind_engram_tables(model, weights, tmp_path):
    """Write Engram embed tensors to a sliceable safetensors dir; return the rest."""
    embed = {
        name: tensor
        for name, tensor in weights.items()
        if is_engram_embed_checkpoint_name(name)
    }
    rest = {name: tensor for name, tensor in weights.items() if name not in embed}
    if embed:
        save_file(embed, str(tmp_path / "engram.safetensors"), metadata=None)
        (tmp_path / _ENGRAM_INDEX).write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 0},
                    "weight_map": {name: "engram.safetensors" for name in embed},
                }
            )
        )
        model.bind_checkpoint_dir(str(tmp_path))
    return rest


def _config():
    return SimpleNamespace(
        decode_monokernel=False,
        vocab_size=128,
        max_position_embeddings=131072,
        hidden_size=128,
        num_hidden_layers=40,
        num_attention_heads=4,
        head_dim=64,
        qk_rope_head_dim=32,
        q_lora_rank=32,
        o_groups=4,
        o_lora_rank=32,
        rms_norm_eps=1e-20,
        rope_theta=10000,
        compress_rope_theta=160000,
        rope_scaling={
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 65536,
        },
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        index_n_heads=4,
        index_head_dim=32,
        index_topk=4,
        candidate_source_layer_id=20,
        candidate_block_size=8,
        candidate_topk_blocks=2,
        sliding_window=128,
        hc_mult=4,
        hc_sinkhorn_iters=3,
        hc_eps=1e-6,
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[72, 204],
        engram_max_ngram_size=4,
        engram_vocab_size=5,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=9,
        num_hash_layers=0,
        n_group=1,
        topk_group=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        hidden_act="silu",
        swiglu_limit=10.0,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        topk_method="noaux_tc",
        expert_dtype="fp4",
        tie_word_embeddings=False,
    )


def _quant():
    return Fp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        }
    )


def _ctx(backend, tokens, mode):
    return ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1 if mode == ForwardMode.EXTEND else 0,
        output_layout=ForwardOutputLayout(
            1 if mode == ForwardMode.EXTEND else 0,
            1 if mode == ForwardMode.EXTEND else 0,
            0 if mode == ForwardMode.EXTEND else 1,
            tokens if mode == ForwardMode.DECODE else 1,
        ),
        input_num_tokens=tokens,
        forward_mode=mode,
    )


def _norm(x, weight, eps):
    x32 = x.float()
    return (
        weight.float() * x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    ).to(x.dtype)


def _initialize(module):
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.dtype == torch.uint8:
                param.fill_(122 if "scale" in name else 0x22)
            elif param.dtype == torch.float8_e4m3fn:
                param.copy_((torch.rand(param.shape, device=param.device) - 0.5) * 2)
            elif "norm.weight" in name or name == "norm.weight":
                param.fill_(1)
            elif name.endswith("attn_sink"):
                param.zero_()
            else:
                param.copy_(torch.randn(param.shape, device=param.device) * 0.03)


class _DenseFFNGate(nn.Module):
    """Gate stub exposing the FFN weight for ``post_quant_warmup`` scans."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.register_parameter("bias_vl", None)
        self._owner_weight = weight

    @property
    def weight(self) -> torch.Tensor:
        return self._owner_weight


class _DenseFFN(nn.Module):
    """An explicit test double for isolating backbone order from expert kernels."""

    deferred_top_k = None

    def __init__(
        self,
        config,
        mapping,
        quant_config,
        layer_index,
        prefix,
        aux_stream,
        load_stream=None,
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.hidden_size, config.hidden_size, dtype=torch.bfloat16)
        )
        self.shared_experts = None
        self.use_mega_moe = False
        self.routed_fp8_input_buffers = False
        self.owns_ep_communication = False
        self.use_gluon_petit = False
        self.gate = _DenseFFNGate(self.weight)

    def forward(
        self,
        x,
        input_ids,
        num_global_tokens,
        max_num_tokens_per_gpu,
        ctx,
        comm_manager,
        out=None,
        staging=None,
    ):
        assert out is None and staging is None
        return F.linear(F.silu(x.float()).to(x.dtype), self.weight)

    def forward_normal_split(
        self, x, input_ids, num_global_tokens, max_num_tokens_per_gpu
    ):
        return F.linear(F.silu(x.float()).to(x.dtype), self.weight), None

    def mega_moe_staging_buffers(self, num_tokens):
        return None

    def _fused_router_kwargs(self, image_mask):
        return None

    def warmup_router(self, max_tokens):
        pass


class _Backend:
    def __init__(self, positions, requests, view=None):
        self.meta = SimpleNamespace(positions=positions, request_indices=requests)
        self.view = (
            V41DecoderView(self.meta, None, (), None, None) if view is None else view
        )
        self.calls = []
        self.global_writes = {}
        self.projections = {}
        self.swa_writes = []

    def query_metadata(self, mode):
        return self.meta

    def decoder_view(self):
        return self.view

    def compress(
        self, owner, content, scores, mode, norm_weight, norm_eps, pair_plan=None
    ):
        assert pair_plan is None
        assert content.dtype == scores.dtype == torch.float32
        positions, requests = self.meta.positions, self.meta.request_indices
        self.projections[owner] = (content.clone(), scores.clone())
        cutoff = content.shape[0] // 2 * 2
        pooled = (
            content[:cutoff].unflatten(0, (-1, 2))
            * scores[:cutoff].unflatten(0, (-1, 2)).softmax(1)
        ).sum(1)
        output = torch.zeros_like(content)
        output[1:cutoff:2] = pooled
        row_positions, row_requests = (
            torch.full_like(positions, -1),
            torch.full_like(requests, -1),
        )
        row_positions[1:cutoff:2] = positions[:cutoff:2]
        row_requests[1:cutoff:2] = requests[:cutoff:2]
        if norm_weight is not None:
            output = _norm(output.to(torch.bfloat16), norm_weight, norm_eps)
        return output, row_positions, row_requests

    def write_global(
        self, owner, main, index, positions, requests, mode, main_rope_cache
    ):
        assert main_rope_cache is None
        self.global_writes[owner] = (
            main.clone(),
            index.clone(),
            positions.clone(),
            requests.clone(),
        )

    def write_decode_swa(self, *args, **kwargs):
        # Index sources write their decode SWA rows early; the synthetic
        # attention below still receives the same rows.
        self.swa_writes.append((args, kwargs))
        return True

    def write_decode_swa_with_q_norm(self, *args, **kwargs):
        """Decline the fused write: the synthetic attention takes rotated
        queries, so the layer normalizes the q latent and rotates the query
        itself."""
        return None

    def forward_v41(
        self,
        q,
        swa,
        *,
        layer_id,
        positions,
        request_indices,
        forward_mode,
        index_q,
        index_weights,
        attn_sink,
        softmax_scale,
        index_process_group,
        swa_rope_cache,
        swa_norm_weight,
        swa_norm_eps,
        fused_decode_groups,
        out_rope_cache,
        key_rows=None,
        fp8_out=None,
        prefill_query_rope_cache=None,
        query_rope_cache=None,
        grouped_decode=None,
    ):
        assert grouped_decode is None
        assert prefill_query_rope_cache is None
        assert key_rows is None
        assert fp8_out is None
        if query_rope_cache is not None:
            # The layer deferred the query RoPE to the attention.
            dsv41.rope_inplace(q, positions, query_rope_cache, None)
        self.calls.append(
            (
                layer_id,
                q.clone(),
                swa.clone(),
                index_q,
                index_weights,
                index_process_group,
            )
        )
        assert softmax_scale == q.shape[-1] ** -0.5
        assert any(
            positions is meta.positions and requests is meta.request_indices
            for meta in (self.meta, self.view.metadata)
            for requests in (request_indices,)
        )
        return (q * 0.25).to(q.dtype)

    def plan_indexer_queries(
        self, layer_id, positions, requests, forward_mode, index_process_group
    ):
        # Projection tests use unpartitioned queries.
        return None

    def indexer_needs_scores(self, layer_id, positions, requests, mode):
        return True

    def begin_indexer_forward(self):
        pass

    def end_indexer_forward(self):
        pass

    def begin_indexer_stage(self):
        pass

    def prepare_decode_index_geometry(self, forward_mode, *, index_heads):
        # Decode builds index geometry ahead of the layers; this backend
        # keeps none.
        pass

    def prepare_reindex_index_geometry(self, forward_mode, *, index_heads):
        pass


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
# The first and last vocab shards bound the interior ones.
@pytest.mark.parametrize(
    "rank,tp_size,world_size",
    [(0, 1, 1), (0, 4, 4), (3, 4, 4), (0, 1, 4)],
)
def test_lm_head_checkpoint_and_logits_follow_model_dtype(
    device, fused, dtype, rank, tp_size, world_size, monkeypatch
):
    monkeypatch.setitem(
        global_server_args_dict, "disable_deepseek_v41_token_blacklist", True
    )
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    config = _config()
    adapter = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(adapter)
    adapter.mapping = _mapping(rank, tp_size, world_size)
    adapter.encoder_only = False
    adapter.vision = None
    adapter.model = nn.Module()
    adapter.model.expert_placement = None
    adapter.model.config = config
    adapter.model.engram_host_layout = None
    with set_default_torch_dtype(dtype), torch.device(device):
        adapter.lm_head = adapter.resolve_lm_head(
            SimpleNamespace(text_config=config), _quant(), ""
        )
    head = adapter.lm_head
    replicated = adapter.mapping.attn.has_dp
    assert isinstance(head, v41.ReplicatedLinear if replicated else v41.ParallelLMHead)
    start = 0 if replicated else rank * (config.vocab_size // tp_size)
    checkpoint = torch.zeros(
        config.vocab_size, config.hidden_size, dtype=torch.bfloat16, device="cpu"
    )
    checkpoint[start + 3 : start + 5, 0] = 1
    checkpoint[start + 4, 1] = 2**-9
    adapter.load_weights([("head.weight", checkpoint)])
    local = checkpoint[start : start + head.weight.shape[0]].to(
        device=device, dtype=dtype
    )
    assert head.weight.dtype == dtype
    torch.testing.assert_close(head.weight, local, rtol=0, atol=0)

    hidden = torch.ones(1, config.hidden_size, dtype=torch.bfloat16, device=device)
    expected = F.linear(hidden.to(dtype), local, bias=None)
    # BF16 rounds the near tie; wider dtypes retain the second token's margin.
    expected_token = 3 if dtype == torch.bfloat16 else 4
    assert expected.argmax(-1).item() == expected_token

    processor = adapter.resolve_logits_processor(SimpleNamespace(text_config=config))
    assert not processor._use_fused_lm_head
    # Check each real TP shard without collectives, including the fused helper
    # even if that helper is enabled for V4.1 in the future.
    processor.skip_all_gather = True
    processor._use_fused_lm_head = fused
    output = processor(
        input_ids=torch.zeros(1, dtype=torch.int64, device=device),
        hidden_states=hidden,
        lm_head=head,
        logits_metadata=LogitsMetadata.from_forward_context(
            _ctx(None, 1, ForwardMode.DECODE)
        ),
        aux_hidden_states=None,
    )
    assert output.next_token_logits.dtype == dtype
    torch.testing.assert_close(output.next_token_logits, expected, rtol=0, atol=0)
    assert output.next_token_logits.argmax(-1).item() == expected_token


@pytest.mark.parametrize("rank,tp_size,world_size", [(0, 1, 8), (0, 4, 4), (3, 4, 4)])
def test_ascend_lm_head_retains_fp32_logit_difference(
    rank, tp_size, world_size, monkeypatch
):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or not v41.current_platform().is_ascend_950:
        pytest.skip("requires Ascend 950")
    monkeypatch.setitem(
        global_server_args_dict, "disable_deepseek_v41_token_blacklist", False
    )
    config = _config()
    config.hidden_size, config.vocab_size = 512, 1024
    adapter = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(adapter)
    adapter.mapping = _mapping(rank, tp_size, world_size)
    with set_default_torch_dtype(torch.bfloat16), torch.device("npu"):
        head = adapter.resolve_lm_head(SimpleNamespace(text_config=config), None, "")
    weight = torch.zeros_like(head.weight, device="cpu")
    if rank == 0:
        weight[0, 0] = 10
    weight[3:5, 0] = 1
    weight[4, 1] = 2**-9
    with torch.no_grad():
        head.weight.copy_(weight)
    processor = adapter.resolve_logits_processor(SimpleNamespace(text_config=config))
    assert processor.sampled_shard_dtype(head) == torch.float32
    for rows in (0, 1, 4):
        hidden = torch.ones(
            rows, config.hidden_size, device="npu", dtype=torch.bfloat16
        )
        logits = processor._project_logits(hidden, head, None)
        expected = hidden.cpu().float() @ weight.float().T
        if rank == 0:
            expected[:, [0, 2]] = -torch.inf
        torch.testing.assert_close(logits.cpu(), expected, rtol=0, atol=0)
        assert logits.cpu().argmax(-1).tolist() == [4] * rows


@pytest.mark.parametrize("disable_blacklist", [False, True])
@pytest.mark.parametrize("fuse_argmax", [False, True])
def test_generation_token_blacklist_precedes_argmax(
    fuse_argmax, disable_blacklist, monkeypatch
):
    monkeypatch.setitem(
        global_server_args_dict,
        "disable_deepseek_v41_token_blacklist",
        disable_blacklist,
    )
    config = _config()
    config.vocab_size = 129280
    config.hidden_size = 1
    adapter = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(adapter)
    adapter.mapping = _mapping(0, 1, 1)
    with torch.device("cpu"):
        adapter.lm_head = adapter.resolve_lm_head(
            SimpleNamespace(text_config=config), None, ""
        )
    blocked = [0, 2, 129262, 129263, 129264]
    with torch.no_grad():
        adapter.lm_head.weight.zero_()
        adapter.lm_head.weight[blocked, 0] = 4
        adapter.lm_head.weight[3, 0] = 2
    processor = adapter.resolve_logits_processor(SimpleNamespace(text_config=config))
    if fuse_argmax:
        processor.fuse_argmax()

    hidden = torch.ones(1, 1)
    output = processor(
        input_ids=torch.zeros(1, dtype=torch.int64),
        hidden_states=hidden,
        lm_head=adapter.lm_head,
        logits_metadata=LogitsMetadata.from_forward_context(
            _ctx(None, 1, ForwardMode.DECODE)
        ),
        aux_hidden_states=None,
    )

    expected = F.linear(hidden, adapter.lm_head.weight)
    expected_token = 3
    if not disable_blacklist:
        expected[0, blocked] = float("-inf")
    else:
        expected_token = 0
    torch.testing.assert_close(output.next_token_logits, expected, rtol=0, atol=0)
    assert output.next_token_logits.argmax(-1).item() == expected_token
    if fuse_argmax:
        assert output.next_token_ids.item() == expected_token


@pytest.mark.parametrize("rank", [0, 3])
def test_generation_token_blacklist_uses_global_ids_on_vocab_shards(rank, monkeypatch):
    monkeypatch.setitem(
        global_server_args_dict, "disable_deepseek_v41_token_blacklist", False
    )
    config = _config()
    config.vocab_size = 129280
    config.hidden_size = 1
    adapter = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(adapter)
    adapter.mapping = _mapping(rank, 4, 4)
    with torch.device("cpu"):
        adapter.lm_head = adapter.resolve_lm_head(
            SimpleNamespace(text_config=config), None, ""
        )
    width = adapter.lm_head.weight.shape[0]
    start = rank * width
    blocked = [0, 2, 129262, 129263, 129264]
    local_blocked = [
        token_id - start for token_id in blocked if start <= token_id < start + width
    ]
    with torch.no_grad():
        adapter.lm_head.weight.zero_()
        adapter.lm_head.weight[local_blocked, 0] = 4
        adapter.lm_head.weight[3, 0] = 2
    processor = adapter.resolve_logits_processor(SimpleNamespace(text_config=config))
    # Exercise the real local shard without substituting a four-rank collective.
    processor.skip_all_gather = True

    hidden = torch.ones(1, 1)
    output = processor(
        input_ids=torch.zeros(1, dtype=torch.int64),
        hidden_states=hidden,
        lm_head=adapter.lm_head,
        logits_metadata=LogitsMetadata.from_forward_context(
            _ctx(None, 1, ForwardMode.DECODE)
        ),
        aux_hidden_states=None,
    )

    expected = F.linear(hidden, adapter.lm_head.weight)
    expected[0, local_blocked] = float("-inf")
    torch.testing.assert_close(output.next_token_logits, expected, rtol=0, atol=0)
    assert output.next_token_logits.argmax(-1).item() == 3


@pytest.mark.parametrize("batch_sizes", [(1, 5, 0), (3,)])
def test_generation_token_blacklist_scatter_matches_index_fill_across_batches(
    batch_sizes, monkeypatch
):
    """Verify scatter blacklist masking matches index_fill across batches."""
    monkeypatch.setitem(
        global_server_args_dict, "disable_deepseek_v41_token_blacklist", False
    )
    config = _config()
    config.vocab_size = 129280
    config.hidden_size = 1
    adapter = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(adapter)
    adapter.mapping = _mapping(0, 1, 1)
    with torch.device("cpu"):
        adapter.lm_head = adapter.resolve_lm_head(
            SimpleNamespace(text_config=config), None, ""
        )
    blocked = [0, 2, 129262, 129263, 129264]
    with torch.no_grad():
        adapter.lm_head.weight.copy_(
            torch.arange(config.vocab_size, dtype=torch.float32).unsqueeze(-1)
        )
    processor = adapter.resolve_logits_processor(SimpleNamespace(text_config=config))
    blocked_idx = torch.tensor(blocked, dtype=torch.int64)
    for rows in batch_sizes:
        hidden = torch.ones(rows, 1)
        logits = processor._project_logits(hidden, adapter.lm_head, None)
        expected = F.linear(hidden, adapter.lm_head.weight).index_fill(
            -1, blocked_idx, float("-inf")
        )
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_mxfp8_prefix_preserves_scale_layout():
    codes = torch.arange(5 * 128).view(5, 128).to(torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.arange(20, dtype=torch.uint8).view(5, 4)
    prefix = v41.MXFP8Rows(codes, scales, "rowwise").leading(3)
    assert torch.equal(prefix.codes.view(torch.uint8), codes[:3].view(torch.uint8))
    assert torch.equal(prefix.scales, scales[:3])
    swizzled = v41.MXFP8Rows.empty_swizzled(5, 128, codes.device)
    assert swizzled.leading(5).scales.numel() == 128 * 4
    with pytest.raises(ValueError, match="exact row count"):
        swizzled.leading(3)


def test_hc_post_rejects_unfinished_reduction(monkeypatch):
    # CUDA fuses a deferred reduction into the consumer's norm instead.
    monkeypatch.setattr(v41, "defers_all_reduce_to_mhc_post", lambda: False)
    x = torch.zeros(1, 4)
    pending = v41.V41HCPost(x, x, x, object())
    with pytest.raises(RuntimeError, match="deferred reduction"):
        pending.finish(x)
    deferred = DeferredExpertRows(
        torch.zeros(6, 4),
        torch.zeros(1, 6),
        torch.arange(6, dtype=torch.int32),
        None,
    )
    with pytest.raises(ValueError, match="Deferred expert rows require"):
        v41.V41HCPost(deferred, x, x, None)
    with pytest.raises(ValueError, match="own their shared output"):
        v41.V41HCPost(deferred, x, x, object(), addend=x)
    deferred_pending = v41.V41HCPost(deferred, x, x, object())
    assert deferred_pending.has_expert_rows
    with pytest.raises(RuntimeError, match="next attention norm"):
        deferred_pending.finish(x)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("with_addend", [False, True])
def test_hc_post_finishes_deferred_reduction_in_post(monkeypatch, fused, with_addend):
    """AMD reduces a deferred partial (plus addend) inside the HC post."""
    monkeypatch.setattr(v41, "defers_all_reduce_to_mhc_post", lambda: True)
    torch.manual_seed(7)
    x = torch.randn(3, 128, dtype=torch.bfloat16)
    addend = torch.randn(3, 128, dtype=torch.bfloat16) if with_addend else None
    residual = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    post = torch.rand(3, 4)
    comb = torch.rand(3, 4, 4)
    group = (0, 1)
    partial = x if addend is None else x + addend
    expected = v41_hc_post(partial * 2, residual, post, comb)
    events = []

    def fuse(tensor, residual_in, post_in, comb_in, reduce_group, backend, addend_in):
        assert tensor is x and addend_in is addend and backend is None
        assert residual_in is residual and post_in is post and comb_in is comb
        assert reduce_group == group
        events.append("fusion")
        return expected.clone() if fused else None

    def reduce(tensor, *, group, backend, op):
        assert backend is None and op == torch.distributed.ReduceOp.SUM
        events.append("all_reduce")
        return tensor * 2

    monkeypatch.setattr(v41, "all_reduce_mhc_post", fuse)
    monkeypatch.setattr(v41, "all_reduce", reduce)
    pending = v41.V41HCPost(x, post, comb, group, addend)
    actual = pending.finish(residual)
    assert events == (["fusion"] if fused else ["fusion", "all_reduce"])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # The consumer's HC join finishes the deferred reduction the same way.
    events.clear()
    joined = v41._v41_hc_post_pre(
        residual,
        None,
        pending,
        hc_weights=None,
        packed_weight=None,
        norm=None,
        hc_norm_eps=0.0,
        hc_eps=0.0,
        sinkhorn_iters=0,
        prefer_overlap=False,
        quantize_fp8=False,
        store_y_bf16=True,
        fp8_staging=None,
    )
    assert events == (["fusion"] if fused else ["fusion", "all_reduce"])
    torch.testing.assert_close(joined[0], expected, atol=0, rtol=0)
    assert joined[1:] == (None, None, None)


def test_decoder_layer_requires_explicit_forward_mode():
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.ced_decoder_start = 20
    with pytest.raises(ValueError, match="requires an explicit forward mode"):
        layer(
            torch.zeros(1, 4, 128),
            None,
            torch.zeros(1),
            None,
            _ctx(None, 1, None),
            pending_post=None,
            allow_ffn_reduce_fusion=False,
            capture_input=False,
            engram_prefetch=None,
        )


@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("owns_ep", [False, True])
@pytest.mark.parametrize("attention_dp", [False, True])
def test_empty_decoder_rows_complete_hc_and_preserve_ep_participation(
    monkeypatch, tokens, owns_ep, attention_dp
):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    config = _config()
    mapping = (
        v41.Mapping(
            rank=0,
            world_size=2,
            attn_tp_size=1,
            dense_tp_size=1,
            moe_tp_size=1,
            moe_ep_size=2,
        )
        if attention_dp
        else _mapping(0, 1, 1)
    )
    layer = DeepseekV41DecoderLayer(
        config,
        mapping,
        0,
        0,
        None,
        "layers.0",
        None,
        None,
        None,
        eplb_load_stream=None,
    )
    _initialize(layer)
    layer.ffn.owns_ep_communication = owns_ep
    positions = torch.arange(tokens)
    empty = torch.empty(0, dtype=torch.int64)
    query = SimpleNamespace(positions=empty, request_indices=empty)
    backend = _Backend(
        positions,
        torch.zeros_like(positions),
        V41DecoderView(query, None, (), empty, None),
    )
    ctx = _ctx(backend, tokens, ForwardMode.EXTEND if tokens else ForwardMode.IDLE)
    hidden = torch.randn(tokens, 4, config.hidden_size, dtype=torch.bfloat16)
    pre = torch.full((tokens, 4), 0.25)
    image_mask = torch.ones(tokens, dtype=torch.bool)
    completed = hidden + 1
    pending = SimpleNamespace(finish=Mock(return_value=completed)) if tokens else None
    events = []

    def attention(positions, x, ctx, reduce_output, hidden_fp8=None):
        events.append("global_kv")
        assert reduce_output
        torch.testing.assert_close(
            x, v41._v41_hc_input(completed, pre, layer.attn_norm)
        )
        return x[:0]

    def ffn(x, mask, total, maximum, *, ctx, comm_manager, out=None, staging=None):
        assert staging is None
        events.append("ffn")
        assert x.shape == (0, config.hidden_size) and mask.shape == (0,)
        assert (total, maximum) == (5, 5)
        assert ctx is None and comm_manager is None
        return x

    monkeypatch.setattr(layer.attn, "forward", attention)
    monkeypatch.setattr(layer.ffn, "forward", ffn)
    monkeypatch.setattr(
        layer.comm_manager, "moe_tp_ep_group_scattered_num_tokens", lambda ctx: [0, 5]
    )
    monkeypatch.setattr(layer.comm_manager, "get_num_tokens", lambda ctx: (5, 5))
    before = Mock(side_effect=lambda x, ctx: x)
    after = Mock(side_effect=lambda x, residual, ctx: (x, residual))
    monkeypatch.setattr(layer.comm_manager, "pre_mlp_comm", before)
    monkeypatch.setattr(layer.comm_manager, "post_mlp_comm", after)
    forbidden = Mock(
        side_effect=AssertionError("empty decoder must not run HC consumers")
    )
    for name in (
        "v41_hc_mixes",
        "try_mhc_shifted_post_pre_norm",
        "supports_all_reduce_mhc_norm",
    ):
        monkeypatch.setattr(v41, name, forbidden)
    residual, pre_out, pending_out, tap, engram_rows = layer(
        hidden,
        pre,
        positions,
        image_mask,
        ctx,
        pending_post=pending,
        allow_ffn_reduce_fusion=True,
        capture_input=True,
        engram_prefetch=None,
    )
    assert residual.shape == (0, 4, config.hidden_size)
    assert pre_out.shape == (0, 4) and pending_out is None and engram_rows is None
    torch.testing.assert_close(tap, completed.mean(1) if tokens else hidden[:, 0, :])
    assert events == (["global_kv"] if tokens else []) + (
        ["ffn"] if owns_ep or attention_dp or not tokens else []
    )
    if tokens:
        pending.finish.assert_called_once_with(hidden)
    assert (
        before.call_count
        == after.call_count
        == int(not owns_ep and (attention_dp or not tokens))
    )
    forbidden.assert_not_called()
    if owns_ep:
        with pytest.raises(ValueError, match="cannot defer its reduction"):
            layer._forward_ffn(
                hidden[:, 0, :], image_mask, ctx, defer_reduce=True, staging=None
            )


@pytest.fixture(params=[(1, 2), (2, 1)], ids=["moe-ep2", "moe-tp2"])
def ordinary_dp_model(monkeypatch, request):
    """Keep real model/communication code; emulate the missing peer and kernels.

    DP2 attention over MoE EP2, and over MoE TP2: both gather the peer's rows
    over the two-rank MoE group and reduce-scatter back.
    """
    moe_tp_size, moe_ep_size = request.param
    from tokenspeed.runtime.distributed import comm_manager
    from tokenspeed.runtime.distributed.process_group_manager import ProcessGroupManager

    mapping = v41.Mapping(
        rank=0,
        world_size=2,
        attn_tp_size=1,
        dense_tp_size=1,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
    )
    manager = ProcessGroupManager()
    group = object()
    manager.register_process_group("gloo", (0, 1), group, name="v41_decoder_counts")
    monkeypatch.setattr(manager, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(v41, "pg_manager", manager)
    monkeypatch.setattr(v41, "get_moe_backend", lambda: MoeBackend.TRITON)
    monkeypatch.setitem(global_server_args_dict, "disable_prefill_graph", True)
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)

    def exchange(counts, local, *, group):
        assert group is manager.get_process_group(
            "gloo", (0, 1), name="v41_decoder_counts"
        )
        counts[:] = [local, 2]

    def gather(x, group, scattered_num_tokens):
        assert tuple(group) == (0, 1)
        assert scattered_num_tokens[0] == len(x)
        peer = x.new_zeros((scattered_num_tokens[1], x.shape[1]))
        # A peer's image rows must travel with that peer's activations.
        if x.shape[1] == 136:
            assert x.stride(0) * x.element_size() % 16 == 0
            peer[:, 128] = 1
        return torch.cat((x, peer))

    def scatter(x, group, scattered_num_tokens):
        assert tuple(group) == (0, 1)
        assert len(x) == sum(scattered_num_tokens)
        return x[: scattered_num_tokens[0]]

    monkeypatch.setattr(torch.distributed, "all_gather_object", exchange)
    monkeypatch.setattr(comm_manager, "token_all_gather", gather)
    monkeypatch.setattr(comm_manager, "token_reduce_scatter", scatter)
    return DeepseekV41Model(_config(), mapping, None, "model", host_table=False)


@pytest.mark.parametrize("dense_tp_size", [1, 2])
@pytest.mark.parametrize("moe_tp_size,moe_ep_size", [(1, 2), (2, 1)])
def test_ordinary_dp_ep_rejects_tensor_parallel_layouts(
    monkeypatch, dense_tp_size, moe_tp_size, moe_ep_size
):
    monkeypatch.setattr(v41, "get_moe_backend", lambda: MoeBackend.TRITON)
    monkeypatch.setitem(global_server_args_dict, "disable_prefill_graph", True)
    mapping = v41.Mapping(
        rank=0,
        world_size=4,
        attn_tp_size=2,
        dense_tp_size=dense_tp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
    )
    with pytest.raises(NotImplementedError, match="V4.1 supports full TP"):
        DeepseekV41Model(_config(), mapping, None, "model", host_table=False)


@pytest.mark.parametrize(
    "backend,attn_tp_size,dense_tp_size,moe_tp_size,moe_ep_size,disable_prefill_graph",
    [
        (MoeBackend.TRITON, 1, 1, 1, 2, True),
        (MoeBackend.TRITON, 1, 1, 2, 1, True),
        (MoeBackend.TRITON, 2, 2, 1, 2, False),
        (MoeBackend.TRITON, 2, 2, 2, 1, False),
        (MoeBackend.MEGA_MOE, 1, 1, 1, 2, False),
        pytest.param(
            MoeBackend.GLUON_PETIT,
            1,
            1,
            1,
            2,
            False,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or not current_platform().is_cdna4,
                reason="Gluon Petit's pair lives on an AMD CDNA4 GPU",
            ),
        ),
    ],
)
def test_model_constructor_accepts_supported_parallel_layouts(
    monkeypatch,
    backend,
    attn_tp_size,
    dense_tp_size,
    moe_tp_size,
    moe_ep_size,
    disable_prefill_graph,
):
    mapping = v41.Mapping(
        rank=0,
        world_size=2,
        attn_tp_size=attn_tp_size,
        dense_tp_size=dense_tp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
    )
    monkeypatch.setattr("tokenspeed.runtime.layers.moe.utils.MOE_BACKEND", backend)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(
        global_server_args_dict, "disable_prefill_graph", disable_prefill_graph
    )
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    # No weights or peers are needed to exercise the real model constructor.
    monkeypatch.setattr(pg_manager, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(pg_manager, "get_device_process_group", lambda group: None)
    monkeypatch.setattr(
        expert_module,
        "kernel_moe_plan",
        lambda *args, **kwargs: {
            "solution": backend.value,
            "support_routing": False,
            "supports_precomputed_topk": True,
            "supports_deferred_finalize": False,
            "topk_weights_dtype": torch.float32,
            "weight_preprocessor": None,
            "warmup": None,
        },
    )
    config = _loader_config()
    config.hidden_size = 256
    config.engram_layer_ids = []
    with torch.device("meta"):
        model = DeepseekV41Model(config, mapping, _quant(), "model", host_table=False)
    if backend.is_mega_moe() or backend.is_gluon_petit():
        # Each prefill stage writes the very pair the layers' MegaMoE kernel
        # reads; a layer running another kernel reads none.
        if backend.is_mega_moe():
            # Isolate the meta-device count pair from other tests' CUDA graphs.
            monkeypatch.setattr(deep_gemm, "_live_requests", None)
            counts = deep_gemm.mega_moe_live_requests(model.embed_tokens.weight.device)
            native_kernel = "deep_gemm_mxfp4_mega_moe_apply"
            other_kernel = "trtllm_nvfp4_mega_moe_apply"
        else:
            from tokenspeed_kernel.ops.moe.gluon import gluon_petit_live_requests

            counts = gluon_petit_live_requests(model.embed_tokens.weight.device)
            native_kernel = "gluon_petit_mxfp4_megamoe_apply"
            other_kernel = "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply"
        for layer in model.layers:
            layer.ffn.experts.plan["apply_kernel_name"] = native_kernel
        assert model.dp_prefill_graph_live_counts() is counts
        model.layers[-1].ffn.experts.plan["apply_kernel_name"] = other_kernel
    assert model.dp_prefill_graph_live_counts() is None


def test_model_constructor_preserves_fused_ep_layout_requirement(monkeypatch):
    monkeypatch.setattr(v41, "get_moe_backend", lambda: MoeBackend.MEGA_MOE)
    mapping = v41.Mapping(
        rank=0,
        world_size=2,
        attn_tp_size=1,
        dense_tp_size=2,
        moe_tp_size=1,
        moe_ep_size=2,
    )
    with pytest.raises(NotImplementedError, match="V4.1 supports full TP"):
        DeepseekV41Model(_config(), mapping, None, "model", host_table=False)


@pytest.mark.parametrize(
    "world_size,dense_tp_size,moe_tp_size,moe_ep_size",
    [(2, 2, 2, 1), (4, 1, 2, 1)],
)
def test_per_gpu_dp_tp_moe_needs_tp1_dense_and_a_group_of_every_gpu(
    monkeypatch, world_size, dense_tp_size, moe_tp_size, moe_ep_size
):
    # Attention TP1 / DP: dense TP2 is still refused, and so is an MoE TP group
    # narrower than the world (DP4 over two MoE TP2 groups).
    monkeypatch.setattr(v41, "get_moe_backend", lambda: MoeBackend.TRITON)
    monkeypatch.setitem(global_server_args_dict, "disable_prefill_graph", True)
    mapping = v41.Mapping(
        rank=0,
        world_size=world_size,
        attn_tp_size=1,
        dense_tp_size=dense_tp_size,
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
    )
    with pytest.raises(NotImplementedError, match="V4.1 supports full TP"):
        DeepseekV41Model(_config(), mapping, None, "model", host_table=False)


@pytest.mark.parametrize("backend", [MoeBackend.MEGA_MOE, MoeBackend.GLUON_PETIT])
def test_fused_moe_rejects_attention_tp_groups_under_dp(monkeypatch, backend):
    # Attention TP2 x DP2 over two MoE EP2 groups is neither full TP nor
    # per-GPU DP; fused MoE backends no longer bypass the layout check.
    monkeypatch.setattr(v41, "get_moe_backend", lambda: backend)
    mapping = v41.Mapping(
        rank=0,
        world_size=4,
        attn_tp_size=2,
        dense_tp_size=2,
        moe_tp_size=1,
        moe_ep_size=2,
    )
    with pytest.raises(NotImplementedError, match="V4.1 supports full TP"):
        DeepseekV41Model(_config(), mapping, None, "model", host_table=False)


def test_ordinary_dp_ep_requires_disabled_prefill_graph(monkeypatch):
    monkeypatch.setattr(v41, "get_moe_backend", lambda: MoeBackend.TRITON)
    monkeypatch.setitem(global_server_args_dict, "disable_prefill_graph", False)
    mapping = v41.Mapping(
        rank=0,
        world_size=2,
        attn_tp_size=1,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=2,
    )
    with pytest.raises(ValueError, match="requires --disable-prefill-graph"):
        DeepseekV41Model(_config(), mapping, None, "model", host_table=False)


def test_decoder_counts_preserve_decode_and_fused_ep_boundaries(
    monkeypatch, ordinary_dp_model
):
    model = ordinary_dp_model
    ctx = _ctx(None, 3, ForwardMode.EXTEND)
    ctx.global_num_tokens = [9, 7]
    assert model.decoder_collective_counts(ctx, 3) == [3, 2]
    assert ctx.global_num_tokens == [9, 7]

    def forbidden(*args, **kwargs):
        raise AssertionError("decode and fused EP must not exchange host counts")

    monkeypatch.setattr(torch.distributed, "all_gather_object", forbidden)
    ctx.all_decode_or_idle = True
    assert model.decoder_collective_counts(ctx, 3) is ctx.global_num_tokens
    ctx.all_decode_or_idle = False
    model.layers[model.ced_decoder_start].ffn.owns_ep_communication = True
    assert model.decoder_collective_counts(ctx, 3) is None


def test_ordinary_dp_prefill_rejects_capture(monkeypatch, ordinary_dp_model):
    ctx = _ctx(None, 3, ForwardMode.EXTEND)
    ctx.global_num_tokens = [9, 7]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="requires --disable-prefill-graph"):
        ordinary_dp_model.decoder_collective_counts(ctx, 3)


def test_ordinary_dp_idle_rank_joins_narrowed_expert_collectives(ordinary_dp_model):
    model = ordinary_dp_model
    seen = []
    stage_counts = []

    def observe(module, args):
        seen.append(len(args[0]))

    def observe_stage(module, args):
        stage_counts.append(args[4].collective_global_num_tokens)

    handles = [layer.ffn.register_forward_pre_hook(observe) for layer in model.layers]
    handles.extend(
        layer.register_forward_pre_hook(observe_stage) for layer in model.layers
    )
    ids = torch.empty(0, dtype=torch.int64)
    ctx = _ctx(None, 0, ForwardMode.IDLE)
    ctx.global_num_tokens = [0, 2]
    hidden, captured = model(
        ids,
        ids,
        ctx,
        None,
        None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    for handle in handles:
        handle.remove()
    assert hidden.shape == (0, model.config.hidden_size) and captured is None
    # The idle rank computes the peer's rows, then scatters an empty local result.
    assert seen == [2] * model.config.num_hidden_layers
    start = model.ced_decoder_start
    assert stage_counts == [None] * start + [[0, 2]] * (len(model.layers) - start)
    assert ctx.collective_num_tokens is ctx.collective_global_num_tokens is None


@pytest.mark.parametrize("local_images", [False, True])
def test_ordinary_dp_gathers_image_mask_with_activations(
    monkeypatch, ordinary_dp_model, local_images
):
    layer = ordinary_dp_model.layers[0]
    layer.ffn.gate.bias_vl = nn.Parameter(torch.ones(1))
    x = torch.arange(3 * 128, dtype=torch.bfloat16).reshape(3, 128)
    mask = torch.tensor([True, False, True]) if local_images else None
    ctx = _ctx(None, 3, ForwardMode.EXTEND)
    ctx.global_num_tokens = [3, 2]
    expected_mask = torch.tensor([local_images, False, local_images, True, True])

    def ffn(x, image_mask, total, maximum, ctx, comm_manager, out=None):
        assert (total, maximum) == (5, 3)
        assert x.is_contiguous()
        torch.testing.assert_close(image_mask, expected_mask)
        return x + image_mask[:, None] * 8

    monkeypatch.setattr(layer.ffn, "forward", ffn)
    actual = layer._forward_ffn(x, mask, ctx, defer_reduce=False, staging=None)
    torch.testing.assert_close(actual, x + expected_mask[:3, None] * 8)


def test_idle_model_calls_every_ep_layer_with_completed_empty_state(monkeypatch):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    config = _config()
    config.engram_layer_ids = []
    model = DeepseekV41Model(config, _mapping(0, 1, 1), None, "model", host_table=False)
    model.mapping = SimpleNamespace(attn=SimpleNamespace(has_dp=True))
    calls = []
    for layer in model.layers:
        layer.ffn.owns_ep_communication = True
        monkeypatch.setattr(
            layer.comm_manager,
            "moe_tp_ep_group_scattered_num_tokens",
            lambda ctx: [0, 5],
        )

        def ffn(
            x,
            mask,
            total,
            maximum,
            *,
            ctx,
            comm_manager,
            out=None,
            staging=None,
            layer_id=layer.layer_id,
        ):
            assert staging is None
            calls.append(layer_id)
            assert x.shape == (0, config.hidden_size)
            assert (total, maximum) == (5, 5)
            return x

        monkeypatch.setattr(layer.ffn, "forward", ffn)
    ids = torch.empty(0, dtype=torch.int64)
    hidden, captured = model(
        ids,
        ids,
        _ctx(None, 0, ForwardMode.IDLE),
        None,
        None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    assert hidden.shape == (0, config.hidden_size) and captured is None
    assert calls == list(range(config.num_hidden_layers))


@pytest.mark.parametrize("attention_dp", [False, True])
def test_cache_only_narrowing_handoff_has_no_pending_hc(monkeypatch, attention_dp):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    config = _config()
    config.engram_layer_ids = []
    model = DeepseekV41Model(config, _mapping(0, 1, 1), None, "model", host_table=False)
    _initialize(model)
    model.mapping = SimpleNamespace(attn=SimpleNamespace(has_dp=attention_dp))
    model.dspark_capture_layers = (20, 21, 39)
    positions = torch.arange(3)
    empty = positions[:0]
    query = SimpleNamespace(positions=empty, request_indices=empty)
    backend = _Backend(
        positions,
        torch.zeros_like(positions),
        V41DecoderView(query, None, (), empty, None),
    )
    ctx = _ctx(backend, 3, ForwardMode.EXTEND)
    state = v41.V41RowState(
        torch.randn(3, 4, config.hidden_size, dtype=torch.bfloat16),
        torch.full((3, 4), 0.25),
        positions,
        None,
        None,
        None,
        [],
    )
    seen = []
    for layer in model.layers:
        layer.ffn.owns_ep_communication = attention_dp
        monkeypatch.setattr(
            layer.comm_manager,
            "moe_tp_ep_group_scattered_num_tokens",
            lambda ctx: [0, 5],
        )

        def ffn(
            x,
            mask,
            total,
            maximum,
            *,
            ctx,
            comm_manager,
            out=None,
            staging=None,
            layer_id=layer.layer_id,
        ):
            assert staging is None
            seen.append(layer_id)
            assert x.shape == (0, config.hidden_size)
            return x

        monkeypatch.setattr(layer.ffn, "forward", ffn)
    producer = Mock(side_effect=lambda positions, x, ctx, **kwargs: x[:0])
    monkeypatch.setattr(model.layers[20].attn, "forward", producer)
    forbidden = Mock(
        side_effect=AssertionError("empty decoder must skip HC arithmetic")
    )
    monkeypatch.setattr(v41, "v41_hc_mixes", forbidden)
    monkeypatch.setattr(v41, "v41_hc_post", forbidden)
    narrowed = model.narrowing_forward(state, ctx)
    hidden, taps = model.decoder_forward(narrowed, ctx)
    assert narrowed.rows == 0 and hidden.shape == (0, config.hidden_size)
    assert [tap.shape for tap in taps] == [(0, config.hidden_size)] * 3
    assert seen == (list(range(20, 40)) if attention_dp else [])
    producer.assert_called_once()
    forbidden.assert_not_called()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reference_fp8_floor_and_rounding(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    levels = [0.0, 1e-7, 1e-4, 448.0 / 64, 449.0 / 64, 448.0, 896.0]
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    x = (
        torch.tensor(levels, dtype=dtype, device=device)
        .unsqueeze(-1)
        .expand(-1, 32)
        .clone()
    )
    x[:, ::2].neg_()
    codes, scales = v41_quantize_fp8(x)
    amax = x.float().abs().amax(-1).clamp_min(1e-4)
    rounded = torch.tensor(
        [2.0 ** math.ceil(math.log2(float(value))) for value in amax * (1.0 / 448.0)],
        dtype=torch.float32,
        device=device,
    )
    torch.testing.assert_close(
        scales.view(torch.float8_e8m0fnu).float().flatten(), rounded, rtol=0, atol=0
    )
    expected = (x / rounded[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(codes.view(torch.uint8), expected.view(torch.uint8))
    assert int(scales[0]) == int(scales[1]) == 105
    assert v41_quantize_fp8(x[:0])[0].shape == (0, 32)


def test_scale_expansion_then_tp_and_merged_sharding():
    config = _config()
    quant = v41_mxfp8_config(_quant())
    for rank in range(4):
        mapping = _mapping(rank, 4, 4)
        attn = DeepseekV41Attention(
            config,
            mapping,
            2,
            v41._ced_decoder_start(config),
            quant,
            "model.layers.2.attn",
            aux_stream=None,
        )
        for linear in (attn.wq_a_wkv, attn.wq_b, attn.wo_b, attn.indexer.wq_b):
            shape = (linear.output_size // 32, linear.input_size // 32)
            scales = (torch.arange(math.prod(shape)).reshape(shape) % 7 + 123).to(
                torch.uint8
            )
            linear.weight_scale_inv.weight_loader(
                linear.weight_scale_inv, scales.view(torch.float8_e8m0fnu)
            )
            expected = scales.repeat_interleave(32, dim=0)
            if isinstance(linear, v41.ColumnParallelLinear):
                expected = expected.chunk(linear.tp_size, dim=0)[linear.tp_rank]
            elif isinstance(linear, v41.RowParallelLinear):
                expected = expected.chunk(4, dim=1)[rank]
            assert torch.equal(linear.weight_scale_inv, expected)
        # Shared experts consume the config through the gated MLP.
        shared = GatedMLP.tensor_parallel(
            hidden_size=128,
            intermediate_size=128,
            activation=gated_activation("silu", swiglu_limit=None),
            tp_rank=mapping.dense.tp_rank,
            tp_size=mapping.dense.tp_size,
            tp_group=mapping.dense.tp_group,
            reduce_results=False,
            fusions=(),
            quant_config=quant,
            prefix="shared",
        )
        merged = shared.gate_up_proj
        assert isinstance(merged.quant_method, v41._ReferenceFp8LinearMethod)
        assert isinstance(shared.down_proj.quant_method, v41._ReferenceFp8LinearMethod)
        scales = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
        shared.down_proj.weight_scale_inv.weight_loader(
            shared.down_proj.weight_scale_inv, scales
        )
        torch.testing.assert_close(
            shared.down_proj.weight_scale_inv,
            scales.repeat_interleave(32, dim=0).chunk(4, dim=1)[rank],
            rtol=0,
            atol=0,
        )
        for shard in (0, 1):
            scales = (torch.arange(16).reshape(4, 4) + 100 + shard).to(torch.uint8)
            merged.weight_scale_inv.weight_loader(
                merged.weight_scale_inv, scales, shard
            )
            expected = scales.repeat_interleave(32, dim=0).chunk(4, dim=0)[rank]
            assert torch.equal(
                merged.weight_scale_inv[shard * 32 : (shard + 1) * 32], expected
            )
    assert quant.weight_block_size == [1, 32]


def _complete_layer(layer, *args, pending_post=None):
    """Materialize a standalone layer so tests compare its full HC output."""
    residual, pre, pending, tap, engram_rows = DeepseekV41DecoderLayer.forward(
        layer,
        *args,
        pending_post=pending_post,
        allow_ffn_reduce_fusion=False,
        capture_input=False,
        engram_prefetch=None,
    )
    assert engram_rows is None
    return (residual if pending is None else pending.finish(residual)), pre, None, tap


@pytest.mark.parametrize("hopper", [False, True])
@pytest.mark.parametrize(
    ("kind", "rank"),
    [
        ("replicated", 0),
        ("column", 0),
        ("column", 3),
        ("merged", 0),
        ("merged", 3),
        ("row", 0),
        ("row", 3),
    ],
)
def test_reference_linear_construction_preserves_checkpoint_loading(
    monkeypatch, hopper, kind, rank
):
    # Exercise both storage contracts without requiring a Hopper allocation.
    monkeypatch.setattr(
        v41, "current_platform", lambda: SimpleNamespace(is_hopper=hopper)
    )
    quant = v41_mxfp8_config(_quant())
    kwargs = dict(
        input_size=128,
        bias=False,
        params_dtype=torch.bfloat16,
        prefix="model.proj",
    )
    if kind != "replicated":
        kwargs.update(tp_rank=rank, tp_size=4, tp_group=(0, 1, 2, 3))
    if kind == "merged":
        cls = v41.MergedColumnParallelLinear
        kwargs["output_sizes"] = [128, 128]
    else:
        kwargs["output_size"] = 128
        cls = {
            "replicated": v41.ReplicatedLinear,
            "column": v41.ColumnParallelLinear,
            "row": v41.RowParallelLinear,
        }[kind]
    layer = cls(quant_config=quant, **kwargs)
    assert isinstance(layer.quant_method, v41._ReferenceFp8LinearMethod)
    assert layer.weight.dtype == (torch.bfloat16 if hopper else torch.float8_e4m3fn)
    expected_weights, expected_scales = [], []
    for shard in range(2 if kind == "merged" else 1):
        codes = ((torch.arange(128 * 128).reshape(128, 128) % 17) - 8 + shard).to(
            torch.float8_e4m3fn
        )
        scales = (torch.arange(16).reshape(4, 4) % 7 + 120 + shard).to(torch.uint8)
        shard_args = (shard,) if kind == "merged" else ()
        layer.weight.weight_loader(layer.weight, codes, *shard_args)
        layer.weight_scale_inv.weight_loader(
            layer.weight_scale_inv, scales.view(torch.float8_e8m0fnu), *shard_args
        )
        values = codes.float()
        expanded = scales.repeat_interleave(32, dim=0)
        if kind in ("column", "merged"):
            values = values.chunk(4, dim=0)[rank]
            expanded = expanded.chunk(4, dim=0)[rank]
        elif kind == "row":
            values = values.chunk(4, dim=1)[rank]
            expanded = expanded.chunk(4, dim=1)[rank]
        expected_weights.append(values)
        expected_scales.append(expanded)
    expected_weight = torch.cat(expected_weights)
    expected_scale = torch.cat(expected_scales)
    torch.testing.assert_close(layer.weight.float(), expected_weight, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale_inv, expected_scale, rtol=0, atol=0)
    if hopper:
        layer.quant_method.process_weights_after_loading(layer)
        expected = (
            (
                expected_weight.unflatten(-1, (-1, 32))
                * expected_scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
            )
            .flatten(-2)
            .to(torch.bfloat16)
        )
        assert isinstance(layer.quant_method, v41.UnquantizedLinearMethod)
        assert layer.weight_scale_inv is None
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)


def _mix_reference(x, weight, scale, base, eps, hc_eps, iters):
    hc = x.shape[-2]
    flat = x.float().flatten(-2)
    logits = F.linear(flat, weight) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + eps
    )
    pre = (logits[..., :hc] * scale[0] + base[:hc]).sigmoid() + hc_eps
    post = (logits[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc]).sigmoid() * 2
    comb = logits[..., 2 * hc :].reshape(*x.shape[:-2], hc, hc) * scale[2] + base[
        2 * hc :
    ].reshape(hc, hc)
    comb = comb.softmax(-1) + hc_eps
    comb /= comb.sum(-2, keepdim=True) + hc_eps
    for _ in range(iters - 1):
        comb /= comb.sum(-1, keepdim=True) + hc_eps
        comb /= comb.sum(-2, keepdim=True) + hc_eps
    return pre, post, comb


@pytest.mark.parametrize(
    "tp_size,can_fuse,fusion_error",
    [(1, False, False), (2, False, False), (2, True, False), (2, True, True)],
)
@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize(
    "mode", [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED]
)
def test_attention_reduction_precedes_hc_join_unless_fusible(
    monkeypatch, tp_size, can_fuse, fusion_error, narrow, mode
):
    """Record the stream-join boundary while running real CPU layer arithmetic."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    monkeypatch.setattr(v41, "defers_all_reduce_to_mhc_post", lambda: False)
    torch.manual_seed(41)
    config = _config()
    mapping = _mapping(0, tp_size, tp_size)
    layer = DeepseekV41DecoderLayer(
        config,
        mapping,
        0,
        0 if narrow else 20,
        None,
        "layers.0",
        None,
        None,
        None,
        eplb_load_stream=None,
    )
    _initialize(layer)
    positions = torch.arange(3)
    backend = _Backend(positions, torch.zeros(3, dtype=torch.int64))
    ctx = _ctx(backend, 3, mode)
    keep = torch.tensor([2]) if narrow else None
    query = (
        SimpleNamespace(
            positions=positions[keep],
            request_indices=backend.meta.request_indices[keep],
        )
        if narrow
        else backend.meta
    )
    backend.view = V41DecoderView(query, None, (), keep, None)
    monkeypatch.setattr(layer.comm_manager, "pre_mlp_comm", lambda x, ctx: x)
    monkeypatch.setattr(layer.comm_manager, "get_num_tokens", lambda ctx: (3, 3))
    monkeypatch.setattr(
        layer.comm_manager, "post_mlp_comm", lambda x, residual, ctx: (x, residual)
    )
    events = []
    scope = layer.hc_stream_fork.scope

    @contextmanager
    def record_scope(*, enable, overlap):
        with scope(enable=enable, overlap=overlap) as fork:
            yield fork
        events.append("hc_join")

    monkeypatch.setattr(layer.hc_stream_fork, "scope", record_scope)

    def reduce(x, *, group, backend, op):
        assert group == mapping.attn.tp_group
        assert backend is None and op == torch.distributed.ReduceOp.SUM
        events.append("all_reduce")
        return x * tp_size

    anticipated_outputs = []

    def supports(x, norm_weight, group):
        assert x.shape == (query.positions.numel(), config.hidden_size)
        assert norm_weight is layer.ffn_norm.weight
        assert group == mapping.attn.tp_group
        anticipated_outputs.append((x.shape, x.dtype, x.device, x.stride()))
        return can_fuse

    def fuse(x, residual, post, comb, pre, weight, eps, group, *, fp8_out):
        assert fp8_out is None
        assert (x.shape, x.dtype, x.device, x.stride()) == anticipated_outputs[-1]
        events.append("fusion")
        if fusion_error:
            raise RuntimeError("mHC execution failed")
        residual = v41_hc_post(x * tp_size, residual, post, comb)
        return residual, v41._v41_hc_input(residual, pre, layer.ffn_norm)

    monkeypatch.setattr(v41, "all_reduce", reduce)
    preflight = Mock(side_effect=supports)
    monkeypatch.setattr(v41, "supports_all_reduce_mhc_norm", preflight)
    monkeypatch.setattr(v41, "all_reduce_mhc_norm", fuse)
    shifted = Mock(wraps=v41.try_mhc_shifted_post_pre_norm)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", shifted)
    hidden = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    pre = torch.full((3, 4), 0.25)
    args = (hidden, pre, positions, None, ctx)
    admitted = tp_size > 1 and mode.is_decode() and can_fuse
    if fusion_error and admitted:
        with pytest.raises(RuntimeError, match="mHC execution failed"):
            _complete_layer(layer, *args)
        assert events == ["hc_join", "fusion"]
        shifted.assert_not_called()
        return
    actual, actual_pre, _, _ = _complete_layer(layer, *args)
    if tp_size == 1:
        preflight.assert_not_called()
        assert events == ["hc_join", "hc_join"]
    elif not admitted:
        assert events == ["all_reduce", "hc_join", "hc_join"]
    else:
        assert events == ["hc_join", "fusion", "hc_join"]
    if tp_size > 1 and mode.is_decode():
        preflight.assert_called_once()
    else:
        preflight.assert_not_called()
    # Select communication before deferring reduction; otherwise use local HC.
    if admitted:
        shifted.assert_not_called()
    else:
        shifted.assert_called_once()
    # Admitted fusion must match ordinary reduction and HC.
    can_fuse = False
    expected, expected_pre, _, _ = _complete_layer(layer, *args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_pre, expected_pre, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,kept", [(16, None), (17, None), (33, 17), (33, 1)])
@pytest.mark.parametrize("supported", [False, True])
def test_shifted_mhc_consumes_reduced_rows_and_reuses_ffn_mixes(
    monkeypatch, tokens, kept, supported
):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(41)
    config = _config()
    mapping = _mapping(0, 2, 2)
    layer = DeepseekV41DecoderLayer(
        config,
        mapping,
        0,
        0 if kept is not None else 20,
        None,
        "layers.0",
        None,
        None,
        None,
        eplb_load_stream=None,
    )
    _initialize(layer)
    positions = torch.arange(tokens)
    backend = _Backend(positions, torch.zeros(tokens, dtype=torch.int64))
    ctx = _ctx(backend, tokens, ForwardMode.EXTEND)
    keep = torch.arange(tokens - kept, tokens) if kept is not None else None
    query = (
        backend.meta
        if keep is None
        else SimpleNamespace(
            positions=positions[keep],
            request_indices=backend.meta.request_indices[keep],
        )
    )
    backend.view = V41DecoderView(query, None, (), keep, None)
    monkeypatch.setattr(layer.comm_manager, "pre_mlp_comm", lambda x, ctx: x)
    monkeypatch.setattr(
        layer.comm_manager, "get_num_tokens", lambda ctx: (tokens, tokens)
    )
    monkeypatch.setattr(layer.comm_manager, "post_mlp_comm", lambda x, r, ctx: (x, r))
    monkeypatch.setattr(v41, "supports_all_reduce_mhc_norm", lambda *args: False)
    events, reduced = [], []

    def reduce(x, **kwargs):
        events.append("reduce")
        reduced.append(x * 2)
        return reduced[-1]

    def shifted(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        iters,
        norm_weight,
        norm_eps,
    ):
        events.append("shifted")
        assert x is reduced[-1]
        assert x.shape[0] == (tokens if kept is None else kept)
        assert weight is layer.hc_ffn_fn
        if not supported:
            return None
        residual = v41_hc_post(x, residual, post, comb)
        # The input consumes attention pre; the returned pre belongs to FFN.
        y = _norm(v41_hc_pre(residual, pre), norm_weight, norm_eps)
        mixes = _mix_reference(residual, weight, scale, base, rms_eps, hc_eps, iters)
        return residual, y, *mixes

    monkeypatch.setattr(v41, "all_reduce", reduce)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", shifted)
    mixes = Mock(wraps=v41.v41_hc_mixes)
    monkeypatch.setattr(v41, "v41_hc_mixes", mixes)
    hidden = torch.randn(tokens, 4, 128, dtype=torch.bfloat16)
    pre = torch.rand(tokens, 4)
    args = (hidden, pre, positions, None, ctx)
    actual = _complete_layer(layer, *args)
    # Local fusion consumes the reduced output, including small/narrowed inputs.
    assert events == ["reduce", "shifted"]
    assert mixes.call_count == (1 if supported else 2)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *args: None)
    expected = _complete_layer(layer, *args)
    for got, ref in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
    assert actual[2] is expected[2] is None


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_nvidia
    or current_platform().arch_version.major != 10,
    reason="requires an SM100-family GPU",
)
@pytest.mark.parametrize(
    "tokens,kept",
    [
        (33, None),
        (33, 1),
        (33, 17),
        (129, 128),
    ],
)
@pytest.mark.parametrize("has_stream", [False, True])
@pytest.mark.parametrize("mega_moe", [False, True])
@pytest.mark.parametrize(
    "mode", [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED]
)
def test_shifted_mhc_gpu_layer_matches_fallback(
    monkeypatch, tokens, kept, has_stream, mega_moe, mode
):
    """Run real HC kernels through the layer, isolating attention/experts."""
    torch.manual_seed(41)
    hidden = 5120
    mapping = _mapping(0, 1, 1)
    positions = torch.arange(tokens, device="cuda")
    backend = _Backend(positions, torch.zeros_like(positions))
    ctx = _ctx(backend, tokens, mode)
    keep = (
        torch.arange(tokens - kept, tokens, device="cuda") if kept is not None else None
    )
    query = (
        backend.meta
        if keep is None
        else SimpleNamespace(
            positions=positions[keep],
            request_indices=backend.meta.request_indices[keep],
        )
    )
    backend.view = V41DecoderView(query, None, (), keep, None)

    class Attention:
        def __init__(self):
            self.mapping = mapping
            self.wq_a_wkv = SimpleNamespace(quant_method=None)

        @v41.break_point
        def __call__(
            self,
            positions,
            x,
            ctx,
            reduce_output,
            hidden_fp8=None,
            decoder_view=None,
        ):
            assert decoder_view is None
            assert reduce_output and hidden_fp8 is None
            return x.sin() if keep is None else x[keep].sin()

    class FFN:
        routed_fp8_input_buffers = False
        use_mega_moe = mega_moe
        owns_ep_communication = mega_moe
        use_gluon_petit = False
        shared_experts = None

        def __init__(self):
            # Whether each staging-buffer request came during graph capture.
            self.staging_requests = []

        def mega_moe_staging_buffers(self, num_tokens):
            self.staging_requests.append(
                v41.is_breakable_capture_active()
                or torch.cuda.is_current_stream_capturing()
            )
            return None

        def __call__(self, x, *args, staging=None, **kwargs):
            assert staging is None
            return x.tanh()

    def norm():
        return SimpleNamespace(
            weight=torch.ones(hidden, device="cuda", dtype=torch.bfloat16),
            variance_epsilon=1e-20,
        )

    def weight():
        return torch.randn(24, 4 * hidden, device="cuda") * 0.03

    class Layer(SimpleNamespace):
        _attention_sublayer = DeepseekV41DecoderLayer._attention_sublayer
        _forward_ffn = DeepseekV41DecoderLayer._forward_ffn
        _ffn_context = DeepseekV41DecoderLayer._ffn_context

    layer = Layer(
        layer_id=0,
        monokernel=None,
        hc_attn_packed_weight=None,
        hc_ffn_packed_weight=None,
        hc_ffn_balance=None,
        hc_attn_shifted_weight=None,
        hc_ffn_shifted_weight=None,
        ced_decoder_start=0 if kept is not None else 20,
        norm_eps=1e-20,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        hc_stream_fork=v41.StreamFork(torch.cuda.Stream() if has_stream else None),
        engram_prefetch_fork=v41.StreamFork(None),
        attn=Attention(),
        ffn=FFN(),
        attn_norm=norm(),
        ffn_norm=norm(),
        hc_attn_fn=weight(),
        hc_attn_scale=torch.ones(3, device="cuda"),
        hc_attn_base=torch.zeros(24, device="cuda"),
        hc_ffn_fn=weight(),
        hc_ffn_scale=torch.ones(3, device="cuda"),
        hc_ffn_base=torch.zeros(24, device="cuda"),
        comm_manager=SimpleNamespace(
            mapping=mapping,
            moe_tp_ep_group_scattered_num_tokens=lambda ctx: [
                tokens if kept is None else kept
            ],
            pre_mlp_comm=lambda x, ctx: x,
            get_num_tokens=lambda ctx: (tokens, tokens),
            moe_output_all_reduced=lambda ctx: False,
            post_mlp_comm=lambda x, r, ctx: (x, r),
        ),
    )
    residual = torch.randn(tokens, 4, hidden, device="cuda", dtype=torch.bfloat16)
    pre = torch.rand(tokens, 4, device="cuda")
    args = (layer, residual, pre, positions, None, ctx)
    native = v41.try_mhc_shifted_post_pre_norm
    captured_native = False

    def shifted(*args):
        nonlocal captured_native
        result = native(*args)
        assert result is not None
        captured_native |= torch.cuda.is_current_stream_capturing()
        return result

    calls = Mock(side_effect=shifted)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", calls)
    scopes = []
    scope = layer.hc_stream_fork.scope

    @contextmanager
    def record_scope(*, enable, overlap):
        scopes.append(enable)
        with scope(enable=enable, overlap=overlap) as fork:
            yield fork

    monkeypatch.setattr(layer.hc_stream_fork, "scope", record_scope)
    actual = _complete_layer(*args)
    # The phase, not CUDA Graph state or row count, selects the HC preference.
    use_mega = not (mode.is_decode() and has_stream)
    assert calls.call_count == int(use_mega)
    # The MegaMHC join asks the experts for their staging buffers.
    assert layer.ffn.staging_requests == [False] * int(use_mega)
    assert scopes == [mode.is_decode() and has_stream, has_stream and not use_mega]
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *args: None)
    scopes.clear()
    expected = _complete_layer(*args)
    # A native decline restores the auxiliary FFN stream.
    assert scopes == [mode.is_decode() and has_stream, has_stream]
    for got, ref in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(got, ref, atol=0.03, rtol=0.02)
    assert actual[2] is expected[2] is None

    if mode == ForwardMode.DECODE and kept in (17, 128) and has_stream:
        monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", shifted)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                _complete_layer(*args)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with _graph_capture(graph, stream=stream):
            captured = _complete_layer(*args)
        for _ in range(3):
            residual.normal_()
            pre.uniform_()
            graph.replay()
            eager = _complete_layer(*args)
            for got, ref in zip(captured[:2], eager[:2], strict=True):
                torch.testing.assert_close(got, ref, atol=0.03, rtol=0.02)

    if mode == ForwardMode.EXTEND and kept == 128 and has_stream:
        from tokenspeed.runtime.execution.breakable_cuda_graph import (
            BreakableCapture,
            active_forward,
        )

        monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", shifted)
        cap = BreakableCapture(
            run_segments_while_capturing=True,
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
        )
        with active_forward(ctx):
            cap.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cap.stream):
                for _ in range(2):
                    _complete_layer(*args)
            cap.stream.synchronize()
            scopes.clear()
            with cap:
                captured = _complete_layer(*args)
            # Attention stays at its eager break; its consumer captures the native join.
            assert captured_native
            assert scopes == [False, False]
            for _ in range(3):
                residual.normal_()
                pre.uniform_()
                cap.replay()
                eager = _complete_layer(*args)
                for got, ref in zip(captured[:2], eager[:2], strict=True):
                    torch.testing.assert_close(got, ref, atol=0.03, rtol=0.02)
    # No forward asks for staging buffers while a graph captures it.
    assert not any(layer.ffn.staging_requests)


def _require_packed_mhc():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires the Blackwell packed mHC kernel")
    pytest.importorskip("tvm_ffi")
    hardware_info = pytest.importorskip("cutlass.utils.hardware_info").HardwareInfo
    torch.empty(1, device="cuda")  # Establish the CUDA context for the driver probe.
    hardware = hardware_info(torch.cuda.current_device())
    if hardware.get_max_active_clusters(16) == 0:
        pytest.skip("requires 16-CTA cluster support")


def _packed_mhc_layer_case(rows, kept, mode, has_stream):
    torch.manual_seed(41)
    config = _config()
    config.hidden_size = 5120
    config.hc_sinkhorn_iters = 20
    # CED narrows the rows between attention and the FFN at its first decoder layer.
    ced_start = 3 if kept is not None else 20
    with (
        pytest.MonkeyPatch.context() as patch,
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        patch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
        layer = DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            3,
            ced_start,
            None,
            "layers.3",
            None,
            torch.cuda.Stream() if has_stream else None,
            None,
            eplb_load_stream=None,
        )
        _initialize(layer)
        residual = torch.randn(rows, 4, config.hidden_size)
        pre, post = torch.rand(2, rows, 4, dtype=torch.float32)
        pending = v41.V41HCPost(
            residual[:, 0].contiguous(),
            post,
            torch.rand(rows, 4, 4, dtype=torch.float32),
            None,
        )
        positions = torch.arange(rows)
        requests = torch.zeros_like(positions)
    view = None
    if kept is not None:
        tail = slice(rows - kept, rows)
        metadata = SimpleNamespace(
            positions=positions[tail], request_indices=requests[tail]
        )
        view = V41DecoderView(metadata, None, (), positions[tail], None)

    def forward():
        ctx = _ctx(_Backend(positions, requests, view), rows, mode)
        return _complete_layer(
            layer, residual, pre, positions, None, ctx, pending_post=pending
        )[0]

    return layer, forward


def _capture_mhc_step(forward, saver):
    with saver.region(tag="weights", enable_cpu_backup=True):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward()
        stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
        output = forward()
    graph.replay()
    return graph, output


@pytest.mark.parametrize(
    "rows,kept,mode,has_stream,expected",
    [
        (16, None, ForwardMode.DECODE, True, ["attn", "ffn"]),
        (16, None, ForwardMode.DECODE, False, ["attn", "ffn"]),
        (17, None, ForwardMode.DECODE, True, ["ffn"]),
        (336, None, ForwardMode.DECODE, True, ["ffn"]),
        (337, None, ForwardMode.DECODE, True, []),
        (337, 336, ForwardMode.DECODE, True, ["ffn"]),
        (16, None, ForwardMode.EXTEND, True, []),
        (16, None, ForwardMode.MIXED, True, []),
    ],
)
@torch.inference_mode()
def test_packed_mhc_uses_consumer_decode_rows(rows, kept, mode, has_stream, expected):
    _require_packed_mhc()
    saver = TorchMemorySaverAdapter.create(enable=False, device="cuda")
    layer, forward = _packed_mhc_layer_case(rows, kept, mode, has_stream)
    layer.prepare_decode_mhc_weights()
    graph, output = _capture_mhc_step(forward, saver)
    reference = output.clone()
    used = []
    for name, weight in (
        ("attn", layer.hc_attn_packed_weight),
        ("ffn", layer.hc_ffn_packed_weight),
    ):
        if weight is not None:
            saved = weight.clone()
            weight.zero_()
            graph.replay()
            if not torch.equal(output, reference):
                used.append(name)
            weight.copy_(saved)
    assert used == expected


@pytest.mark.parametrize("kept", [None, 127])
@torch.inference_mode()
def test_packed_mhc_balance_overlaps_ffn(kept, request):
    _require_packed_mhc()
    previous = pdl_enabled()
    request.addfinalizer(lambda: pdl_enabled(previous))
    pdl_enabled(True)
    rows = 128 if kept is None else 337
    layer, forward = _packed_mhc_layer_case(rows, kept, ForwardMode.DECODE, True)
    layer.prepare_decode_mhc_weights()
    assert layer.hc_ffn_balance is not None
    saver = TorchMemorySaverAdapter.create(enable=False, device="cuda")
    graph, output = _capture_mhc_step(forward, saver)

    # Recompute the same boundary with all normalizations in the packed kernel.
    streams = layer.hc_stream_fork
    layer.hc_stream_fork = v41.StreamFork(None)
    layer.prepare_decode_mhc_weights()
    layer.hc_stream_fork = streams
    assert layer.hc_ffn_balance is None
    for _ in range(2):
        layer.hc_ffn_scale.normal_()
        graph.replay()
        assert torch.equal(output, forward())


@pytest.mark.parametrize(
    "role,numerics,dtype",
    [
        ("null", "auto", torch.float32),
        ("prefill", "auto", torch.bfloat16),
        ("decode", "rl-bitwise", torch.bfloat16),
    ],
)
def test_unused_decode_mhc_weights_skip_packing(monkeypatch, role, numerics, dtype):
    _require_packed_mhc()
    layer, _ = _packed_mhc_layer_case(1, None, ForwardMode.DECODE, False)
    layer.attn_norm.to(dtype)
    layer.ffn_norm.to(dtype)
    monkeypatch.setitem(global_server_args_dict, "disaggregation_mode", role)
    monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
    layer.prepare_decode_mhc_weights()
    assert layer.hc_attn_packed_weight is layer.hc_ffn_packed_weight is None


def _old_share_hc_residual(residual, fork, enabled):
    """The record every HC fork made before eager forwards stopped making it."""
    if enabled:
        residual.record_stream(fork.aux_stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
def test_hc_residual_waits_for_the_aux_stream_only_under_capture(enabled, capturing):
    """A freed residual stays reserved for the aux stream only in a capture.

    Captures keep the record their pools were probed with; an eager free is
    reusable at once, the fork's join guarding the aux stream's read.
    """
    fork = v41.StreamFork(torch.cuda.Stream())
    main = torch.cuda.Stream()
    pending = []

    def share_and_free():
        residual = torch.zeros(1 << 20, device="cuda")
        v41._share_hc_residual(residual, fork, enabled)
        del residual
        stats = torch.cuda.memory_stats()
        pending.append(
            stats["active_bytes.all.current"] - stats["allocated_bytes.all.current"]
        )

    torch.cuda.synchronize()
    with torch.cuda.stream(main):
        if capturing:
            graph = torch.cuda.CUDAGraph()
            with _graph_capture(graph, stream=main):
                share_and_free()
        else:
            share_and_free()
    torch.cuda.synchronize()
    (bytes_pending,) = pending
    if enabled and capturing:
        assert bytes_pending >= 4 << 20
    else:
        assert bytes_pending == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_eager_hc_fork_leaves_no_residual_pending_free(monkeypatch):
    """Eager prefill layers free each HC residual on the main stream at once.

    The aux stream's coefficient branch is slowed, so the host runs the whole
    stack ahead of it, as a 32k prefill step does. Recording the residual on
    the aux stream kept every freed one reserved (``active`` but not
    ``allocated``) until the aux stream caught up; without it, the join's
    stream order guards their reuse and nothing waits. The outputs are those
    of the recorded path, bit for bit.
    """
    torch.manual_seed(41)
    tokens, hidden, depth = 2048, 5120, 8
    residual_bytes = tokens * 4 * hidden * 2
    mapping = _mapping(0, 1, 1)
    main = torch.cuda.Stream()

    class Attention:
        def __init__(self):
            self.mapping = mapping
            self.wq_a_wkv = SimpleNamespace(quant_method=None)

        def __call__(
            self,
            positions,
            x,
            ctx,
            reduce_output,
            hidden_fp8=None,
            decoder_view=None,
        ):
            assert decoder_view is None
            assert reduce_output and hidden_fp8 is None
            return x.sin()

    class FFN:
        use_mega_moe = False
        routed_fp8_input_buffers = False
        owns_ep_communication = False
        use_gluon_petit = False
        shared_experts = None

        def mega_moe_staging_buffers(self, num_tokens):
            return None

        def __call__(self, x, *args, staging=None, **kwargs):
            assert staging is None
            return x.tanh()

    def norm():
        return SimpleNamespace(
            weight=torch.ones(hidden, device="cuda", dtype=torch.bfloat16),
            variance_epsilon=1e-6,
        )

    def weight():
        return torch.randn(24, 4 * hidden, device="cuda") * 0.03

    class Layer(SimpleNamespace):
        _attention_sublayer = DeepseekV41DecoderLayer._attention_sublayer
        _forward_ffn = DeepseekV41DecoderLayer._forward_ffn
        _ffn_context = DeepseekV41DecoderLayer._ffn_context

    with torch.cuda.stream(main):
        positions = torch.arange(tokens, device="cuda")
        backend = _Backend(positions, torch.zeros_like(positions))
        ctx = _ctx(backend, tokens, ForwardMode.EXTEND)
        layer = Layer(
            layer_id=0,
            monokernel=None,
            hc_attn_packed_weight=None,
            hc_ffn_packed_weight=None,
            hc_ffn_balance=None,
            hc_attn_shifted_weight=None,
            hc_ffn_shifted_weight=None,
            ced_decoder_start=20,
            norm_eps=1e-6,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
            hc_stream_fork=v41.StreamFork(torch.cuda.Stream()),
            engram_prefetch_fork=v41.StreamFork(None),
            attn=Attention(),
            ffn=FFN(),
            attn_norm=norm(),
            ffn_norm=norm(),
            hc_attn_fn=weight(),
            hc_attn_scale=torch.ones(3, device="cuda"),
            hc_attn_base=torch.zeros(24, device="cuda"),
            hc_ffn_fn=weight(),
            hc_ffn_scale=torch.ones(3, device="cuda"),
            hc_ffn_base=torch.zeros(24, device="cuda"),
            comm_manager=SimpleNamespace(
                mapping=mapping,
                pre_mlp_comm=lambda x, ctx: x,
                get_num_tokens=lambda ctx: (tokens, tokens),
                moe_output_all_reduced=lambda ctx: False,
                post_mlp_comm=lambda x, r, ctx: (x, r),
            ),
        )
        start = torch.randn(tokens, 4, hidden, device="cuda", dtype=torch.bfloat16)
        start_pre = torch.rand(tokens, 4, device="cuda")
    main.synchronize()

    mixes = v41.v41_hc_mixes
    branches = []

    def slow_mixes(*args):
        # Only the fork's branch runs on the aux stream; hold it back there.
        if torch.cuda.current_stream() == layer.hc_stream_fork.aux_stream:
            torch.cuda._sleep(50_000_000)
            branches.append(1)
        return mixes(*args)

    monkeypatch.setattr(v41, "v41_hc_mixes", slow_mixes)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *args: None)

    def run():
        """The stack's outputs, and the most bytes pending free between layers."""
        torch.cuda.synchronize()
        branches.clear()
        pending = []
        with torch.cuda.stream(main):
            residual, pre, post = start.clone(), start_pre.clone(), None
            for _ in range(depth):
                residual, pre, post, _, _ = DeepseekV41DecoderLayer.forward(
                    layer,
                    residual,
                    pre,
                    positions,
                    None,
                    ctx,
                    pending_post=post,
                    allow_ffn_reduce_fusion=False,
                    capture_input=False,
                    engram_prefetch=None,
                )
                stats = torch.cuda.memory_stats()
                pending.append(
                    stats["active_bytes.all.current"]
                    - stats["allocated_bytes.all.current"]
                )
            out = post.finish(residual)
        torch.cuda.synchronize()
        # Prefill forks only the FFN's coefficients, on every layer.
        assert len(branches) == depth
        return (out, pre), max(pending)

    expected, join_pending = run()
    monkeypatch.setattr(v41, "_share_hc_residual", _old_share_hc_residual)
    retries = torch.cuda.memory_stats()["num_alloc_retries"]
    old, old_pending = run()
    # A cudaMalloc retry (other tests filling the GPU) frees every pending block.
    flushed = torch.cuda.memory_stats()["num_alloc_retries"] > retries
    monkeypatch.undo()
    monkeypatch.setattr(v41, "v41_hc_mixes", slow_mixes)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *args: None)
    actual, actual_pending = run()
    print(
        f"residual {residual_bytes} B; pending free at most: old record "
        f"{old_pending} B, eager join {join_pending} and {actual_pending} B"
    )
    # The recorded path holds the earlier layers' residuals for the aux stream.
    assert flushed or old_pending >= (depth - 2) * residual_bytes
    # Without it only the small coefficient tensors (read on main) can wait.
    assert actual_pending < residual_bytes // 8
    assert join_pending < residual_bytes // 8
    for got, ref, first in zip(actual, old, expected, strict=True):
        assert torch.equal(got, ref) and torch.equal(got, first)


def test_single_pass_two_layer_chain_and_comb_orientation(monkeypatch):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    config = _config()
    config.engram_layer_ids = []
    positions = torch.arange(3)
    backend = _Backend(positions, torch.zeros(3, dtype=torch.int64))
    ctx = _ctx(backend, 3, ForwardMode.EXTEND)
    torch.manual_seed(41)
    layers = [
        DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            i,
            v41._ced_decoder_start(config),
            None,
            f"layers.{i}",
            None,
            None,
            None,
            eplb_load_stream=None,
        )
        for i in (0, 1)
    ]
    for layer in layers:
        _initialize(layer)
        layer.hc_attn_scale.data.fill_(1)
        layer.hc_ffn_scale.data.fill_(1)
    initial = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    pre = torch.zeros(3, 4)
    pre[:, 0] = 1
    actual, expected = initial.clone(), initial.clone()
    actual_pre, expected_pre = pre.clone(), pre.clone()
    for layer in layers:
        actual, actual_pre, _, _ = _complete_layer(
            layer,
            actual,
            actual_pre,
            positions,
            torch.arange(3),
            ctx,
        )
        for sublayer, norm, name in (
            (layer.attn, layer.attn_norm, "attn"),
            (layer.ffn, layer.ffn_norm, "ffn"),
        ):
            pre, post, comb = torch_mhc_mixes(
                expected,
                getattr(layer, f"hc_{name}_fn"),
                getattr(layer, f"hc_{name}_scale"),
                getattr(layer, f"hc_{name}_base"),
                1e-20,
                1e-6,
                3,
            )
            collapsed = (
                (expected.float() * expected_pre.unsqueeze(-1))
                .sum(-2)
                .to(expected.dtype)
            )
            x = _norm(collapsed, norm.weight, 1e-20)
            x = (
                sublayer(positions, x, ctx, reduce_output=True)
                if name == "attn"
                else sublayer(x, None, 3, 3, None, None)
            )
            mixed = torch.stack(
                [
                    sum(
                        comb[:, source, target, None] * expected[:, source].float()
                        for source in range(4)
                    )
                    for target in range(4)
                ],
                dim=1,
            )
            expected = (post.unsqueeze(-1) * x.float().unsqueeze(-2) + mixed).to(
                x.dtype
            )
            expected_pre = pre
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_pre, expected_pre, rtol=0, atol=0)
    assert not torch.equal(actual_pre, torch.ones_like(actual_pre) / 4)
    torch.testing.assert_close(
        v41_hc_pre(actual, actual_pre),
        (actual.float() * actual_pre[..., None]).sum(-2).to(actual.dtype),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("post_only", [False, True])
@pytest.mark.parametrize("fusion", ["unavailable", "success", "error"])
@pytest.mark.parametrize(
    "mode", [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED]
)
def test_cross_layer_reduction_uses_consumer_norm(
    monkeypatch, fusion, mode, post_only, prepared
):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    monkeypatch.setattr(v41, "defers_all_reduce_to_mhc_post", lambda: post_only)
    torch.manual_seed(91)
    config = _config()
    layers = [
        DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            i,
            20,
            None,
            f"layers.{i}",
            None,
            None,
            None,
            eplb_load_stream=None,
        )
        for i in range(2)
    ]
    for layer in layers:
        _initialize(layer)
        monkeypatch.setattr(layer.comm_manager, "pre_mlp_comm", lambda x, ctx: x)
        monkeypatch.setattr(layer.comm_manager, "get_num_tokens", lambda ctx: (3, 3))
        monkeypatch.setattr(
            layer.comm_manager, "post_mlp_comm", lambda x, r, ctx: (x, r)
        )
    producer, consumer = layers
    if prepared:
        # A prepared shifted join keeps the post where the backend fuses only
        # the post; the producer stands in for the next layer's preparation.
        producer.hc_attn_shifted_weight = torch.empty(1)
    with torch.no_grad():
        consumer.attn_norm.weight.fill_(0.7)
    consumer.attn_norm.variance_epsilon = 1e-5
    group = (0, 1)
    monkeypatch.setattr(
        producer.comm_manager,
        "mapping",
        SimpleNamespace(moe=SimpleNamespace(has_tp_ep=True, tp_ep_group=group)),
    )
    monkeypatch.setattr(producer.comm_manager, "use_all_reduce", lambda *, is_moe: True)
    events = []
    original_scope = producer.hc_stream_fork.scope

    @contextmanager
    def scope(*, enable, overlap):
        with original_scope(enable=enable, overlap=overlap) as fork:
            yield fork
        events.append("join")

    def reduce(x, residual, ctx):
        events.append("reduce")
        return x * 2, residual

    def supports(x, norm_weight, tp_group):
        assert norm_weight is producer.ffn_norm.weight and tp_group == group
        return fusion != "unavailable"

    def fuse(x, residual, post, comb, pre, weight, eps, tp_group, *, fp8_out):
        assert fp8_out is None
        assert weight is consumer.attn_norm.weight
        assert eps == consumer.attn_norm.variance_epsilon and tp_group == group
        events.append("fusion")
        if fusion == "error":
            raise RuntimeError("mHC execution failed")
        residual = v41_hc_post(x * 2, residual, post, comb)
        return residual, v41._v41_hc_input(residual, pre, consumer.attn_norm)

    def supports_post(x, tp_group):
        assert tp_group == group
        return fusion != "unavailable"

    def fuse_post(x, residual, post, comb, tp_group, backend, addend):
        assert tp_group == group and backend is None
        events.append("fusion")
        if fusion == "error":
            raise RuntimeError("mHC execution failed")
        partial = x if addend is None else x + addend
        return v41_hc_post(partial * 2, residual, post, comb)

    def shifted(*args):
        if args[5] is consumer.hc_attn_fn:
            events.append("local_hc")
        return None

    monkeypatch.setattr(producer.hc_stream_fork, "scope", scope)
    monkeypatch.setattr(producer.comm_manager, "post_mlp_comm", reduce)
    admission = Mock(side_effect=supports_post if post_only else supports)
    if post_only:
        monkeypatch.setattr(v41, "supports_all_reduce_mhc_post", admission)
        monkeypatch.setattr(v41, "all_reduce_mhc_post", fuse_post)
    else:
        monkeypatch.setattr(v41, "supports_all_reduce_mhc_norm", admission)
        monkeypatch.setattr(v41, "all_reduce_mhc_norm", fuse)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", shifted)
    initial = torch.randn(3, 4, config.hidden_size, dtype=torch.bfloat16)
    initial_pre = torch.rand(3, 4)
    positions = torch.arange(3)
    ctx = _ctx(_Backend(positions, torch.zeros_like(positions)), 3, mode)

    def run():
        residual, pre, pending = initial, initial_pre, None
        for i, layer in enumerate(layers):
            residual, pre, pending, tap, engram_rows = layer(
                residual,
                pre,
                positions,
                None,
                ctx,
                pending_post=pending,
                allow_ffn_reduce_fusion=i == 0,
                capture_input=i == 1,
                engram_prefetch=None,
            )
            assert engram_rows is None
        return pending.finish(residual), pre, tap

    consulted = mode.is_decode() and not (prepared and post_only)
    admitted = consulted and fusion != "unavailable"
    if admitted and fusion == "error":
        with pytest.raises(RuntimeError, match="mHC execution failed"):
            run()
        assert events == ["join", "join", "fusion"]
        return
    actual = run()
    assert admission.call_count == int(consulted)
    assert events == (
        ["join", "join", "fusion"]
        if admitted
        else ["join", "reduce", "join", "local_hc"]
    )
    monkeypatch.setattr(v41, "supports_all_reduce_mhc_norm", lambda *args: False)
    monkeypatch.setattr(v41, "supports_all_reduce_mhc_post", lambda *args: False)
    expected = run()
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize("routed_admitted", [True, False])
@pytest.mark.parametrize("swizzled_consumer", [True, False])
def test_cross_layer_deferred_expert_rows_and_swizzled_fp8_handoff(
    monkeypatch, routed_admitted, swizzled_consumer
):
    class _DeferredFFN(_DenseFFN):
        deferred_top_k = 6

        def forward_uncombined(
            self,
            x,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            *,
            shared_x_quantized,
        ):
            assert shared_x_quantized is None
            combined = F.linear(F.silu(x.float()).to(x.dtype), self.weight)
            rows = combined.shape[0]
            routes = combined.repeat_interleave(6, dim=0)
            weights = torch.tensor(
                [0.125, 0.125, 0.125, 0.125, 0.0, 0.0], dtype=torch.float32
            ).expand(rows, 6)
            index = torch.arange(rows * 6, dtype=torch.int32)
            shared = combined * 0.5
            return DeferredExpertRows(routes, weights, index, shared)

    monkeypatch.setattr(v41, "DeepseekV41MoE", _DeferredFFN)
    monkeypatch.setattr(v41, "defers_all_reduce_to_mhc_post", lambda: False)
    torch.manual_seed(97)
    config = _config()
    quant = _quant()
    layers = [
        DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            i,
            20,
            quant if i == 1 else None,
            f"layers.{i}",
            None,
            None,
            None,
            eplb_load_stream=None,
        )
        for i in range(2)
    ]
    for layer in layers:
        _initialize(layer)
        monkeypatch.setattr(layer.comm_manager, "pre_mlp_comm", lambda x, ctx: x)
        monkeypatch.setattr(layer.comm_manager, "get_num_tokens", lambda ctx: (3, 3))
        monkeypatch.setattr(
            layer.comm_manager, "post_mlp_comm", lambda x, r, ctx: (x, r)
        )
    producer, consumer = layers
    if swizzled_consumer:
        consumer.attn.wq_a_wkv.quant_method.prepared_weight_scales = torch.empty(
            1, dtype=torch.uint8
        )
    with torch.no_grad():
        consumer.attn_norm.weight.fill_(0.7)
    consumer.attn_norm.variance_epsilon = 1e-5
    group = (0, 1)
    monkeypatch.setattr(
        producer.comm_manager,
        "mapping",
        SimpleNamespace(moe=SimpleNamespace(has_tp_ep=True, tp_ep_group=group)),
    )
    monkeypatch.setattr(producer.comm_manager, "use_all_reduce", lambda *, is_moe: True)
    monkeypatch.setattr(
        producer.comm_manager, "post_mlp_comm", lambda x, r, ctx: (x * 2, r)
    )

    admission_top_ks = []
    fuse_calls = []
    observed_hidden_fp8 = []

    def supports(x, norm_weight, tp_group, *, routed_top_k=None):
        assert norm_weight is producer.ffn_norm.weight and tp_group == group
        admission_top_ks.append(routed_top_k)
        return routed_top_k is None or routed_admitted

    def fuse(x, residual, post, comb, pre, weight, eps, tp_group, *, fp8_out):
        assert weight is consumer.attn_norm.weight
        assert eps == consumer.attn_norm.variance_epsilon and tp_group == group
        fuse_calls.append((isinstance(x, DeferredExpertRows), fp8_out))
        if isinstance(x, DeferredExpertRows):
            rows = residual.shape[0]
            gathered = x.routed[x.index.long()].float().view(rows, 6, -1)
            local = (gathered * x.weights.float().unsqueeze(-1)).sum(dim=1)
            if x.shared is not None:
                local = local + x.shared.float()
            reduced = local.to(residual.dtype) * 2
        else:
            reduced = x * 2
        residual = v41_hc_post(reduced, residual, post, comb)
        normed = v41._v41_hc_input(residual, pre, consumer.attn_norm)
        if fp8_out is not None:
            fp8_out.codes.zero_()
            fp8_out.scales.fill_(127)
        return residual, normed

    def observe_attn(
        positions, hidden, ctx, reduce_output, hidden_fp8=None, decoder_view=None
    ):
        assert reduce_output and decoder_view is None
        observed_hidden_fp8.append(hidden_fp8)
        return hidden.sin()

    monkeypatch.setattr(v41, "supports_all_reduce_mhc_norm", supports)
    monkeypatch.setattr(v41, "all_reduce_mhc_norm", fuse)
    monkeypatch.setattr(consumer.attn, "forward", observe_attn)
    initial = torch.randn(3, 4, config.hidden_size, dtype=torch.bfloat16)
    initial_pre = torch.rand(3, 4)
    positions = torch.arange(3)
    ctx = _ctx(_Backend(positions, torch.zeros_like(positions)), 3, ForwardMode.DECODE)

    def run(*, expect_deferred: bool):
        residual, pre, pending = initial, initial_pre, None
        for i, layer in enumerate(layers):
            residual, pre, pending, tap, engram_rows = layer(
                residual,
                pre,
                positions,
                None,
                ctx,
                pending_post=pending,
                allow_ffn_reduce_fusion=i == 0,
                capture_input=i == 1,
                engram_prefetch=None,
            )
            assert engram_rows is None
            if i == 0:
                assert pending.has_expert_rows is expect_deferred
        return pending.finish(residual), pre, tap

    actual = run(expect_deferred=routed_admitted)
    assert admission_top_ks == [None, 6]
    assert len(fuse_calls) == 1
    was_deferred, fp8_out = fuse_calls[0]
    assert was_deferred is routed_admitted
    if routed_admitted and swizzled_consumer:
        assert isinstance(fp8_out, MXFP8Rows)
        assert fp8_out.layout == "swizzled"
        assert observed_hidden_fp8 == [fp8_out]
    else:
        assert fp8_out is None
        assert observed_hidden_fp8 == [None]

    monkeypatch.setattr(
        v41, "supports_all_reduce_mhc_norm", lambda *args, **kwargs: False
    )
    expected = run(expect_deferred=False)
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize(
    "mode", [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED]
)
@pytest.mark.parametrize("narrow", [False, True])
def test_cross_layer_chain_preserves_engram_taps_and_stage_handoffs(
    monkeypatch, mode, narrow
):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(91)
    config = _config()
    model = v41.DeepseekV41Model(
        config, _mapping(0, 1, 1), None, "model", host_table=False
    )
    _initialize(model)
    model.initialize_engram(_Tokenizer())
    model.dspark_capture_layers = (1, 3, 14, 19, 20, 21, 39)
    positions = torch.arange(6)

    class Backend(_Backend):
        def prepare_global_selection(self, *args, **kwargs):
            # The backbone fixture returns synthetic attention output in all
            # modes; decode still performs the real projection/selection call.
            return None

    backend = Backend(positions, torch.zeros_like(positions))
    keep = torch.tensor([2, 5]) if narrow else None
    if keep is not None:
        query = SimpleNamespace(
            positions=positions[keep],
            request_indices=backend.meta.request_indices[keep],
        )
        backend.view = V41DecoderView(query, None, (), keep, None)
    ctx = _ctx(backend, 6, mode)
    ctx.capture_hidden_mode = CaptureHiddenMode.FULL
    args = (torch.tensor([0, 3, 4, 6, 3, 4]), positions, ctx, None, None)
    mask = torch.ones(6, dtype=torch.bool)
    kwargs = dict(
        engram_hash_ids=model.engram_hash(args[0], torch.full((6, 3), -1), mask),
        engram_token_mask=mask,
        image_mask=None,
    )
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *args: None)
    expected, expected_taps = model(*args, **kwargs)
    attention_weights = {
        layer.hc_attn_fn.data_ptr(): layer.layer_id for layer in model.layers
    }
    calls = []

    def shifted(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        iters,
        norm_weight,
        norm_eps,
    ):
        # Isolate cross-layer fusion from the already-covered FFN boundary.
        if weight.data_ptr() not in attention_weights:
            return None
        calls.append((attention_weights[weight.data_ptr()], x.shape[0]))
        residual = v41.v41_hc_post(x, residual, post, comb)
        norm = SimpleNamespace(weight=norm_weight, variance_epsilon=norm_eps)
        y = v41._v41_hc_input(residual, pre, norm)
        mixes = _mix_reference(residual, weight, scale, base, rms_eps, hc_eps, iters)
        return residual, y, *mixes

    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", shifted)
    mixes = Mock(wraps=v41.v41_hc_mixes)
    monkeypatch.setattr(v41, "v41_hc_mixes", mixes)
    encoded = model.encoder_forward(*args, **kwargs)
    narrowed = model.narrowing_forward(encoded, ctx)
    carry_20 = mode.is_decode()
    carry_21 = mode.is_decode() and not narrow
    # The fixed graph input rejects carried posts and stays zero-padded once
    # completed; no optional coefficient cache leaks across stage handoffs.
    statics = model.allocate_decoder_state(narrowed.rows + 3)
    if carry_21:
        assert isinstance(narrowed.pending, v41.V41HCPost)
        with pytest.raises(ValueError, match="do not land"):
            narrowed.land_into(statics)
        completed = replace(
            narrowed,
            hidden=narrowed.pending.finish(narrowed.hidden),
            pending=None,
        )
        completed.land_into(statics)
        assert not statics.hidden[completed.rows :].any()
    else:
        assert narrowed.pending is None
        narrowed.land_into(statics)
        assert not statics.hidden[narrowed.rows :].any()
    actual, taps = model.finish_forward(*model.decoder_forward(narrowed, ctx), ctx)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, ref in zip(taps, expected_taps, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
    unfused = {1, 14}
    if not carry_20:
        unfused.add(20)
    if not carry_21:
        unfused.add(21)
    expected_layers = set(range(1, 40)) - unfused
    assert [layer for layer, _ in calls] == sorted(expected_layers)
    assert all(rows == (2 if narrow and layer > 20 else 6) for layer, rows in calls)
    regular_layers = [
        attention_weights[call.args[1].data_ptr()]
        for call in mixes.call_args_list
        if call.args[1].data_ptr() in attention_weights
    ]
    assert regular_layers == sorted({0} | unfused)


@pytest.mark.parametrize("layer_id", [0, 2, 3, 20, 24])
def test_attention_owner_cast_index_and_grouped_output(layer_id):
    torch.manual_seed(100 + layer_id)
    config = _config()
    attn = DeepseekV41Attention(
        config,
        _mapping(0, 1, 1),
        layer_id,
        v41._ced_decoder_start(config),
        None,
        f"layers.{layer_id}.attn",
        aux_stream=None,
    )
    _initialize(attn)
    positions = torch.arange(6)
    requests = torch.zeros(6, dtype=torch.int64)
    backend = _Backend(positions, requests)
    ctx = _ctx(backend, 6, ForwardMode.EXTEND)
    x = torch.randn(6, 128, dtype=torch.bfloat16)
    actual = attn(positions, x, ctx, reduce_output=True)
    qr = _norm(
        F.linear(x, attn.wq_a_wkv.weight[: config.q_lora_rank]),
        attn.q_norm.weight,
        config.rms_norm_eps,
    )
    unrotated_q = F.linear(qr, attn.wq_b.weight).reshape(6, 4, 64)
    expected_q = attn.rotary_emb(unrotated_q, positions, False)
    _, q, swa, iq, iw, group = backend.calls[-1]
    torch.testing.assert_close(q, expected_q, rtol=0, atol=0)
    assert not torch.allclose(q.float().square().mean(-1), torch.ones(6, 4))
    expected_swa = attn.rotary_emb(
        _norm(
            F.linear(x, attn.wq_a_wkv.weight[config.q_lora_rank :]),
            attn.kv_norm.weight,
            config.rms_norm_eps,
        ),
        positions,
        False,
    )
    torch.testing.assert_close(swa, expected_swa, rtol=0, atol=0)
    output = attn.rotary_emb((q * 0.25).to(q.dtype), positions, True).reshape(6, 4, 64)
    grouped = torch.stack(
        [
            F.linear(output[:, g], attn.wo_a.weight.reshape(4, 32, 64)[g])
            for g in range(4)
        ],
        dim=1,
    )
    torch.testing.assert_close(
        actual, F.linear(grouped.flatten(1), attn.wo_b.weight), rtol=0, atol=0
    )
    assert group is None
    if layer_id in config.kv_source_layer_ids:
        main, index, row_pos, row_req = backend.global_writes[layer_id]
        if config.compress_ratios[layer_id] == 2:
            content, score = backend.projections[layer_id]
            pooled = (
                (content.reshape(3, 2, 64) * score.reshape(3, 2, 64).softmax(1))
                .sum(1)
                .to(torch.bfloat16)
            )
            padded = torch.zeros_like(content, dtype=torch.bfloat16)
            padded[1::2] = pooled
            pooled = padded
            assert attn.compressor.wkv_wgate.weight.dtype == torch.bfloat16
            assert content.dtype == score.dtype == torch.float32
        else:
            pooled = F.linear(x, attn.compressor.wkv.weight)
            assert attn.compressor.wkv.weight.dtype == torch.bfloat16
            assert not hasattr(attn.compressor, "wkv_wgate")
        latent = _norm(pooled, attn.compressor.norm.weight, config.rms_norm_eps)
        torch.testing.assert_close(
            main, attn.rotary_emb(latent, row_pos, False), rtol=0, atol=0
        )
        key = _norm(
            F.linear(latent, attn.indexer.wk.weight),
            attn.indexer.k_norm.weight,
            config.rms_norm_eps,
        )
        torch.testing.assert_close(
            index, attn.rotary_emb(key, row_pos, False), rtol=0, atol=0
        )
        live = row_pos >= 0
        assert row_req[live].tolist() == [0] * int(live.sum())
        assert row_pos[live].tolist() == list(
            range(0, 6, config.compress_ratios[layer_id])
        )
        assert (row_req[~live] == -1).all()
        assert (main[~live] == 0).all() and (index[~live] == 0).all()
    else:
        assert not backend.global_writes and attn.compressor is None
    if layer_id in config.index_source_layer_ids:
        assert iq.shape == (6, 4, 32)
        torch.testing.assert_close(
            iw,
            F.linear(x, attn.indexer.weights_proj.weight) * (32**-0.5 * 4**-0.5),
            rtol=0,
            atol=0,
        )
        if layer_id not in config.kv_source_layer_ids:
            assert attn.indexer.wk is None and attn.indexer.k_norm is None
    else:
        assert iq is iw is None and attn.indexer is None


@pytest.mark.parametrize("layer_id", [1, 2, 3, 24])
def test_index_source_decode_writes_swa_rows_inside_its_fork(layer_id):
    """An index source writes its decode SWA rows right after its Q
    projection, inside the stream fork, with the exact tensors forward_v41
    attends; nothing forward_v41 receives changes."""

    class Backend(_Backend):
        def prepare_global_selection(self, *args, **kwargs):
            events.append("selection")
            return None

        def write_decode_swa(self, *args, **kwargs):
            events.append("swa_write")
            return super().write_decode_swa(*args, **kwargs)

        def forward_v41(self, q, swa, **kwargs):
            events.append("attention")
            self.attended.append((swa, kwargs["positions"], kwargs))
            return super().forward_v41(q, swa, **kwargs)

    class LateBackend(Backend):
        def write_decode_swa(self, *args, **kwargs):
            # Declines, as for rows outside the refreshed decode window:
            # forward_v41 then writes them itself.
            events.append("swa_write")
            return False

    torch.manual_seed(300 + layer_id)
    config = _config()
    attn = DeepseekV41Attention(
        config,
        _mapping(0, 1, 1),
        layer_id,
        v41._ced_decoder_start(config),
        None,
        f"layers.{layer_id}.attn",
        aux_stream=None,
    )
    _initialize(attn)
    attn.wq_b.register_forward_hook(lambda *args: events.append("q_projection"))
    positions = torch.arange(6)
    x = torch.randn(6, 128, dtype=torch.bfloat16)
    events = []

    def run(backend_type):
        backend = backend_type(positions, torch.zeros(6, dtype=torch.int64))
        backend.swa_writes, backend.attended = [], []
        events.clear()
        out = attn(positions, x, _ctx(backend, 6, ForwardMode.DECODE), True)
        return out, backend, list(events)

    expected, late, late_events = run(LateBackend)
    actual, early, early_events = run(Backend)
    source = layer_id in config.index_source_layer_ids
    if source:
        assert early_events == ["selection", "q_projection", "swa_write", "attention"]
        assert late_events == early_events and not late.swa_writes
        ((args, kwargs),) = early.swa_writes
        swa, attended_positions, attended = early.attended[0]
        assert args[0] == layer_id and args[1] is swa
        assert args[2] is attended_positions is early.meta.positions
        assert args[3] is attended["request_indices"] is early.meta.request_indices
        assert args[4] is ForwardMode.DECODE
        assert kwargs == dict(
            swa_rope_cache=attended["swa_rope_cache"],
            swa_norm_weight=attended["swa_norm_weight"],
            swa_norm_eps=attended["swa_norm_eps"],
        )
    else:
        assert "swa_write" not in early_events and not early.swa_writes
        assert late_events == early_events
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, want in zip(early.calls[-1][1:], late.calls[-1][1:], strict=True):
        assert (got is None) == (want is None)
        if isinstance(got, torch.Tensor):
            assert torch.equal(got, want)


@pytest.mark.parametrize("mode", [ForwardMode.EXTEND, ForwardMode.DECODE])
def test_decode_forward_builds_index_geometry_ahead_of_its_layers(monkeypatch, mode):
    """A decode forward builds the Full sources' geometry before its first
    layer and the Reindex sources' right after the candidate source; a
    backend that builds nothing ahead yields the same outputs."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *args: None)
    torch.manual_seed(92)
    config = _config()
    config.engram_layer_ids = []
    model = DeepseekV41Model(config, _mapping(0, 1, 1), None, "model", host_table=False)
    _initialize(model)
    positions = torch.arange(6)

    class Backend(_Backend):
        def __init__(self, *args):
            super().__init__(*args)
            self.builds = []

        def prepare_global_selection(self, *args, **kwargs):
            return None

        def prepare_decode_index_geometry(self, forward_mode, *, index_heads):
            # Layers whose attention ran before the build.
            self.builds.append(("full", len(self.calls), forward_mode, index_heads))

        def prepare_reindex_index_geometry(self, forward_mode, *, index_heads):
            self.builds.append(("reindex", len(self.calls), forward_mode, index_heads))

    class PlainBackend(Backend):
        def prepare_decode_index_geometry(self, forward_mode, *, index_heads):
            pass

        def prepare_reindex_index_geometry(self, forward_mode, *, index_heads):
            pass

    def run(backend_type):
        backend = backend_type(positions, torch.zeros_like(positions))
        hidden, _ = model(
            torch.tensor([0, 3, 4, 6, 3, 4]),
            positions,
            _ctx(backend, 6, mode),
            None,
            None,
            engram_hash_ids=None,
            engram_token_mask=None,
            image_mask=None,
        )
        return hidden, backend

    expected, plain = run(PlainBackend)
    actual, early = run(Backend)
    assert not plain.builds
    heads = config.index_n_heads
    assert early.builds == (
        [("full", 0, mode, heads), ("reindex", 21, mode, heads)]
        if mode.is_decode()
        else []
    )
    assert len(early.calls) == len(plain.calls) == config.num_hidden_layers
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.EXTEND])
def test_cuda_layer_gathers_next_engram_rows_beside_its_ffn(monkeypatch, mode):
    """Verify next-layer Engram prefetch overlaps FFN in eager and graphs.

    Checks that the layer before an Engram layer gathers MXFP8 rows on the HC
    stream while its FFN runs, produces bit-for-bit identical layer and Engram
    outputs to non-prefetched execution, and joins inside decode and prefill
    captured graph segments.
    """
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )

    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(5)
    config = _config()
    rows = 5
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        layer = DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            0,
            v41._ced_decoder_start(config),
            None,
            "layers.0",
            None,
            torch.cuda.Stream(),
            None,
            eplb_load_stream=None,
        )
        _initialize(layer)
    engram = DeepseekV41Engram(
        config,
        1,
        _mapping(0, 1, 1),
        v41_mxfp8_config(_quant()),
        "model.layers.1.engram",
        "cuda",
        EngramHostAlloc("shared", "mmap", "writer"),
    )
    _initialize(engram)
    engram.wkv.quant_method.process_weights_after_loading(engram.wkv)
    ids = torch.randint(0, 72, (rows, engram.n_hash_cols), device="cuda")
    if not engram.serves_mxfp8_rows(ids):
        pytest.skip("wkv keeps BF16 weights on this GPU")
    residual = torch.randn(
        rows, 4, config.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    pre = torch.rand(rows, 4, device="cuda")
    positions = torch.arange(rows, device="cuda")
    ctx = _ctx(_Backend(positions, torch.zeros_like(positions)), rows, mode)

    def run(prefetch):
        hidden, ffn_pre, pending, _, engram_rows = DeepseekV41DecoderLayer.forward(
            layer,
            residual,
            pre,
            positions,
            None,
            ctx,
            pending_post=None,
            allow_ffn_reduce_fusion=False,
            capture_input=False,
            engram_prefetch=EngramPrefetch(engram, ids) if prefetch else None,
        )
        return pending.finish(hidden), ffn_pre, engram_rows

    def assert_rows(engram_rows):
        codes, scales = engram.mxfp8_rows(ids)
        assert torch.equal(engram_rows[0].view(torch.uint8), codes.view(torch.uint8))
        assert torch.equal(engram_rows[1], scales)

    expected_hidden, expected_pre, unrequested = run(False)
    hidden, ffn_pre, engram_rows = run(True)
    assert unrequested is None
    assert torch.equal(hidden, expected_hidden) and torch.equal(ffn_pre, expected_pre)
    assert_rows(engram_rows)
    hc_states = torch.randn(
        rows, 4, config.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    mask = torch.ones(rows, dtype=torch.bool, device="cuda")
    assert torch.equal(
        engram(hc_states, ids, mask, query_shard=None, prefetched=engram_rows),
        engram(hc_states, ids, mask, query_shard=None),
    )

    with active_forward(ctx):
        if mode.is_decode():
            capture_stream = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            capture = _graph_capture(graph, stream=capture_stream)
            replay = graph.replay
        else:
            capture = BreakableCapture(
                run_segments_while_capturing=True,
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    False, device="cuda"
                ),
            )
            capture_stream = capture.stream
            replay = capture.replay
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                run(True)
        capture_stream.synchronize()
        with capture:
            captured = run(True)
        for _ in range(2):
            ids.copy_(torch.randint(-1, 73, ids.shape, device="cuda"))
            residual.normal_()
            replay()
            torch.cuda.synchronize()
            assert_rows(captured[2])
            eager_hidden, eager_pre, _ = run(False)
            torch.testing.assert_close(captured[0], eager_hidden, atol=0.03, rtol=0.02)
            torch.testing.assert_close(captured[1], eager_pre, atol=0.03, rtol=0.02)


def test_full_40_layer_backbone_engram_and_final_mix(monkeypatch):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(7)
    config = _config()
    model = DeepseekV41Model(config, _mapping(0, 1, 1), None, "model", host_table=False)
    _initialize(model)
    model.initialize_engram(_Tokenizer())
    ids = torch.tensor([0, 3, 4, 6])
    positions = torch.arange(4)
    previous = torch.tensor([[-1, -1, -1], [0, -1, -1], [3, 0, -1], [4, 3, 0]])
    mask = torch.ones(4, dtype=torch.bool)
    hashes = model.engram_hash(ids, previous, mask)
    monkeypatch.setattr(
        model.engram_hash,
        "forward",
        lambda *args: pytest.fail("model recomputed Engram hashes"),
    )
    backend = _Backend(positions, torch.zeros(4, dtype=torch.int64))
    ctx = _ctx(backend, 4, ForwardMode.EXTEND)
    captured = []
    handle = model.layers[-1].register_forward_hook(
        lambda module, args, output: captured.append(output)
    )
    actual, aux = model(
        ids,
        positions,
        ctx,
        None,
        None,
        engram_hash_ids=hashes,
        engram_token_mask=mask,
        image_mask=None,
    )
    handle.remove()
    assert [call[0] for call in backend.calls] == list(range(40))
    assert sorted(backend.global_writes) == [2, 8, 14, 20]
    assert all(torch.isfinite(actual).flatten())
    h, last_pre, pending, tap, engram_rows = captured[0]
    assert tap is None and engram_rows is None and pending.reduce_group is None
    h = pending.finish(h)
    torch.testing.assert_close(
        actual, _norm(v41_hc_pre(h, last_pre), model.norm.weight, 1e-20), rtol=0, atol=0
    )
    assert not hasattr(model, "hc_head_fn") and aux is None
    assert not hasattr(model, "engram_previous_tokens")
    with pytest.raises(RuntimeError, match="prepared hash IDs"):
        model(
            ids,
            positions,
            ctx,
            None,
            None,
            engram_hash_ids=None,
            engram_token_mask=mask,
            image_mask=None,
        )
    with pytest.raises(RuntimeError, match="already initialized"):
        model.initialize_engram(_Tokenizer())
    adapter = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(adapter)
    forwarded = adapter.prepare_model_kwargs(
        ctx, ids, {"engram_hash_ids": hashes, "engram_token_mask": mask}
    )
    assert forwarded["engram_hash_ids"] is hashes
    assert forwarded["input_embeds"] is forwarded["pp_inbound"] is None


@pytest.mark.parametrize("attention_dp", [False, True])
def test_decoder_narrowing_projects_global_from_all_rows_then_runs_the_tail(
    monkeypatch,
    attention_dp,
    ordinary_dp_model,
):
    """Layers below the candidate source see every row; the candidate source
    writes its global KV for every row and then narrows to the decoder view;
    every later layer, its collectives and the DSpark taps run on the view;
    the sampled rows are the view's logits rows."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(7)
    config = _config()
    model = (
        ordinary_dp_model
        if attention_dp
        else DeepseekV41Model(
            config, _mapping(0, 1, 1), None, "model", host_table=False
        )
    )
    _initialize(model)
    model.initialize_engram(_Tokenizer())
    # Taps at, before and after the narrowing layer all reach the drafter in
    # the narrowed layout ctx.captured_rows reports.
    model.dspark_capture_layers = (19, 20, 39)
    # A synthetic view selects one row of request 0 and both rows of
    # request 1, independently of the backend's row-selection policy.
    ids = torch.tensor([0, 3, 4, 6, 3, 4])
    positions = torch.tensor([0, 1, 2, 3, 0, 1])
    requests = torch.tensor([0, 0, 0, 0, 1, 1])
    keep_rows = torch.tensor([3, 4, 5])
    tail = SimpleNamespace(
        positions=positions[keep_rows], request_indices=requests[keep_rows]
    )
    view = V41DecoderView(
        tail,
        tail,
        (V41PrefillSpan(0, 0, 3, 1, 3), V41PrefillSpan(1, 1, 0, 2, 0)),
        keep_rows,
        torch.tensor([0, 2]),
    )
    backend = _Backend(positions, requests, view)
    ctx = _ctx(backend, 6, ForwardMode.EXTEND)
    if attention_dp:
        ctx.global_num_tokens = [6, 2]
    ctx.bs = ctx.num_extends = 2
    ctx.output_layout = ForwardOutputLayout(2, 2, 0, 1)
    ctx.capture_hidden_mode = CaptureHiddenMode.FULL
    seen = {}
    projection_rows = {}
    original_mixes = v41.v41_hc_mixes

    def observe_mixes(hidden, weight, *args):
        if weight is model.layers[20].hc_attn_fn:
            projection_rows["hc"] = hidden.shape[0]
        return original_mixes(hidden, weight, *args)

    def observe_qkv(module, args):
        projection_rows["qkv"] = args[0].shape[0]

    monkeypatch.setattr(v41, "v41_hc_mixes", observe_mixes)

    def observe(layer_id):
        def hook(module, args):
            hidden, _, layer_positions, image_mask, layer_ctx = args
            seen[layer_id] = (
                hidden.shape[0],
                layer_positions.tolist(),
                layer_ctx.collective_num_tokens,
                layer_ctx.collective_global_num_tokens,
                v41._row_plan(
                    module.layer_id, module.ced_decoder_start, layer_ctx
                ).keep_rows
                is not None,
            )

        return hook

    handles = [
        model.layers[i].register_forward_pre_hook(observe(i)) for i in (19, 20, 21, 39)
    ]
    handles.append(
        model.layers[20].attn.wq_a_wkv.register_forward_pre_hook(observe_qkv)
    )
    previous = torch.tensor([[-1, -1, -1], [0, -1, -1], [3, 0, -1], [4, 3, 0]])
    previous = torch.cat((previous, previous[:2]))
    actual, aux = model(
        ids,
        positions,
        ctx,
        None,
        None,
        engram_hash_ids=model.engram_hash(
            ids, previous, torch.ones(6, dtype=torch.bool)
        ),
        engram_token_mask=torch.ones(6, dtype=torch.bool),
        image_mask=None,
    )
    for handle in handles:
        handle.remove()
    counts = [3, 2] if attention_dp else None
    assert seen[19] == (6, [0, 1, 2, 3, 0, 1], None, None, False)
    assert seen[20] == (6, [0, 1, 2, 3, 0, 1], 3, counts, True)
    assert seen[21] == (3, [3, 0, 1], 3, counts, False)
    assert seen[39] == (3, [3, 0, 1], 3, counts, False)
    # Changing these batch shapes can change split-K/quantized arithmetic
    # for the retained rows. Only zero-output chunks may bypass projections.
    assert projection_rows == {"hc": 6, "qkv": 6}
    rows_attended = {layer: q.shape[0] for layer, q, *_ in backend.calls}
    assert all(rows_attended[layer] == 6 for layer in range(20))
    assert all(rows_attended[layer] == 3 for layer in range(20, 40))
    # Every owner wrote from all six rows: the ratio-2 owners their pair
    # rows, the candidate source (which then narrows) every token row.
    assert sorted(backend.global_writes) == [2, 8, 14, 20]
    assert all(w[2].numel() == 6 for w in backend.global_writes.values())
    assert backend.global_writes[20][2].tolist() == positions.tolist()
    assert actual.shape == (2, config.hidden_size)
    assert [h.shape for h in aux] == [(3, config.hidden_size)] * 3
    assert ctx.captured_rows == CapturedRows(tail.positions, ((0, 1), (1, 2)))
    assert torch.isfinite(actual).all()


def test_published_ced_source_narrows_and_lands_decoder_rows(monkeypatch):
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    model = DeepseekV41Model(
        _config(), _mapping(0, 1, 1), None, "model", host_table=False
    )
    model.dspark_capture_layers = (19, 20)
    # Exercise the published-source branch on CPU without fused CUDA weights.
    monkeypatch.setattr(model, "_decoder_starts_at_source", lambda ctx: True)
    source = model.allocate_decoder_state(9)
    target = model.allocate_decoder_state(9)
    for activation in (source.hidden, source.pre_mix, *source.captured):
        activation.normal_()
    source.hashes = torch.arange(9).view(9, 1, 1)
    source.engram_token_mask = torch.ones(9, dtype=torch.bool)

    backend, tables = _backend("cpu", 2), _tables("cpu")
    ctx = _ctx(backend, 7, ForwardMode.EXTEND)
    ctx.bs = ctx.num_extends = 2
    for prompts, outputs, keep in (
        ([4, 3], 2, list(range(7))),
        ([5, 3], 1, [3, 4, 5, 6]),
        ([5, 4], 0, []),
    ):
        meta = _extend(backend, tables, [4, 3], [0, 0], [0, 0], prompts)
        source.positions[:7].copy_(meta.positions)
        ctx.output_layout = ForwardOutputLayout(2, outputs, 0, 1)
        narrowed = model.narrowing_forward(source, ctx)
        assert narrowed.rows == len(keep)
        assert narrowed.hashes is None and narrowed.engram_token_mask is None
        narrowed.land_into(target)
        for original, landed in zip(
            (source.hidden, source.pre_mix, source.positions, *source.captured),
            (target.hidden, target.pre_mix, target.positions, *target.captured),
            strict=True,
        ):
            torch.testing.assert_close(
                landed[: len(keep)], original[keep], rtol=0, atol=0
            )
            assert not landed[len(keep) :].any()


def test_staged_forward_pads_like_the_prefill_graph(monkeypatch):
    """The four stages compose to ``forward`` under the prefill graph's padding
    contract: the narrowing stage accepts an encoder state padded past the
    real rows, the decoder stage computes a fixed-row static state whose
    leading rows are the narrowed state, and the finish stage recovers the
    sampled rows, taps and the DSpark row report from the leading rows."""
    from tokenspeed.runtime.execution.breakable_cuda_graph import active_forward
    from tokenspeed.runtime.execution.prefill_graph import NarrowingPrefillModel

    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(7)
    config = _config()
    model = DeepseekV41Model(config, _mapping(0, 1, 1), None, "model", host_table=False)
    _initialize(model)
    model.initialize_engram(_Tokenizer())
    model.dspark_capture_layers = (19, 20, 39)
    assert isinstance(model, NarrowingPrefillModel)
    assert model.max_decoder_rows_per_request == 128
    assert not model.decoder_uses_engram
    ids = torch.tensor([0, 3, 4, 6, 3, 4])
    positions = torch.tensor([0, 1, 2, 3, 0, 1])
    requests = torch.tensor([0, 0, 0, 0, 1, 1])
    keep_rows = torch.tensor([3, 4, 5])
    tail = SimpleNamespace(
        positions=positions[keep_rows], request_indices=requests[keep_rows]
    )
    view = V41DecoderView(
        tail,
        tail,
        (V41PrefillSpan(0, 0, 3, 1, 3), V41PrefillSpan(1, 1, 0, 2, 0)),
        keep_rows,
        torch.tensor([0, 2]),
    )
    backend = _Backend(positions, requests, view)
    previous = torch.tensor([[-1, -1, -1], [0, -1, -1], [3, 0, -1], [4, 3, 0]])
    previous = torch.cat((previous, previous[:2]))
    mask = torch.ones(6, dtype=torch.bool)

    def whole():
        ctx = _ctx(backend, 6, ForwardMode.EXTEND)
        ctx.bs = ctx.num_extends = 2
        ctx.output_layout = ForwardOutputLayout(2, 2, 0, 1)
        ctx.capture_hidden_mode = CaptureHiddenMode.FULL
        out = model(
            ids,
            positions,
            ctx,
            None,
            None,
            engram_hash_ids=model.engram_hash(ids, previous, mask),
            engram_token_mask=mask,
            image_mask=None,
        )
        return out, ctx

    (expected, expected_aux), expected_ctx = whole()

    stage_refresh = Mock(wraps=backend.begin_indexer_stage)
    monkeypatch.setattr(backend, "begin_indexer_stage", stage_refresh)

    ctx = _ctx(backend, 6, ForwardMode.EXTEND)
    ctx.bs = ctx.num_extends = 2
    ctx.output_layout = ForwardOutputLayout(2, 2, 0, 1)
    ctx.capture_hidden_mode = CaptureHiddenMode.FULL
    assert model.decoder_rows(ctx) == 3
    state = model.encoder_forward(
        ids,
        positions,
        ctx,
        None,
        None,
        engram_hash_ids=model.engram_hash(ids, previous, mask),
        engram_token_mask=mask,
        image_mask=None,
    )
    # The layer-19 tap is taken below the candidate source, on every row.
    assert stage_refresh.call_count == 1
    assert state.rows == 6 and [tap.shape[0] for tap in state.captured] == [6]
    # An encoder graph output carries a padded tail past the real rows.
    padded = v41.V41RowState(
        torch.cat((state.hidden, torch.zeros_like(state.hidden[:2]))),
        torch.cat((state.pre_mix, torch.zeros_like(state.pre_mix[:2]))),
        torch.cat((state.positions, torch.zeros_like(state.positions[:2]))),
        None,
        torch.cat((state.hashes, torch.zeros_like(state.hashes[:2]))),
        torch.cat((state.engram_token_mask, torch.zeros(2, dtype=torch.bool))),
        [torch.cat((tap, torch.zeros_like(tap[:2]))) for tap in state.captured],
    )
    narrowed = model.narrowing_forward(padded, ctx)
    assert stage_refresh.call_count == 2
    assert narrowed.rows == 3
    assert narrowed.positions.tolist() == [3, 0, 1]
    assert narrowed.hashes is None and narrowed.engram_token_mask is None
    assert [tap.shape for tap in narrowed.captured] == [(3, config.hidden_size)] * 2
    # The decoder graph's static state: fixed rows, the narrowed state landed
    # into its leading rows, a zero tail.
    statics = model.allocate_decoder_state(8)
    assert statics.rows == 8 and len(statics.captured) == 2
    statics.hidden.fill_(3)
    narrowed.land_into(statics)
    torch.testing.assert_close(statics.hidden[:3], narrowed.hidden, rtol=0, atol=0)
    assert not statics.hidden[3:].any()
    assert statics.positions.tolist() == [3, 0, 1, 0, 0, 0, 0, 0]

    # Under the graph's ambient context the attention breaks slice the padded
    # rows down to the live metadata and the break machinery lands their
    # output back into a bucket-shaped handoff with a zero tail; the
    # row-local compute in between covers every row. Emulate the handoff
    # here, where no CUDA graph can run.
    def landed(original):
        def forward(self, positions, hidden_states, ctx, *args, **kwargs):
            out = original(self, positions, hidden_states, ctx, *args, **kwargs)
            pad = hidden_states.shape[0] - out.shape[0]
            return (
                torch.cat((out, out.new_zeros((pad, *out.shape[1:])))) if pad else out
            )

        return forward

    with active_forward(ctx), monkeypatch.context() as patched:
        patched.setattr(
            DeepseekV41Attention, "forward", landed(DeepseekV41Attention.forward)
        )
        hidden, captured = model.decoder_forward(statics, ctx)
    assert stage_refresh.call_count == 3
    assert hidden.shape == (8, config.hidden_size)
    assert [tap.shape for tap in captured] == [(8, config.hidden_size)] * 3
    actual, aux = model.finish_forward(hidden[:3], [tap[:3] for tap in captured], ctx)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for tap, expected_tap in zip(aux, expected_aux, strict=True):
        torch.testing.assert_close(tap, expected_tap, rtol=0, atol=0)
    assert ctx.captured_rows == expected_ctx.captured_rows
    # A state that does not fit, or disagrees on its optional tensors, is refused.
    with pytest.raises(ValueError, match="exceeds"):
        narrowed.land_into(model.allocate_decoder_state(2))
    with pytest.raises(ValueError, match="optional tensors"):
        narrowed.land_into(
            v41.V41RowState(
                statics.hidden,
                statics.pre_mix,
                statics.positions,
                torch.zeros(8, dtype=torch.bool),
                None,
                None,
                statics.captured,
            )
        )
    # A window-only stack (the draft) has no candidate source: the narrowing
    # stage passes through and the decoder stage sizes nothing.
    draft = copy(config)
    draft.num_hidden_layers, draft.engram_layer_ids = 2, []
    draft.kv_source_layer_ids = draft.index_source_layer_ids = []
    draft.compress_ratios = [0, 0]
    stack = DeepseekV41Model(draft, _mapping(0, 1, 1), None, "draft", host_table=False)
    _initialize(stack)
    plain = _Backend(positions, requests)
    ctx = _ctx(plain, 6, ForwardMode.EXTEND)
    state = stack.encoder_forward(
        ids,
        positions,
        ctx,
        None,
        None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    assert stack.narrowing_forward(state, ctx) is state
    hidden, captured = stack.decoder_forward(state, ctx)
    assert hidden.shape == (6, config.hidden_size) and captured == []
    assert ctx.collective_num_tokens is None


def test_upstream_rope_and_hc_methods():
    root = os.environ.get("DEEPSEEK_V41_REFERENCE_DIR")
    if root is None:
        pytest.skip("set DEEPSEEK_V41_REFERENCE_DIR for upstream parity")
    path = Path(root) / "inference/model.py"
    tree = ast.parse(path.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "precompute_freqs_cis",
            "apply_rotary_emb",
        ):
            node.decorator_list = []
            selected.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "Block":
            selected.extend(
                method
                for method in node.body
                if isinstance(method, ast.FunctionDef)
                and method.name in ("hc_pre", "hc_post")
            )
    namespace = {"torch": torch, "math": math}
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    config = _config()
    pos = torch.tensor([0, 1, 100, 70000])
    x = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    for ratio in (0, 1, 2):
        rope = DeepseekV41RotaryEmbedding(config, ratio)
        freqs = namespace["precompute_freqs_cis"](
            32, 70001, 65536 if ratio else 0, 160000 if ratio else 10000, 16, 32, 1
        )[pos]
        for inverse in (False, True):
            expected = x.clone()
            namespace["apply_rotary_emb"](expected[None, ..., -32:], freqs, inverse)
            torch.testing.assert_close(rope(x, pos, inverse), expected, rtol=0, atol=0)
    residual = torch.randn(2, 3, 4, 32, dtype=torch.bfloat16)
    sublayer = torch.randn(2, 3, 32, dtype=torch.bfloat16)
    pre = torch.rand(2, 3, 4)
    comb = torch.rand(2, 3, 4, 4)
    torch.testing.assert_close(
        v41_hc_pre(residual, pre),
        namespace["hc_pre"](None, residual, pre),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        v41_hc_post(sublayer, residual, pre, comb),
        namespace["hc_post"](None, sublayer, residual, pre, comb),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize(
    ("max_model_len", "algorithm", "rows"),
    [
        (None, None, 64),
        (64, "DSPARK", 64 + 4 * 6),
        # A shorter service keeps the checkpoint's rows.
        (32, "DSPARK", 64 + 4 * 6),
        (96, "DSPARK", 96 + 4 * 6),
    ],
)
def test_rope_tables_cover_speculation_at_the_context_limit(
    monkeypatch, ratio, max_model_len, algorithm, rows
):
    monkeypatch.setitem(global_server_args_dict, "enable_memory_saver", False)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", max_model_len)
    monkeypatch.setitem(global_server_args_dict, "speculative_algorithm", algorithm)
    monkeypatch.setitem(global_server_args_dict, "speculative_num_draft_tokens", 6)
    config = _config()
    config.max_position_embeddings = 64
    rope = DeepseekV41RotaryEmbedding(config, ratio)
    device = torch.device("cpu")
    rope._prepare_cache(device)
    angles = torch.arange(rows, dtype=torch.float32)[:, None] * rope.inv_freq
    cosine, sine = angles.cos(), angles.sin()
    forward = torch.cat((cosine, sine), dim=-1)
    for table, expected in (
        (rope.cos_sin_cache, forward),
        (rope.inverse_cos_sin_cache, torch.cat((cosine, -sine), dim=-1)),
        (rope.prepare_prefill_table(device), forward),
    ):
        torch.testing.assert_close(table, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_exact_fp8_linear_and_engram_method(monkeypatch):
    config = _config()
    quant = v41_mxfp8_config(_quant())
    with torch.device("cuda:0"):
        attn = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            0,
            v41._ced_decoder_start(config),
            quant,
            "layers.0.attn",
            aux_stream=None,
        )
    linear = attn.wq_a_wkv
    weight = torch.randn_like(linear.weight, dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    linear.weight.data.copy_(weight)
    scales = torch.full(
        (linear.output_size // 32, 4), 121, dtype=torch.uint8, device="cuda:0"
    )
    linear.weight_scale_inv.weight_loader(linear.weight_scale_inv, scales)
    linear.quant_method.process_weights_after_loading(linear)
    x = torch.randn(5, 128, dtype=torch.bfloat16, device="cuda:0")
    x[0] = 0
    x[1] *= 1e-6
    actual, _ = linear(x, block_scale=None, output_dtype=None)
    if current_platform().is_hopper:
        # Hopper expands the weights to BF16 and leaves the activations alone.
        assert linear.weight.dtype == torch.bfloat16
        assert linear.weight_scale_inv is None
        expected = F.linear(x.float(), weight.float() / 64).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
    else:
        codes, sf = v41_quantize_fp8(x)
        prequantized, _ = linear(codes, block_scale=sf, output_dtype=x.dtype)
        torch.testing.assert_close(prequantized, actual, rtol=0, atol=0)
        dequant = (
            codes.float().unflatten(-1, (-1, 32))
            * sf.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
        ).flatten(-2)
        expected = F.linear(dequant, weight.float() / 64).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.002)
        assert linear.weight.dtype == torch.float8_e4m3fn
    graph = torch.cuda.CUDAGraph()
    with _graph_capture(graph):
        captured, _ = linear(x, block_scale=None, output_dtype=None)
    x.mul_(0.5)
    graph.replay()
    torch.testing.assert_close(
        captured, linear(x, block_scale=None, output_dtype=None)[0], rtol=0, atol=0
    )


class _TinyFp8Model(BaseCausalLM):
    """One V4.1 FP8 projection behind the V4.1 weight-loading hooks."""

    def __init__(self):
        super().__init__(
            config=SimpleNamespace(), mapping=SimpleNamespace(), encoder_only=True
        )
        self.proj = ReplicatedLinear(
            input_size=128,
            output_size=256,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=v41_mxfp8_config(_quant()),
            prefix="proj",
        )
        self.monokernel = None

    def post_load_weights(self):
        DeepseekV41ForCausalLM.post_load_weights(self)

    def post_quant_warmup(self):
        DeepseekV41ForCausalLM.post_quant_warmup(self)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_sharded_state_load_prepares_fp8_scales_from_loaded_state(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    with torch.device("cuda"):
        source = _TinyFp8Model()
    source.load_weights(
        [
            (
                "proj.weight",
                torch.randn(256, 128, device="cuda").to(torch.float8_e4m3fn),
            ),
            (
                "proj.weight_scale_inv",
                torch.full((8, 4), 123, device="cuda", dtype=torch.uint8),
            ),
        ]
    )
    source.proj.quant_method.process_weights_after_loading(source.proj)
    save_file(
        {name: value.contiguous() for name, value in source.state_dict().items()},
        str(tmp_path / "model-rank-0-part-0.safetensors"),
    )

    def fresh_model(model_config, load_config):
        model = _TinyFp8Model()
        # Post-processing must not keep scales derived from pre-load contents.
        model.proj.weight_scale_inv.data.fill_(0)
        return model

    monkeypatch.setattr(loader_module, "_initialize_model", fresh_model)
    loader = loader_module.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    model = loader.load_model(
        model_config=SimpleNamespace(
            model_path=str(tmp_path),
            revision=None,
            dtype=torch.bfloat16,
            mapping=SimpleNamespace(rank=0),
        ),
        device_config=SimpleNamespace(device="cuda"),
    )
    x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(model.proj(x)[0], source.proj(x)[0], rtol=0, atol=0)


class _TinyFp8WoAModel(BaseCausalLM):
    """One V4.1 attention layer behind the V4.1 wo_a loading and warmup hooks."""

    def __init__(self, config):
        mapping = _mapping(0, 1, 1)
        super().__init__(config=SimpleNamespace(), mapping=mapping, encoder_only=True)
        layer = nn.Module()
        layer.attn = DeepseekV41Attention(
            config,
            mapping,
            0,
            0,
            v41_mxfp8_config(_quant()),
            "layers.0.attn",
            aux_stream=None,
        )
        self.model = nn.Module()
        self.model.config = config
        self.model.engram_host_layout = None
        self.model.layers = nn.ModuleList([layer])
        self.monokernel = None

    def post_load_weights(self):
        DeepseekV41ForCausalLM.post_load_weights(self)

    def post_quant_warmup(self):
        DeepseekV41ForCausalLM.post_quant_warmup(self)


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        # The test's o_lora_rank and wo_a input width.
        and has_grouped_fp8_projection(torch.device("cuda"), 128, 512)
    ),
    reason="needs a grouped FP8 kernel for wo_a",
)
@torch.inference_mode()
def test_sharded_state_load_restores_fp8_wo_a(monkeypatch, tmp_path):
    """A state dict saved after loading FP8 wo_a fits a freshly built model,
    and the sharded-state load rederives the kernels' wo_a and wo_b scales."""
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    monkeypatch.setattr(v41, "_max_forward_tokens", lambda: 32)
    config = _config()
    config.hidden_size = 256
    config.num_attention_heads = config.o_groups = 2
    config.head_dim, config.qk_rope_head_dim = 512, 64
    config.q_lora_rank = 128
    # A 128-wide wo_a group output lets FP8 kernels serve wo_a and wo_b.
    config.o_lora_rank = 128
    torch.manual_seed(17)
    with torch.device("cuda"):
        source = _TinyFp8WoAModel(config)
        a_codes = torch.randn(256, 512).to(torch.float8_e4m3fn)
        a_scales = torch.randint(118, 124, (8, 16), dtype=torch.uint8)
        b_codes = torch.randn(256, 256).to(torch.float8_e4m3fn)
        b_scales = torch.randint(118, 124, (8, 8), dtype=torch.uint8)
    pending = {}
    for field, tensor in (("weight", a_codes), ("scale", a_scales)):
        DeepseekV41ForCausalLM._load_wo_a(
            source, f"layers.0.attn.wo_a.{field}", tensor, pending
        )
    source.load_weights(
        [
            ("model.layers.0.attn.wo_b.weight", b_codes),
            ("model.layers.0.attn.wo_b.weight_scale_inv", b_scales),
        ]
    )
    source.post_load_weights()
    save_file(
        {name: value.contiguous() for name, value in source.state_dict().items()},
        str(tmp_path / "model-rank-0-part-0.safetensors"),
    )

    monkeypatch.setattr(
        loader_module,
        "_initialize_model",
        lambda model_config, load_config: _TinyFp8WoAModel(config),
    )
    loader = loader_module.ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    model = loader.load_model(
        model_config=SimpleNamespace(
            model_path=str(tmp_path),
            revision=None,
            dtype=torch.bfloat16,
            mapping=SimpleNamespace(rank=0),
        ),
        device_config=SimpleNamespace(device="cuda"),
    )
    attn = model.model.layers[0].attn
    assert attn.wo_a_fp8 and attn.wo_b_fp8
    _assert_fp8_wo_a_matches_checkpoint(attn, a_codes, a_scales, b_codes, b_scales)
    with pytest.raises(ValueError, match="BF16 wo_a"):
        DeepseekV41ForCausalLM._load_wo_a(
            model, "layers.0.attn.wo_a.weight", a_codes.bfloat16(), {}
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell_plus,
    reason="requires Blackwell MXFP8",
)
@pytest.mark.parametrize("layer_id", [0, 20, 24])
@pytest.mark.parametrize("rows", ["all", "narrowed", "partitioned"])
@torch.inference_mode()
def test_cuda_swizzled_query_scales_match_canonical(monkeypatch, layer_id, rows):
    """wq_b and the indexer's wq_b read the fused norm's F8_128x4 scales as
    written. A narrowed batch keeps the canonical scales it selects rows of; an
    indexer partition quantizes its local BF16 rows into the same codes."""
    from tokenspeed.runtime.layers.attention.query_partition import (
        InterleavedQueryPlan,
    )

    class Partitioned(_Backend):
        def __init__(self, positions, requests, view):
            super().__init__(positions, requests, view)
            self.selections = []

        def plan_indexer_queries(self, *args):
            return InterleavedQueryPlan(total_rows=6, rank=1, size=2)

        def prepare_global_selection(
            self, layer_id, index_q, index_weights, *args, **kwargs
        ):
            assert kwargs["projected_partition"] is not None
            self.selections.append((index_q.clone(), index_weights.clone()))
            return None

    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    previous_pdl = pdl_enabled()
    pdl_enabled(True)
    try:
        config = _config()
        config.q_lora_rank = 128
        torch.manual_seed(23)
        with torch.device("cuda:0"):
            attn = DeepseekV41Attention(
                config,
                _mapping(0, 1, 1),
                layer_id,
                layer_id if rows == "narrowed" else v41._ced_decoder_start(config),
                v41_mxfp8_config(_quant()),
                f"layers.{layer_id}.attn",
                aux_stream=None,
            )
        _initialize(attn)
        for module in attn.modules():
            if isinstance(module, LinearBase):
                module.quant_method.process_weights_after_loading(module)
        # Prepared for at least one layout its GEMM reads without a repack.
        assert v41.fp8_activation_scale_layouts(attn.wq_b) != frozenset({"canonical"})
        positions = torch.arange(6, device="cuda:0")
        requests = torch.zeros(6, dtype=torch.int64, device="cuda:0")
        x = torch.randn(6, 128, dtype=torch.bfloat16, device="cuda:0")
        layouts = []
        quantize = v41.rmsnorm_quantize_fp8_group32

        def recording(*args, **kwargs):
            layouts.append(kwargs["scale_layout"])
            return quantize(*args, **kwargs)

        monkeypatch.setattr(v41, "rmsnorm_quantize_fp8_group32", recording)

        def run():
            view = None
            if rows == "narrowed":
                keep = torch.tensor([1, 3, 5], device="cuda:0")
                query = SimpleNamespace(
                    positions=positions[keep], request_indices=requests[keep]
                )
                view = V41DecoderView(query, None, (), keep, None)
            backend = (Partitioned if rows == "partitioned" else _Backend)(
                positions, requests, view
            )
            out = attn(
                positions, x, _ctx(backend, 6, ForwardMode.EXTEND), reduce_output=True
            )
            selections = backend.selections if rows == "partitioned" else []
            return out, [*backend.calls[-1][1:5], *sum(selections, ())]

        actual, actual_inputs = run()
        monkeypatch.setattr(
            v41, "fp8_activation_scale_layouts", lambda layer: frozenset({"canonical"})
        )
        expected, expected_inputs = run()
        # Narrowing selects rows of the scales, which only canonical allows.
        assert (layouts[0] == "canonical") == (rows == "narrowed")
        assert layouts[1] == "canonical"
        if rows == "partitioned" and attn.indexer is not None:
            assert len(actual_inputs) == 6
        assert torch.equal(actual, expected)
        assert len(actual_inputs) == len(expected_inputs)
        for got, want in zip(actual_inputs, expected_inputs):
            assert (got is None) == (want is None)
            if got is not None:
                assert torch.equal(got, want)
    finally:
        pdl_enabled(previous_pdl)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell_plus,
    reason="requires Blackwell MXFP8",
)
@torch.inference_mode()
def test_cuda_fp8_weight_update_preserves_graph(monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    previous_pdl = pdl_enabled()
    pdl_enabled(True)
    try:
        with torch.device("cuda"):
            model = _TinyFp8Model()
        model.load_weights(
            [
                (
                    "proj.weight",
                    torch.randn(256, 128, device="cuda").to(torch.float8_e4m3fn),
                ),
                (
                    "proj.weight_scale_inv",
                    torch.full((8, 4), 123, device="cuda", dtype=torch.uint8),
                ),
            ]
        )
        layer = model.proj
        layer.quant_method.process_weights_after_loading(layer)
        native = layer.quant_method.prepared_weight_scales
        address = native.data_ptr()
        assert set(model.state_dict()) == {"proj.weight", "proj.weight_scale_inv"}
        x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
        eager, _ = layer(x)
        # Attention shares pre-quantized Q codes; they must reuse the prepared
        # weight scales too, with only the small activation scales swizzled.
        from tokenspeed_kernel.ops.gemm import flashinfer as gemm_flashinfer

        swizzle = gemm_flashinfer.swizzle_mxfp8_scale

        def activation_only(sf, m, k):
            assert m == x.shape[0], "shared Q codes repacked the weight scales"
            return swizzle(sf, m, k)

        codes, scales = v41_quantize_fp8(x)
        with monkeypatch.context() as patched:
            patched.setattr(gemm_flashinfer, "swizzle_mxfp8_scale", activation_only)
            shared = layer.quant_method.apply(layer, codes, None, scales, x.dtype)
        torch.testing.assert_close(shared, eager, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with _graph_capture(graph):
            captured, _ = layer(x)
        for exponent in (125, 121):
            before = native.clone()
            with weight_update_session([model], require_complete=False, cpu_group=None):
                model.load_weights(
                    [
                        (
                            "proj.weight_scale_inv",
                            torch.full(
                                (8, 4), exponent, device="cuda", dtype=torch.uint8
                            ),
                        )
                    ]
                )
                torch.testing.assert_close(native, before, rtol=0, atol=0)
                model.load_weights(
                    [
                        (
                            "proj.weight",
                            torch.randn(256, 128, device="cuda").to(
                                torch.float8_e4m3fn
                            ),
                        )
                    ]
                )
            assert layer.quant_method.prepared_weight_scales is native
            assert native.data_ptr() == address
            x.normal_()
            graph.replay()
            codes, scales = v41_quantize_fp8(x)
            expected = mm(
                codes,
                layer.weight,
                A_scales=scales,
                B_scales=layer.weight_scale_inv,
                out_dtype=x.dtype,
                quant="mxfp8",
                block_size=[1, 32],
            )
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
    finally:
        pdl_enabled(previous_pdl)


def _capture_prefill_stage_with_pinned_allocator(_rank):
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )

    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    capacity = 16

    def batch(rows):
        # Two requests with old SWA prefixes: the break also builds the SWA
        # plan, uploading each request's prefix positions and first key.
        _extend(backend, tables, [rows, rows], [4, 2], [0, 0], [rows + 4, rows + 2])
        return _ctx(backend, 2 * rows, ForwardMode.EXTEND)

    ctx = batch(capacity // 2)
    backend.prepare_prefill_stage(ctx, capacity, decoder=False)
    counts = torch.empty_like(backend.prefill_stage.counts)
    torch.cuda.synchronize()
    graph = BreakableCapture(
        run_segments_while_capturing=True,
        memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
    )
    with active_forward(ctx), graph:
        for _ in range(8):
            # Queue work ahead of the upload, then leave the next capture
            # segment open while the pinned allocator polls outstanding copies.
            torch.cuda._sleep(5_000_000)
            backend.prepare_prefill_stage(ctx, capacity, decoder=False)
            time.sleep(0.005)
            counts.copy_(backend.prefill_stage.counts)

    with active_forward(batch(3)):
        graph.replay()
    assert counts.tolist() == [6, 6]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA"
)
def test_prefill_stage_descriptor_capture_with_pinned_allocator(monkeypatch):
    # The spawned process reads the service's host allocator setting at startup.
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_HIP_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "pinned_use_background_threads:True")
    torch.multiprocessing.spawn(_capture_prefill_stage_with_pinned_allocator, nprocs=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "execution_mode", ["eager", "decode", "prefill", "split_prefill_graph", "packed"]
)
def test_cuda_40_layer_real_flatkv_and_moe(monkeypatch, tmp_path, execution_mode):
    monkeypatch.setitem(
        global_server_args_dict, "disable_deepseek_v41_token_blacklist", True
    )
    config = _config()
    config.hidden_size = 256
    config.moe_intermediate_size = 256
    config.num_attention_heads = config.o_groups = config.index_n_heads = 2
    config.head_dim, config.index_head_dim = 512, 128
    config.qk_rope_head_dim, config.q_lora_rank = 64, 128
    # A 128-wide wo_a group output lets FP8 kernels serve wo_a and wo_b.
    config.o_lora_rank = 128
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    torch.manual_seed(41)
    with torch.device("cuda:0"):
        adapter = DeepseekV41ForCausalLM(
            SimpleNamespace(text_config=config),
            _mapping(0, 1, 1),
            _quant(),
            is_multimodal_active=False,
            mm_attention_backend=None,
        )
    weights = _checkpoint(config)
    adapter.load_weights(_bind_engram_tables(adapter, weights, tmp_path).items())
    adapter.initialize_engram(_Tokenizer())
    model = adapter.model
    # GPUs with a grouped FP8 kernel run wo_a on its FP8 codes and feed wo_b
    # its FP8 output; other GPUs dequantize wo_a.
    fp8_wo_a = has_grouped_fp8_projection(
        torch.device("cuda:0"),
        config.o_lora_rank,
        config.num_attention_heads * config.head_dim // config.o_groups,
    )
    for layer in model.layers:
        assert layer.attn.wo_a_fp8 is fp8_wo_a
        assert layer.attn.wo_b_fp8 is (True if fp8_wo_a else None)
        assert layer.attn.wo_a.weight.dtype == (
            torch.float8_e4m3fn if fp8_wo_a else torch.bfloat16
        )
    if fp8_wo_a and execution_mode == "eager":
        _assert_fp8_wo_a_matches_checkpoint(
            model.layers[0].attn,
            *(
                weights[f"layers.0.attn.{name}"]
                for name in ("wo_a.weight", "wo_a.scale")
            ),
            *(
                weights[f"layers.0.attn.{name}"]
                for name in ("wo_b.weight", "wo_b.scale")
            ),
        )
    for module in model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
        elif isinstance(module, MoELayer):
            module.process_weights_after_loading(module)
    backend = _backend("cuda:0", 2)
    backend.cache_pool.arena.buffer.zero_()
    tables = _tables("cuda:0")
    meta = _extend(backend, tables, [4], [0], [0], [4])
    ctx = _ctx(backend, 4, ForwardMode.EXTEND)
    ids = torch.tensor([0, 3, 4, 6], device="cuda:0")
    previous = torch.tensor(
        [[-1, -1, -1], [0, -1, -1], [3, 0, -1], [4, 3, 0]], device="cuda:0"
    )
    mask = torch.ones(4, dtype=torch.bool, device="cuda:0")
    actual, _ = model(
        ids,
        meta.positions,
        ctx,
        None,
        None,
        engram_hash_ids=model.engram_hash(ids, previous, mask),
        engram_token_mask=mask,
        image_mask=None,
    )
    assert actual.shape == (4, 256) and torch.isfinite(actual).all()
    # All 40 layers use the same decode path; the first decode has no ratio-2 row.
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([0], device="cuda:0"),
        torch.tensor([5], device="cuda:0"),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=False,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    decoded, _ = model(
        ids[:1],
        meta.positions,
        _ctx(backend, 1, ForwardMode.DECODE),
        None,
        None,
        engram_hash_ids=model.engram_hash(
            ids[:1], torch.tensor([[6, 4, 3]], device="cuda:0"), mask[:1]
        ),
        engram_token_mask=mask[:1],
        image_mask=None,
    )
    assert decoded.shape == (1, 256) and torch.isfinite(decoded).all()
    if execution_mode == "eager":
        return
    if execution_mode == "packed":
        _assert_packed_verify_rounds(adapter)
        return
    if execution_mode == "prefill":
        _assert_chunked_prefill_replays_and_narrows(adapter, backend, tables)
        return
    if execution_mode == "split_prefill_graph":
        _assert_split_prefill_graph_matches_eager(adapter, backend, tables)
        return

    _assert_decode_graph_matches_eager(
        adapter, backend, tables, "cuda:0", ((6, 1), (7, 1), (8, 1), (1, 0), (9, 1))
    )


def _dequantize_checkpoint(codes, scales):
    exponents = scales.view(torch.uint8).repeat_interleave(32, 0)
    exponents = exponents.repeat_interleave(32, 1).cuda().to(torch.int32)
    return codes.cuda().float() * (exponents << 23).view(torch.float32)


def _dequantize_packed(codes, scales):
    exponents = torch.stack(
        [(scales >> (8 * byte)) & 255 for byte in range(4)], dim=-1
    ).flatten(-2)
    values = codes.float().unflatten(-1, (-1, 32))
    return (values * (exponents << 23).view(torch.float32)[..., None]).flatten(-2)


def _assert_fp8_wo_a_matches_checkpoint(attn, a_codes, a_scales, b_codes, b_scales):
    """The loaded FP8 wo_a and wo_b compute the checkpoint's dequantized
    projections of their FP8-rounded inputs."""
    groups, rank = attn.n_local_groups, attn.o_lora_rank
    torch.manual_seed(5)
    out = torch.randn(9, attn.n_local_heads, 512, device="cuda").bfloat16()
    x, x_scales = attn.rotary_emb.inverse_quantize_grouped(
        out, torch.arange(9, device="cuda"), groups
    )
    wo_a = attn.wo_a.weight.view(groups, rank, -1)
    actual = grouped_fp8_projection(x, x_scales, wo_a, attn.wo_a_scales, None)
    expected = torch.einsum(
        "tgk,grk->tgr",
        _dequantize_packed(x, x_scales).double(),
        _dequantize_checkpoint(a_codes, a_scales).view(groups, rank, -1).double(),
    )
    torch.testing.assert_close(actual.double(), expected, rtol=2**-8, atol=1e-3)
    z, z_scales = grouped_fp8_projection_quantize_fp8(
        x, x_scales, wo_a, attn.wo_a_scales
    )
    actual = fp8_projection(z, z_scales, attn.wo_b.weight, attn.wo_b_scales, None)
    expected = _dequantize_packed(z, z_scales).double() @ (
        _dequantize_checkpoint(b_codes, b_scales).double().T
    )
    torch.testing.assert_close(actual.double(), expected, rtol=2**-8, atol=1e-3)


@torch.inference_mode()
def _assert_packed_verify_rounds(adapter):
    """Real target layers across shortened windows and rejected suffixes.

    Acceptance is supplied deliberately to exercise boundary cases; this is a
    target/cache equivalence test, not an autonomous speculative serving loop.
    """
    from test.runtime.test_deepseek_v41_cache import _verify_backend

    device, width = "cuda:0", 4
    backend = _verify_backend(device, 2, width)
    backend.cache_pool.arena.buffer.zero_()
    tables = _tables(device)
    model = adapter.model
    vocab = len(_Tokenizer())
    histories = [list(range(12)), [i % vocab for i in range(20, 33)]]

    def inputs(candidates):
        ids, previous = [], []
        for history, row in zip(histories, candidates, strict=True):
            combined = history + row
            for column, token in enumerate(row):
                position = len(history) + column
                ids.append(token)
                previous.append(
                    [
                        combined[position - back] if position >= back else -1
                        for back in (1, 2, 3)
                    ]
                )
        return (torch.tensor(ids, device=device), torch.tensor(previous, device=device))

    prompt_ids = torch.tensor(histories[0] + histories[1], device=device)
    prompt_previous = torch.tensor(
        [
            [row[i - back] if i >= back else -1 for back in (1, 2, 3)]
            for row in histories
            for i in range(len(row))
        ],
        device=device,
    )
    lengths = [len(row) for row in histories]
    meta = _extend(backend, tables, lengths, [0, 0], [0, 1], lengths)
    ctx = _ctx(backend, len(prompt_ids), ForwardMode.EXTEND)
    ctx.bs = ctx.num_extends = 2
    ctx.output_layout = ForwardOutputLayout(2, 2, 0, 1)
    mask = torch.ones_like(prompt_ids, dtype=torch.bool)
    model(
        prompt_ids,
        meta.positions,
        ctx,
        None,
        None,
        engram_hash_ids=model.engram_hash(prompt_ids, prompt_previous, mask),
        engram_token_mask=mask,
        image_mask=None,
    )
    arena = backend.cache_pool.arena.buffer
    caches = [arena.clone(), arena.clone()]

    for step, (selected, accepted) in enumerate(
        [
            ([2, 3], [1, 2]),
            ([4, 1], [3, 1]),
            ([1, 4], [1, 3]),
        ]
    ):
        candidates = [
            [(40 + step * 12 + request * 4 + i) % vocab for i in range(width)]
            for request in range(2)
        ]
        ids, previous = inputs(candidates)
        kept = torch.tensor(
            [r * width + col for r in range(2) for col in range(selected[r])],
            device=device,
        )
        outputs = []
        for packed in (False, True):
            arena.copy_(caches[int(packed)])
            rows = kept if packed else torch.arange(2 * width, device=device)
            offsets = (
                torch.tensor([0, selected[0], sum(selected)], device=device)
                if packed
                else None
            )
            backend.refresh_decode_metadata(
                2,
                2,
                torch.tensor([0, 1], device=device),
                torch.tensor([len(row) + width for row in histories], device=device),
                num_tokens=len(rows),
                decode_query_indptr=offsets,
                forward_mode=ForwardMode.DECODE,
                block_tables=tables,
                for_graph_replay=False,
            )
            meta = backend.query_metadata(ForwardMode.DECODE)
            ctx = _ctx(backend, len(rows), ForwardMode.DECODE)
            ctx.bs = 2
            ctx.output_layout = ForwardOutputLayout(0, 0, 2, width)
            ctx.decode_query_indptr = offsets
            mask = torch.ones_like(rows, dtype=torch.bool)
            hidden, _ = model(
                ids[rows],
                meta.positions,
                ctx,
                None,
                None,
                engram_hash_ids=model.engram_hash(ids[rows], previous[rows], mask),
                engram_token_mask=mask,
                image_mask=None,
            )
            outputs.append(hidden.clone())
            caches[int(packed)].copy_(arena)
        torch.testing.assert_close(outputs[1], outputs[0][kept])
        processor = adapter.resolve_logits_processor(
            SimpleNamespace(text_config=model.config)
        )
        logits = []
        for hidden in outputs:
            logits.append(
                processor(
                    input_ids=torch.zeros(
                        len(hidden), dtype=torch.int64, device=device
                    ),
                    hidden_states=hidden,
                    lm_head=adapter.lm_head,
                    logits_metadata=LogitsMetadata.from_forward_context(
                        _ctx(None, len(hidden), ForwardMode.DECODE)
                    ),
                    aux_hidden_states=None,
                ).next_token_logits.clone()
            )
        reference, actual = logits[0][kept], logits[1]
        torch.testing.assert_close(actual, reference, rtol=1.6e-2, atol=1e-4)
        torch.testing.assert_close(
            actual.argmax(-1), reference.argmax(-1), rtol=0, atol=0
        )
        error = actual.float() - reference.float()
        print(
            f"packed round={step} rows={len(kept)} "
            f"logit_max_abs={error.abs().max().item():.6g} "
            f"logit_rmse={error.square().mean().sqrt().item():.6g}"
        )
        for request, count in enumerate(accepted):
            histories[request].extend(candidates[request][:count])


@torch.inference_mode()
def _assert_chunked_prefill_replays_and_narrows(adapter, backend, tables):
    """A prompt prefilled in two chunks and the same prompt admitted on a
    prefix hit (replaying the cached window) sample the same next token; the
    decoder runs on no rows for non-final chunks and on the last window of a
    final one."""
    device = backend.device
    length, hit, window = 200, 128, 128
    torch.manual_seed(3)
    prompt = torch.randint(0, 7, (length,), device=device)
    history = torch.stack(
        [
            torch.cat((torch.full((d,), -1, device=device), prompt[:-d]))
            for d in (1, 2, 3)
        ],
        dim=1,
    )
    arena = backend.cache_pool.arena.buffer
    arena.zero_()
    # Every window the model hands the backend -- full rows and the decoder
    # view alike -- must plan from host spans; a device snapshot would also
    # look back past the replay start.
    canonical_window = backend._window

    def checked_window(positions, requests, mode):
        found = canonical_window(positions, requests, mode)
        assert found is not None, "decoder rows fell back to a device snapshot"
        return found

    backend._window = checked_window

    def run(request, tables, start, count, replay, prompt_len):
        counts = torch.tensor([count], dtype=torch.int32)
        prefix = torch.tensor([start], dtype=torch.int32)
        backend.init_forward_metadata(
            1,
            1,
            torch.tensor([request], device=device),
            (counts + prefix).to(device),
            ForwardMode.EXTEND,
            block_tables=tables,
            extend_seq_lens=counts.to(device),
            extend_seq_lens_cpu=counts,
            extend_prefix_lens=prefix.to(device),
            extend_prefix_lens_cpu=prefix,
            extend_replay_lens_cpu=torch.tensor([replay], dtype=torch.int32),
            extend_prompt_lens_cpu=torch.tensor([prompt_len], dtype=torch.int32),
            extend_with_prefix=start > 0,
            query_shard=None,
        )
        rows = slice(start, start + count)
        ctx = ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=backend.cache_pool,
            bs=1,
            num_extends=1,
            output_layout=ForwardOutputLayout.from_prefill(
                prefix_lengths=[start],
                input_lengths=[count],
                prompt_lengths=[prompt_len],
                num_decodes=0,
                decode_width=1,
            ),
            input_num_tokens=count,
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            gather_ids=torch.tensor([count - 1], device=device),
        )
        output = adapter(
            ctx=ctx,
            input_ids=prompt[rows],
            positions=backend.query_metadata(ForwardMode.EXTEND).positions,
            engram_hash_ids=adapter.model.engram_hash(
                prompt[rows],
                history[rows],
                torch.ones(count, dtype=torch.bool, device=device),
            ),
            engram_token_mask=torch.ones(count, dtype=torch.bool, device=device),
            image_mask=None,
        )
        assert output.next_token_logits.shape[0] == int(start + count == prompt_len)
        assert torch.isfinite(output.next_token_logits).all()
        return output.next_token_logits.clone(), backend.decoder_view()

    # Request 0: a non-final chunk keeps no decoder rows, the final chunk the
    # prompt's last window.
    _, view = run(0, tables, 0, 72, 0, length)
    assert view.metadata.positions.numel() == 0
    assert view.logits_rows.numel() == 0
    chunked, view = run(0, tables, 72, length - 72, 0, length)
    assert view.keep_rows.tolist() == list(range(length - 72))
    assert view.logits_rows.tolist() == [length - 72 - 1]
    assert view.metadata.positions.tolist() == list(range(72, length))
    # Request 1 hits request 0's global rows [0, hit) and replays the window
    # before the hit into its own SWA/tail pages; the rows above the hit get
    # private global pages.
    hit_pages = {2: tables[R2][0, : hit // 128], 8: tables[R2][0, : hit // 128]}
    hit_pages[14] = hit_pages[2]
    hit_pages[20] = tables[R1][0, : hit // 64]
    hit_tables = {gid: table.clone() for gid, table in tables.items()}
    hit_tables[R2][1, : hit // 128] = hit_pages[2]
    hit_tables[R1][1, : hit // 64] = hit_pages[20]
    pool = backend.cache_pool
    aliased = {
        (owner, name): getattr(pool, name)(owner)[pages].clone()
        for owner, pages in hit_pages.items()
        for name in ("global_kv", "index_k")
    }
    replayed, view = run(
        1, hit_tables, hit - window, length - (hit - window), window, length
    )
    assert view.metadata.positions.tolist() == list(range(length - window, length))
    # Different prefill GEMM shapes can round differently in BF16/FP8.
    if current_platform().is_hopper:
        torch.testing.assert_close(replayed, chunked, rtol=2**-6, atol=2**-7)
    else:
        torch.testing.assert_close(replayed, chunked, rtol=0.015, atol=0.002)
    torch.testing.assert_close(replayed.argmax(-1), chunked.argmax(-1), rtol=0, atol=0)
    # The replayed rows never rewrote the hit's global rows.
    for (owner, name), before in aliased.items():
        torch.testing.assert_close(
            getattr(pool, name)(owner)[hit_pages[owner]], before, rtol=0, atol=0
        )


@torch.inference_mode()
def _assert_split_prefill_graph_matches_eager(adapter, backend, tables):
    """The prefill graph's two captured stages around the eager narrowing
    reproduce the eager forward, driven through the real breakable-graph
    machinery: an encoder graph over a padded token bucket, a decoder graph
    over a padded static state (its breaks landing narrowed rows into
    bucket-shaped handoffs) and the eager decoder route a forward takes when
    its narrowed rows exceed every decoder bucket. A prompt prefilled in two
    chunks exercises no decoder rows (open chunk) and a kept window (final)."""
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )

    model, device = adapter.model, backend.device
    bucket, decoder_bucket, length, first = 256, 192, 200, 72
    hidden_size = model.config.hidden_size
    dtype = model.embed_tokens.weight.dtype
    # The graph owner's static inputs: the encoder graph reads these.
    ids_buf = torch.ones(bucket, dtype=torch.int64, device=device)
    positions_buf = torch.zeros(bucket, dtype=torch.int64, device=device)
    embeds_buf = torch.zeros((bucket, hidden_size), dtype=dtype, device=device)
    previous_buf = torch.full((bucket, 3), -1, dtype=torch.int64, device=device)
    mask_buf = torch.zeros(bucket, dtype=torch.bool, device=device)
    hashes_buf = model.engram_hash(ids_buf, previous_buf, mask_buf)

    def land(prompt, positions, history):
        n = prompt.numel()
        ids_buf[:n].copy_(prompt)
        ids_buf[n:].fill_(1)
        positions_buf[:n].copy_(positions)
        positions_buf[n:].zero_()
        embeds_buf[:n].copy_(model.embed_tokens(prompt))
        embeds_buf[n:].zero_()
        previous_buf[:n].copy_(history)
        previous_buf[n:].fill_(-1)
        mask_buf[:n].fill_(True)
        mask_buf[n:].fill_(False)
        hashes_buf.copy_(model.engram_hash(ids_buf, previous_buf, mask_buf))

    def context(tokens, bs, gather_ids, num_prefill_outputs):
        return ForwardContext(
            attn_backend=backend,
            token_to_kv_pool=backend.cache_pool,
            bs=bs,
            num_extends=bs,
            output_layout=ForwardOutputLayout(bs, num_prefill_outputs, 0, 1),
            input_num_tokens=tokens,
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            gather_ids=torch.tensor(gather_ids, device=device),
        )

    def encoder(ctx):
        return model.encoder_forward(
            ids_buf,
            positions_buf,
            ctx,
            embeds_buf,
            None,
            engram_hash_ids=hashes_buf,
            engram_token_mask=mask_buf,
            image_mask=None,
        )

    # Encoder capture: one completing request over the whole bucket.
    _extend(backend, tables, [bucket], [0], [0], [bucket])
    land(
        torch.ones(bucket, dtype=torch.int64, device=device),
        backend.query_metadata(ForwardMode.EXTEND).positions,
        torch.full((bucket, 3), -1, dtype=torch.int64, device=device),
    )
    ctx = context(bucket, 1, [bucket - 1], 1)
    with active_forward(ctx):
        for _ in range(2):
            encoder(ctx)
        torch.cuda.synchronize()
        encoder_capture = BreakableCapture(
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda")
        )
        with encoder_capture:
            encoder_state = encoder(ctx)
        encoder_state = encoder_state.encoder_replay_view()
        encoder_capture.replay()
    assert encoder_state.rows == bucket
    # Decoder capture: two completing requests of at most a window each, so
    # the dummy decoder view keeps exactly the bucket's rows. The eager
    # encoder and narrowing stages run first: the reuse layers need the index
    # source's selection from this forward, and their output fills the statics.
    statics = model.allocate_decoder_state(decoder_bucket)
    half = decoder_bucket // 2
    _extend(backend, tables, [half, half], [0, 0], [0, 0], [half, half])
    land(
        torch.ones(decoder_bucket, dtype=torch.int64, device=device),
        backend.query_metadata(ForwardMode.EXTEND).positions,
        torch.full((decoder_bucket, 3), -1, dtype=torch.int64, device=device),
    )
    ctx = context(decoder_bucket, 2, [half - 1, decoder_bucket - 1], 2)
    assert model.decoder_rows(ctx) == decoder_bucket
    with active_forward(ctx):
        encoded = model.encoder_forward(
            ids_buf[:decoder_bucket],
            positions_buf[:decoder_bucket],
            ctx,
            embeds_buf[:decoder_bucket],
            None,
            engram_hash_ids=hashes_buf[:decoder_bucket],
            engram_token_mask=mask_buf[:decoder_bucket],
            image_mask=None,
        )

        def rearm():
            # Every decoder run follows a narrowing run, as it does when serving:
            # later index sources overwrite the selection the reuse layers read.
            narrowed = model.narrowing_forward(encoded, ctx)
            assert narrowed.rows == decoder_bucket
            narrowed.land_into(statics)

        for _ in range(2):
            rearm()
            model.decoder_forward(statics, ctx)
        torch.cuda.synchronize()
        rearm()
        decoder_capture = BreakableCapture(
            pool=encoder_capture.pool,
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
        )
        with decoder_capture:
            decoder_hidden, decoder_taps = model.decoder_forward(statics, ctx)
        rearm()
        decoder_capture.replay()
    torch.cuda.synchronize()
    assert decoder_hidden.shape == (decoder_bucket, hidden_size)
    assert [tap.shape for tap in decoder_taps] == []

    torch.manual_seed(5)
    prompt = torch.randint(0, 7, (length,), device=device)
    history = torch.stack(
        [
            torch.cat((torch.full((d,), -1, device=device), prompt[:-d]))
            for d in (1, 2, 3)
        ],
        dim=1,
    )
    arena = backend.cache_pool.arena.buffer
    chunks = ((0, first), (first, length - first))

    def run(route):
        """Prefill the prompt in two chunks; return each chunk's logits and
        DSpark row report."""
        arena.zero_()
        outputs, reports = [], []
        for start, count in chunks:
            rows = slice(start, start + count)
            _extend(backend, tables, [count], [start], [0], [length])
            positions = backend.query_metadata(ForwardMode.EXTEND).positions
            ctx = context(count, 1, [count - 1], int(start + count == length))
            mask = torch.ones(count, dtype=torch.bool, device=device)
            if route == "eager":
                logits = adapter(
                    ctx=ctx,
                    input_ids=prompt[rows],
                    positions=positions,
                    engram_hash_ids=model.engram_hash(
                        prompt[rows], history[rows], mask
                    ),
                    engram_token_mask=mask,
                    image_mask=None,
                ).next_token_logits
                outputs.append(logits.clone())
                reports.append(ctx.captured_rows)
                continue
            land(prompt[rows], positions, history[rows])
            kept = model.decoder_rows(ctx)
            assert kept == (0 if start + count < length else 128)
            # PrefillGraph._padded_to: the ambient context is pinned to the bucket.
            ctx.input_num_tokens = bucket
            with active_forward(ctx):
                encoder_capture.replay(valid_rows=count)
                narrowed = model.narrowing_forward(encoder_state, ctx)
                assert narrowed.rows == kept
                if route == "decoder graph" and kept > 0:
                    narrowed.land_into(statics)
                    decoder_capture.replay(valid_rows=kept)
                    hidden = decoder_hidden[:kept]
                    taps = [tap[:kept] for tap in decoder_taps]
                else:
                    hidden, taps = model.decoder_forward(narrowed, ctx)
            ctx.input_num_tokens = count
            hidden, aux = model.finish_forward(hidden, list(taps), ctx)
            logits = adapter.logits_processor(
                prompt[rows],
                hidden,
                adapter.lm_head,
                LogitsMetadata.from_forward_context(ctx),
                aux,
            ).next_token_logits
            outputs.append(logits.clone())
            reports.append(ctx.captured_rows)
        return outputs, reports

    expected, expected_reports = run("eager")
    # Both chunks report their decoder rows, including an empty open chunk.
    assert expected_reports[0].prefill_spans == ((0, 0),)
    assert expected_reports[0].positions.numel() == 0
    assert expected_reports[1].prefill_spans == ((0, length - first),)
    assert expected_reports[1].positions.tolist() == list(range(first, length))
    for route in ("decoder graph", "decoder eager"):
        actual, reports = run(route)
        for report, expected_report in zip(reports, expected_reports, strict=True):
            assert report.prefill_spans == expected_report.prefill_spans
            assert torch.equal(report.positions, expected_report.positions)
        for (start, count), logits, reference in zip(
            chunks, actual, expected, strict=True
        ):
            assert (
                logits.shape
                == reference.shape
                == (int(start + count == length), reference.shape[1])
            )
            assert torch.isfinite(logits).all()
            # Padded GEMM shapes round differently in BF16/FP8 than eager.
            torch.testing.assert_close(logits, reference, rtol=2**-6, atol=2**-7)
            torch.testing.assert_close(
                logits.argmax(-1), reference.argmax(-1), rtol=0, atol=0
            )

    # An idle peer replays both common buckets after a populated round. Its
    # empty metadata must prevent every attention break from writing live KV.
    before_idle = arena.clone()
    empty = ids_buf[:0]
    backend.refresh_decode_metadata(
        0,
        0,
        empty,
        empty,
        forward_mode=ForwardMode.IDLE,
        block_tables={gid: table[:0] for gid, table in tables.items()},
        for_graph_replay=True,
    )
    idle = context(0, 0, [], 0)
    idle.forward_mode = ForwardMode.IDLE
    assert model.decoder_rows(idle) == 0
    with active_forward(idle), backend.prefill_graph_scope():
        encoder_capture.replay(valid_rows=0)
        narrowed = model.narrowing_forward(encoder_state, idle)
        assert narrowed.rows == 0
        narrowed.land_into(statics)
        decoder_capture.replay(valid_rows=0)
    assert torch.equal(arena, before_idle)


def _assert_decode_graph_matches_eager(adapter, backend, tables, device, steps):
    ids = torch.zeros(2, dtype=torch.int64, device=device)
    previous = torch.full((2, 3), -1, dtype=torch.int64, device=device)
    mask = torch.zeros(2, dtype=torch.bool, device=device)
    hashes = adapter.model.engram_hash(ids, previous, mask)
    ctx = _ctx(backend, 2, ForwardMode.DECODE)
    arena = backend.cache_pool.arena.buffer
    before_capture = arena.clone()

    def forward():
        return adapter(
            ctx=ctx,
            input_ids=ids,
            positions=backend.query_metadata(ForwardMode.DECODE).positions,
            engram_hash_ids=hashes,
            engram_token_mask=mask,
            image_mask=None,
        ).next_token_logits

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            backend.init_forward_metadata_capture_cuda_graph(
                2,
                torch.zeros(2, device=device, dtype=torch.int64),
                torch.ones(2, device=device, dtype=torch.int32),
                ForwardMode.DECODE,
                block_tables=tables,
            )
            forward()
        graph = torch.cuda.CUDAGraph()
        with _graph_capture(graph, stream=stream):
            captured = forward()
    torch.cuda.current_stream().wait_stream(stream)
    arena.copy_(before_capture)
    try:
        for step, (length, actual_bs) in enumerate(steps):
            ids.fill_(7 + step)
            previous[0] = torch.tensor([6 + step, 4 + step, 3 + step], device=device)
            mask[0] = bool(actual_bs)
            hashes.copy_(adapter.model.engram_hash(ids, previous, mask))
            before = arena.clone()
            for replay in (False, True):
                backend.refresh_decode_metadata(
                    2,
                    actual_bs,
                    torch.tensor([0], device=device),
                    torch.tensor([length], device=device),
                    forward_mode=ForwardMode.DECODE,
                    block_tables=tables,
                    num_extends=0,
                    for_graph_replay=replay,
                )
                if not replay:
                    expected = forward().clone()
                    expected_cache = arena.clone()
                    arena.copy_(before)
                else:
                    graph.replay()
                    torch.testing.assert_close(captured, expected, rtol=0, atol=0)
                    torch.testing.assert_close(arena, expected_cache, rtol=0, atol=0)
                    assert captured.dtype == torch.float32
                    assert torch.isfinite(captured).all()
    finally:
        # Release captured collectives before process-group teardown, even on failure.
        graph.reset()


def test_distributed_attention_tp4(monkeypatch, tmp_path):
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("launch with torchrun --nproc_per_node=4")
    rank = int(os.environ["RANK"])
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    torch.cuda.set_device(device)
    mapping = _mapping(rank, 4, 4)
    pg_manager.init_distributed(
        mapping,
        distributed_init_method="env://",
        backend="nccl",
        timeout=60,
        device_id=device,
    )
    pg_manager.init_process_group(mapping.attn.tp_group, backend="nccl")
    try:
        config = _config()
        with torch.device(device):
            start = v41._ced_decoder_start(config)
            sharded = DeepseekV41Attention(
                config, mapping, 2, start, None, "attn", aux_stream=None
            )
            full = DeepseekV41Attention(
                config, _mapping(0, 1, 1), 2, start, None, "attn", aux_stream=None
            )
        torch.manual_seed(41)
        _initialize(full)
        full_params = dict(full.named_parameters())
        for name, param in sharded.named_parameters():
            source = full_params[name]
            loader = getattr(param, "weight_loader", v41.default_weight_loader)
            loader(param, source)
        pos = torch.arange(4, device=device)
        backend = _Backend(pos, torch.zeros_like(pos))
        x = torch.randn(4, 128, dtype=torch.bfloat16, device=device)
        out = sharded(pos, x, _ctx(backend, 4, ForwardMode.EXTEND), reduce_output=True)
        assert backend.calls[-1][-1] is None
        assert sharded.indexer.n_local_heads == config.index_n_heads
        expected = full(
            pos,
            x,
            _ctx(_Backend(pos, torch.zeros_like(pos)), 4, ForwardMode.EXTEND),
            reduce_output=True,
        )
        torch.testing.assert_close(out, expected, rtol=0.02, atol=0.003)
        # Exercise the real packed-weight MegaMoE lifecycle, not the CPU loader
        # plan mocks: load -> process -> dense preparation -> full text forward.
        monkeypatch.setattr(v4, "get_moe_backend", lambda: MoeBackend.MEGA_MOE)
        monkeypatch.setattr(v41, "get_moe_backend", lambda: MoeBackend.MEGA_MOE)
        monkeypatch.setattr(
            expert_module, "get_moe_backend", lambda: MoeBackend.MEGA_MOE
        )
        monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
        monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
        monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", 128)
        monkeypatch.setitem(global_server_args_dict, "max_num_seqs", 8)
        config = _loader_config()
        config.hidden_size = 512
        config.moe_intermediate_size = 256
        config.n_routed_experts = 32
        config.head_dim, config.index_head_dim = 512, 128
        config.qk_rope_head_dim, config.q_lora_rank = 64, 128
        with set_default_torch_dtype(torch.bfloat16), torch.device(device):
            adapter = DeepseekV41ForCausalLM(
                SimpleNamespace(text_config=config),
                mapping,
                _quant(),
                is_multimodal_active=False,
                mm_attention_backend=None,
            )
        adapter.load_weights(
            _bind_engram_tables(adapter, _checkpoint(config), tmp_path).items()
        )
        adapter.initialize_engram(_Tokenizer())
        for module in adapter.modules():
            if isinstance(module, LinearBase):
                module.quant_method.process_weights_after_loading(module)
        assert all(
            layer.ffn.experts._weights_processed
            and layer.ffn.experts._moe_backend_state is not None
            for layer in adapter.model.layers
        )
        backend = _backend(str(device), 2)
        tables = _tables(str(device))
        meta = _extend(backend, tables, [4], [0], [0], [4])
        ids = torch.tensor([0, 3, 4, 6], device=device)
        previous = torch.tensor(
            [[-1, -1, -1], [0, -1, -1], [3, 0, -1], [4, 3, 0]], device=device
        )
        result, _ = adapter.model(
            ids,
            meta.positions,
            _ctx(backend, 4, ForwardMode.EXTEND),
            None,
            None,
            engram_hash_ids=adapter.model.engram_hash(
                ids, previous, torch.ones(4, dtype=torch.bool, device=device)
            ),
            engram_token_mask=torch.ones(4, dtype=torch.bool, device=device),
            image_mask=None,
        )
        assert result.shape == (4, 512) and torch.isfinite(result).all()
        gathered = [torch.empty_like(result) for _ in range(4)]
        torch.distributed.all_gather(gathered, result)
        for other in gathered:
            torch.testing.assert_close(result, other, rtol=0.01, atol=0.01)
        _assert_decode_graph_matches_eager(
            adapter, backend, tables, device, ((5, 1), (6, 1), (7, 1), (1, 0), (8, 1))
        )
    finally:
        torch.distributed.destroy_process_group()


def _loader_config():
    config = _config()
    config.num_hidden_layers = 3
    config.engram_layer_ids = [1]
    config.engram_num_embeddings = [72]
    config.kv_source_layer_ids = config.index_source_layer_ids = [2]
    config.candidate_source_layer_id = 2
    return config


def _mock_loader_hardware(monkeypatch, mapping):
    # Keep standard MXFP4 allocation and per-expert loading; only hardware
    # planning and processing are mocked in CPU/meta checkpoint tests.
    monkeypatch.setattr(v4, "get_moe_backend", lambda: MoeBackend.MEGA_MOE)
    monkeypatch.setattr(v41, "get_moe_backend", lambda: MoeBackend.MEGA_MOE)
    monkeypatch.setattr(expert_module, "get_moe_backend", lambda: MoeBackend.MEGA_MOE)
    monkeypatch.setattr(
        expert_module,
        "kernel_moe_plan",
        lambda *args, **kwargs: {
            "solution": "mega_moe",
            "support_routing": False,
            "supports_precomputed_topk": True,
            "supports_deferred_finalize": False,
            "topk_weights_dtype": torch.float32,
            "weight_preprocessor": None,
            "warmup": None,
        },
    )
    monkeypatch.setattr(pg_manager, "get_device_process_group", lambda group: None)
    monkeypatch.setattr(MoELayer, "process_weights_after_loading", Mock())
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)


@pytest.mark.parametrize(
    "backend,major,expert_dtype,intermediate,expected",
    [
        (MoeBackend.MEGA_MOE, 10, "fp4", 2304, 2304),
        (MoeBackend.DEEP_GEMM_MEGA_MOE, 10, "fp4", 2304, 2304),
        (MoeBackend.MEGA_MOE, 10, "fp4", 2240, 2304),
        (MoeBackend.MEGA_MOE, 10, "fp4", 2560, 2560),
        (MoeBackend.MEGA_MOE, 10, "fp8", 2304, 2560),
        (MoeBackend.MEGA_MOE, 10, None, 2304, 2560),
        (MoeBackend.MEGA_MOE, 9, "fp4", 2304, 2560),
        (MoeBackend.TRITON, 10, "fp4", 2304, 2304),
        (MoeBackend.AUTO, 10, "fp4", 2304, 2304),
    ],
)
def test_moe_intermediate_alignment(
    monkeypatch, backend, major, expert_dtype, intermediate, expected
):
    metadata = vars(_loader_config())
    metadata["hidden_size"] = 256
    metadata["moe_intermediate_size"] = intermediate
    if expert_dtype is None:
        metadata.pop("expert_dtype")
    else:
        metadata["expert_dtype"] = expert_dtype
    config = v41.DeepseekV41Config(text_config=metadata).text_config
    mapping = _mapping(1, 1, 2)
    _mock_loader_hardware(monkeypatch, mapping)
    for module in (v41, v4, expert_module):
        monkeypatch.setattr(module, "get_moe_backend", lambda: backend)
    platform = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(major, 0)
    )
    monkeypatch.setattr(v41, "current_platform", lambda: platform)
    moe = v41.DeepseekV41MoE(config, mapping, _quant(), 0, "ffn", None, None)
    assert moe.experts.intermediate_size == expected
    assert moe.experts.w13_weight.shape[1] == 2 * expected
    assert moe.shared_experts.down_proj.input_size == intermediate
    assert moe.config is config
    assert config.moe_intermediate_size == intermediate
    assert config.n_shared_experts == 1


def _loader_model(monkeypatch, config, rank, device, *, mapping=None):
    if mapping is None:
        mapping = _mapping(rank, 4, 4)
    _mock_loader_hardware(monkeypatch, mapping)
    wrapper = SimpleNamespace(text_config=config)
    with torch.device(device):
        return DeepseekV41ForCausalLM(
            wrapper,
            mapping,
            _quant(),
            is_multimodal_active=False,
            mm_attention_backend=None,
        )


def test_rope_capacity_warning_uses_the_speculative_table(monkeypatch, caplog):
    import tokenspeed.runtime.execution.model_executor as executor

    mapping = _mapping(0, 1, 1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", 32)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", None)
    monkeypatch.setitem(global_server_args_dict, "speculative_algorithm", "DSPARK")
    monkeypatch.setitem(global_server_args_dict, "speculative_num_draft_tokens", 6)
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    config = _loader_config()
    context = config.max_position_embeddings
    model = DeepseekV41ForCausalLM(
        SimpleNamespace(text_config=config), mapping, None, False, None
    )
    model_config = SimpleNamespace(hf_text_config=config, is_draft_worker=False)
    monkeypatch.setattr(executor.logger, "propagate", True)
    with caplog.at_level("WARNING"):
        # The three verify widths speculation can write past the context fit.
        executor.warn_past_rope_table(model, model_config, context, context + 3 * 6)
        assert caplog.text == ""
        executor.warn_past_rope_table(model, model_config, context, context + 4 * 6 + 1)
    assert f"{context + 4 * 6} positions" in caplog.text


@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_engram_publication_follows_final_dummy_fill(monkeypatch, mxfp8):
    mapping = _mapping(0, 1, 1)
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", 32)
    monkeypatch.setitem(global_server_args_dict, "engram_host_table", True)
    monkeypatch.setitem(global_server_args_dict, "engram_host_table_layout", "shared")
    monkeypatch.setitem(global_server_args_dict, "engram_host_table_alloc", "mmap")
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    model = DeepseekV41ForCausalLM(
        SimpleNamespace(text_config=_loader_config()),
        mapping,
        _quant() if mxfp8 else None,
        False,
        None,
    )
    # Snapshot the rows a peer may read at publication.
    engram = model.model.layers[1].engram
    assert engram.embed.has_full_packed_table
    weight = engram.embed.weight
    published = []

    def publish(*, mxfp8_tables):
        expected = [engram.embed] if mxfp8 and not current_platform().is_hopper else []
        assert list(mxfp8_tables) == expected
        published.append(weight.view(torch.uint8).clone())

    model.model.engram_group = Mock(
        spec=v41.EngramGroup,
        publish_loaded=publish,
    )
    monkeypatch.setattr(loader_module, "_initialize_model", lambda *_: model)
    loader = loader_module.DummyModelLoader(LoadConfig(load_format="dummy"))
    loaded = loader.load_model(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert not published
    loaded.initialize_engram(_Tokenizer())
    assert len(published) == 1
    assert torch.equal(published[0], weight.view(torch.uint8))


def _checkpoint(config):
    """Independent raw checkpoint schema, with deliberately distinct shard values."""
    weights = {}

    def dense(name, n, k, fp8):
        values = (torch.arange(n * k).reshape(n, k) % 13 - 6).float() / 8
        weights[name + ".weight"] = values.to(
            torch.float8_e4m3fn if fp8 else torch.bfloat16
        )
        if fp8:
            shape = ((n + 31) // 32, (k + 31) // 32)
            weights[name + ".scale"] = (
                (torch.arange(math.prod(shape)).reshape(shape) % 7 + 121)
                .to(torch.uint8)
                .view(torch.float8_e8m0fnu)
            )

    h, d = config.hidden_size, config.head_dim
    dense("embed", config.vocab_size, h, False)
    dense("head", config.vocab_size, h, False)
    weights["norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    for i in range(config.num_hidden_layers):
        p = f"layers.{i}"
        for kind in ("attn", "ffn"):
            weights[f"{p}.{kind}_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
            for suffix, shape in (
                ("fn", (24, 4 * h)),
                ("base", (24,)),
                ("scale", (3,)),
            ):
                weights[f"{p}.hc_{kind}_{suffix}"] = torch.full(
                    shape, 0.01, dtype=torch.float32
                )
        a = p + ".attn"
        weights[a + ".attn_sink"] = torch.arange(
            config.num_attention_heads, dtype=torch.float32
        )
        for name, n, k in (
            ("wq_a", config.q_lora_rank, h),
            ("wq_b", config.num_attention_heads * d, config.q_lora_rank),
            ("wkv", d, h),
            (
                "wo_a",
                config.o_groups * config.o_lora_rank,
                config.num_attention_heads * d // config.o_groups,
            ),
            ("wo_b", h, config.o_groups * config.o_lora_rank),
        ):
            dense(a + "." + name, n, k, True)
        for name, n in (("q_norm", config.q_lora_rank), ("kv_norm", d)):
            weights[f"{a}.{name}.weight"] = torch.ones(n, dtype=torch.bfloat16)
        if i in config.kv_source_layer_ids:
            dense(a + ".compressor.wkv", d, h, False)
            if config.compress_ratios[i] == 2:
                dense(a + ".compressor.wgate", d, h, False)
            weights[a + ".compressor.norm.weight"] = torch.ones(d, dtype=torch.bfloat16)
            dense(a + ".indexer.wk", config.index_head_dim, d, False)
            weights[a + ".indexer.k_norm.weight"] = torch.ones(
                config.index_head_dim, dtype=torch.bfloat16
            )
        if i in config.index_source_layer_ids:
            dense(
                a + ".indexer.wq_b",
                config.index_n_heads * config.index_head_dim,
                config.q_lora_rank,
                True,
            )
            dense(a + ".indexer.weights_proj", config.index_n_heads, h, False)
        dense(p + ".ffn.gate", config.n_routed_experts, h, False)
        weights[p + ".ffn.gate.bias"] = torch.arange(
            config.n_routed_experts, dtype=torch.float32
        )
        for shard in ("w1", "w2", "w3"):
            n, k = (
                (h, config.moe_intermediate_size)
                if shard == "w2"
                else (config.moe_intermediate_size, h)
            )
            dense(f"{p}.ffn.shared_experts.{shard}", n, k, True)
            for expert in range(config.n_routed_experts):
                e = f"{p}.ffn.experts.{expert}.{shard}"
                weights[e + ".weight"] = torch.full(
                    (n, k // 2), 128 + expert * 3 + int(shard[-1]), dtype=torch.uint8
                ).view(torch.int8)
                weights[e + ".scale"] = torch.full(
                    (n, k // 32), 120 + expert + int(shard[-1]), dtype=torch.uint8
                ).view(torch.float8_e8m0fnu)
        if i in config.engram_layer_ids:
            rows = config.engram_num_embeddings[config.engram_layer_ids.index(i)]
            weights[p + ".engram.embed.weight"] = (
                torch.arange(rows * config.engram_head_dim).reshape(
                    rows, config.engram_head_dim
                )
                % 7
            ).to(torch.float8_e4m3fn)
            weights[p + ".engram.embed.scale"] = torch.full(
                (rows, config.engram_head_dim // 32), 122, dtype=torch.uint8
            ).view(torch.float8_e8m0fnu)
            for name in ("q_weight", "k_weight"):
                weights[f"{p}.engram.{name}"] = torch.ones(4, h, dtype=torch.bfloat16)
            dense(
                p + ".engram.wkv",
                5 * h,
                3 * config.engram_n_heads * config.engram_head_dim,
                True,
            )
    return weights


@pytest.mark.parametrize(
    "active,encoder_only", [(True, False), (False, False), (True, True)]
)
def test_multimodal_checkpoint_load(monkeypatch, tmp_path, active, encoder_only):
    mapping = _mapping(0, 4, 4)
    _mock_loader_hardware(monkeypatch, mapping)
    text_config = _loader_config()
    config = SimpleNamespace(
        text_config=text_config,
        vision_config=SimpleNamespace(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            patch_size=2,
            downsample_ratio=2,
            rope_theta=10000,
        ),
        encoder_only=encoder_only,
    )
    with set_default_torch_dtype(torch.bfloat16):
        model = v41.DeepseekV41ForCausalLM(
            config=config,
            mapping=mapping,
            quant_config=_quant(),
            is_multimodal_active=active,
            mm_attention_backend="triton_attn",
        )
    weights = {} if encoder_only else _checkpoint(text_config)
    if active:
        for name, param in model.vision.named_parameters():
            raw = name.replace(".attn.qkv_proj.", ".attn.wqkv.").replace(
                ".attn.proj.", ".attn.wo."
            )
            module = model.vision.get_submodule(name.rpartition(".")[0])
            shape = tuple(param.shape)
            if isinstance(module, LinearBase):
                shape = (
                    (module.output_size, module.input_size)
                    if param.ndim == 2
                    else (module.output_size,)
                )
            weights[raw] = torch.full(shape, 0.25, dtype=param.dtype)
    if not encoder_only:
        for i in range(text_config.num_hidden_layers):
            weights[f"layers.{i}.ffn.gate.bias_vl"] = torch.full(
                (text_config.n_routed_experts,), 0.5, dtype=torch.float32
            )
    rest = _bind_engram_tables(model, weights, tmp_path)
    model.load_weights(("model." + name, tensor) for name, tensor in rest.items())
    if active:
        for param in model.vision.parameters():
            torch.testing.assert_close(param, torch.full_like(param, 0.25))
    if encoder_only:
        assert model.model is model.lm_head is model.logits_processor is None
    else:
        model.set_dspark_layers_to_capture([0, 2])
        assert model.model.dspark_capture_layers == (0, 2)
        embed, head = model.get_embed_and_head()
        assert embed is model.get_input_embeddings().weight
        assert head is model.lm_head.weight
        if active:
            assert "bias_vl" not in model.checkpoint_load_report["skipped"]
            for layer in model.model.layers:
                torch.testing.assert_close(
                    layer.ffn.gate.bias_vl,
                    torch.full_like(layer.ffn.gate.bias_vl, 0.5),
                )
        else:
            assert model.vision is None
            assert model.checkpoint_load_report["skipped"]["bias_vl"] == 3


@pytest.mark.parametrize(
    "rank,prefixed,reverse",
    [(0, False, False), (1, True, True), (2, False, True), (3, True, False)],
)
@pytest.mark.parametrize(
    "intermediate,major,expected_width", [(128, 9, 512), (2304, 10, 2304)]
)
def test_strict_checkpoint_load_tp4_ep4(
    monkeypatch, rank, prefixed, reverse, tmp_path, intermediate, major, expected_width
):
    config = _loader_config()
    config.moe_intermediate_size = intermediate
    platform = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(major, 0)
    )
    monkeypatch.setattr(v41, "current_platform", lambda: platform)
    with set_default_torch_dtype(torch.bfloat16):
        model = _loader_model(monkeypatch, config, rank, "cpu")
    weights = _checkpoint(config)
    for name in (
        "vision.blocks.0.weight",
        "aligner.weight",
        "image_start",
        "image_end",
        "image_newline",
        "mtp.layers.0.weight",
        "layers.0.ffn.gate.bias_vl",
    ):
        weights[name] = torch.empty(0)
    rest = _bind_engram_tables(model, weights, tmp_path)
    items = list(rest.items())
    if reverse:
        items.reverse()
    model.load_weights(
        (("model." + name if prefixed else name), tensor) for name, tensor in items
    )
    report = model.checkpoint_load_report
    assert report["skipped"] == {
        "vision": 5,
        "draft": 1,
        "bias_vl": 1,
        "remote_expert": 54,
    }
    assert report["loaded"] == len(weights) - sum(report["skipped"].values())
    assert MoELayer.process_weights_after_loading.call_count == 3
    assert model.lm_head.weight.dtype == torch.bfloat16
    torch.testing.assert_close(
        model.lm_head.weight,
        weights["head.weight"].chunk(4, dim=0)[rank],
        rtol=0,
        atol=0,
    )
    for i, layer in enumerate(model.model.layers):
        assert layer.ffn.experts.intermediate_size == expected_width
        a = f"layers.{i}.attn"
        raw = weights[a + ".wo_a.weight"].float()
        scales = (
            weights[a + ".wo_a.scale"]
            .float()
            .repeat_interleave(32, 0)
            .repeat_interleave(32, 1)
        )
        expected = (raw * scales).bfloat16().chunk(4, 0)[rank]
        torch.testing.assert_close(layer.attn.wo_a.weight, expected, rtol=0, atol=0)
        codes = weights[a + ".wq_b.weight"].chunk(4, 0)[rank]
        if platform.is_hopper:
            # Loaded straight into BF16; scales fold in after loading.
            assert layer.attn.wq_b.weight.dtype == torch.bfloat16
            torch.testing.assert_close(
                layer.attn.wq_b.weight, codes.to(torch.bfloat16), rtol=0, atol=0
            )
        else:
            assert layer.attn.wq_b.weight.dtype == torch.float8_e4m3fn
            torch.testing.assert_close(
                layer.attn.wq_b.weight.view(torch.uint8),
                codes.view(torch.uint8),
                rtol=0,
                atol=0,
            )
        shared = layer.ffn.shared_experts.gate_up_proj
        for slot, shard in enumerate(("w1", "w3")):
            source = (
                weights[f"layers.{i}.ffn.shared_experts.{shard}.scale"]
                .view(torch.uint8)
                .repeat_interleave(32, 0)
                .chunk(4, 0)[rank]
            )
            torch.testing.assert_close(
                shared.weight_scale_inv.chunk(2, 0)[slot], source, rtol=0, atol=0
            )
            expert = weights[f"layers.{i}.ffn.experts.{rank}.{shard}.weight"].view(
                torch.uint8
            )
            assert layer.ffn.experts.w13_weight.dtype == torch.uint8
            padded = layer.ffn.experts.w13_weight[0].chunk(2, 0)[slot]
            torch.testing.assert_close(
                padded[: config.moe_intermediate_size], expert, rtol=0, atol=0
            )
            assert not padded[config.moe_intermediate_size :].any()
            scales = layer.ffn.experts.w13_weight_scale[0].chunk(2, 0)[slot]
            expected_scales = weights[
                f"layers.{i}.ffn.experts.{rank}.{shard}.scale"
            ].view(torch.uint8)
            torch.testing.assert_close(
                scales[: config.moe_intermediate_size], expected_scales, rtol=0, atol=0
            )
            assert (scales[config.moe_intermediate_size :] == 127).all()
        down = layer.ffn.experts.w2_weight[0]
        torch.testing.assert_close(
            down[:, : config.moe_intermediate_size // 2],
            weights[f"layers.{i}.ffn.experts.{rank}.w2.weight"].view(torch.uint8),
            rtol=0,
            atol=0,
        )
        assert not down[:, config.moe_intermediate_size // 2 :].any()
        scales = layer.ffn.experts.w2_weight_scale[0]
        expected_scales = weights[f"layers.{i}.ffn.experts.{rank}.w2.scale"].view(
            torch.uint8
        )
        torch.testing.assert_close(
            scales[:, : config.moe_intermediate_size // 32],
            expected_scales,
            rtol=0,
            atol=0,
        )
        assert (scales[:, config.moe_intermediate_size // 32 :] == 127).all()
        assert (
            layer.ffn.shared_experts.gate_up_proj.output_size
            == 2 * config.moe_intermediate_size
        )
    embed = model.model.layers[1].engram.embed
    for field in ("weight", "scale"):
        expected = weights[f"layers.1.engram.embed.{field}"][
            embed.row_start : embed.row_end
        ].view(torch.uint8)
        torch.testing.assert_close(
            getattr(embed, field).view(torch.uint8), expected, rtol=0, atol=0
        )
    assert (
        model.model.layers[2].attn.compressor.wkv_wgate.weight.dtype == torch.bfloat16
    )
    torch.testing.assert_close(
        model.model.layers[2].attn.compressor.wkv_wgate.weight,
        torch.cat(
            (
                weights["layers.2.attn.compressor.wkv.weight"],
                weights["layers.2.attn.compressor.wgate.weight"],
            )
        ),
        rtol=0,
        atol=0,
    )
    assert model.model.config is config
    location = model.get_model_config_for_expert_location(model.config)
    assert (location.num_layers, location.num_logical_experts, location.num_groups) == (
        3,
        4,
        1,
    )


def test_post_load_can_free_the_loaded_experts(monkeypatch, tmp_path):
    """Post-processing replaces loader-format experts (on sm90 the MXFP4
    interleave); nothing the load built may still reference them then, or
    every replaced tensor stays alive and the expert footprint doubles."""
    config = _loader_config()
    with set_default_torch_dtype(torch.bfloat16):
        model = _loader_model(monkeypatch, config, 0, "cpu")
    rest = _bind_engram_tables(model, _checkpoint(config), tmp_path)
    released = []

    def post_load_weights(self):
        for module in self.modules():
            if isinstance(module, MoELayer):
                loaded = weakref.ref(module.w13_weight)
                module.w13_weight = nn.Parameter(torch.empty(0), requires_grad=False)
                released.append(loaded() is None)

    monkeypatch.setattr(DeepseekV41ForCausalLM, "post_load_weights", post_load_weights)
    model.load_weights(rest.items())
    assert released and all(released)


@pytest.mark.parametrize(
    "missing",
    [
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.0.hc_attn_fn",
        "layers.0.attn.wo_a.scale",
        "layers.0.attn.wq_b.scale",
        "layers.0.ffn.shared_experts.w3.weight",
        "layers.0.ffn.shared_experts.w1.scale",
        "layers.0.ffn.experts.0.w3.weight",
        "layers.0.ffn.experts.0.w2.scale",
        "layers.1.engram.embed.weight",
        "layers.1.engram.embed.scale",
        "layers.1.engram.wkv.scale",
        "layers.2.attn.indexer.wk.weight",
    ],
)
def test_checkpoint_requires_every_local_constituent(monkeypatch, missing, tmp_path):
    config = _loader_config()
    model = _loader_model(monkeypatch, config, 0, "cpu")
    weights = _checkpoint(config)
    del weights[missing]
    rest = _bind_engram_tables(model, weights, tmp_path)
    with pytest.raises(ValueError, match=re.escape(missing)):
        model.load_weights(rest.items())
    MoELayer.process_weights_after_loading.assert_not_called()
    assert not hasattr(model, "checkpoint_load_report")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_futuretensor_loads_engram_table_shard(monkeypatch, tmp_path):
    loading = pytest.importorskip("futuretensor._runtime.loading")
    config = _loader_config()
    with set_default_torch_dtype(torch.bfloat16):
        model = _loader_model(monkeypatch, config, 1, "cuda")
    weights = _checkpoint(config)
    rest = _bind_engram_tables(model, weights, tmp_path)
    embed = model.model.layers[1].engram.embed
    # Exercise multiple parts with a shard starting inside a part.
    monkeypatch.setattr(loading, "ROW_RANGE_PART_SIZE", 7 * config.engram_head_dim)
    loader = loader_module.DefaultModelLoader(LoadConfig(load_format="futuretensor"))
    tables = dict(
        loader.get_checkpoint_weights(str(tmp_path), None, model, model.mapping)
    )
    assert tables.keys() == weights.keys() - rest.keys()
    for name, local in tables.items():
        expected = weights[name][embed.row_start : embed.row_end]
        torch.testing.assert_close(
            local.cpu().view(torch.uint8), expected.view(torch.uint8)
        )
    # Coverage must be complete without reopening the tables through get_slice.
    (tmp_path / "engram.safetensors").unlink()
    model.load_weights((rest | tables).items())


def test_load_weights_rejects_engram_embed_in_iterator(monkeypatch):
    config = _loader_config()
    model = _loader_model(monkeypatch, config, 0, "cpu")
    weights = _checkpoint(config)
    with pytest.raises(ValueError, match="get_slice"):
        model.load_weights(weights.items())


@pytest.mark.parametrize(
    "bad",
    [
        "layers.40.attn.wq_a.weight",
        "layers.0.typo.weight",
        "layers.0.ffn.experts.4.w1.weight",
        "layers.0.ffn.gate.bias_vl_typo",
        "vision_typo.weight",
        "draft_typo.weight",
        "layers.0.attn.wq_a.bias",
        "layers.0.ffn.experts.0.w1.typo",
    ],
)
def test_checkpoint_rejects_unexpected(monkeypatch, bad):
    model = _loader_model(monkeypatch, _loader_config(), 0, "cpu")
    with pytest.raises(ValueError, match="Unexpected"):
        model.load_weights([(bad, torch.empty(0))])


def test_checkpoint_rejects_duplicate_alias_and_shapes(monkeypatch):
    config = _loader_config()
    model = _loader_model(monkeypatch, config, 0, "cpu")
    with pytest.raises(TypeError, match="Unsupported"):
        model.load_weights([], strict=False)
    weights = _checkpoint(config)
    name = "layers.0.attn.wq_b.weight"
    with pytest.raises(ValueError, match="Duplicate"):
        model.load_weights([(name, weights[name]), ("model." + name, weights[name])])
    with pytest.raises(ValueError, match="expected"):
        model.load_weights([(name, torch.empty(512, 32, dtype=torch.float8_e4m3fn))])
    with pytest.raises(TypeError, match="FP8 E4M3"):
        model.load_weights([(name, weights[name].bfloat16())])
    name = "layers.0.ffn.experts.0.w1.weight"
    alias = "layers.0.ffn.experts.00.w1.weight"
    with pytest.raises(
        ValueError, match=f"Unexpected V4.1 expert tensor: {re.escape(alias)}"
    ):
        model.load_weights([(name, weights[name]), (alias, weights[name])])
    with pytest.raises(TypeError, match="packed FP4"):
        model.load_weights([(name, weights[name].bfloat16())])
    name = "layers.0.attn.wo_a.scale"
    with pytest.raises(TypeError, match="E8M0"):
        model.load_weights([(name, weights[name].float())])
    for name in ("norm.weight", "layers.0.ffn.gate.weight", "layers.1.engram.q_weight"):
        with pytest.raises(TypeError, match="bfloat16"):
            model.load_weights([(name, weights[name].float())])
    name = "layers.0.hc_attn_fn"
    with pytest.raises(TypeError, match="float32"):
        model.load_weights([(name, weights[name].bfloat16())])


@pytest.mark.parametrize("with_scale", [False, True])
def test_bf16_wo_a_checkpoint(monkeypatch, with_scale, tmp_path):
    config = _loader_config()
    model = _loader_model(monkeypatch, config, 0, "cpu")
    weights = _checkpoint(config)
    for i in range(3):
        name = f"layers.{i}.attn.wo_a"
        raw = weights[name + ".weight"].float()
        scales = (
            weights[name + ".scale"]
            .float()
            .repeat_interleave(32, 0)
            .repeat_interleave(32, 1)
        )
        weights[name + ".weight"] = (raw * scales).bfloat16()
        if not with_scale:
            del weights[name + ".scale"]
    rest = _bind_engram_tables(model, weights, tmp_path)
    if with_scale:
        with pytest.raises(ValueError, match="BF16 wo_a"):
            model.load_weights(rest.items())
    else:
        model.load_weights(rest.items())
        assert model.model.layers[0].attn.wo_a.weight.dtype == torch.bfloat16


def test_generic_safetensors_engram_load_is_bounded(monkeypatch, tmp_path):
    config = _loader_config()
    from sympy import nextprime

    config.engram_vocab_size = 90000
    prime, rows = 89999, 0
    for _ in range(6):
        prime = int(nextprime(prime))
        rows += prime
    config.engram_num_embeddings = [rows]
    model = _loader_model(monkeypatch, config, 2, "cpu")
    weights = _checkpoint(config)
    rest = _bind_engram_tables(model, weights, tmp_path)

    embed = model.model.layers[1].engram.embed
    copies = []
    original = embed._copy_rows

    def copy_rows(param, rows, local_start):
        assert rows.device.type == "cpu"
        assert rows.shape[0] <= 65536
        assert rows.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu)
        copies.append((local_start, rows.shape[0]))
        original(param, rows, local_start)

    monkeypatch.setattr(embed, "_copy_rows", copy_rows)
    model.load_weights(rest.items())
    local_rows = embed.row_end - embed.row_start
    assert (
        copies
        == [
            (start, min(65536, local_rows - start))
            for start in range(0, local_rows, 65536)
        ]
        * 2
    )
    assert (
        embed.weight.dtype == torch.float8_e4m3fn and embed.scale.dtype == torch.uint8
    )


@pytest.mark.parametrize("topk", [1, 2])
@pytest.mark.parametrize(
    "vision,with_images", [(False, False), (True, False), (True, True)]
)
def test_routing_matches_reference_bias_and_normalization(topk, vision, with_images):
    logits = torch.tensor([[-100.0, -99.0, -98.0, -97.0], [0.0, 1.0, 2.0, 3.0]])
    bias = torch.tensor([4.0, 3.0, 0.0, 0.0])
    bias_vl = torch.tensor([0.0, 0.0, 5.0, 0.0]) if vision else None
    image_mask = torch.tensor([False, True]) if with_images else None
    moe = v41.DeepseekV41MoE.__new__(v41.DeepseekV41MoE)
    nn.Module.__init__(moe)
    moe.config = SimpleNamespace(num_experts_per_tok=topk, norm_topk_prob=True)
    moe.gate = SimpleNamespace(
        weight=torch.eye(4), e_score_correction_bias=bias, bias_vl=bias_vl
    )
    moe.hash_indices_dtype = torch.int64
    moe.use_mega_moe = False
    moe.use_gluon_petit = False
    empty = logits[:0]
    target = torch.empty_like(empty)
    assert moe(empty, image_mask, 0, 0) is empty
    assert moe(empty, image_mask, 0, 0, out=target) is target
    moe.use_mega_moe = True
    with pytest.raises(ValueError, match="MegaMoE does not support out"):
        moe(empty, image_mask, 0, 0, out=target)
    router_logits, actual_bias, _, _ = moe._routing_inputs(logits, image_mask)
    weights, ids = moe_topk(
        router_logits,
        top_k=topk,
        score_function="sqrt_softplus",
        selection_method="topk",
        renormalize=topk > 1,
        routed_scaling_factor=1.0,
        correction_bias=actual_bias,
        solution="torch",
    )
    expected_scores = F.softplus(logits).sqrt()
    expected_bias = torch.stack([bias, bias_vl]) if with_images else bias
    expected_ids = (expected_scores + expected_bias).topk(topk, dim=-1).indices
    expected_weights = expected_scores.gather(1, expected_ids)
    if topk > 1:
        # Even tiny positive scores normalize to unit sum, without an additive eps.
        expected_weights /= expected_weights.sum(-1, keepdim=True)
    torch.testing.assert_close(ids, expected_ids.to(torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


def test_snapshot_full_text_manifest_and_wo_a_dtype(monkeypatch):
    root = os.environ.get("DEEPSEEK_V41_REFERENCE_DIR")
    if root is None:
        pytest.skip("set DEEPSEEK_V41_REFERENCE_DIR for full snapshot coverage")
    path = Path(root)
    raw_config = json.loads((path / "config.json").read_text())
    config = v41.DeepseekV41Config(**raw_config).text_config
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    platform = v41.current_platform()
    routed_width = 2304 if platform.is_blackwell or platform.is_ascend_950 else 2560
    union = set()
    for rank in range(4):
        model = _loader_model(monkeypatch, config, rank, "meta")
        union.update(model._checkpoint_targets())
        assert all(
            layer.ffn.experts.intermediate_size == routed_width
            for layer in model.model.layers
        )
        assert all(
            layer.ffn.shared_experts.down_proj.input_size == 2304
            for layer in model.model.layers
        )
    union.update(f"layers.{i}.attn.wo_a.scale" for i in range(40))
    skipped = {
        name for name in index if model._skip_checkpoint_weight(name) is not None
    }
    assert union == set(index) - skipped
    assert len(index) == 96085
    for filename in {index[f"layers.{i}.attn.wo_a.weight"] for i in range(40)}:
        with safe_open(str(path / filename), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in union and name.endswith(".attn.wo_a.weight"):
                    tensor = handle.get_slice(name)
                    assert tensor.get_dtype() == "F8_E4M3"
                    assert tensor.get_shape() == [8192, 4096]


@pytest.mark.parametrize("layer_id", [0, 20])
def test_ced_q_input_follows_narrowed_rows(layer_id):
    torch.manual_seed(913)
    config = _config()
    attn = DeepseekV41Attention(
        config,
        _mapping(0, 1, 1),
        layer_id,
        layer_id,
        None,
        f"layers.{layer_id}.attn",
        aux_stream=None,
    )
    _initialize(attn)
    positions = torch.arange(6)
    requests = torch.zeros(6, dtype=torch.int64)
    x = torch.randn(6, 128, dtype=torch.bfloat16)
    full = _Backend(positions, requests)
    expected = attn(positions, x, _ctx(full, 6, ForwardMode.EXTEND), reduce_output=True)
    keep = torch.tensor([1, 3, 5])
    query = SimpleNamespace(positions=positions[keep], request_indices=requests[keep])
    view = V41DecoderView(query, None, (), keep, None)
    narrowed = _Backend(positions, requests, view)
    actual = attn(
        positions, x, _ctx(narrowed, 6, ForwardMode.EXTEND), reduce_output=True
    )
    torch.testing.assert_close(actual, expected[keep], rtol=0, atol=0)
    if layer_id == 20:
        assert narrowed.global_writes[layer_id][0].shape[0] == 6


@pytest.mark.parametrize("layer_id", [2, 20, 24])
def test_short_history_skips_query_projections_but_preserves_keys(
    monkeypatch, layer_id
):
    config = _config()
    attention = DeepseekV41Attention(
        config,
        _mapping(0, 1, 1),
        layer_id,
        v41._ced_decoder_start(config),
        None,
        f"layers.{layer_id}.attn",
        aux_stream=None,
    )
    _initialize(attention)
    positions = torch.arange(4)
    backend = _Backend(positions, torch.zeros_like(positions))
    monkeypatch.setattr(_Backend, "indexer_needs_scores", lambda *args: False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Short history must not project index Q or weights")

    monkeypatch.setattr(attention.indexer, "forward", forbidden)
    attention(
        positions,
        torch.randn(4, 128, dtype=torch.bfloat16),
        _ctx(backend, 4, ForwardMode.EXTEND),
        reduce_output=True,
    )
    assert backend.calls[-1][3:5] == (None, None)
    assert bool(backend.global_writes) == (layer_id in (2, 20))
    if layer_id in (2, 20):
        assert backend.global_writes[layer_id][1].numel() > 0


@pytest.mark.parametrize(
    "lengths,prefixes,complete",
    [
        ([257, 3], [0, 0], [True, False]),
        ([1, 2], [0, 0], [True, True]),
        ([7, 2], [0, 0], [False, False]),
        ([140, 3], [64, 0], [True, True]),
    ],
)
def test_model_qcp_ced_communication_and_outputs(
    monkeypatch, lengths, prefixes, complete
):
    from tokenspeed.runtime.distributed import comm_ops
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    total = sum(lengths)
    ends = [p + n for p, n in zip(prefixes, lengths)]
    prompts = [end if done else end + 64 for end, done in zip(ends, complete)]
    sample_encoder = torch.tensor(lengths).cumsum(0)[torch.tensor(complete)] - 1
    for rank in range(4):
        mapping = Mapping(
            rank=rank,
            world_size=4,
            attn_tp_size=4,
            attn_qcp_size=4,
            dense_tp_size=4,
            moe_tp_size=1,
            moe_ep_size=4,
        )
        config = _config()
        config.hidden_size = 256
        config.engram_layer_ids = []
        # Real model/communication classes; weights are unnecessary when testing
        # stage layouts and output gathering, so allocate them on meta.
        with torch.device("meta"):
            model = DeepseekV41Model(
                config, mapping, _quant(), "model", host_table=False
            )
        backend = _backend("cpu", 2)
        plan = QueryShardPlan.from_forward(
            total_tokens=total, input_lengths=lengths, size=4, rank=rank, device="cpu"
        )
        meta = _extend(
            backend,
            _tables("cpu"),
            lengths,
            prefixes,
            [0, 0],
            prompts,
            query_shard=plan,
        )
        view = backend.decoder_view()
        ctx = _ctx(backend, total, ForwardMode.EXTEND)
        ctx.bs = ctx.num_extends = 2
        ctx.output_layout = ForwardOutputLayout.from_prefill(
            prefix_lengths=prefixes,
            input_lengths=lengths,
            prompt_lengths=prompts,
            num_decodes=0,
            decode_width=1,
        )
        ctx.query_shard = plan
        ctx.collective_num_tokens = view.metadata.positions.numel()
        local = backend.prefill_query_shard()
        for layer_id in (2, 20, 24):
            layer = model.layers[layer_id]
            ffn_ctx = layer._ffn_context(ctx)
            wanted = plan.row_counts if layer_id < 20 else local.decoder_plan.row_counts
            assert layer.comm_manager.scattered_num_tokens(ffn_ctx) == list(wanted)
            assert ctx.query_shard is plan
            assert ctx.collective_num_tokens == view.metadata.positions.numel()
        full_hidden = torch.arange(view.metadata.positions.numel() * config.hidden_size)
        full_hidden = (
            full_hidden.remainder(257)
            .reshape(-1, config.hidden_size)
            .to(torch.bfloat16)
        )
        samples = torch.tensor(view.logits_rows_cpu, dtype=torch.int64)
        torch.testing.assert_close(
            view.metadata.positions[samples], meta.positions[sample_encoder]
        )
        torch.testing.assert_close(
            view.metadata.request_indices[samples], meta.request_indices[sample_encoder]
        )
        expected = full_hidden[samples]
        split = local.decoder_plan.split_rows(samples)
        counts = split.rows_per_rank
        gathered_samples = expected[torch.argsort(split.to_rows_order)]

        def gather(payload, group, row_counts, backend=None):
            assert group == mapping.attn.qcp_group
            assert row_counts == list(counts)
            first = sum(counts[:rank])
            torch.testing.assert_close(
                payload, gathered_samples[first : first + counts[rank]]
            )
            return gathered_samples.clone()

        monkeypatch.setattr(comm_ops, "token_all_gather", gather)
        actual, captured = model.finish_forward(
            full_hidden[local.decoder_plan.local_row_ids], [], ctx
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.shape[0] == sum(complete)
        assert captured is None and ctx.logits_rows_selected
        assert ctx.query_shard is plan

        # CPU tests replace only the unavailable distributed collective.
        # Include empty owners and open chunks with no sampled output.
        taps = [full_hidden, full_hidden + 1]

        def gather_taps(payload, group, row_counts):
            assert group == mapping.attn.qcp_group
            assert row_counts == list(local.decoder_plan.row_counts)
            expected_taps = torch.cat(taps, dim=-1)
            torch.testing.assert_close(
                payload, expected_taps[local.decoder_plan.local_row_ids], rtol=0, atol=0
            )
            return local.decoder_plan.to_gather_order(expected_taps)

        monkeypatch.setattr(
            "tokenspeed.runtime.models.deepseek_v41.token_all_gather_rows",
            gather_taps,
        )
        ctx.capture_hidden_mode = CaptureHiddenMode.FULL
        actual, captured = model.finish_forward(
            full_hidden[local.decoder_plan.local_row_ids],
            [tap[local.decoder_plan.local_row_ids] for tap in taps],
            ctx,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual_tap, expected_tap in zip(captured, taps, strict=True):
            torch.testing.assert_close(actual_tap, expected_tap, rtol=0, atol=0)
        if view.keep_rows is not None:
            torch.testing.assert_close(
                ctx.captured_rows.positions, view.metadata.positions
            )


@torch.inference_mode()
def test_distributed_model_qcp_four_way(monkeypatch, tmp_path):
    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("launch with torchrun --nproc_per_node=4")
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    kvp_size = 4
    rank = int(os.environ["RANK"])
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    torch.cuda.set_device(device)
    mapping = Mapping(
        rank=rank,
        world_size=4,
        attn_tp_size=4,
        attn_qcp_size=4,
        attn_kvp_size=kvp_size,
        dense_tp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
    )
    for key, value in dict(
        mapping=mapping,
        chunked_prefill_size=512,
        max_prefill_tokens=512,
        max_model_len=512,
        max_num_seqs=4,
        ep_num_redundant_experts=0,
        speculative_algorithm=None,
    ).items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    pg_manager.init_distributed(
        mapping,
        distributed_init_method="env://",
        backend="nccl",
        timeout=120,
        device_id=device,
    )
    pg_manager.init_process_group(mapping.attn.tp_group, backend="nccl")
    try:
        config = _config()
        config.hidden_size = config.moe_intermediate_size = 256
        config.num_attention_heads = config.o_groups = config.index_n_heads = 2
        config.head_dim, config.index_head_dim = 512, 128
        config.qk_rope_head_dim, config.q_lora_rank = 64, 128
        with set_default_torch_dtype(torch.bfloat16), torch.device(device):
            adapter = DeepseekV41ForCausalLM(
                SimpleNamespace(text_config=config),
                mapping,
                _quant(),
                is_multimodal_active=False,
                mm_attention_backend=None,
            )
        adapter.load_weights(
            _bind_engram_tables(adapter, _checkpoint(config), tmp_path).items()
        )
        adapter.initialize_engram(_Tokenizer())
        for module in adapter.modules():
            if isinstance(module, LinearBase):
                module.quant_method.process_weights_after_loading(module)
            elif isinstance(module, MoELayer):
                module.process_weights_after_loading(module)
        from test.runtime.test_deepseek_v41_cache import _pool, _recipe

        from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
            DeepseekV41AttentionBackend,
        )
        from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import (
            DeepseekV41Config,
        )

        replicated = _backend(str(device), 2)
        recipe = _recipe(str(device))
        recipe.attn_config = replace(
            recipe.attn_config,
            kvp_size=kvp_size,
            kvp_rank=rank,
            kvp_group=tuple(range(kvp_size)),
        )
        sharded_config = recipe.attn_config
        partitioned = DeepseekV41AttentionBackend(
            sharded_config, sharded_config.component(DeepseekV41Config)
        )
        partitioned.set_cache_pool(_pool(recipe, str(device)))
        tables = _tables(str(device))
        kvp_tables = {gid: table.clone() for gid, table in tables.items()}
        # Virtual KVP pages must map to the same disjoint physical LCM
        # parents as the replicated fixture, rather than aliasing SWA pages.
        for gid in (R1, R2):
            table = kvp_tables[gid]
            offset = (table[0, 0] - 1) * (kvp_size - 1)
            table.add_(torch.where(table > 0, offset, 0))
        for length in (2, 7, 257):
            ids = torch.arange(length, device=device) % 7
            previous = torch.stack(
                [
                    torch.where(
                        torch.arange(length, device=device) >= distance,
                        (torch.arange(length, device=device) - distance) % 7,
                        -1,
                    )
                    for distance in (1, 2, 3)
                ],
                dim=1,
            )
            mask = torch.ones(length, dtype=torch.bool, device=device)
            hashes = adapter.model.engram_hash(ids, previous, mask)
            outputs = []
            for sharded, backend in (
                (False, replicated),
                (True, replicated),
                (True, partitioned),
            ):
                backend.cache_pool.arena.buffer.zero_()
                plan = (
                    QueryShardPlan.from_forward(
                        total_tokens=length,
                        input_lengths=[length],
                        size=4,
                        rank=rank,
                        device=device,
                    )
                    if sharded
                    else None
                )
                meta = _extend(
                    backend,
                    kvp_tables if backend is partitioned else tables,
                    [length],
                    [0],
                    [0],
                    [length],
                    query_shard=plan,
                )
                ctx = _ctx(backend, length, ForwardMode.EXTEND)
                ctx.query_shard = plan
                rows = plan.local_row_ids if plan is not None else slice(None)
                result, _ = adapter.model(
                    ids[rows],
                    meta.positions[rows],
                    ctx,
                    None,
                    None,
                    engram_hash_ids=hashes[rows],
                    engram_token_mask=mask[rows],
                    image_mask=None,
                )
                assert torch.isfinite(result).all(), (length, sharded, backend.kvp_size)
                outputs.append(result[-1:].clone())
            # Different GEMM row shapes and EP reduction order may round BF16
            # differently; this checks the sampled hidden output, not task accuracy.
            torch.testing.assert_close(outputs[1], outputs[0], rtol=0.03, atol=0.03)
            # Packed history transport must not change the QCP computation.
            torch.testing.assert_close(outputs[2], outputs[1], rtol=0, atol=0)
            gathered = [torch.empty_like(outputs[2]) for _ in range(4)]
            torch.distributed.all_gather(gathered, outputs[2])
            for other in gathered:
                torch.testing.assert_close(outputs[2], other, rtol=0, atol=0)

            # Verify capture transport independently of GEMM/EP rounding:
            # deterministic taps must be restored byte-for-byte across uneven
            # CED owners, including ranks with no local rows.
            view = backend.decoder_view()
            local = backend.prefill_query_shard()
            full = (
                torch.arange(
                    view.metadata.positions.numel() * config.hidden_size,
                    device=device,
                )
                .remainder(127)
                .reshape(-1, config.hidden_size)
                .to(torch.bfloat16)
            )
            taps = [full, -full]
            ctx.capture_hidden_mode = CaptureHiddenMode.FULL
            actual, captured = adapter.model.finish_forward(
                full[local.decoder_plan.local_row_ids],
                [tap[local.decoder_plan.local_row_ids] for tap in taps],
                ctx,
            )
            expected = full[torch.tensor(view.logits_rows_cpu, device=device)]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for actual_tap, expected_tap in zip(captured, taps, strict=True):
                torch.testing.assert_close(actual_tap, expected_tap, rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("case", ["fused", "limit_differs", "kernel_declines"])
def test_mega_moe_takes_the_shared_expert_once(monkeypatch, caplog, case):
    """The MoE hands its FP8 shared expert to a kernel that fuses it, once, and
    keeps it, saying why, when MegaMoE would clamp it with a different SwiGLU
    limit or the kernel declines it."""
    metadata = vars(_loader_config())
    metadata["hidden_size"] = 256
    metadata["moe_intermediate_size"] = 256
    config = v41.DeepseekV41Config(text_config=metadata).text_config
    mapping = _mapping(1, 1, 2)
    _mock_loader_hardware(monkeypatch, mapping)
    platform = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(10, 0)
    )
    monkeypatch.setattr(v41, "current_platform", lambda: platform)
    moe = v41.DeepseekV41MoE(config, mapping, _quant(), 0, "ffn", None, None)
    shared = moe.shared_experts
    assert shared.gate_up_proj.weight.dtype == torch.float8_e4m3fn
    if case == "limit_differs":
        shared.act_fn.swiglu_limit = 2 * moe.experts.swiglu_arg.limit
    calls = []

    def fuse(plan, layer, *tensors):
        calls.append((layer, tensors))
        return case == "fused"

    moe.experts.plan["fuse_shared_expert"] = fuse
    # The mocked loader hardware stubs the routed weight processing.
    moe.experts._weights_processed = True
    caplog.set_level(logging.INFO, logger=v4.__name__)
    moe.process_weights_after_loading(moe)
    moe.process_weights_after_loading(moe)

    assert moe.shared_expert_fused is (case == "fused")
    unfused = [
        r.getMessage() for r in caplog.records if "outside MegaMoE" in r.getMessage()
    ]
    if case != "fused":
        assert len(unfused) == 2
        assert all(message.startswith("Layer 0 ") for message in unfused)
        expected = "SwiGLU limit" if case == "limit_differs" else "weight shapes"
        assert all(expected in message for message in unfused)
        assert len(calls) == (0 if case == "limit_differs" else 2)
        return
    assert unfused == []
    assert len(calls) == 1
    layer, tensors = calls[0]
    assert layer is moe.experts
    params = (
        shared.gate_up_proj.weight,
        shared.gate_up_proj.weight_scale_inv,
        shared.down_proj.weight,
        shared.down_proj.weight_scale_inv,
    )
    assert all(t.data_ptr() == p.data_ptr() for t, p in zip(tensors, params))


def _eplb_mapping(rank, size):
    return v41.Mapping(rank, size, attn_dp_size=size, dense_tp_size=1, moe_ep_size=size)


def test_v41_loads_every_placed_mxfp4_replica_and_its_scales(monkeypatch, tmp_path):
    from tokenspeed.runtime.moe import expert_location

    config = _loader_config()
    config.moe_intermediate_size = 512
    rows = [[e, e, 0, 1, 2, 3, 0, 1] for e in (2, 3, 1)]
    placement = expert_location.ExpertLocationMetadata.from_physical_to_logical_map(
        torch.tensor(rows), 4, ep_size=4, ep_rank=0, ep_rank_nodes=(0,) * 4
    )
    monkeypatch.setattr(expert_location, "_global_expert_location_metadata", placement)
    monkeypatch.setitem(global_server_args_dict, "ep_dispatch_algorithm", "static")
    with set_default_torch_dtype(torch.bfloat16):
        mapping = _eplb_mapping(0, 4)
        model = _loader_model(monkeypatch, config, 0, "cpu", mapping=mapping)
    weights = _checkpoint(config)
    model.load_weights(_bind_engram_tables(model, weights, tmp_path).items())
    for layer, (w13, s13, w2, s2) in model.routed_experts_weights_of_layer.items():
        prefix = f"layers.{layer}.ffn.experts.{rows[layer][0]}."
        for field, pair, down in (("weight", w13, w2), ("scale", s13, s2)):
            for proj, slots in zip(("w1", "w3", "w2"), (*pair.chunk(2, dim=1), down)):
                raw = weights[f"{prefix}{proj}.{field}"].view(torch.uint8)
                assert torch.equal(slots, raw.expand_as(slots))

    # Layer 0 skips the remote expert 0 alias and rejects the local expert 2 alias.
    prefix = "layers.0.ffn.experts."
    with pytest.raises(ValueError, match=re.escape(f"{prefix}02.w1.weight")):
        model.load_weights(
            (f"{prefix}0{e}.w1.weight", weights[f"{prefix}{e}.w1.weight"])
            for e in (0, 2)
        )


def _native_eplb_layer(monkeypatch, mapping, n):
    from test.runtime.moe.test_expert_location_updater import _placement

    from tokenspeed.runtime.moe import expert_location

    slots = torch.tensor([[*range(n), 0, 1]], device="cuda")
    placement = _placement(slots, mapping.rank, (0, 0), local_rows=True)
    placement.reserve_load_rows(16)
    monkeypatch.setattr(expert_location, "_global_expert_location_metadata", placement)
    config = _config()
    config.hidden_size, config.moe_intermediate_size = 512, 256
    config.n_routed_experts, config.n_shared_experts = n, None
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        layer = v41.DeepseekV41MoE(config, mapping, _quant(), 0, "ffn", None, None)
    local = placement.local_slot_logical_experts(0, mapping.rank)
    rng = torch.Generator().manual_seed(n)
    weights = {
        name: param
        for name, param in layer.experts.named_parameters()
        if name.startswith(("w13_", "w2_"))
    }
    for name, param in weights.items():
        low, high = (120, 124) if "scale" in name else (0, 256)
        bank = torch.randint(
            low, high, (n, *param.shape[1:]), dtype=torch.uint8, generator=rng
        )
        param.copy_(bank[local])
    layer.experts.process_weights_after_loading(layer.experts)
    layer.warmup()
    rows = torch.arange(16, device="cuda")
    ids = torch.stack((rows % n, (rows + 1) % n), dim=1).int()
    scores = torch.tensor([0.3, 0.7], device="cuda").repeat(16, 1)
    topk = v4.StandardTopKOutput(scores, ids, None)
    x = (torch.randn(16, 512, generator=rng) * 0.25).bfloat16().cuda()

    def forward():
        return layer._forward_routed_experts(
            x,
            topk,
            32,
            16,
            do_finalize=True,
            low_latency=None,
            x_quantized=None,
            routing_staged=False,
            load_fork=layer.load_stream_fork,
        )

    return forward, placement, tuple(weights.values())


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) != 2 or not current_platform().is_blackwell,
    reason="requires torchrun with two Blackwell GPUs",
)
@torch.no_grad()
def test_captured_target_and_draft_read_migrated_experts(monkeypatch):
    from test.runtime.moe.test_expert_location_updater import (
        _moves,
        _single_layer_updater,
    )

    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map
    from torch.distributed.nn.functional import all_gather

    from tokenspeed.runtime.layers.moe import utils as moe_utils

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    mapping = _eplb_mapping(int(os.environ["RANK"]), 2)
    pg_manager.init_distributed(mapping, device_id=device)
    try:
        group = torch.distributed.group.WORLD
        control = torch.distributed.new_group(backend="gloo")
        gather_fabric_map()
        monkeypatch.setattr(pg_manager, "_process_groups", {})
        pg_manager.register_process_group("nccl", mapping.moe.ep_group, group)
        monkeypatch.setattr(moe_utils, "MOE_BACKEND", MoeBackend.MEGA_MOE)
        for name, value in dict(
            mapping=mapping,
            ep_dispatch_algorithm="static",
            enable_eplb=True,
            deepseek_v4_mega_moe_max_num_tokens=32,
        ).items():
            monkeypatch.setitem(global_server_args_dict, name, value)
        banks = [_native_eplb_layer(monkeypatch, mapping, n) for n in (8, 4)]
        assert all(
            not placement.physical_load.any().item() for _, placement, _ in banks
        )
        expected = [forward().clone() for forward, _, _ in banks]
        graph = torch.cuda.CUDAGraph()
        with _graph_capture(graph):
            actual = [forward() for forward, _, _ in banks]
        for (_, p, weights), slots in zip(
            banks, ([7, 5, 6, 7, 4, 0, 1, 2, 3, 7], [2, 3, 3, 0, 1, 3])
        ):
            reference = [torch.cat(all_gather(w)).cpu() for w in weights]
            updater = _single_layer_updater(p, weights, group, cpu_group=control)
            updater.prewarm()
            new = torch.tensor([slots])
            updater.apply([0], new, _moves(p.physical_to_logical_map_cpu, new, p))
            local = p.local_slot_logical_experts(0, mapping.rank)
            for w, ref in zip(weights, reference):
                assert torch.equal(w.cpu(), ref[local])
            for _, placement, _ in banks:
                placement.reset_load()
            target, draft = (placement.load_rows for _, placement, _ in banks)
            live = [16, 5]
            target.mark_padded(
                padded_global_num_tokens=[16, 16], live_global_num_tokens=live
            )
            draft_rows = 0 if mapping.rank else 8
            with draft.local_replay(16, draft_rows):
                graph.replay()
            target.clear()
            assert draft.rows(16).all()
            for output, ref, (_, placement, _), rows in zip(
                actual, expected, banks, (live[mapping.rank], draft_rows)
            ):
                assert torch.equal(output, ref)
                assert placement.snapshot_load().physical_count.sum() == 2 * rows

    finally:
        torch.distributed.destroy_process_group()


class _TinyCompressorAndLayerWarmupModel(BaseCausalLM):
    """Real compressor and decoder layer behind V4.1 post_quant_warmup."""

    def __init__(self, config):
        mapping = _mapping(0, 1, 1)
        super().__init__(config=SimpleNamespace(), mapping=mapping, encoder_only=True)
        self.compressor = v41.DeepseekV41Compressor(config, 2, "compressor")
        self.layer = DeepseekV41DecoderLayer(
            config,
            mapping,
            0,
            0,
            None,
            "layers.0",
            None,
            None,
            None,
            eplb_load_stream=None,
        )
        _initialize(self)
        self.monokernel = None

    def post_load_weights(self):
        DeepseekV41ForCausalLM.post_load_weights(self)

    def post_quant_warmup(self):
        DeepseekV41ForCausalLM.post_quant_warmup(self)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_post_quant_warmup_warms_mhc_and_caches_compressor_kernels(monkeypatch):
    """Warm compressor and MegaMHC layers, checking zero compressor CuTe JITs.

    Runs ``post_quant_warmup`` across a real ratio-2 compressor and decoder
    layer, then verifies that subsequent off-bucket ``dsv4_linear_fp32``
    compressor calls trigger zero CuTe-DSL compilations and match FP32
    reference outputs. DeepGEMM MegaMHC calls are exercised during warmup and
    separate unit tests; they are not tracked by ``assert_no_cute_compile``.
    """
    import importlib.util
    from contextlib import nullcontext

    from tokenspeed_kernel.thirdparty.cute_dsl.ll_bf16 import ll_bf16_router

    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    monkeypatch.setattr(v41, "_max_forward_tokens", lambda: 64)
    config = _config()
    config.hidden_size = 1024
    config.num_attention_heads = config.o_groups = 4
    config.q_lora_rank = config.o_lora_rank = 64
    config.moe_intermediate_size = 256
    config.engram_layer_ids = []

    with torch.device("cuda"):
        model = _TinyCompressorAndLayerWarmupModel(config)

    compile_check = nullcontext()
    if current_platform().is_nvidia and ll_bf16_router.is_available():
        helper_path = (
            Path(__file__).resolve().parents[2]
            / "tokenspeed-kernel"
            / "test"
            / "utils.py"
        )
        helper_spec = importlib.util.spec_from_file_location(
            "v41_model_kernel_test_utils", helper_path
        )
        helper = importlib.util.module_from_spec(helper_spec)
        helper_spec.loader.exec_module(helper)
        ll_bf16_router._dotprod.clear()
        ll_bf16_router._splitk.clear()
        compile_check = helper.assert_no_cute_compile()

    model.post_quant_warmup()

    weight = model.compressor.wkv_wgate.weight
    with compile_check:
        for tokens in (1, 5, 16, 17, 24, 32, 64):
            x = torch.randn(
                (tokens, config.hidden_size), dtype=torch.bfloat16, device="cuda"
            )
            out = dsv4_linear_fp32(x, weight, override=None, solution=None)
            ref = F.linear(x.float(), weight.float())
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_mega_mhc_warmup_counts_cover_decode_and_dynamic_prefill_buckets():
    """Verify MegaMHC warmup counts scale dynamically beyond 8192 tokens."""
    assert v41._mega_mhc_warmup_counts(0) == []
    assert v41._mega_mhc_warmup_counts(1) == [1]
    assert v41._mega_mhc_warmup_counts(16) == list(range(1, 17))
    assert v41._mega_mhc_warmup_counts(64) == [*range(1, 17), 24, 32, 48, 64]
    counts_20k = v41._mega_mhc_warmup_counts(20000)
    assert counts_20k == sorted(set(counts_20k))
    assert counts_20k[0] == 1 and counts_20k[-1] == 20000
    for expected in (
        1,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        768,
        4096,
        6144,
        8192,
        12288,
        16384,
        20000,
    ):
        assert expected in counts_20k


def test_warmup_mega_mhc_stops_after_ineligible_probe(monkeypatch):
    """Stop MegaMHC warmup after m=1 when the kernel is ineligible."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    config = _config()
    config.hidden_size = 1024
    config.num_attention_heads = config.o_groups = 4
    config.q_lora_rank = config.o_lora_rank = 64
    config.moe_intermediate_size = 256
    config.engram_layer_ids = []
    model = _TinyCompressorAndLayerWarmupModel(config)
    # CPU layers are ineligible for MegaMHC; a 10M-token limit would OOM if
    # _warmup_mega_mhc allocated full buffers instead of probing m=1 first.
    v41._warmup_mega_mhc([model.layer], max_tokens=10_000_000)


@pytest.mark.parametrize("join", [False, True])
def test_monokernel_launch_hands_on_its_outputs_in_order(join):
    """A decode monokernel launch's outputs reach the next layer in order:
    the FFN post pending, or (joined) the next attention boundary."""
    outputs = tuple(torch.full((1,), float(i)) for i in range(13))
    attn = (torch.zeros(1), torch.ones(1), (outputs[0], outputs[0], outputs[0]))
    calls = []

    class Monokernel:
        def fronts(self, layer_id):
            return False

        def joins(self, layer_id):
            return True

        def engram_joins(self, *args):
            return False

        def run(self, *args):
            calls.append(args)
            return outputs if args[-1] else outputs[:5]

    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_id = 3
    layer.monokernel = Monokernel()
    layer._attention_sublayer = lambda *args, **kwargs: (
        attn[0],
        attn[1],
        attn[2],
        True,
        None,
    )
    residual, pre, pending, captured = layer._forward_monokernel(
        None, None, None, None, None, None, False, join
    )
    assert calls[0][0] == 3 and calls[0][-1] == join
    assert calls[0][1] is attn[0] and calls[0][2] is attn[1]
    assert pre is outputs[1] and captured is None
    if join:
        assert residual is outputs[5]
        assert isinstance(pending, v41.V41HCJoined)
        got = (pending.pre, pending.post, pending.comb, pending.x)
        got += (pending.codes, pending.scales, pending.tap)
        assert all(a is b for a, b in zip(got, outputs[6:13]))
    else:
        assert residual is outputs[0]
        assert isinstance(pending, v41.V41HCPost)
        got = (pending.x, pending.post, pending.comb)
        assert all(a is b for a, b in zip(got, (outputs[4], outputs[2], outputs[3])))


class _FakeCudaTensor(torch.Tensor):
    """A CPU tensor the fused-router admission takes for a CUDA one."""

    @property
    def is_cuda(self) -> bool:
        return True


class _RouterGate(nn.Module):
    """The V4.1 gate's fields the routing reads, with a CUDA-looking weight."""

    def __init__(self, experts, hidden, *, bias_vl, tid2eid):
        super().__init__()
        self.weight = torch.randn(experts, hidden, dtype=torch.bfloat16).as_subclass(
            _FakeCudaTensor
        )
        self.e_score_correction_bias = torch.zeros(experts)
        self.bias_vl = bias_vl
        self.tid2eid = tid2eid

    def forward(self, hidden_states):
        return hidden_states.float() @ self.weight.float().t()


class _RecordingExperts:
    """Stands in for the MegaMoE experts, which need GPUs and an EP group."""

    supports_precomputed_topk = True

    def __init__(self):
        self.calls = []
        self.plan = {"decode_low_latency_rows": None}

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["hidden_states"]


def _router_moe(
    *,
    experts=4,
    hidden=256,
    top_k=2,
    bias_vl=None,
    tid2eid=None,
    renormalize=True,
):
    moe = v41.DeepseekV41MoE.__new__(v41.DeepseekV41MoE)
    nn.Module.__init__(moe)
    moe.gate = _RouterGate(experts, hidden, bias_vl=bias_vl, tid2eid=tid2eid)
    moe.experts = _RecordingExperts()
    moe.topk = v4.DeepseekV4TopK(
        top_k=top_k,
        renormalize=renormalize,
        correction_bias=moe.gate.e_score_correction_bias,
        routed_scaling_factor=1.0,
        hash_routing=tid2eid is not None,
        weights_dtype=torch.float32,
    )
    moe.config = SimpleNamespace(
        num_experts_per_tok=top_k,
        norm_topk_prob=renormalize,
        n_routed_experts=experts,
    )
    moe.use_mega_moe = True
    moe.shared_expert_fused = True
    moe.load_stream_fork = v4.StreamFork(None)
    moe.eplb_routing = None
    moe.static_dispatch = None
    moe._static_single_replica_counts = None
    return moe


def _fake_moe_topk(calls, *, max_fused_rows=None):
    """Routes row r to experts (2r, 2r + 1) mod 4; fused calls fill ``out``."""

    def moe_topk(router_logits, top_k, *args, **kwargs):
        calls.append((router_logits, kwargs))
        rows = (
            router_logits if router_logits is not None else kwargs["hidden_states"]
        ).shape[0]
        if (
            router_logits is None
            and max_fused_rows is not None
            and rows > max_fused_rows
        ):
            raise NoKernelFoundError("no fused router serves this batch")
        weights = torch.full((rows, top_k), 0.5)
        ids = torch.arange(rows * top_k).view(rows, top_k) % 4
        expert_dispatch = kwargs.get("expert_dispatch")
        if expert_dispatch is not None:
            dispatch, ep_rank = expert_dispatch
            row_idx = torch.arange(rows, dtype=torch.int64)[:, None]
            counts = dispatch.num_replicas.long()[ids]
            col = (ep_rank + row_idx * 23333) % counts
            ids = dispatch.replicas.long()[ids, col]
        token_mask = kwargs.get("token_mask")
        if token_mask is not None:
            filler = ~token_mask
            weights = weights.masked_fill(filler[:, None], 0.0)
            ids = ids.masked_fill(filler[:, None], -1)
        out = kwargs.get("out")
        if out is not None:
            out[0].copy_(weights)
            out[1].copy_(ids)
            return out
        return weights, ids.to(kwargs.get("topk_indices_dtype", torch.int32))

    return moe_topk


def _cpu_staging(rows, hidden, top_k):
    return MegaMoEStagingBuffers(
        x=torch.empty(rows, hidden, dtype=torch.float8_e4m3fn),
        x_sf=torch.empty(rows, hidden // 128, dtype=torch.int32),
        shared_x_sf=torch.empty(rows, hidden // 128, dtype=torch.int32),
        shared_block_m=64,
        topk_weights=torch.empty(rows, top_k),
        topk_idx=torch.empty(rows, top_k, dtype=torch.int64),
    )


def test_v41_fused_router_takes_image_bias_and_fills_staging_views(monkeypatch):
    """Verify fused router image bias, staging views, and unfused fallbacks."""
    calls = []
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls))
    monkeypatch.setattr(v4, "moe_topk", _fake_moe_topk(calls))
    moe = _router_moe(bias_vl=torch.ones(4))
    x = torch.randn(2, 256, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)

    # Image rows select with bias_vl inside the fused router.
    image_mask = torch.tensor([False, True])
    moe._compute_topk_output(x, image_mask)
    router_logits, kwargs = calls[-1]
    assert router_logits is None and "out" not in kwargs
    assert kwargs["image_bias"] is moe.gate.bias_vl
    assert kwargs["image_token_mask"] is image_mask

    # Staged routing is the staging buffers' views, filled by the router.
    staging = _cpu_staging(2, 256, 2)
    staged = moe._compute_staged_topk_output(x, None, staging.routing_out)
    assert staged.topk_weights is staging.topk_weights
    assert staged.topk_ids is staging.topk_idx
    assert calls[-1][1]["topk_indices_dtype"] == torch.int64
    assert "image_bias" not in calls[-1][1]

    # Without a fused kernel nothing is staged; the router computes logits.
    calls.clear()
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls, max_fused_rows=0))
    assert moe._compute_staged_topk_output(x, None, staging.routing_out) is None
    moe._compute_topk_output(x, None)
    assert calls[-1][0] is not None and calls[-1][0].shape == (2, 4)

    # Hash layers route through their table.
    hashed = _router_moe(tid2eid=torch.zeros(8, 2, dtype=torch.int32))
    assert hashed._fused_router_kwargs(None) is None

    # Non-fused top-k (e.g. rl-bitwise / --router-topk torch) skips MegaGate.
    with monkeypatch.context() as non_fused_ctx:
        non_fused_ctx.setitem(global_server_args_dict, "router_topk", "torch")
        assert _router_moe(renormalize=False)._fused_router_kwargs(None) is None


@pytest.mark.parametrize("placement", ["none", "eplb", "static"])
def test_v41_mega_moe_stages_routing_only_without_placement(monkeypatch, placement):
    """Verify MegaMoE direct staging across none, EPLB, static, and capture.

    MegaMHC's staged activations always reach MegaMoE. Uncaptured forwards and
    captured forwards with a per-step ``live_token_mask`` write routing
    directly into staging buffers across unplaced, online EPLB, and static
    placement modes, while captures without ``live_token_mask`` keep routing
    unstaged for ``mega_moe_live_requests`` masking.
    """
    from test.runtime.moe.test_expert_location_updater import _placement

    from tokenspeed_kernel.ops.moe import EplbDispatch

    from tokenspeed.runtime.layers.moe.topk import ExpertLocationDispatchInfo

    calls = []
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls))
    monkeypatch.setattr(v4, "moe_topk", _fake_moe_topk(calls))
    moe = _router_moe()
    placed = _placement(
        torch.tensor([[0, 1, 2, 3, 0, 1]]), 0, (0, 0), local_rows=True, windowed=True
    )
    placed.reserve_load_rows(16)
    placed.load_rows.set_recording_enabled(True)
    if placement == "eplb":
        dispatch = EplbDispatch(
            placed.logical_to_all_physical_map[0],
            placed.logical_to_all_physical_map_num_valid[0],
            placed.physical_load[0],
            placed.load_rows.recording_enabled,
            source_rank=2,
        )
        moe.eplb_routing = dispatch, placed.load_rows
    elif placement == "static":
        moe.static_dispatch = ExpertLocationDispatchInfo.init_new(
            layer_id=0,
            ep_dispatch_algorithm="static",
            expert_location_metadata=placed,
            all_to_all_ep=True,
        )
    rows = 3
    staging = _cpu_staging(rows, 256, 2)
    x = torch.randn(rows, 256, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    moe.forward_mega_moe(x, None, rows, rows, None, None, staging)

    ((router_logits, router_kwargs),) = calls
    assert router_logits is None
    ((experts_kwargs),) = moe.experts.calls
    assert all(
        a is b for a, b in zip(experts_kwargs["x_quantized"], staging.x_quantized)
    )
    topk = experts_kwargs["topk_output"]
    logical = torch.arange(rows * 2).view(rows, 2) % 4
    assert router_kwargs["out"][0] is staging.topk_weights
    assert router_kwargs["out"][1] is staging.topk_idx
    assert experts_kwargs["routing_staged"] is True
    assert experts_kwargs["routing_prepared"] is None
    assert topk.topk_ids is staging.topk_idx
    assert topk.topk_weights is staging.topk_weights

    if placement == "none":
        assert "expert_dispatch" not in router_kwargs
        expected_ids = logical
    elif placement == "eplb":
        assert router_kwargs["expert_dispatch"] == (dispatch, 2)
        row_idx = torch.arange(rows, dtype=torch.int64)[:, None]
        expected_ids = dispatch.replicas.long()[
            logical, (2 + row_idx * 23333) % dispatch.num_replicas.long()[logical]
        ]
        assert torch.equal(topk.topk_ids.long(), expected_ids)
        counts = torch.bincount(expected_ids.flatten(), minlength=6)
        assert torch.equal(placed.physical_load[0], counts)
    else:
        fused_dispatch, ep_rank = router_kwargs["expert_dispatch"]
        assert ep_rank == 0 and fused_dispatch.replicas.shape == (4, 1)
        expected_ids = (
            moe.static_dispatch.partial_logical_to_rank_dispatch_physical_map[
                logical
            ].long()
        )
        assert torch.equal(topk.topk_ids.long(), expected_ids)
        counts = torch.bincount(expected_ids.flatten(), minlength=6)
        assert torch.equal(placed.physical_load[0], counts)

    # Captured forward WITH live_token_mask stays direct-staged, masks filler
    # rows to -1 / 0.0, and keeps device-gated load recording under capture.
    live_mask = torch.tensor([True, False, True], dtype=torch.bool)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    placed.physical_load[0].zero_()
    calls.clear()
    moe.experts.calls.clear()
    moe.forward_mega_moe(
        x, None, rows, rows, None, None, staging, live_token_mask=live_mask
    )
    assert calls[-1][1]["out"][0] is staging.topk_weights
    assert calls[-1][1]["out"][1] is staging.topk_idx
    assert calls[-1][1]["token_mask"] is live_mask
    assert moe.experts.calls[-1]["routing_staged"] is True
    assert moe.experts.calls[-1]["routing_prepared"] is None
    assert (staging.topk_idx[1] == -1).all()
    assert (staging.topk_weights[1] == 0.0).all()
    assert torch.equal(staging.topk_idx[live_mask].long(), expected_ids[live_mask])
    if placement in ("eplb", "static"):
        live_counts = torch.bincount(expected_ids[live_mask].flatten(), minlength=6)
        assert torch.equal(placed.physical_load[0], live_counts)

    # Under capture, closing the host window mirror still launches the device-
    # toggled load recorder so a graph captured while closed counts once open.
    if placement == "eplb":
        placed.load_rows.set_recording_enabled(False)
        load_calls = []
        monkeypatch.setattr(
            v4, "kernel_record_expert_load", lambda *a, **k: load_calls.append(a)
        )
        calls.clear()
        moe.experts.calls.clear()
        moe.forward_mega_moe(
            x, None, rows, rows, None, None, staging, live_token_mask=live_mask
        )
        assert len(load_calls) == 1
        assert moe.experts.calls[-1]["routing_staged"] is True

        # Uncaptured forwards skip recording when the host window is closed.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        load_calls.clear()
        moe.forward_mega_moe(x, None, rows, rows, None, None, staging)
        assert not load_calls
        assert moe.experts.calls[-1]["routing_staged"] is True
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    # Captured forward WITHOUT live_token_mask keeps routing unstaged so
    # stage_mega_moe_routing_inputs masks fillers via mega_moe_live_requests.
    calls.clear()
    moe.experts.calls.clear()
    moe.forward_mega_moe(x, None, rows, rows, None, None, staging)
    assert "out" not in calls[-1][1]
    assert "token_mask" not in calls[-1][1]
    assert "expert_dispatch" not in calls[-1][1]
    assert moe.experts.calls[-1]["routing_staged"] is False
    if placement == "eplb":
        routing_dispatch, record_rows = moe.experts.calls[-1]["routing_prepared"]
        assert routing_dispatch is dispatch
        assert record_rows.shape == (rows,) and bool(record_rows.all())
    else:
        assert moe.experts.calls[-1]["routing_prepared"] is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # When no fused router serves the batch, fall back cleanly to unstaged.
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls, max_fused_rows=0))
    calls.clear()
    moe.experts.calls.clear()
    moe.forward_mega_moe(x, None, rows, rows, None, None, staging)
    assert moe.experts.calls[-1]["routing_staged"] is False
    if placement == "eplb":
        assert moe.experts.calls[-1]["routing_prepared"][0] is dispatch

    with pytest.raises(ValueError, match="pre-staged MegaMoE inputs"):
        moe.forward_mega_moe(
            x, None, rows, rows, None, None, None, live_token_mask=live_mask
        )

    moe.shared_expert_fused = False
    with pytest.raises(ValueError, match="fused shared expert"):
        moe.forward_mega_moe(x, None, rows, rows, None, None, staging)


def test_v41_hc_join_writes_mega_moe_staging_buffers(monkeypatch):
    """Verify shifted HC join targets MegaMoE staging buffers and falls back."""
    rows, hidden = 2, 256
    residual = torch.randn(rows, 4, hidden, dtype=torch.bfloat16)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    pre, post = torch.rand(rows, 4), torch.rand(rows, 4)
    comb = torch.rand(rows, 4, 4)
    staging = _cpu_staging(rows, hidden, 2)
    joins = []

    def quantized_join(*args, **kwargs):
        joins.append(("fp8", kwargs))
        return residual + 1, x, pre, post, comb, kwargs.get("y_fp8_out"), None

    def bf16_join(*args, **kwargs):
        joins.append(("bf16", kwargs))
        return residual + 2, x, pre, post, comb

    monkeypatch.setattr(
        v41, "try_mhc_shifted_post_pre_norm_quantize_fp8", quantized_join
    )
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", bf16_join)

    def join():
        return v41._v41_hc_post_pre(
            residual,
            pre,
            v41.V41HCPost(x, post, comb, None),
            hc_weights=(torch.zeros(24, 4 * hidden), torch.ones(3), torch.zeros(24)),
            packed_weight=None,
            norm=v41.RMSNorm(hidden, eps=1e-5),
            hc_norm_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=1,
            prefer_overlap=False,
            quantize_fp8=False,
            store_y_bf16=True,
            fp8_staging=staging,
        )

    new_residual, _, mixes, quantized = join()
    kind, kwargs = joins[-1]
    assert kind == "fp8"
    assert kwargs["y_fp8_out"] is staging.x
    assert kwargs["y_routed_sf_out"] is staging.x_sf
    assert kwargs["y_shared_sf_out"] is staging.shared_x_sf
    assert kwargs["shared_sf_block_m"] == staging.shared_block_m
    assert all(a is b for a, b in zip(quantized, staging.x_quantized))
    assert mixes is not None
    torch.testing.assert_close(new_residual, residual + 1)

    # A MegaMHC that cannot write the buffers leaves the FFN to stage itself.
    monkeypatch.setattr(
        v41, "try_mhc_shifted_post_pre_norm_quantize_fp8", lambda *a, **k: None
    )
    new_residual, _, _, quantized = join()
    assert joins[-1][0] == "bf16" and quantized is None
    torch.testing.assert_close(new_residual, residual + 2)


def test_v41_router_warmup_sweeps_mega_gate_configurations(monkeypatch):
    """Verify router and static load-recording warmup sweeps and dedup."""
    calls = []
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls))
    # The CPU test has no device to ask for its SM count.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=148),
    )
    moe = _router_moe(experts=256, hidden=1024, bias_vl=torch.ones(256))
    # Batches smaller than MEGA_GATE_MIN_TOKENS never invoke the fused router.
    moe.warmup_router(MEGA_GATE_MIN_TOKENS - 1)
    assert not calls

    moe.warmup_router(4096)
    counts = mega_gate_warmup_token_counts(
        4096,
        hidden=1024,
        num_experts=256,
        num_sms=148,
        min_tokens=MEGA_GATE_MIN_TOKENS,
    )
    launched = [
        (
            kwargs["hidden_states"].shape[0],
            "image_bias" in kwargs,
            "token_mask" in kwargs,
        )
        for _, kwargs in calls
    ]
    assert launched == [
        *((tokens, False, False) for tokens in counts),
        *((tokens, False, True) for tokens in counts),
        *((tokens, True, False) for tokens in counts),
        *((tokens, True, True) for tokens in counts),
    ]

    # Non-MegaMoE routers skip the masked sweep.
    calls.clear()
    moe.use_mega_moe = False
    moe.warmup_router(4096)
    assert all("token_mask" not in kwargs for _, kwargs in calls)
    moe.use_mega_moe = True

    # Batches no fused kernel serves end the sweep; larger ones would too.
    calls.clear()
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls, max_fused_rows=3000))
    moe.warmup_router(4096)
    served = [tokens for tokens in counts if tokens <= 3000]
    if len(served) < len(counts):
        first_unserved = counts[len(served)]
        expected = [*served, first_unserved] * 4
    else:
        expected = served * 4
    launched = [kwargs["hidden_states"].shape[0] for _, kwargs in calls]
    assert launched == expected

    # A platform without a fused router stops at the initial probe count.
    calls.clear()
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls, max_fused_rows=0))
    moe.warmup_router(4096)
    assert [kwargs["hidden_states"].shape[0] for _, kwargs in calls] == [counts[0]]

    # post_quant_warmup deduplicates identical CUDA routers and static load
    # recording warmups, using fallback token limits.
    from tokenspeed.runtime.moe.expert_load_rows import (
        ExpertLoadRowMask,
        LayerExpertLoad,
    )

    warm_calls = []
    load_warm_calls = []
    monkeypatch.setattr(
        v41,
        "kernel_record_expert_load",
        lambda ids, mask, phys, *, recording_enabled=None, override, solution: (
            load_warm_calls.append(
                (ids.dtype, phys.dtype, recording_enabled is not None)
            )
        ),
    )
    row_mask = ExpertLoadRowMask(SimpleNamespace(rank=0, world_size=1), local_rows=True)
    row_mask.recording_enabled = torch.zeros((), dtype=torch.bool)
    fake_load = LayerExpertLoad(
        torch.zeros(4, dtype=torch.int64).as_subclass(_FakeCudaTensor), row_mask
    )

    class _WarmupHost(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = None
            first = _router_moe(experts=256, hidden=1024)
            second = _router_moe(experts=256, hidden=1024)
            first.static_dispatch = SimpleNamespace(
                load=fake_load,
                partial_logical_to_rank_dispatch_physical_map=None,
            )
            second.static_dispatch = SimpleNamespace(
                load=fake_load,
                partial_logical_to_rank_dispatch_physical_map=None,
            )
            cpu_router = _router_moe(experts=256, hidden=1024)
            cpu_router.gate.weight = nn.Parameter(
                torch.randn(256, 1024, dtype=torch.bfloat16)
            )
            for layer in (first, second, cpu_router):
                layer.warmup = lambda: None
                layer.warmup_router = lambda tokens, layer=layer: warm_calls.append(
                    (layer, tokens)
                )
            self.layers = nn.ModuleList([first, second, cpu_router])

        def post_load_weights(self):
            return None

    host = _WarmupHost()
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", None)
    monkeypatch.setitem(global_server_args_dict, "max_prefill_tokens", 1024)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", 2048)
    monkeypatch.setitem(global_server_args_dict, "max_cudagraph_capture_size", 16)
    monkeypatch.setitem(global_server_args_dict, "max_num_seqs", 16)
    monkeypatch.setitem(global_server_args_dict, "speculative_algorithm", None)
    v41.DeepseekV41ForCausalLM.post_quant_warmup(host)
    assert warm_calls == [(host.layers[0], 3072)]
    assert load_warm_calls == [
        (torch.int32, torch.int64, True),
        (torch.int64, torch.int64, True),
    ]


def test_v41_router_warmup_covers_eplb_dispatch_and_load_recording(monkeypatch):
    """Verify router and post-quant warmup cover EPLB dispatch variants."""
    from tokenspeed_kernel.ops.moe import EplbDispatch

    from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask

    calls = []
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=148),
    )
    moe = _router_moe(experts=256, hidden=1024)
    replicas = torch.arange(256, dtype=torch.int32).unsqueeze(1).repeat(1, 2)
    num_replicas = torch.ones(256, dtype=torch.int32)
    phys_load = torch.zeros(260, dtype=torch.int64).as_subclass(_FakeCudaTensor)
    toggle = torch.zeros((), dtype=torch.bool).as_subclass(_FakeCudaTensor)
    row_mask = ExpertLoadRowMask(_mapping(0, 1, 1), local_rows=True)
    row_mask.recording_enabled = toggle
    dispatch = EplbDispatch(
        replicas.as_subclass(_FakeCudaTensor),
        num_replicas.as_subclass(_FakeCudaTensor),
        phys_load,
        toggle,
        source_rank=1,
    )
    moe.eplb_routing = dispatch, row_mask

    moe.warmup_router(4096)
    counts = mega_gate_warmup_token_counts(
        4096,
        hidden=1024,
        num_experts=256,
        num_sms=148,
        min_tokens=MEGA_GATE_MIN_TOKENS,
    )
    launched = [
        (
            kwargs["hidden_states"].shape[0],
            "expert_dispatch" in kwargs,
            "token_mask" in kwargs,
        )
        for _, kwargs in calls
    ]
    assert launched == [
        *((tokens, False, False) for tokens in counts),
        *((tokens, False, True) for tokens in counts),
        *((tokens, True, False) for tokens in counts),
        *((tokens, True, True) for tokens in counts),
    ]
    assert calls[-1][1]["expert_dispatch"] == (dispatch, 1)
    assert calls[-1][1]["token_mask"].dtype == torch.bool

    # post_quant_warmup warms record_expert_load for eplb_routing and keeps
    # distinct replica widths separate in router_key deduplication.
    warm_calls = []
    load_warm_calls = []
    monkeypatch.setattr(
        v41,
        "kernel_record_expert_load",
        lambda ids, mask, phys, *, recording_enabled=None, override, solution: (
            load_warm_calls.append(
                (ids.dtype, phys.dtype, recording_enabled is not None)
            )
        ),
    )
    wider_dispatch = EplbDispatch(
        torch.arange(256, dtype=torch.int32)
        .unsqueeze(1)
        .repeat(1, 3)
        .as_subclass(_FakeCudaTensor),
        num_replicas.as_subclass(_FakeCudaTensor),
        phys_load,
        toggle,
        source_rank=1,
    )

    class _EplbWarmupHost(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = None
            first = _router_moe(experts=256, hidden=1024)
            dup = _router_moe(experts=256, hidden=1024)
            wider = _router_moe(experts=256, hidden=1024)
            first.eplb_routing = dispatch, row_mask
            dup.eplb_routing = dispatch, row_mask
            wider.eplb_routing = wider_dispatch, row_mask
            for layer in (first, dup, wider):
                layer.warmup = lambda: None
                layer.warmup_router = lambda tokens, layer=layer: warm_calls.append(
                    (layer, tokens)
                )
            self.layers = nn.ModuleList([first, dup, wider])

        def post_load_weights(self):
            return None

    host = _EplbWarmupHost()
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", None)
    monkeypatch.setitem(global_server_args_dict, "max_prefill_tokens", 1024)
    monkeypatch.setitem(global_server_args_dict, "max_model_len", 2048)
    monkeypatch.setitem(global_server_args_dict, "max_cudagraph_capture_size", 16)
    monkeypatch.setitem(global_server_args_dict, "max_num_seqs", 16)
    monkeypatch.setitem(global_server_args_dict, "speculative_algorithm", None)
    v41.DeepseekV41ForCausalLM.post_quant_warmup(host)
    assert warm_calls == [(host.layers[0], 3072), (host.layers[2], 3072)]
    assert load_warm_calls == [
        (torch.int32, torch.int64, True),
        (torch.int64, torch.int64, True),
    ]


class _MaskRecordingLayer(nn.Module):
    """Minimal decoder layer recording the live_token_mask passed to it."""

    def __init__(self, layer_id: int, seen: list) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.engram = None
        self.ffn = _router_moe()
        self.hc_ffn_packed_weight = None
        self.hc_stream_fork = v41.StreamFork(None)
        self._seen = seen

    def _admits_mega_moe_fp8_staging(self, n, *, decode_hc, is_cuda, device):
        return v41.DeepseekV41DecoderLayer._admits_mega_moe_fp8_staging(
            self, n, decode_hc=decode_hc, is_cuda=is_cuda, device=device
        )

    def forward(
        self,
        h,
        pre_mix,
        positions,
        image_mask,
        ctx,
        *,
        live_token_mask=None,
        **kwargs,
    ):
        self._seen.append((self.layer_id, live_token_mask))
        return h, pre_mix, None, None, None


def test_v41_decode_capture_threads_live_token_mask_target(monkeypatch):
    """Verify target decode capture shares one live_token_mask across stages."""
    model = DeepseekV41Model.__new__(DeepseekV41Model)
    nn.Module.__init__(model)
    model.monokernel = None
    model.ced_decoder_start = 1
    model.dspark_capture_layers = ()
    model.decoder_uses_engram = False
    model.config = SimpleNamespace(
        hc_mult=4,
        hidden_size=256,
        engram_layer_ids=[],
        num_hidden_layers=3,
    )
    model.mapping = _mapping(0, 1, 1)
    seen_target_masks = []
    model.layers = nn.ModuleList(
        [_MaskRecordingLayer(i, seen_target_masks) for i in range(3)]
    )

    rows = MEGA_GATE_MIN_TOKENS
    req_indices = torch.arange(rows, dtype=torch.int32)
    req_indices[30:] = -1
    req_indices[5] = -1
    meta = SimpleNamespace(request_indices=req_indices, positions=torch.zeros(rows))
    backend = SimpleNamespace(
        query_metadata=lambda mode: meta,
        begin_indexer_stage=lambda: None,
        decoder_view=lambda: SimpleNamespace(
            metadata=meta, keep_rows=None, logits_rows=None, spans=()
        ),
        prefill_stage=None,
    )
    ctx = _ctx(backend, rows, ForwardMode.DECODE)
    ctx.all_decode_or_idle = True
    cuda_hidden = torch.zeros(rows, 4, 256, dtype=torch.bfloat16).as_subclass(
        _FakeCudaTensor
    )

    # Eager decode returns None.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert model._decode_live_token_mask(ctx, cuda_hidden, None) is None

    # Captured decode below MEGA_GATE_MIN_TOKENS returns None; packed HC
    # stages MegaMoE directly so it admits live_token_mask.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    small_hidden = torch.zeros(
        MEGA_GATE_MIN_TOKENS - 1, 4, 256, dtype=torch.bfloat16
    ).as_subclass(_FakeCudaTensor)
    assert model._decode_live_token_mask(ctx, small_hidden, None) is None
    model.layers[0].hc_ffn_packed_weight = torch.zeros(1)
    assert model._decode_live_token_mask(ctx, cuda_hidden, None) is not None
    model.layers[0].hc_ffn_packed_weight = None

    # Captured decode admitting MegaMoE staging builds one contiguous bool mask.
    mask = model._decode_live_token_mask(ctx, cuda_hidden, None)
    assert mask is not None
    assert mask.dtype == torch.bool and mask.is_contiguous()
    assert torch.equal(mask, req_indices >= 0)

    # V41RowState.land_into rejects decode-only live_token_mask.
    dst = v41.V41RowState(
        torch.zeros(rows, 4, 256),
        torch.zeros(rows, 4),
        torch.zeros(rows, dtype=torch.int64),
        None,
        None,
        None,
        [],
    )
    src = replace(dst, live_token_mask=mask)
    with pytest.raises(ValueError, match="live masks do not land"):
        src.land_into(dst)

    # Stage threading: encoder -> narrowing -> decoder shares one mask object.
    model.norm = v41.RMSNorm(256, eps=1e-5)
    model.embed_tokens = lambda ids, query_shard=None: torch.zeros(
        ids.numel(), 256, dtype=torch.bfloat16
    ).as_subclass(_FakeCudaTensor)
    monkeypatch.setattr(v41, "_uses_mhc_kernels", lambda h: False)
    monkeypatch.setattr(v41, "_v41_hc_input", lambda h, pre_mix, norm: h[:, 0, :])
    monkeypatch.setattr(
        v41,
        "_row_plan",
        lambda lid, start, c: SimpleNamespace(
            source_shard=None, source=meta, keep_rows=None, query_shard=None
        ),
    )
    monkeypatch.setattr(model, "_prepare_prefill_stage", lambda *a, **k: None)
    monkeypatch.setattr(model, "_decoder_starts_at_source", lambda c: False)
    monkeypatch.setattr(model, "_gate_rows", lambda *a, **k: None)

    state = model.encoder_forward(
        torch.zeros(rows, dtype=torch.int64),
        torch.zeros(rows, dtype=torch.int64),
        ctx,
        input_embeds=None,
        pp_inbound=None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    state = model.narrowing_forward(state, ctx)
    model.decoder_forward(state, ctx)
    assert [lid for lid, _ in seen_target_masks] == [0, 1, 2]
    assert seen_target_masks[0][1] is not None
    assert seen_target_masks[1][1] is seen_target_masks[0][1]
    assert seen_target_masks[2][1] is seen_target_masks[0][1]
    assert torch.equal(seen_target_masks[0][1], req_indices >= 0)


def test_v41_packed_replay_live_token_mask_and_moe_forward_abi(monkeypatch):
    """Verify packed replay masks padded anchors and preserves MoE ABI."""
    from tokenspeed.runtime.execution.adaptive_verify_layout import (
        AdaptiveVerifyLayout,
    )
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )

    # Non-MegaMoE positional shared_x_quantized slot stays intact; live mask is
    # keyword-only and rejected on non-MegaMoE.
    normal_moe = _router_moe()
    normal_moe.use_mega_moe = False
    normal_seen = []
    monkeypatch.setattr(
        normal_moe,
        "forward_normal",
        lambda *args: (normal_seen.append(args), args[0])[1],
    )
    x_small = torch.zeros(2, 256, dtype=torch.bfloat16)
    shared_pair = (
        torch.zeros(2, 256, dtype=torch.float8_e4m3fn),
        torch.zeros(2, 8, dtype=torch.uint8),
    )
    normal_moe(x_small, None, 2, 2, None, None, None, None, None, None, shared_pair)
    assert normal_seen[-1][5] is shared_pair
    with pytest.raises(ValueError, match="require MegaMoE"):
        normal_moe(
            x_small,
            None,
            2,
            2,
            live_token_mask=torch.ones(2, dtype=torch.bool),
        )

    # Packed replay assigns nonnegative request_indices to padded request
    # anchors; _decode_live_token_mask must read the persistent CSR-bounded
    # mask instead of request_indices >= 0.
    rows = MEGA_GATE_MIN_TOKENS
    model = DeepseekV41Model.__new__(DeepseekV41Model)
    nn.Module.__init__(model)
    model.monokernel = None
    model.ced_decoder_start = 1
    model.dspark_capture_layers = ()
    model.decoder_uses_engram = False
    model.config = SimpleNamespace(
        hc_mult=4, hidden_size=256, engram_layer_ids=[], num_hidden_layers=1
    )
    model.mapping = _mapping(0, 1, 1)
    layer = _MaskRecordingLayer(0, [])
    model.layers = nn.ModuleList([layer])

    # 12 padded requests: 4 live (6 rows each = 24) + 8 padded anchors (8 rows)
    # + 16 trailing padding rows = 48. request_indices is nonnegative on 0..31.
    req_indices = torch.full((rows,), -1, dtype=torch.int32)
    req_indices[:24] = torch.arange(4, dtype=torch.int32).repeat_interleave(6)
    req_indices[24:32] = torch.arange(4, 12, dtype=torch.int32)
    meta = SimpleNamespace(request_indices=req_indices, positions=torch.zeros(rows))
    backend = SimpleNamespace(query_metadata=lambda mode: meta)
    ctx = _ctx(backend, rows, ForwardMode.DECODE)
    ctx.all_decode_or_idle = True
    indptr = torch.tensor(
        [0, 6, 12, 18, 24, 25, 26, 27, 28, 29, 30, 31, 32], dtype=torch.int64
    )
    ctx.decode_query_indptr = indptr
    cuda_hidden = torch.zeros(rows, 4, 256, dtype=torch.bfloat16).as_subclass(
        _FakeCudaTensor
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    # Without a persistent packed live mask, refuse direct staging.
    assert model._decode_live_token_mask(ctx, cuda_hidden, None) is None

    # AdaptiveVerifyLayout.live_rows serves packed non-DSpark drafters.
    layout_mask = torch.zeros(rows, dtype=torch.bool)
    layout_mask[:24] = True
    ctx.adaptive_verify_layout = AdaptiveVerifyLayout(
        query_capacity=rows,
        candidate_width=6,
        query_start_loc=indptr,
        source_rows=torch.arange(rows, dtype=torch.int64),
        live_rows=layout_mask,
    )
    assert model._decode_live_token_mask(ctx, cuda_hidden, None) is layout_mask
    ctx.adaptive_verify_layout = None

    # DSpark persistent _verify_live_rows updates in place for padded anchors
    # and idle ranks (actual_bs=0), masking them to -1 IDs and 0.0 weights.
    drafter = object.__new__(DeepseekV41DSpark)
    drafter._verify_indptr = indptr.clone()
    drafter._verify_live_rows = torch.empty(rows, dtype=torch.bool)
    mask_ptr = drafter._verify_live_rows.data_ptr()
    ctx.decode_live_rows = drafter._verify_live_rows[:rows]
    mask = model._decode_live_token_mask(ctx, cuda_hidden, None)
    assert mask is ctx.decode_live_rows
    assert mask.data_ptr() == mask_ptr

    calls = []
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls))
    monkeypatch.setattr(v4, "moe_topk", _fake_moe_topk(calls))
    moe = layer.ffn
    moe.mapping = _mapping(0, 1, 1)
    staging = _cpu_staging(rows, 256, 2)
    x_cuda = cuda_hidden[:, 0, :]

    drafter.mark_packed_verify_rows(drafter._verify_live_rows[:rows], bs=4)
    assert drafter._verify_live_rows.data_ptr() == mask_ptr
    moe.forward_mega_moe(
        x_cuda, None, rows, rows, ctx, None, staging, live_token_mask=mask
    )
    assert (staging.topk_idx[:24] >= 0).all()
    assert (staging.topk_weights[:24] > 0.0).all()
    assert (staging.topk_idx[24:] == -1).all()
    assert (staging.topk_weights[24:] == 0.0).all()

    # Idle rank: all 12 anchors have nonnegative request_indices, yet all mask.
    drafter._verify_indptr.copy_(torch.arange(13, dtype=torch.int64))
    drafter.mark_packed_verify_rows(drafter._verify_live_rows[:rows], bs=0)
    assert drafter._verify_live_rows.data_ptr() == mask_ptr
    moe.forward_mega_moe(
        x_cuda, None, rows, rows, ctx, None, staging, live_token_mask=mask
    )
    assert (staging.topk_idx == -1).all()
    assert (staging.topk_weights == 0.0).all()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_nvidia
    or current_platform().arch_version.major != 10,
    reason="requires an SM100-family GPU",
)
@torch.inference_mode()
def test_v41_packed_replay_cuda_graph_masks_padded_anchors():
    """Verify captured MegaGate replay masks packed padded anchors on GPU."""
    from tokenspeed_kernel.thirdparty.cuda.mega_gate import (
        is_bf16_mega_gate_available,
    )

    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )

    if not is_bf16_mega_gate_available():
        pytest.skip("requires deep_gemm.bf16_mega_gate")

    torch.manual_seed(43)
    rows, hidden, experts, top_k = MEGA_GATE_MIN_TOKENS, 512, 64, 8
    model = DeepseekV41Model.__new__(DeepseekV41Model)
    nn.Module.__init__(model)
    model.monokernel = None
    model.ced_decoder_start = 1
    model.dspark_capture_layers = ()
    model.decoder_uses_engram = False
    model.config = SimpleNamespace(
        hc_mult=4, hidden_size=hidden, engram_layer_ids=[], num_hidden_layers=1
    )
    model.mapping = _mapping(0, 1, 1)
    layer = _MaskRecordingLayer(0, [])
    moe = _router_moe(experts=experts, hidden=hidden, top_k=top_k)
    moe.mapping = _mapping(0, 1, 1)
    moe.gate.weight = nn.Parameter(
        (torch.randn(experts, hidden, device="cuda") * 0.1).bfloat16()
    )
    moe.gate.e_score_correction_bias = nn.Parameter(
        torch.randn(experts, device="cuda") * 0.05
    )
    moe.topk.topk_config.correction_bias = moe.gate.e_score_correction_bias
    layer.ffn = moe
    model.layers = nn.ModuleList([layer])

    drafter = object.__new__(DeepseekV41DSpark)
    drafter._verify_indptr = torch.arange(
        0, rows + 1, 4, dtype=torch.int64, device="cuda"
    )
    drafter._verify_live_rows = torch.empty(rows, dtype=torch.bool, device="cuda")
    drafter.mark_packed_verify_rows(drafter._verify_live_rows, bs=12)

    meta = SimpleNamespace(
        request_indices=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        positions=torch.zeros(rows, dtype=torch.int64, device="cuda"),
    )
    ctx = _ctx(
        SimpleNamespace(query_metadata=lambda mode: meta), rows, ForwardMode.DECODE
    )
    ctx.all_decode_or_idle = True
    ctx.decode_query_indptr = drafter._verify_indptr
    ctx.decode_live_rows = drafter._verify_live_rows

    hidden_bf16 = (torch.randn(rows, 4, hidden, device="cuda") * 0.1).bfloat16()
    x = hidden_bf16[:, 0, :].contiguous()
    staging = MegaMoEStagingBuffers(
        x=torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device="cuda"),
        x_sf=torch.empty(rows, hidden // 128, dtype=torch.int32, device="cuda"),
        shared_x_sf=torch.empty(rows, hidden // 128, dtype=torch.int32, device="cuda"),
        shared_block_m=64,
        topk_weights=torch.empty(rows, top_k, dtype=torch.float32, device="cuda"),
        topk_idx=torch.empty(rows, top_k, dtype=torch.int64, device="cuda"),
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        moe.forward_mega_moe(
            x,
            None,
            rows,
            rows,
            ctx,
            None,
            staging,
            live_token_mask=drafter._verify_live_rows,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            live_mask = model._decode_live_token_mask(ctx, hidden_bf16, None)
            assert live_mask is drafter._verify_live_rows
            moe.forward_mega_moe(
                x, None, rows, rows, ctx, None, staging, live_token_mask=live_mask
            )
    stream.synchronize()
    assert moe.experts.calls[-1]["routing_staged"] is True

    # Replay 1: 4 live requests (rows 0..23) + 8 padded anchors (24..31).
    drafter._verify_indptr.copy_(
        torch.tensor(
            [0, 6, 12, 18, 24, 25, 26, 27, 28, 29, 30, 31, 32],
            dtype=torch.int64,
            device="cuda",
        )
    )
    drafter.mark_packed_verify_rows(drafter._verify_live_rows, bs=4)
    staging.topk_weights.fill_(-2.0)
    staging.topk_idx.fill_(-2)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    assert (staging.topk_idx[:24] >= 0).all()
    assert (staging.topk_weights[:24] > 0.0).all()
    assert (staging.topk_idx[24:] == -1).all()
    assert (staging.topk_weights[24:] == 0.0).all()

    # Replay 2: idle rank (bs=0), all 12 padded anchors masked to -1 / 0.0.
    drafter._verify_indptr.copy_(torch.arange(13, dtype=torch.int64, device="cuda"))
    drafter.mark_packed_verify_rows(drafter._verify_live_rows, bs=0)
    staging.topk_weights.fill_(-2.0)
    staging.topk_idx.fill_(-2)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    assert (staging.topk_idx == -1).all()
    assert (staging.topk_weights == 0.0).all()
    graph.reset()


def test_v41_decode_capture_threads_live_token_mask_dspark(monkeypatch):
    """Verify DSpark decode capture shares one live_token_mask across stages."""
    from tokenspeed.runtime.models.deepseek_v41_dspark import DeepseekV41DSparkModel

    draft = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    nn.Module.__init__(draft)
    draft.block_size = 4
    draft.noise_token_id = 0
    draft.random_decode_gate = False
    draft.monokernel = None
    draft.aux_stream = None
    draft._workspace_device_module = None
    draft._workspace_fork_event = None
    draft._workspace_join_event = None
    draft.config = SimpleNamespace(hc_mult=4, hidden_size=256, decode_monokernel=False)
    draft.norm = v41.RMSNorm(256, eps=1e-5)
    draft.embed_tokens = lambda ids: torch.zeros(ids.numel(), 256, dtype=torch.bfloat16)
    seen_draft_masks = []
    draft.layers = nn.ModuleList(
        [_MaskRecordingLayer(i, seen_draft_masks) for i in range(3)]
    )

    batch = 12  # 12 * 4 = 48 == MEGA_GATE_MIN_TOKENS
    bonus = torch.zeros(batch, dtype=torch.int32).as_subclass(_FakeCudaTensor)
    start_pos = torch.zeros(batch, dtype=torch.int32)
    history = torch.full((batch, 8), -1, dtype=torch.int32)
    history[:7, 0] = torch.arange(7, dtype=torch.int32)
    cache_pool = SimpleNamespace(dspark_kv=lambda s: torch.empty(1, 64))
    draft_ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=cache_pool,
        bs=batch,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, batch, 4),
        input_num_tokens=batch * 4,
        forward_mode=ForwardMode.DECODE,
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    draft.forward_backbone(bonus, start_pos, history, cache_pool, draft_ctx)
    assert [lid for lid, _ in seen_draft_masks] == [0, 1, 2]
    assert seen_draft_masks[0][1] is not None
    assert seen_draft_masks[1][1] is seen_draft_masks[0][1]
    assert seen_draft_masks[2][1] is seen_draft_masks[0][1]
    expected_draft = (history >= 0).any(dim=1).repeat_interleave(4)
    assert torch.equal(seen_draft_masks[0][1], expected_draft)

    # Eager DSpark decode skips the capture-only mask.
    seen_draft_masks.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    draft.forward_backbone(bonus, start_pos, history, cache_pool, draft_ctx)
    assert [mask for _, mask in seen_draft_masks] == [None, None, None]


def test_v41_engram_mhc_post_fusion_and_post_carry(monkeypatch):
    """Verify Engram mHC-post fusion, CPU parity, and CED post carry."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(17)
    config = _ced_stage_carry_config(engram_layers=[1])
    mapping = _mapping(0, 1, 1)
    model = DeepseekV41Model(config, mapping, None, "model", host_table=False)
    _initialize(model)
    engram_layer = model.layers[1].engram
    assert engram_layer is not None

    tokens = 5
    hidden = torch.randn(tokens, 4, config.hidden_size, dtype=torch.bfloat16)
    x_prev = torch.randn(tokens, config.hidden_size, dtype=torch.bfloat16)
    post = torch.rand(tokens, 4, dtype=torch.float32)
    comb = torch.rand(tokens, 4, 4, dtype=torch.float32)
    hashes = torch.randint(
        0,
        config.engram_num_embeddings[0],
        (tokens, engram_layer.n_hash_cols),
        dtype=torch.int64,
    )
    mask = torch.tensor([True, False, True, False, True], dtype=torch.bool)

    unfused_post = (
        post.unsqueeze(-1) * x_prev.float().unsqueeze(1)
        + torch.einsum("tik,tih->tkh", comb, hidden.float())
    ).to(torch.bfloat16)
    expected = engram_layer(unfused_post, hashes, mask, query_shard=None)
    fused_cpu = engram_layer(
        hidden, hashes, mask, query_shard=None, mhc_post=(x_prev, post, comb)
    )
    torch.testing.assert_close(fused_cpu, expected, rtol=0, atol=0)
    post_wide = torch.zeros(tokens, 8, dtype=torch.float32)
    post_wide[:, ::2] = post
    strided_cpu = engram_layer(
        hidden,
        hashes,
        mask,
        query_shard=None,
        mhc_post=(x_prev, post_wide[:, ::2], comb),
    )
    torch.testing.assert_close(strided_cpu, expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match="cannot be combined with out"):
        engram_layer(
            hidden,
            hashes,
            mask,
            query_shard=None,
            out=hidden,
            mhc_post=(x_prev, post, comb),
        )

    # _run_layer hands an unreduced hc=4 CUDA V41HCPost directly into
    # layer.engram via mhc_post without calling pending_post.finish().
    engram_calls = []
    finish_calls = []

    def fake_engram(h, h_ids, tok_mask, **kwargs):
        engram_calls.append(kwargs)
        return h

    def fake_layer_call(h, pre_mix, positions, image_mask, ctx, **kwargs):
        return h, pre_mix, None, None, None

    monkeypatch.setattr(model.layers[1].engram, "forward", fake_engram)
    monkeypatch.setattr(model.layers[1], "forward", fake_layer_call)
    monkeypatch.setattr(
        v41.V41HCPost,
        "finish",
        lambda self, res: (finish_calls.append(res), res)[1],
    )
    cuda_hidden = hidden.as_subclass(_FakeCudaTensor)
    cuda_x = x_prev.as_subclass(_FakeCudaTensor)
    cuda_post = post.as_subclass(_FakeCudaTensor)
    cuda_comb = comb.as_subclass(_FakeCudaTensor)
    pending = v41.V41HCPost(cuda_x, cuda_post, cuda_comb, None)
    state = v41.V41RowState(
        cuda_hidden,
        torch.zeros(tokens, 4),
        torch.arange(tokens, dtype=torch.int64),
        None,
        hashes.unsqueeze(1),
        mask,
        [],
    )
    ctx = _ctx(
        _DecodeBackend(state.positions, torch.zeros(tokens, dtype=torch.int64)),
        tokens,
        ForwardMode.EXTEND,
    )
    model._run_layer(
        model.layers[1],
        cuda_hidden,
        state.pre_mix,
        state,
        ctx,
        [],
        pending,
        None,
        stage_end=2,
    )
    assert not finish_calls
    assert len(engram_calls) == 1
    assert engram_calls[0]["mhc_post"] == (cuda_x, cuda_post, cuda_comb)
    assert "out" not in engram_calls[0]

    # decoder_forward carries self.layers[start]'s post directly into
    # self.layers[start + 1] as pending_post instead of finishing eagerly.
    no_engram_model = DeepseekV41Model(
        _ced_stage_carry_config(engram_layers=[]),
        mapping,
        None,
        "model",
        host_table=False,
    )
    carried_posts = []
    source_post = v41.V41HCPost(x_prev, post, comb, None)
    monkeypatch.setattr(no_engram_model, "_decoder_starts_at_source", lambda _ctx: True)
    monkeypatch.setattr(
        no_engram_model.layers[2],
        "forward",
        lambda h, pre_mix, *a, **k: (h, pre_mix, source_post, None, None),
    )

    def capture_next_layer(
        layer, h, pre_mix, st, c, cap, pending_post, er, *, stage_end, gate_rows=None
    ):
        carried_posts.append((layer.layer_id, pending_post))
        return h, pre_mix, None, None

    monkeypatch.setattr(no_engram_model, "_run_layer", capture_next_layer)
    dec_state = v41.V41RowState(
        hidden,
        torch.zeros(tokens, 4),
        torch.arange(tokens, dtype=torch.int64),
        None,
        None,
        None,
        [],
    )
    no_engram_model.decoder_forward(dec_state, ctx)
    assert carried_posts == [(3, source_post)]


def test_v41_hc_input_fp8_scale_layout_platform_selection(monkeypatch):
    """Verify _v41_hc_input_fp8_scale_layout across Blackwell, CDNA4, Hopper."""
    base = current_platform()
    blackwell = replace(base, vendor="nvidia", arch_version=ArchVersion(10, 0))
    cdna4 = replace(base, vendor="amd", arch_version=ArchVersion(9, 5))
    hopper = replace(base, vendor="nvidia", arch_version=ArchVersion(9, 0))
    monkeypatch.setattr(v41, "current_platform", lambda: blackwell)
    method = v41._ReferenceFp8LinearMethod(
        v41.v41_mxfp8_config(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[32, 32],
                scale_fmt="ue8m0",
            )
        )
    )
    cuda_res = torch.randn(2, 4, 256, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    method.projection_weight_scales = None
    assert v41._v41_hc_input_fp8_scale_layout(cuda_res, method) is None
    method.projection_weight_scales = torch.zeros(2, 2, dtype=torch.int32)
    assert v41._v41_hc_input_fp8_scale_layout(cuda_res, method) == "packed"
    # Non-128-aligned hidden widths cannot pack 4 group-32 exponents per word.
    odd_res = torch.randn(2, 4, 64, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    assert v41._v41_hc_input_fp8_scale_layout(odd_res, method) is None

    monkeypatch.setattr(v41, "current_platform", lambda: cdna4)
    method.projection_weight_scales = None
    assert v41._v41_hc_input_fp8_scale_layout(cuda_res, method) == "canonical"

    monkeypatch.setattr(v41, "current_platform", lambda: hopper)
    method.projection_weight_scales = torch.zeros(2, 2, dtype=torch.int32)
    assert v41._v41_hc_input_fp8_scale_layout(cuda_res, method) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_front_entry_without_pending_post_uses_canonical_fp8(monkeypatch):
    """Verify _front_entry passes canonical scale_layout with no post."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(23)
    config = _ced_stage_carry_config(engram_layers=[])
    model = DeepseekV41Model(config, _mapping(0, 1, 1), None, "model", host_table=False)
    _initialize(model)
    layer = model.layers[1].to("cuda")
    layer.attn_norm.weight.data = layer.attn_norm.weight.data.to(torch.bfloat16)

    tokens = 6
    residual = torch.randn(
        tokens, 4, config.hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    pre_mix = torch.rand(tokens, 4, dtype=torch.float32, device="cuda")
    out_res, x, codes, scales, mixes, captured = layer._front_entry(
        residual, pre_mix, pending_post=None, capture_input=False
    )
    assert captured is None
    assert out_res is residual
    assert len(mixes) == 3
    assert scales.dtype == torch.uint8
    assert scales.shape == (tokens, config.hidden_size // 32)
    ref_x, ref_codes, ref_scales = mhc_apply_pre_quantize_fp8(
        residual, pre_mix, layer.attn_norm.weight, layer.attn_norm.variance_epsilon
    )
    torch.testing.assert_close(x, ref_x, rtol=0, atol=0)
    torch.testing.assert_close(
        codes.view(torch.uint8), ref_codes.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(scales, ref_scales, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_nvidia
    or current_platform().arch_version.major != 10,
    reason="requires an SM100-family GPU",
)
def test_v41_fused_router_matches_the_unfused_router(monkeypatch):
    """Verify fused MegaGate matches unfused V4 routing at M >= min tokens."""
    from tokenspeed_kernel.thirdparty.cuda.mega_gate import is_bf16_mega_gate_available

    if not is_bf16_mega_gate_available():
        pytest.skip("requires deep_gemm.bf16_mega_gate")
    config = _loader_config()
    config.hidden_size = 512
    config.n_routed_experts = 8
    config.num_experts_per_tok = 2
    config.moe_intermediate_size = 128
    torch.manual_seed(29)
    tokens, experts = MEGA_GATE_MIN_TOKENS, config.n_routed_experts
    hidden = (torch.randn(tokens, config.hidden_size, device="cuda") * 0.05).bfloat16()
    gate_weight = (
        torch.randn(experts, config.hidden_size, device="cuda") * 0.05
    ).bfloat16()
    gate_weight[:, :experts] += (
        torch.eye(experts, device="cuda", dtype=torch.bfloat16) * 1.5
    )
    for row in range(tokens):
        primary = row % experts
        hidden[row, primary] = 2.0
        hidden[row, (primary + 3) % experts] = 1.6
    bias = torch.randn(experts, device="cuda", dtype=torch.float32) * 0.02
    bias_vl = torch.randn(experts, device="cuda", dtype=torch.float32) * 0.02
    image_mask = torch.arange(tokens, device="cuda") % 3 == 0

    for module in (v41, v4, expert_module):
        monkeypatch.setattr(module, "get_moe_backend", lambda: MoeBackend.TRITON)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        moe = v41.DeepseekV41MoE(
            config, _mapping(0, 1, 1), _quant(), 0, "ffn", None, None
        )
    with torch.no_grad():
        moe.gate.weight.copy_(gate_weight)
        moe.gate.e_score_correction_bias.copy_(bias)
    moe.gate.bias_vl = nn.Parameter(bias_vl, requires_grad=False)

    # Small batches below MEGA_GATE_MIN_TOKENS keep the unfused router.
    small = moe._compute_topk_output(hidden[:12], None)
    assert small.router_logits is not None

    for mask in (None, image_mask):
        fused = moe._compute_topk_output(hidden, mask)
        assert fused.router_logits is None  # The fused router served the batch.
        unfused = v4.DeepseekV4MoE._compute_topk_output(moe, hidden, mask)
        fused_order = torch.argsort(fused.topk_ids, dim=-1)
        unfused_order = torch.argsort(unfused.topk_ids, dim=-1)
        torch.testing.assert_close(
            fused.topk_ids.gather(1, fused_order).long(),
            unfused.topk_ids.gather(1, unfused_order).long(),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            fused.topk_weights.gather(1, fused_order),
            unfused.topk_weights.gather(1, unfused_order),
            atol=2e-3,
            rtol=2e-3,
        )


def test_v41_fused_router_keeps_int64_ids_for_mega_moe(monkeypatch):
    """MegaMoE keeps MegaGate's int64 IDs when routing is unstaged."""
    calls = []
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls))
    hidden = torch.randn(4, 256, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)

    mega_moe = _router_moe(experts=4, hidden=256)
    mega_moe.use_mega_moe = True
    mega_out = mega_moe._compute_topk_output(hidden, None)
    assert mega_out.router_logits is None
    assert mega_out.topk_ids.dtype == torch.int64

    plain_moe = _router_moe(experts=4, hidden=256)
    plain_moe.use_mega_moe = False
    plain_out = plain_moe._compute_topk_output(hidden, None)
    assert plain_out.router_logits is None
    assert plain_out.topk_ids.dtype == torch.int32


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@torch.inference_mode()
def test_ratio1_wkv_weights_proj_in_place_refresh_and_parity(device):
    """Verify fused ratio-1 wkv + weights_proj parity and in-place refresh."""
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    config = _config()
    torch.manual_seed(53)
    with torch.device(device):
        ratio2 = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            2,
            v41._ced_decoder_start(config),
            None,
            "layers.2.attn",
            aux_stream=None,
        )
        ratio1 = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            20,
            v41._ced_decoder_start(config),
            None,
            "layers.20.attn",
            aux_stream=None,
        )
    _initialize(ratio2)
    _initialize(ratio1)
    ratio2.prepare_wkv_weights_proj()
    ratio1.prepare_wkv_weights_proj()
    assert ratio2.fused_wkv_weights_proj is None
    assert ratio1.fused_wkv_weights_proj is not None
    assert "fused_wkv_weights_proj" not in ratio1.state_dict()
    addr = ratio1.fused_wkv_weights_proj.data_ptr()

    positions = torch.arange(8, device=device)
    requests = torch.zeros_like(positions)
    x = torch.randn(8, config.hidden_size, dtype=torch.bfloat16, device=device)
    b_fused = _Backend(positions, requests)
    got = ratio1(positions, x, _ctx(b_fused, 8, ForwardMode.EXTEND), reduce_output=True)

    ratio1.fused_wkv_weights_proj = None
    b_ref = _Backend(positions, requests)
    ref = ratio1(positions, x, _ctx(b_ref, 8, ForwardMode.EXTEND), reduce_output=True)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(
        b_fused.calls[-1][4], b_ref.calls[-1][4], rtol=1e-2, atol=1e-2
    )

    # ShardedStateLoader refresh updates the same buffer address in place.
    ratio1.prepare_wkv_weights_proj()
    addr = ratio1.fused_wkv_weights_proj.data_ptr()
    with torch.no_grad():
        ratio1.compressor.wkv.weight.add_(0.05)
        ratio1.indexer.weights_proj.weight.sub_(0.02)
    ratio1.prepare_wkv_weights_proj()
    assert ratio1.fused_wkv_weights_proj.data_ptr() == addr
    b_after = _Backend(positions, requests)
    got_after = ratio1(
        positions, x, _ctx(b_after, 8, ForwardMode.EXTEND), reduce_output=True
    )
    saved = ratio1.fused_wkv_weights_proj
    ratio1.fused_wkv_weights_proj = None
    b_after_ref = _Backend(positions, requests)
    ref_after = ratio1(
        positions, x, _ctx(b_after_ref, 8, ForwardMode.EXTEND), reduce_output=True
    )
    ratio1.fused_wkv_weights_proj = saved
    torch.testing.assert_close(got_after, ref_after, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_dsv41_prefill_aux_overlap_and_capture_match_eager(monkeypatch):
    """Verify aux_stream overlap and breakable capture match serial eager."""
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )
    from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod

    monkeypatch.setitem(
        global_server_args_dict, "disable_deepseek_v41_token_blacklist", True
    )
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    config = _config()
    config.hidden_size = 256
    config.num_attention_heads = config.o_groups = config.index_n_heads = 2
    config.head_dim, config.index_head_dim = 512, 128
    config.qk_rope_head_dim, config.q_lora_rank = 64, 128
    config.o_lora_rank = 128

    torch.manual_seed(61)
    with torch.device("cuda:0"):
        attn = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            20,
            v41._ced_decoder_start(config),
            v41_mxfp8_config(_quant()),
            "layers.20.attn",
            aux_stream=torch.cuda.Stream(),
        )
    _initialize(attn)
    for module in attn.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
            if isinstance(
                module.quant_method, (Fp8LinearMethod, v41._ReferenceFp8LinearMethod)
            ):
                module.quant_method.prepare_weight_scales(module)
    attn.prepare_output_projections()
    attn.prepare_wkv_weights_proj()

    backend = _backend("cuda:0", 2)
    tables = _tables("cuda:0")
    x = torch.randn(6, config.hidden_size, dtype=torch.bfloat16, device="cuda:0")

    # Eager prefill with aux_stream overlap and fused ratio-1 projection.
    backend.cache_pool.arena.buffer.zero_()
    meta = _extend(backend, tables, [6], [0], [0], [6])
    actual_overlap = attn(
        meta.positions, x, _ctx(backend, 6, ForwardMode.EXTEND), reduce_output=True
    )
    ref_global = backend.cache_pool.global_kv(20).clone()

    # Unfused serial baseline: no aux_stream overlap or fused projection.
    saved_fused = attn.fused_wkv_weights_proj
    saved_stream = attn.stream_fork.aux_stream
    attn.fused_wkv_weights_proj = None
    attn.stream_fork.aux_stream = None
    backend.cache_pool.arena.buffer.zero_()
    meta_ref = _extend(backend, tables, [6], [0], [0], [6])
    expected_serial = attn(
        meta_ref.positions, x, _ctx(backend, 6, ForwardMode.EXTEND), reduce_output=True
    )
    torch.testing.assert_close(actual_overlap, expected_serial, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(
        backend.cache_pool.global_kv(20), ref_global, rtol=0, atol=0
    )

    # Decode aux_stream overlap and fused ratio-1 projection match serial.
    attn.fused_wkv_weights_proj = saved_fused
    attn.stream_fork.aux_stream = saved_stream
    decode_x = torch.randn(2, config.hidden_size, dtype=torch.bfloat16, device="cuda:0")
    decode_before = backend.cache_pool.arena.buffer.clone()
    backend.refresh_decode_metadata(
        2,
        1,
        torch.tensor([0], device="cuda:0"),
        torch.tensor([7], device="cuda:0"),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=False,
    )
    backend.begin_indexer_forward()
    decode_meta = backend.query_metadata(ForwardMode.DECODE)
    decode_overlap = attn(
        decode_meta.positions,
        decode_x,
        _ctx(backend, 2, ForwardMode.DECODE),
        reduce_output=True,
    )
    decode_global = backend.cache_pool.global_kv(20).clone()

    backend.cache_pool.arena.buffer.copy_(decode_before)
    attn.fused_wkv_weights_proj = None
    attn.stream_fork.aux_stream = None
    backend.refresh_decode_metadata(
        2,
        1,
        torch.tensor([0], device="cuda:0"),
        torch.tensor([7], device="cuda:0"),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=False,
    )
    backend.begin_indexer_forward()
    decode_serial = attn(
        decode_meta.positions,
        decode_x,
        _ctx(backend, 2, ForwardMode.DECODE),
        reduce_output=True,
    )
    torch.testing.assert_close(decode_overlap, decode_serial, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(
        backend.cache_pool.global_kv(20), decode_global, rtol=0, atol=0
    )

    # Breakable captured prefill with fused projections matches serial eager.
    attn.fused_wkv_weights_proj = saved_fused
    attn.stream_fork.aux_stream = saved_stream
    cap = BreakableCapture(
        memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda")
    )
    with active_forward(_ctx(backend, 6, ForwardMode.EXTEND)):
        cap.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap.stream):
            for _ in range(2):
                backend.cache_pool.arena.buffer.zero_()
                capture_meta = _extend(backend, tables, [6], [0], [0], [6])
                attn(
                    capture_meta.positions,
                    x,
                    _ctx(backend, 6, ForwardMode.EXTEND),
                    reduce_output=True,
                )
        cap.stream.synchronize()
        backend.cache_pool.arena.buffer.zero_()
        capture_meta = _extend(backend, tables, [6], [0], [0], [6])
        ctx = _ctx(backend, 6, ForwardMode.EXTEND)
        with active_forward(ctx), cap:
            captured = attn(capture_meta.positions, x, ctx, reduce_output=True)
    torch.testing.assert_close(captured, expected_serial, rtol=1e-2, atol=1e-2)


def test_forward_mega_moe_defers_direct_routing_during_cuda_graph_capture(
    monkeypatch,
):
    """Verify forward_mega_moe stages routing during CUDA-graph capture."""
    calls = []
    monkeypatch.setattr(v41, "moe_topk", _fake_moe_topk(calls))
    monkeypatch.setattr(v4, "moe_topk", _fake_moe_topk(calls))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    moe = _router_moe()
    rows = 3
    staging = _cpu_staging(rows, 256, 2)
    x = torch.randn(rows, 256, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    moe.forward_mega_moe(x, None, rows, rows, None, None, staging)

    ((router_logits, router_kwargs),) = calls
    assert router_logits is None
    assert "out" not in router_kwargs
    ((experts_kwargs),) = moe.experts.calls
    assert all(
        a is b for a, b in zip(experts_kwargs["x_quantized"], staging.x_quantized)
    )
    assert experts_kwargs["routing_staged"] is False


class _DecodeBackend(_Backend):
    """Synthetic V4.1 backend supporting decode index-selection calls."""

    def prepare_global_selection(self, *args, **kwargs):
        """Return None; synthetic decode attention does not select global KV."""
        return None


def _ced_stage_carry_config(*, engram_layers: list[int]):
    """Build a small 4-layer V4.1 config with ced_decoder_start == 2."""
    config = _config()
    config.num_hidden_layers = 4
    config.compress_ratios = [0, 0, 1, 1]
    config.kv_source_layer_ids = [2]
    config.index_source_layer_ids = [2]
    config.candidate_source_layer_id = 2
    config.engram_layer_ids = list(engram_layers)
    config.engram_num_embeddings = config.engram_num_embeddings[: len(engram_layers)]
    return config


@torch.inference_mode()
def test_decode_carries_hc_post_across_ced_stage_boundaries(monkeypatch):
    """Verify decode carries unreduced V41HCPost across CED stage boundaries."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    torch.manual_seed(7121)
    config = _ced_stage_carry_config(engram_layers=[])
    model = DeepseekV41Model(config, _mapping(0, 1, 1), None, "model", host_table=False)
    _initialize(model)

    rows = 3
    ids = torch.tensor([1, 2, 3], dtype=torch.int64)
    positions = torch.tensor([5, 6, 7], dtype=torch.int64)
    requests = torch.tensor([0, 1, 2], dtype=torch.int64)
    decode_ctx = _ctx(_DecodeBackend(positions, requests), rows, ForwardMode.DECODE)

    enc_state = model.encoder_forward(
        ids,
        positions,
        decode_ctx,
        None,
        None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    assert isinstance(enc_state.pending, v41.V41HCPost)
    assert enc_state.pending.reduce_group is None
    with pytest.raises(ValueError, match="do not land"):
        enc_state.land_into(model.allocate_decoder_state(rows))

    narrow_state = model.narrowing_forward(enc_state, decode_ctx)
    assert isinstance(narrow_state.pending, v41.V41HCPost)
    assert narrow_state.pending.reduce_group is None
    carried_out, _ = model.decoder_forward(narrow_state, decode_ctx)

    # Compare against eagerly finishing pending posts at both boundaries.
    materialized_enc = replace(
        enc_state,
        hidden=enc_state.pending.finish(enc_state.hidden),
        pending=None,
    )
    ref_narrow = model.narrowing_forward(materialized_enc, decode_ctx)
    assert isinstance(ref_narrow.pending, v41.V41HCPost)
    materialized_narrow = replace(
        ref_narrow,
        hidden=ref_narrow.pending.finish(ref_narrow.hidden),
        pending=None,
    )
    ref_out, _ = model.decoder_forward(materialized_narrow, decode_ctx)
    torch.testing.assert_close(carried_out, ref_out, rtol=0, atol=0)

    # Decode-only DP rounds also carry across both stage boundaries.
    dp_decode_ctx = replace(
        decode_ctx, global_num_tokens=[rows, 2], all_decode_or_idle=True
    )
    dp_decode_enc = model.encoder_forward(
        ids,
        positions,
        dp_decode_ctx,
        None,
        None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    assert isinstance(dp_decode_enc.pending, v41.V41HCPost)
    dp_decode_narrow = model.narrowing_forward(dp_decode_enc, dp_decode_ctx)
    assert isinstance(dp_decode_narrow.pending, v41.V41HCPost)

    # A decode rank joining a prefilling DP peer must materialize at both
    # boundaries so narrowing can land into a captured decoder's fixed state.
    mixed_dp_ctx = replace(
        _ctx(_DecodeBackend(positions, requests), rows, ForwardMode.DECODE),
        global_num_tokens=[rows, 16],
        all_decode_or_idle=False,
    )
    assert not model._decoder_starts_at_source(mixed_dp_ctx)
    mixed_dp_enc = model.encoder_forward(
        ids,
        positions,
        mixed_dp_ctx,
        None,
        None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    assert mixed_dp_enc.pending is None
    mixed_dp_narrow = model.narrowing_forward(mixed_dp_enc, mixed_dp_ctx)
    assert mixed_dp_narrow.pending is None
    statics = model.allocate_decoder_state(rows + 2)
    mixed_dp_narrow.land_into(statics)
    assert not statics.hidden[rows:].any()
    dp_out, _ = model.decoder_forward(statics.leading(rows), mixed_dp_ctx)
    torch.testing.assert_close(dp_out, carried_out, rtol=0, atol=0)

    # Prefill completes pending posts at stage boundaries.
    extend_ctx = _ctx(_DecodeBackend(positions, requests), rows, ForwardMode.EXTEND)
    extend_enc = model.encoder_forward(
        ids,
        positions,
        extend_ctx,
        None,
        None,
        engram_hash_ids=None,
        engram_token_mask=None,
        image_mask=None,
    )
    assert extend_enc.pending is None
    extend_narrow = model.narrowing_forward(extend_enc, extend_ctx)
    assert extend_narrow.pending is None

    # Engram on ced_decoder_start or ced_decoder_start + 1 materializes first.
    engram_cfg = _ced_stage_carry_config(engram_layers=[2, 3])
    engram_model = DeepseekV41Model(
        engram_cfg, _mapping(0, 1, 1), None, "model", host_table=False
    )
    _initialize(engram_model)
    engram_model.initialize_engram(_Tokenizer())
    mask = torch.ones(rows, dtype=torch.bool)
    hashes = engram_model.engram_hash(ids, torch.full((rows, 3), -1), mask)
    engram_enc = engram_model.encoder_forward(
        ids,
        positions,
        decode_ctx,
        None,
        None,
        engram_hash_ids=hashes,
        engram_token_mask=mask,
        image_mask=None,
    )
    assert engram_enc.pending is None
    engram_narrow = engram_model.narrowing_forward(engram_enc, decode_ctx)
    assert engram_narrow.pending is None


@torch.inference_mode()
def test_packed_mhc_prepares_ced_boundary_layers():
    """Verify packed decode mHC weights prepare for CED boundary layers."""
    _require_packed_mhc()
    config = _config()
    config.hidden_size = 5120
    config.hc_sinkhorn_iters = 20
    config.engram_layer_ids = [1]
    config.engram_num_embeddings = [72]
    ced_start = 20
    with (
        pytest.MonkeyPatch.context() as patch,
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        patch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
        layers = {
            layer_id: DeepseekV41DecoderLayer(
                config,
                _mapping(0, 1, 1),
                layer_id,
                ced_start,
                None,
                f"layers.{layer_id}",
                None,
                None,
                None,
                eplb_load_stream=None,
            )
            for layer_id in (0, 1, ced_start, ced_start + 1)
        }
        for layer in layers.values():
            _initialize(layer)
            layer.prepare_decode_mhc_weights()
    assert layers[0].hc_attn_packed_weight is None
    assert layers[1].hc_attn_packed_weight is None
    assert layers[ced_start].hc_attn_packed_weight is not None
    assert layers[ced_start + 1].hc_attn_packed_weight is not None

    # Verify a captured M<=16 decode step on ced_start uses its packed weight.
    saver = TorchMemorySaverAdapter.create(enable=False, device="cuda")
    layer, forward = _packed_mhc_layer_case(16, 16, ForwardMode.DECODE, True)
    assert layer.layer_id == layer.ced_decoder_start
    layer.prepare_decode_mhc_weights()
    assert layer.hc_attn_packed_weight is not None
    graph, output = _capture_mhc_step(forward, saver)
    reference = output.clone()
    layer.hc_attn_packed_weight.zero_()
    graph.replay()
    assert not torch.equal(output, reference)


def test_v41_hc_post_pre_packed_decode_modes_and_fallback(monkeypatch):
    """Verify _v41_hc_post_pre packed FP8, y_bf16 elision, and staging."""
    rows, hidden = 4, 256
    residual = torch.randn(rows, 4, hidden, dtype=torch.bfloat16)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    pre, post = torch.rand(rows, 4), torch.rand(rows, 4)
    comb = torch.rand(rows, 4, 4)
    packed_weight = torch.zeros((16, 4, 3, 32, 4), dtype=torch.int32)
    hc_weights = (torch.zeros(24, 4 * hidden), torch.ones(3), torch.zeros(24))
    norm = v41.RMSNorm(hidden, eps=1e-5)
    staging = _cpu_staging(rows, hidden, 2)
    codes = torch.zeros((rows, hidden), dtype=torch.float8_e4m3fn)
    scales = torch.zeros((rows, hidden // 128), dtype=torch.int32)

    recorded: list[dict] = []

    def fake_bf16_boundary(*args):
        recorded.append({"quantize_mode": "none", "store_y_bf16": True})
        return residual + 1, x + 1, pre, post, comb

    def fake_fp8_boundary(*args, **kwargs):
        recorded.append(kwargs)
        mode = kwargs["quantize_mode"]
        y_out = x + 1 if kwargs["store_y_bf16"] else None
        if mode == "packed":
            return residual + 2, y_out, pre, post, comb, codes, scales
        return (
            residual + 3,
            y_out,
            pre,
            post,
            comb,
            kwargs["y_fp8_out"],
            kwargs["y_routed_sf_out"],
        )

    monkeypatch.setattr(v41, "try_mhc_decode_boundary", fake_bf16_boundary)
    monkeypatch.setattr(v41, "try_mhc_decode_boundary_quantize_fp8", fake_fp8_boundary)
    pending = v41.V41HCPost(x, post, comb, None)

    def run(*, quantize_fp8: bool, store_y_bf16: bool, fp8_staging):
        return v41._v41_hc_post_pre(
            residual,
            pre,
            pending,
            hc_weights=hc_weights,
            packed_weight=packed_weight,
            norm=norm,
            hc_norm_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            prefer_overlap=False,
            quantize_fp8=quantize_fp8,
            store_y_bf16=store_y_bf16,
            fp8_staging=fp8_staging,
        )

    res_bf16, y_bf16, mixes_bf16, quant_bf16 = run(
        quantize_fp8=False, store_y_bf16=True, fp8_staging=None
    )
    assert recorded[-1] == {"quantize_mode": "none", "store_y_bf16": True}
    assert y_bf16 is not None and mixes_bf16 is not None and quant_bf16 is None
    torch.testing.assert_close(res_bf16, residual + 1)

    res_p1, y_p1, _, quant_p1 = run(
        quantize_fp8=True, store_y_bf16=True, fp8_staging=None
    )
    assert recorded[-1] == {"quantize_mode": "packed", "store_y_bf16": True}
    assert y_p1 is not None and isinstance(quant_p1, v41.MXFP8Rows)
    assert quant_p1.codes is codes and quant_p1.scales is scales
    torch.testing.assert_close(res_p1, residual + 2)

    res_p0, y_p0, _, quant_p0 = run(
        quantize_fp8=True, store_y_bf16=False, fp8_staging=None
    )
    assert recorded[-1] == {"quantize_mode": "packed", "store_y_bf16": False}
    assert y_p0 is None and isinstance(quant_p0, v41.MXFP8Rows)
    assert quant_p0.codes is codes and quant_p0.scales is scales
    torch.testing.assert_close(res_p0, residual + 2)

    res_moe, y_moe, _, quant_moe = run(
        quantize_fp8=False, store_y_bf16=True, fp8_staging=staging
    )
    assert recorded[-1]["quantize_mode"] == "mega_moe"
    assert recorded[-1]["store_y_bf16"] is True
    assert recorded[-1]["y_fp8_out"] is staging.x
    assert recorded[-1]["y_routed_sf_out"] is staging.x_sf
    assert recorded[-1]["y_shared_sf_out"] is staging.shared_x_sf
    assert recorded[-1]["shared_sf_block_m"] == staging.shared_block_m
    assert y_moe is not None
    assert all(a is b for a, b in zip(quant_moe, staging.x_quantized))
    torch.testing.assert_close(res_moe, residual + 3)

    # Decline from packed decode falls through cleanly to MegaMHC, preserving
    # store_y_bf16=False.
    monkeypatch.setattr(v41, "try_mhc_decode_boundary", lambda *a, **k: None)
    monkeypatch.setattr(
        v41, "try_mhc_decode_boundary_quantize_fp8", lambda *a, **k: None
    )
    monkeypatch.setattr(
        v41,
        "try_mhc_shifted_post_pre_norm_quantize_fp8",
        lambda *a, **k: (
            residual + 4,
            x if k["store_y_bf16"] else None,
            pre,
            post,
            comb,
            codes,
            scales,
        ),
    )
    res_fb, y_fb, _, quant_fb = run(
        quantize_fp8=True, store_y_bf16=False, fp8_staging=None
    )
    assert y_fb is None and isinstance(quant_fb, v41.MXFP8Rows)
    torch.testing.assert_close(res_fb, residual + 4)

    res_fb_bf16, y_fb_bf16, _, quant_fb_bf16 = run(
        quantize_fp8=True, store_y_bf16=True, fp8_staging=None
    )
    assert y_fb_bf16 is x and isinstance(quant_fb_bf16, v41.MXFP8Rows)
    torch.testing.assert_close(res_fb_bf16, residual + 4)


class _StagingDenseFFN(_DenseFFN):
    """Dense FFN test double exposing CPU MegaMoE staging buffers."""

    def __init__(
        self,
        config,
        mapping,
        quant_config,
        layer_index,
        prefix,
        aux_stream,
        load_stream=None,
    ):
        super().__init__(
            config,
            mapping,
            quant_config,
            layer_index,
            prefix,
            aux_stream,
            load_stream=load_stream,
        )
        self.owns_ep_communication = True
        self.received_staging: list[MegaMoEStagingBuffers | None] = []

    def mega_moe_staging_buffers(self, num_tokens: int) -> MegaMoEStagingBuffers:
        """Return CPU MegaMoE staging buffers sized for ``num_tokens``."""
        return _cpu_staging(num_tokens, self.weight.shape[1], 2)

    def forward(
        self,
        x,
        input_ids,
        num_global_tokens,
        max_num_tokens_per_gpu,
        ctx,
        comm_manager,
        out=None,
        staging=None,
    ):
        """Record received staging views and return a deterministic BF16 row."""
        self.received_staging.append(staging)
        return x


def test_v41_decoder_layer_decode_elides_y_bf16_only_on_fp8_only_attn(monkeypatch):
    """Verify y_bf16 elision and direct MegaMoE staging across layer types."""
    config = _config()
    config.num_hidden_layers = 6
    config.index_source_layer_ids = [2, 3]
    config.kv_source_layer_ids = [3]
    config.candidate_source_layer_id = 3
    config.compress_ratios = [0, 0, 0, 2, 0, 0]
    config.engram_layer_ids = [4]
    config.engram_num_embeddings = [72]
    hidden = config.hidden_size
    monkeypatch.setattr(v41, "DeepseekV41MoE", _StagingDenseFFN)

    packed_calls: list[dict] = []

    def fake_bf16_boundary(*args):
        x_in, res_in, pre_in, post_in, comb_in = args[:5]
        packed_calls.append(
            {"rows": x_in.shape[0], "quantize_mode": "none", "store_y_bf16": True}
        )
        return res_in, x_in + 1, pre_in, post_in, comb_in

    def fake_fp8_boundary(*args, **kwargs):
        x_in, res_in, pre_in, post_in, comb_in = args[:5]
        rows_in = x_in.shape[0]
        packed_calls.append({"rows": rows_in, **kwargs})
        y_out = x_in + 1 if kwargs["store_y_bf16"] else None
        if kwargs["quantize_mode"] == "packed":
            return (
                res_in,
                y_out,
                pre_in,
                post_in,
                comb_in,
                torch.zeros((rows_in, hidden), dtype=torch.float8_e4m3fn),
                torch.zeros((rows_in, hidden // 128), dtype=torch.int32),
            )
        return (
            res_in,
            y_out,
            pre_in,
            post_in,
            comb_in,
            kwargs["y_fp8_out"],
            kwargs["y_routed_sf_out"],
        )

    monkeypatch.setattr(v41, "try_mhc_decode_boundary", fake_bf16_boundary)
    monkeypatch.setattr(v41, "try_mhc_decode_boundary_quantize_fp8", fake_fp8_boundary)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *a, **k: None)
    monkeypatch.setattr(
        v41, "try_mhc_shifted_post_pre_norm_quantize_fp8", lambda *a, **k: None
    )

    def make_layer(layer_id: int) -> DeepseekV41DecoderLayer:
        layer = DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            layer_id,
            ced_decoder_start=5,
            quant_config=_quant(),
            prefix=f"layers.{layer_id}",
            aux_stream=None,
            hc_stream=None,
            engram_storage=None,
            eplb_load_stream=None,
        )
        _initialize(layer)
        # Simulate prepared DeepGEMM int32 projection scales and packed weights.
        layer.attn.wq_a_wkv.quant_method.projection_weight_scales = torch.zeros(
            1, dtype=torch.int32
        )
        dummy_packed = torch.zeros((16, 4, 3, 32, 4), dtype=torch.int32)
        layer.hc_attn_packed_weight = dummy_packed
        layer.hc_ffn_packed_weight = dummy_packed
        return layer

    def run_layer(layer: DeepseekV41DecoderLayer, rows: int, mode: ForwardMode):
        attn_seen: list[tuple[torch.Tensor, object]] = []

        def fake_attn(
            positions,
            hidden_states,
            ctx,
            reduce_output,
            hidden_fp8=None,
            decoder_view=None,
        ):
            attn_seen.append((hidden_states, hidden_fp8))
            return torch.zeros_like(hidden_states)

        monkeypatch.setattr(layer.attn, "forward", fake_attn)
        residual = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
        pre = torch.full((rows, 4), 0.25)
        post = torch.full((rows, 4), 0.5)
        comb = torch.full((rows, 4, 4), 0.25)
        pending = v41.V41HCPost(
            torch.randn((rows, hidden), dtype=torch.bfloat16), post, comb, None
        )
        positions = torch.arange(rows)
        ctx = _ctx(_Backend(positions, torch.zeros_like(positions)), rows, mode)
        packed_calls.clear()
        layer.ffn.received_staging.clear()
        layer(
            residual,
            pre,
            positions,
            None,
            ctx,
            pending_post=pending,
            allow_ffn_reduce_fusion=False,
            capture_input=False,
            engram_prefetch=None,
        )
        return list(packed_calls), attn_seen, list(layer.ffn.received_staging)

    # Layer 1 (FP8-only attention): elides y_bf16 on single-wave decode and
    # stages MegaMoE directly on FFN up to _MHC_SINGLE_WAVE_MAX_ROWS (336).
    plain_layer = make_layer(1)
    for rows in (16, 336):
        calls, attn_seen, ffn_staged = run_layer(plain_layer, rows, ForwardMode.DECODE)
        assert len(calls) == 2
        assert calls[0]["quantize_mode"] == "packed"
        assert calls[0]["store_y_bf16"] is False
        assert calls[1]["quantize_mode"] == "mega_moe"
        assert calls[1]["store_y_bf16"] is True
        assert isinstance(attn_seen[0][1], v41.MXFP8Rows)
        assert attn_seen[0][0].shape == (rows, hidden)
        assert ffn_staged[0] is not None

    # Above single-wave capacity (337+ rows), decode bypasses packed CuTe so
    # full-SM MegaMHC handles both boundaries.
    multi_wave_calls, _, _ = run_layer(plain_layer, 337, ForwardMode.DECODE)
    assert multi_wave_calls == []

    # Prefill never uses the packed decode boundary.
    extend_calls, _, _ = run_layer(plain_layer, 16, ForwardMode.EXTEND)
    assert extend_calls == []

    # Indexer (layer 2), compressor/KV-source (layer 3), and Engram (layer 4)
    # must always materialize y_bf16 (never store_y_bf16=False).
    for layer_id, attr in (
        (2, "indexer"),
        (3, "compressor"),
        (4, "engram"),
    ):
        layer = make_layer(layer_id)
        if attr == "engram":
            assert layer.engram is not None
        else:
            assert getattr(layer.attn, attr) is not None
        calls, _, _ = run_layer(layer, 336, ForwardMode.DECODE)
        assert len(calls) == 2
        assert calls[0]["quantize_mode"] == "packed"
        assert calls[0]["store_y_bf16"] is True
        assert calls[1]["quantize_mode"] == "mega_moe"
        assert calls[1]["store_y_bf16"] is True


@pytest.mark.parametrize(
    ("use_packed", "mode"),
    [
        (True, ForwardMode.DECODE),
        (False, ForwardMode.EXTEND),
        (False, ForwardMode.DECODE),
    ],
    ids=["packed_decode", "mega_extend", "mega_decode"],
)
def test_v41_elided_y_bf16_real_attention_ignores_nan_pending_x(
    monkeypatch, use_packed, mode
):
    """Verify real DeepseekV41Attention ignores NaN hidden_states if elided."""
    torch.manual_seed(31)
    blackwell = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(10, 0)
    )
    monkeypatch.setattr(v41, "current_platform", lambda: blackwell)
    config = _config()
    config.num_hidden_layers = 4
    config.index_source_layer_ids = []
    config.kv_source_layer_ids = []
    config.candidate_source_layer_id = 3
    config.compress_ratios = [0, 0, 0, 0]
    config.engram_layer_ids = []
    config.engram_num_embeddings = []
    hidden = config.hidden_size
    monkeypatch.setattr(v41, "DeepseekV41MoE", _StagingDenseFFN)

    with set_default_torch_dtype(torch.bfloat16):
        layer = DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            1,
            ced_decoder_start=3,
            quant_config=_quant(),
            prefix="layers.1",
            aux_stream=None,
            hc_stream=None,
            engram_storage=None,
            eplb_load_stream=None,
        )
        _initialize(layer)
    layer.attn.wq_a_wkv.quant_method.projection_weight_scales = torch.zeros(
        1, dtype=torch.int32
    )
    packed_weight = (
        torch.zeros((16, 4, 3, 32, 4), dtype=torch.int32) if use_packed else None
    )
    layer.hc_attn_packed_weight = packed_weight
    layer.hc_ffn_packed_weight = packed_weight

    rows = 4
    residual = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    clean_x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    codes, scales = v41.v41_quantize_fp8(clean_x)
    pre = torch.full((rows, 4), 0.25)
    post = torch.full((rows, 4), 0.5)
    comb = torch.full((rows, 4, 4), 0.25)
    positions = torch.arange(rows)

    seen_attn_store_flags: list[bool] = []
    seen_ffn_store_flags: list[bool] = []

    def fake_fp8_boundary(*args, **kwargs):
        x_in, res_in, pre_in, post_in, comb_in = args[:5]
        if kwargs.get("y_fp8_out") is not None:
            seen_ffn_store_flags.append(kwargs["store_y_bf16"])
            return (
                res_in,
                x_in,
                pre_in,
                post_in,
                comb_in,
                kwargs["y_fp8_out"],
                kwargs["y_routed_sf_out"],
            )
        seen_attn_store_flags.append(kwargs["store_y_bf16"])
        y_out = clean_x if kwargs["store_y_bf16"] else None
        return res_in, y_out, pre_in, post_in, comb_in, codes, scales

    monkeypatch.setattr(v41, "try_mhc_decode_boundary", lambda *a, **k: None)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *a, **k: None)
    if use_packed:
        monkeypatch.setattr(
            v41, "try_mhc_decode_boundary_quantize_fp8", fake_fp8_boundary
        )
        monkeypatch.setattr(
            v41, "try_mhc_shifted_post_pre_norm_quantize_fp8", lambda *a, **k: None
        )
    else:
        monkeypatch.setattr(v41, "mhc_shifted_supports_elided_y_bf16", lambda *a: True)
        monkeypatch.setattr(
            v41, "try_mhc_decode_boundary_quantize_fp8", lambda *a, **k: None
        )
        monkeypatch.setattr(
            v41, "try_mhc_shifted_post_pre_norm_quantize_fp8", fake_fp8_boundary
        )

    nan_pending = v41.V41HCPost(
        torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16),
        post,
        comb,
        None,
    )
    ctx_elided = _ctx(_Backend(positions, torch.zeros_like(positions)), rows, mode)
    # Scope the reference block-scale GEMM so CPU projections work on GPU hosts.
    with kernel_override("gemm", "mm", "torch_mm_fp8_blockscale"):
        _, _, elided_post, _, _ = layer(
            residual,
            pre,
            positions,
            None,
            ctx_elided,
            pending_post=nan_pending,
            allow_ffn_reduce_fusion=False,
            capture_input=False,
            engram_prefetch=None,
        )
        assert seen_attn_store_flags == [False]
        assert seen_ffn_store_flags == [True]
        assert elided_post is not None and torch.isfinite(elided_post.x).all()

        # Non-elided baseline gives clean_x to the same real attention forward.
        monkeypatch.setattr(
            layer.attn, "reads_bf16_hidden_states", lambda *a, **k: True
        )
        clean_pending = v41.V41HCPost(clean_x, post, comb, None)
        ctx_ref = _ctx(_Backend(positions, torch.zeros_like(positions)), rows, mode)
        _, _, ref_post, _, _ = layer(
            residual,
            pre,
            positions,
            None,
            ctx_ref,
            pending_post=clean_pending,
            allow_ffn_reduce_fusion=False,
            capture_input=False,
            engram_prefetch=None,
        )
    assert seen_attn_store_flags == [False, True]
    assert seen_ffn_store_flags == [True, True]
    assert ref_post is not None
    torch.testing.assert_close(elided_post.x, ref_post.x, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_megamhc_elided_y_bf16_staged_prefill_ignores_nan_pending_x(monkeypatch):
    """Verify staged prefill attention ignores NaN hidden_states if elided."""
    torch.manual_seed(43)
    config = _config()
    config.hidden_size = 256
    config.moe_intermediate_size = 256
    config.num_attention_heads = 64
    config.o_groups = 8
    config.index_n_heads = 2
    config.head_dim, config.index_head_dim = 512, 128
    config.qk_rope_head_dim, config.q_lora_rank = 64, 128
    config.o_lora_rank = 128
    config.num_hidden_layers = 4
    config.index_source_layer_ids = []
    config.kv_source_layer_ids = []
    config.candidate_source_layer_id = 3
    config.compress_ratios = [0, 0, 0, 0]
    config.engram_layer_ids = []
    config.engram_num_embeddings = []
    hidden = config.hidden_size
    monkeypatch.setattr(v41, "DeepseekV41MoE", _StagingDenseFFN)

    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        layer = DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            1,
            ced_decoder_start=3,
            quant_config=_quant(),
            prefix="layers.1",
            aux_stream=None,
            hc_stream=None,
            engram_storage=None,
            eplb_load_stream=None,
        )
        _initialize(layer)
    for module in layer.modules():
        if isinstance(module, LinearBase) and module.quant_method is not None:
            module.quant_method.process_weights_after_loading(module)
    layer.attn.prepare_output_projections()
    layer.attn.prepare_fused_decode()
    if layer.attn.fused_q_weight is None:
        pytest.skip("requires fused staged prefill attention")
    layer.hc_attn_packed_weight = None
    layer.hc_ffn_packed_weight = None

    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    rows = 8
    _extend(backend, tables, [4, 4], [2, 2], [0, 0], [6, 6])
    ctx = _ctx(backend, rows, ForwardMode.EXTEND)
    backend.prepare_prefill_stage(ctx, rows, decoder=False)
    assert backend.prefill_stage is not None

    residual = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device="cuda")
    clean_x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    codes, scales = v41.v41_quantize_fp8(clean_x)
    pre = torch.full((rows, 4), 0.25, device="cuda")
    post = torch.full((rows, 4), 0.5, device="cuda")
    comb = torch.full((rows, 4, 4), 0.25, device="cuda")
    positions = backend.query_metadata(ForwardMode.EXTEND).positions

    seen_attn_store_flags: list[bool] = []

    def fake_mega_mhc_fp8(*args, **kwargs):
        x_in, res_in, pre_in, post_in, comb_in = args[:5]
        if kwargs.get("y_fp8_out") is not None:
            return (
                res_in,
                x_in,
                pre_in,
                post_in,
                comb_in,
                kwargs["y_fp8_out"],
                kwargs["y_routed_sf_out"],
            )
        seen_attn_store_flags.append(kwargs["store_y_bf16"])
        y_out = clean_x if kwargs["store_y_bf16"] else None
        return res_in, y_out, pre_in, post_in, comb_in, codes, scales

    monkeypatch.setattr(v41, "mhc_shifted_supports_elided_y_bf16", lambda *a: True)
    monkeypatch.setattr(v41, "try_mhc_decode_boundary", lambda *a, **k: None)
    monkeypatch.setattr(
        v41, "try_mhc_decode_boundary_quantize_fp8", lambda *a, **k: None
    )
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", lambda *a, **k: None)
    monkeypatch.setattr(
        v41, "try_mhc_shifted_post_pre_norm_quantize_fp8", fake_mega_mhc_fp8
    )

    nan_pending = v41.V41HCPost(
        torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device="cuda"),
        post,
        comb,
        None,
    )
    _, _, elided_post, _, _ = layer(
        residual,
        pre,
        positions,
        None,
        ctx,
        pending_post=nan_pending,
        allow_ffn_reduce_fusion=False,
        capture_input=False,
        engram_prefetch=None,
    )
    assert seen_attn_store_flags == [False]
    assert elided_post is not None and torch.isfinite(elided_post.x).all()

    monkeypatch.setattr(layer.attn, "reads_bf16_hidden_states", lambda *a, **k: True)
    clean_pending = v41.V41HCPost(clean_x, post, comb, None)
    _, _, ref_post, _, _ = layer(
        residual,
        pre,
        positions,
        None,
        ctx,
        pending_post=clean_pending,
        allow_ffn_reduce_fusion=False,
        capture_input=False,
        engram_prefetch=None,
    )
    assert seen_attn_store_flags == [False, True]
    assert ref_post is not None
    torch.testing.assert_close(elided_post.x, ref_post.x, rtol=0, atol=0)


def test_warmup_mega_mhc_warms_both_store_y_bf16_variants(monkeypatch):
    """Verify MegaMHC startup warmup exercises store_y_bf16=True and False."""
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    config = _config()
    config.hidden_size = 1024
    config.num_attention_heads = config.o_groups = 4
    config.q_lora_rank = config.o_lora_rank = 64
    config.moe_intermediate_size = 256
    config.engram_layer_ids = []
    model = _TinyCompressorAndLayerWarmupModel(config)

    seen_fp8: set[tuple[int, bool]] = set()
    seen_bf16: set[int] = set()

    def fake_fp8(x, res, pre, post, comb, *rest, store_y_bf16, **kwargs):
        seen_fp8.add((x.shape[0], store_y_bf16))
        y_out = x if store_y_bf16 else None
        return res, y_out, pre, post, comb, x, pre

    def fake_bf16(x, res, pre, post, comb, *rest):
        seen_bf16.add(x.shape[0])
        return res, x, pre, post, comb

    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm_quantize_fp8", fake_fp8)
    monkeypatch.setattr(v41, "try_mhc_shifted_post_pre_norm", fake_bf16)

    v41._warmup_mega_mhc([model.layer], max_tokens=24)
    expected_counts = set(v41._mega_mhc_warmup_counts(24))
    assert seen_bf16 == expected_counts
    expected_fp8: set[tuple[int, bool]] = set()
    for rows in expected_counts:
        expected_fp8.add((rows, True))
        expected_fp8.add((rows, False))
    assert seen_fp8 == expected_fp8


class _DecodeMhcWarmupHost(BaseCausalLM):
    """Minimal BaseCausalLM host for V4.1 decode mHC warmup tests."""

    def __init__(self, layer: DeepseekV41DecoderLayer):
        super().__init__(
            config=SimpleNamespace(), mapping=_mapping(0, 1, 1), encoder_only=True
        )
        self.layer = layer
        self.monokernel = None

    def post_load_weights(self) -> None:
        """Delegate post-load preparation to DeepseekV41ForCausalLM."""
        DeepseekV41ForCausalLM.post_load_weights(self)

    def post_quant_warmup(self) -> None:
        """Delegate post-quant warmup to DeepseekV41ForCausalLM."""
        DeepseekV41ForCausalLM.post_quant_warmup(self)


def test_v41_prepare_decode_mhc_weights_warms_reachable_variants(monkeypatch):
    """Verify prepare_decode_mhc_weights passes only reachable CuTe variants."""
    blackwell = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(10, 0)
    )
    monkeypatch.setattr(v41, "current_platform", lambda: blackwell)
    config = _config()
    config.num_hidden_layers = 4
    config.index_source_layer_ids = [2]
    config.kv_source_layer_ids = []
    config.candidate_source_layer_id = 3
    config.compress_ratios = [0, 0, 0, 0]
    config.engram_layer_ids = []
    config.engram_num_embeddings = []
    mega_moe_ffn = _router_moe()
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)

    recorded: list[tuple[bool, tuple[tuple[str, bool], ...] | None]] = []

    def fake_prepare(weight, sinkhorn_iters, *, out, variants=None):
        recorded.append((weight is active_layer.hc_attn_fn, variants))
        return torch.zeros(1, dtype=torch.int32)

    def fake_prepare_ffn(weight, sinkhorn_iters, *, overlap, out, variants):
        assert not overlap
        packed = v41.prepare_mhc_decode_weight(
            weight, sinkhorn_iters, out=out, variants=variants
        )
        return packed, None

    monkeypatch.setattr(v41, "prepare_mhc_decode_weight", fake_prepare)
    monkeypatch.setattr(v41, "prepare_mhc_decode_ffn", fake_prepare_ffn)

    # BF16 attention + dense FFN warms only BF16 ("none", True).
    with set_default_torch_dtype(torch.bfloat16):
        bf16_layer = DeepseekV41DecoderLayer(
            config,
            _mapping(0, 1, 1),
            1,
            ced_decoder_start=3,
            quant_config=None,
            prefix="layers.1",
            aux_stream=None,
            hc_stream=None,
            engram_storage=None,
            eplb_load_stream=None,
        )
    active_layer = bf16_layer
    bf16_layer.prepare_decode_mhc_weights()
    assert recorded == [
        (True, (("none", True),)),
        (False, (("none", True),)),
    ]

    # Plain FP8 attention warms ("packed", True) and ("packed", False); an
    # indexer layer warms only ("packed", True).
    for layer_id, expected_attn in (
        (1, (("packed", True), ("packed", False))),
        (2, (("packed", True),)),
    ):
        recorded.clear()
        with set_default_torch_dtype(torch.bfloat16):
            fp8_layer = DeepseekV41DecoderLayer(
                config,
                _mapping(0, 1, 1),
                layer_id,
                ced_decoder_start=3,
                quant_config=_quant(),
                prefix=f"layers.{layer_id}",
                aux_stream=None,
                hc_stream=None,
                engram_storage=None,
                eplb_load_stream=None,
            )
        fp8_layer.attn.wq_a_wkv.quant_method.projection_weight_scales = torch.zeros(
            1, dtype=torch.int32
        )
        active_layer = fp8_layer
        fp8_layer.prepare_decode_mhc_weights()
        assert recorded == [
            (True, expected_attn),
            (False, (("none", True),)),
        ]

    # MegaMoE with fused shared expert warms ("mega_moe", True) on FFN; without
    # fused shared expert it falls back to ("none", True).
    fp8_layer.ffn = mega_moe_ffn
    for fused, expected_ffn in (
        (True, (("mega_moe", True),)),
        (False, (("none", True),)),
    ):
        recorded.clear()
        mega_moe_ffn.shared_expert_fused = fused
        fp8_layer.prepare_decode_mhc_weights()
        assert recorded == [
            (True, (("packed", True),)),
            (False, expected_ffn),
        ]

    # Decode monokernel adds ("none", True) on FP8 attention for _front_entry.
    recorded.clear()
    fp8_layer.decode_monokernel = True
    mega_moe_ffn.shared_expert_fused = True
    fp8_layer.prepare_decode_mhc_weights()
    assert recorded == [
        (True, (("packed", True), ("none", True))),
        (False, (("mega_moe", True),)),
    ]

    # post_load_weights before fuse_shared_expert must not prematurely warm
    # ("none", True) on FFN; post_quant_warmup warms only ("mega_moe", True)
    # once fusion runs, and later post_load_weights refreshes in place.
    fp8_layer.decode_monokernel = False
    fp8_layer.hc_attn_packed_weight = None
    fp8_layer.hc_ffn_packed_weight = None
    mega_moe_ffn.shared_expert_fused = False

    host = _DecodeMhcWarmupHost(fp8_layer)
    monkeypatch.setattr(fp8_layer.attn, "prepare_output_projections", lambda: None)
    monkeypatch.setattr(fp8_layer.attn, "prepare_fused_decode", lambda: None)
    monkeypatch.setattr(fp8_layer.attn, "prepare_joint_query", lambda: None)
    monkeypatch.setattr(fp8_layer.attn, "prepare_joint_compressor", lambda: None)
    monkeypatch.setattr(fp8_layer, "prepare_shifted_mhc_weights", lambda: None)
    monkeypatch.setattr(
        v41._ReferenceFp8LinearMethod,
        "prepare_weight_scales",
        lambda self, _m: None,
    )
    monkeypatch.setattr(v41, "_warmup_query_projections", lambda *a, **k: None)
    monkeypatch.setattr(v41, "_max_forward_tokens", lambda: 64)
    monkeypatch.setattr(v41, "_decode_all_reduce_rows", lambda: 16)
    monkeypatch.setattr(mega_moe_ffn, "warmup", lambda: None)
    monkeypatch.setattr(mega_moe_ffn, "warmup_router", lambda _max_tokens: None)

    refresh_outs: list[tuple[bool, torch.Tensor | None, object]] = []

    def track_prepare(weight, sinkhorn_iters, *, out, variants=None):
        refresh_outs.append((weight is fp8_layer.hc_attn_fn, out, variants))
        return torch.zeros(1, dtype=torch.int32) if out is None else out

    monkeypatch.setattr(v41, "prepare_mhc_decode_weight", track_prepare)

    # First post_load_weights (before run_post_load_hooks / fuse_shared_expert).
    host.post_load_weights()
    assert refresh_outs == []

    # Fusion completes, then post_quant_warmup warms the final variants.
    mega_moe_ffn.shared_expert_fused = True
    host.post_quant_warmup()
    assert refresh_outs == [
        (True, None, (("packed", True),)),
        (False, None, (("mega_moe", True),)),
    ]
    attn_buf = fp8_layer.hc_attn_packed_weight
    ffn_buf = fp8_layer.hc_ffn_packed_weight
    assert attn_buf is not None and ffn_buf is not None

    # Subsequent post_load_weights (weight reload) refreshes existing buffers.
    refresh_outs.clear()
    host.post_load_weights()
    assert refresh_outs == [
        (True, attn_buf, (("packed", True),)),
        (False, ffn_buf, (("mega_moe", True),)),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_eplb_staged_load_overlap_eager_and_cudagraph(monkeypatch):
    """Verify staged EPLB load recording dispatches on load_stream_fork.

    Checks that open-window eager forwards and CUDA graph captures launch
    ``kernel_record_expert_load`` on ``load_stream_fork.aux_stream`` (rather
    than inline on the main stream), that closed-window eager forwards skip
    launching it, and that replaying the graph respects device-side
    ``recording_enabled`` toggles.
    """
    from tokenspeed_kernel.ops.moe import EplbDispatch

    from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask
    from tokenspeed.runtime.utils.cuda_stream import graph_branches_overlap

    device = torch.device("cuda")
    rows, hidden, top_k, num_phys = 8, 256, 2, 6
    load_stream = torch.cuda.Stream(device=device)

    staged_ids_src = torch.tensor(
        [[0, 1], [2, 3], [4, 5], [0, 2], [1, 3], [4, 0], [5, 1], [2, 4]],
        dtype=torch.int64,
        device=device,
    )
    staged_weights_src = torch.full(
        (rows, top_k), 0.5, dtype=torch.float32, device=device
    )

    def _cuda_moe_topk(_logits, _k, *_args, **kwargs):
        out = kwargs["out"]
        mask = kwargs.get("token_mask")
        if mask is None:
            out[0].copy_(staged_weights_src)
            out[1].copy_(staged_ids_src)
        else:
            filler = ~mask[:, None]
            out[0].copy_(staged_weights_src.masked_fill(filler, 0.0))
            out[1].copy_(staged_ids_src.masked_fill(filler, -1))
        return out

    recorded_streams: list[torch.cuda.Stream] = []
    real_record_load = v4.kernel_record_expert_load

    def _observe_record_load(*args, **kwargs):
        recorded_streams.append(torch.cuda.current_stream(device=device))
        return real_record_load(*args, **kwargs)

    monkeypatch.setattr(v41, "moe_topk", _cuda_moe_topk)
    monkeypatch.setattr(v4, "moe_topk", _cuda_moe_topk)
    monkeypatch.setattr(v4, "kernel_record_expert_load", _observe_record_load)

    moe = _router_moe(experts=4, hidden=hidden, top_k=top_k)
    moe.load_stream_fork = v4.StreamFork(load_stream)
    row_mask = ExpertLoadRowMask(_mapping(0, 1, 1), local_rows=True)
    row_mask.reserve(rows, device=device)
    row_mask.recording_enabled = torch.ones((), dtype=torch.bool, device=device)
    row_mask.set_recording_enabled(True)
    physical_load = torch.zeros(num_phys, dtype=torch.int64, device=device)
    dispatch = EplbDispatch(
        torch.arange(4, dtype=torch.int32, device=device).unsqueeze(1).repeat(1, 2),
        torch.ones(4, dtype=torch.int32, device=device),
        physical_load,
        row_mask.recording_enabled,
        source_rank=0,
    )
    moe.eplb_routing = dispatch, row_mask

    staging = MegaMoEStagingBuffers(
        x=torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device),
        x_sf=torch.empty(rows, hidden // 128, dtype=torch.int32, device=device),
        shared_x_sf=torch.empty(rows, hidden // 128, dtype=torch.int32, device=device),
        shared_block_m=64,
        topk_weights=torch.empty(rows, top_k, dtype=torch.float32, device=device),
        topk_idx=torch.empty(rows, top_k, dtype=torch.int64, device=device),
    )
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device)

    # Open-window eager forward dispatches load recording on load_stream.
    moe.forward_mega_moe(x, None, rows, rows, None, None, staging)
    assert recorded_streams == [load_stream]
    staging.topk_idx.fill_(-1)
    torch.cuda.synchronize(device)
    expected_all = torch.bincount(staged_ids_src.flatten(), minlength=num_phys)
    assert torch.equal(physical_load, expected_all)

    # Closed window skips recording completely in eager mode.
    recorded_streams.clear()
    physical_load.zero_()
    row_mask.set_recording_enabled(False)
    moe.forward_mega_moe(x, None, rows, rows, None, None, staging)
    torch.cuda.synchronize(device)
    assert recorded_streams == []
    assert torch.equal(physical_load, torch.zeros_like(physical_load))

    # CUDA graph capture with live_token_mask dispatches on load_stream when
    # graph branches overlap and respects device-side recording_enabled toggles.
    live_mask = torch.tensor(
        [True, False, True, True, False, True, False, True],
        dtype=torch.bool,
        device=device,
    )
    # Warm up the recording kernel before graph capture.
    row_mask.set_recording_enabled(True)
    moe.forward_mega_moe(
        x, None, rows, rows, None, None, staging, live_token_mask=live_mask
    )
    torch.cuda.synchronize(device)
    recorded_streams.clear()
    physical_load.zero_()
    row_mask.set_recording_enabled(False)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_stream = torch.cuda.current_stream(device=device)
        moe.forward_mega_moe(
            x, None, rows, rows, None, None, staging, live_token_mask=live_mask
        )
    expected_capture_stream = (
        load_stream if graph_branches_overlap() else capture_stream
    )
    assert recorded_streams == [expected_capture_stream]

    # Replay with recording disabled leaves physical_load zero.
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(physical_load, torch.zeros_like(physical_load))

    # Replay with recording enabled records live rows and joins before reuse.
    row_mask.set_recording_enabled(True)
    graph.replay()
    staging.topk_idx.fill_(-1)
    torch.cuda.synchronize(device)
    expected_live = torch.bincount(
        staged_ids_src[live_mask].flatten(), minlength=num_phys
    )
    assert torch.equal(physical_load, expected_live)
